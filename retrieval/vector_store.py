"""
Vector store module for the offline multimodal RAG system.

Manages a persistent ChromaDB collection backed by sentence-transformers
embeddings. Chunking is handled upstream; this module stores one chunk at a time.
"""

import hashlib
import os
import re
import sys
from pathlib import Path
from typing import Dict, List

import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover - declared in project requirements
    BM25Okapi = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CHROMA_DB_PATH, EMBEDDING_MODEL, TOP_K

COLLECTION_NAME = "documents"


class VectorStore:
    """Persistent ChromaDB-backed vector store with local sentence-transformer embeddings."""

    def __init__(self):
        self._embedder = self._load_embedder()
        self._reranker = self._load_reranker()
        self._client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        self._collection = self._client.get_or_create_collection(COLLECTION_NAME)

    @staticmethod
    def _load_embedder() -> SentenceTransformer:
        """Load the embedding model from local cache first to avoid offline hub warnings."""
        try:
            return SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
        except Exception:
            return SentenceTransformer(EMBEDDING_MODEL)

    def _load_reranker(self):
        """Load a local cross-encoder reranker when available on CPU.

        The project is designed to stay offline-first. If a local model path is
        configured via RERANK_MODEL_PATH, that path is used; otherwise the
        default sentence-transformers cross-encoder is tried as a local cacheable
        option. If loading fails, we silently disable reranking instead of
        breaking retrieval.
        """
        model_path = os.getenv("RERANK_MODEL_PATH")
        if model_path and os.path.exists(model_path):
            try:
                return CrossEncoder(model_path, device="cpu")
            except Exception:
                return None

        default_name = os.getenv("RERANK_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        try:
            return CrossEncoder(default_name, device="cpu", local_files_only=True)
        except Exception:
            return None

    def _rerank_candidates(self, query: str, candidates: List[Dict]) -> List[Dict]:
        """Re-rank the top hybrid candidates with a local cross-encoder."""
        reranker = getattr(self, "_reranker", None)
        if not candidates or reranker is None:
            return candidates

        pairs = [(query, c["text"]) for c in candidates]
        try:
            scores = reranker.predict(pairs)
            ranked = sorted(
                zip(candidates, scores),
                key=lambda item: float(item[1]),
                reverse=True,
            )
            return [hit for hit, _ in ranked]
        except Exception:
            return candidates

    def store_chunks(self, chunks: List[Dict]) -> int:
        """
        Embed and store a batch of chunks produced by ingestion/chunker.py.

        Each chunk must have the shape::

            {"text": str, "metadata": {"source": str, "file_type": str,
                                        "page_or_timestamp": str, ...}}

        A stable ID is derived from sha256(text + source) so exact duplicates
        (same text from the same source file) are silently skipped.

        Args:
            chunks: List of chunk dicts as returned by chunk_text().

        Returns:
            Number of chunks actually written (0 means all were duplicates).
        """
        if not chunks:
            return 0

        # Build candidate ids, de-duplicating *within this batch* first
        # (e.g. a document with repeated headers/boilerplate can otherwise
        # produce two chunks with the same text+source, which ChromaDB's
        # .get()/.add() calls reject as duplicate ids in a single call).
        candidates_by_id: Dict[str, Dict] = {}
        for chunk in chunks:
            text = chunk["text"]
            source = chunk["metadata"].get("source", "")
            chunk_id = hashlib.sha256(f"{text}{source}".encode()).hexdigest()
            candidates_by_id[chunk_id] = {"id": chunk_id, "text": text, "metadata": chunk["metadata"]}
        candidates: List[Dict] = list(candidates_by_id.values())

        # Filter out ids already present in the collection
        existing_ids = set(
            self._collection.get(ids=[c["id"] for c in candidates])["ids"]
        )
        new_chunks = [c for c in candidates if c["id"] not in existing_ids]

        if not new_chunks:
            return 0

        # Batch-embed all new chunks in one call
        texts = [c["text"] for c in new_chunks]
        embeddings = self._embedder.encode(texts, show_progress_bar=False).tolist()

        self._collection.add(
            ids=[c["id"] for c in new_chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=[c["metadata"] for c in new_chunks],
        )
        return len(new_chunks)

    def search(
        self,
        query: str,
        top_k: int = None,
        file_type: str = None,
        source: str = None,
    ) -> List[Dict]:
        """
        Find the most relevant chunks using hybrid retrieval:
        dense ChromaDB similarity + lexical BM25 keyword scoring via RRF.

        Args:
            query:     Natural-language query string.
            top_k:     Number of results to return. Defaults to TOP_K from config.
            file_type: If set, restrict results to chunks whose metadata
                       ``file_type`` equals this value (e.g. ``"pdf"``).
            source:    If set, restrict results to chunks from this filename
                       (e.g. ``"report.pdf"``).

        Returns:
            List of {"text": str, "metadata": dict, "score": float} sorted
            by descending relevance score.
        """
        if top_k is not None and top_k <= 0:
            return []

        where: Dict | None = None
        if file_type and source:
            where = {"$and": [{"file_type": {"$eq": file_type}},
                              {"source":    {"$eq": source}}]}
        elif file_type:
            where = {"file_type": {"$eq": file_type}}
        elif source:
            where = {"source": {"$eq": source}}

        get_kwargs = {"where": where} if where else {}
        collection_data = self._collection.get(include=["documents", "metadatas"], **get_kwargs)
        all_ids = collection_data.get("ids", [])
        all_docs = collection_data.get("documents", [])
        all_metas = collection_data.get("metadatas", [])

        if not all_ids:
            return []

        if not query or not query.strip():
            return []

        limit = TOP_K if top_k is None else top_k
        pool_k = max(15, limit)

        # Dense retrieval candidate pool
        dense_k = min(pool_k, len(all_ids))

        query_embedding = self._embedder.encode(query).tolist()
        dense_kwargs: Dict = {
            "query_embeddings": [query_embedding],
            "n_results": dense_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            dense_kwargs["where"] = where

        dense_results = self._collection.query(**dense_kwargs)
        dense_ids = dense_results.get("ids", [[]])[0]
        dense_docs = dense_results.get("documents", [[]])[0]
        dense_metas = dense_results.get("metadatas", [[]])[0]
        dense_distances = dense_results.get("distances", [[]])[0]

        doc_map = {doc_id: {"text": doc, "metadata": meta} for doc_id, doc, meta in zip(all_ids, all_docs, all_metas)}

        # Lexical retrieval (BM25) candidate pool
        lexical_ranks: Dict[str, int] = {}
        if BM25Okapi is not None:
            tokenized_docs = [re.findall(r"\w+", (doc or "").lower()) for doc in all_docs]
            query_tokens = re.findall(r"\w+", query.lower())
            if tokenized_docs and query_tokens:
                bm25 = BM25Okapi(tokenized_docs)
                bm25_scores = bm25.get_scores(query_tokens)
                lexical_order = sorted(
                    range(len(all_ids)),
                    key=lambda idx: bm25_scores[idx],
                    reverse=True,
                )[:pool_k]
                lexical_ranks = {all_ids[idx]: rank for rank, idx in enumerate(lexical_order, start=1)}

        dense_ranks = {doc_id: rank for rank, doc_id in enumerate(dense_ids, start=1)}

        # Reciprocal Rank Fusion (RRF)
        rrf_scores: Dict[str, float] = {}
        candidate_ids = set(dense_ranks) | set(lexical_ranks)
        for doc_id in candidate_ids:
            rrf = 0.0
            if doc_id in dense_ranks:
                rrf += 1 / (60 + dense_ranks[doc_id])
            if doc_id in lexical_ranks:
                rrf += 1 / (60 + lexical_ranks[doc_id])
            if rrf > 0:
                rrf_scores[doc_id] = rrf

        final_hits: List[Dict] = []
        for doc_id, rrf in sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True):
            payload = doc_map.get(doc_id)
            if payload is None:
                continue
            final_hits.append({
                "text": payload["text"],
                "metadata": payload["metadata"],
                "score": round(rrf, 6),
            })

        if not final_hits:
            # Dense-only fallback if the hybrid ranker produces no candidates.
            for doc, meta, dist in sorted(
                zip(dense_docs, dense_metas, dense_distances),
                key=lambda t: t[2],
            ):
                final_hits.append({
                    "text": doc,
                    "metadata": meta,
                    "score": round(1 / (1 + dist), 4),
                })

        # Second-stage rerank: hybrid top candidates -> top `limit` most relevant.
        candidate_hits = final_hits[:pool_k]
        reranked_hits = self._rerank_candidates(query, candidate_hits)
        return reranked_hits[:limit]

    def reset(self) -> None:
        """Delete and recreate the collection, removing all stored chunks."""
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(COLLECTION_NAME)

    def count(self) -> int:
        """Return the total number of chunks currently stored in the collection."""
        return self._collection.count()

    def list_ingested_sources(self) -> list[dict]:
        """Return unique sources from ChromaDB as [{source, file_type, chunk_count}]."""
        result = self._collection.get(include=["metadatas"])
        counts: dict[tuple, int] = {}
        for meta in result["metadatas"]:
            key = (meta.get("source", ""), meta.get("file_type", ""))
            counts[key] = counts.get(key, 0) + 1
        return [
            {"source": src, "file_type": ft, "chunk_count": n}
            for (src, ft), n in sorted(counts.items())
        ]

    def remove_source(self, source: str) -> None:
        """Delete all chunks whose metadata 'source' matches the given filename."""
        self._collection.delete(where={"source": {"$eq": source}})


if __name__ == "__main__":
    store = VectorStore()

    # --- seed 4 topically distinct chunks -----------------------------------
    sample_chunks = [
        {
            "text": "The Eiffel Tower is a wrought-iron lattice tower in Paris, built in 1889.",
            "metadata": {"source": "travel.txt", "file_type": "pdf", "page_or_timestamp": "page 1", "chunk_index": 0},
        },
        {
            "text": "Photosynthesis is the process by which plants convert sunlight into glucose.",
            "metadata": {"source": "biology.txt", "file_type": "pdf", "page_or_timestamp": "page 1", "chunk_index": 0},
        },
        {
            "text": "Python is a high-level programming language known for its readable syntax.",
            "metadata": {"source": "cs.txt", "file_type": "pdf", "page_or_timestamp": "page 1", "chunk_index": 0},
        },
        {
            "text": "The mitochondria is the powerhouse of the cell and produces ATP.",
            "metadata": {"source": "biology.txt", "file_type": "pdf", "page_or_timestamp": "page 2", "chunk_index": 1},
        },
    ]

    before = store.count()
    store.store_chunks(sample_chunks)
    print(f"Stored {store.count() - before} new chunk(s) ({store.count()} total)\n")

    # --- run a query and print ranked results --------------------------------
    query = "How do plants make energy from sunlight?"
    print(f"Query : {query!r}\n")

    hits = store.search(query, top_k=3)
    for rank, hit in enumerate(hits, 1):
        print(f"  #{rank}  score={hit['score']}  source={hit['metadata']['source']}")
        print(f"       {hit['text'][:100]}")
        print()
