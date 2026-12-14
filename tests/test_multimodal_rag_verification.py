"""
tests/test_multimodal_rag_verification.py

Verifies existing multimodal RAG ingestion (PDF, DOCX, PNG OCR, MP3 Whisper)
and retrieval + prompt generation using real files in `test_data/test_knowledge_base/`
against an isolated ephemeral ChromaDB client (never touches production DB).
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import chromadb
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from app.rag_pipeline import build_prompt, generate_answer
from ingestion.chunker import chunk_text
from ingestion.ingest import ingest_file
from retrieval.vector_store import COLLECTION_NAME, VectorStore

KB_DIR = Path(__file__).resolve().parents[1] / "test_data" / "test_knowledge_base"


class TestMultimodalRAGVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = object.__new__(VectorStore)
        cls.store._embedder = VectorStore._load_embedder()
        cls.store._reranker = None
        cls.store._client = chromadb.Client()
        cls.store._collection = cls.store._client.get_or_create_collection(COLLECTION_NAME)

        cls.sample_files = [
            KB_DIR / "D1_GreenLeaf_Sustainability_Report.pdf",
            KB_DIR / "D4_Project_Phoenix_SRS.docx",
            KB_DIR / "D6_Meridian_Bank_Fraud_Alert.png",
            KB_DIR / "D8_Amazon_Rainforest_Briefing.mp3",
        ]
        cls.ingested_types: dict[str, set[str]] = {}

        for path in cls.sample_files:
            pages = ingest_file(str(path))
            cls.ingested_types[path.name] = {p["metadata"]["file_type"] for p in pages}
            chunks = []
            for page in pages:
                meta = {**page["metadata"], "source": path.name}
                chunks.extend(chunk_text(page["text"], meta))
            cls.store.store_chunks(chunks)

    def test_all_four_modalities_ingested_and_indexed(self) -> None:
        self.assertEqual(self.ingested_types["D1_GreenLeaf_Sustainability_Report.pdf"], {"pdf"})
        self.assertEqual(self.ingested_types["D4_Project_Phoenix_SRS.docx"], {"docx"})
        self.assertEqual(self.ingested_types["D6_Meridian_Bank_Fraud_Alert.png"], {"image"})
        self.assertEqual(self.ingested_types["D8_Amazon_Rainforest_Briefing.mp3"], {"audio"})
        self.assertGreater(self.store.count(), 0)

    def test_retrieval_and_prompt_generation_across_modalities(self) -> None:
        cases = [
            ("How much did water usage drop after the irrigation upgrade?", "D1_GreenLeaf_Sustainability_Report.pdf"),
            ("How many users does the warehouse software need to support at once?", "D4_Project_Phoenix_SRS.docx"),
            ("What should I do if I don't recognize a charge on my account?", "D6_Meridian_Bank_Fraud_Alert.png"),
            ("Is there any file that is related to Amazon?", "D8_Amazon_Rainforest_Briefing.mp3"),
        ]
        for query, expected_source in cases:
            hits = self.store.search(query, top_k=4)
            self.assertTrue(hits, f"Expected hits for query: {query}")
            sources = [h["metadata"]["source"] for h in hits]
            self.assertIn(expected_source, sources, f"Missing {expected_source} in {sources}")

            prompt = build_prompt(query, hits)
            self.assertIn(expected_source, prompt)

        class _FakeOllama:
            def __init__(self, host: str):
                self.host = host

            def chat(self, model: str, messages: list[dict]) -> dict:
                return {"message": {"content": "Mocked grounded answer [D1_GreenLeaf_Sustainability_Report.pdf, Page 1]."}}

        hits = self.store.search(cases[0][0], top_k=4)
        with patch("app.rag_pipeline.ollama.Client", _FakeOllama):
            res = generate_answer(cases[0][0], hits)
        self.assertIn("Mocked grounded answer", res["answer"])
        self.assertTrue(res["sources"])


if __name__ == "__main__":
    unittest.main()
