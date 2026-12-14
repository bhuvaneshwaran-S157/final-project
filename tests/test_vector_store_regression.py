"""
tests/test_vector_store_regression.py

Regression tests for VectorStore fixes:
- Configurable top_k > 4 works without the legacy min(top_k, 4) cap
- Default top_k=None uses config.TOP_K
- Missing _reranker attribute on object.__new__(VectorStore) does not raise AttributeError
- Offline local_files_only embedder loading works without network errors
"""

import sys
import unittest
from pathlib import Path

import chromadb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from retrieval.vector_store import COLLECTION_NAME, VectorStore


class TestVectorStoreRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = object.__new__(VectorStore)
        cls.store._embedder = VectorStore._load_embedder()
        # Deliberately omit cls.store._reranker to verify getattr safety
        cls.store._client = chromadb.Client()
        cls.store._collection = cls.store._client.get_or_create_collection(COLLECTION_NAME)

        chunks = [
            {
                "text": f"Safety rule number {i}: workers must inspect equipment {i} before shift.",
                "metadata": {
                    "source": f"doc_{i}.pdf",
                    "file_type": "pdf",
                    "page_or_timestamp": "page 1",
                    "chunk_index": 0,
                },
            }
            for i in range(1, 8)
        ]
        cls.store.store_chunks(chunks)

    def test_top_k_above_four_and_default_top_k_respected(self) -> None:
        hits_6 = self.store.search("workers inspect equipment safety rule", top_k=6)
        self.assertEqual(len(hits_6), 6)

        hits_default = self.store.search("workers inspect equipment safety rule", top_k=None)
        self.assertEqual(len(hits_default), min(config.TOP_K, 7))


if __name__ == "__main__":
    unittest.main()
