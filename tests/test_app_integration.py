"""
tests/test_app_integration.py

Integration tests for Phase 5 upload + version registration + isolated ChromaDB
indexing via `app.main.process_uploaded_file_path`, ensuring:
- PDF/DOCX uploads register in DocumentVersionRegistry and index into ChromaDB
- Duplicate uploads do not create new versions or duplicate chunks
- Genuine v2 uploads register v2 without overwriting v1 and safely replace only
  that document's chunks in ChromaDB without resetting other documents
"""

import sys
import tempfile
import unittest
from pathlib import Path

import chromadb
from docx import Document
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from app.main import process_uploaded_file_path
from retrieval.vector_store import COLLECTION_NAME, VectorStore
from versioning.registry import DocumentVersionRegistry


class TestAppUploadAndVersioningIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="app_integ_test_")
        self.root = Path(self._tmp.name)
        self.uploads = self.root / "uploads"
        self.uploads.mkdir(parents=True, exist_ok=True)

        self.registry = DocumentVersionRegistry(
            db_path=self.root / "version_registry.db",
            versions_dir=self.root / "versions",
        )

        # Isolated ephemeral in-memory ChromaDB store (never touches production ./data/chroma_db)
        self.store = object.__new__(VectorStore)
        self.store._embedder = VectorStore._load_embedder()
        self.store._reranker = None
        self.store._client = chromadb.Client()
        self.store._collection = self.store._client.get_or_create_collection(COLLECTION_NAME)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_docx(self, name: str, paragraphs: list[str]) -> Path:
        path = self.uploads / name
        doc = Document()
        for p in paragraphs:
            doc.add_paragraph(p)
        doc.save(path)
        return path

    def test_upload_duplicate_and_v2_update_preserve_other_docs(self) -> None:
        # 1. Seed an unrelated document
        other_path = self._make_docx("other_guide.docx", ["Office hours are 9 AM to 5 PM."])
        added_other, err, warn, reg_other = process_uploaded_file_path(
            other_path, "other_guide.docx", self.store, registry=self.registry
        )
        self.assertEqual(err, "")
        self.assertEqual(warn, "")
        self.assertGreater(added_other, 0)
        self.assertEqual(reg_other["version"], 1)

        # 2. Upload policy.docx v1
        v1_path = self._make_docx("policy.docx", ["Retention period is 30 days for all logs."])
        added_v1, err, warn, reg_v1 = process_uploaded_file_path(
            v1_path, "policy.docx", self.store, registry=self.registry
        )
        self.assertEqual(err, "")
        self.assertEqual(warn, "")
        self.assertGreater(added_v1, 0)
        self.assertEqual(reg_v1["version"], 1)
        self.assertFalse(reg_v1["is_duplicate"])

        # 3. Re-upload identical policy.docx -> duplicate warning, no v2 created
        dup_path = self._make_docx("policy_dup.docx", ["Retention period is 30 days for all logs."])
        added_dup, err, warn, reg_dup = process_uploaded_file_path(
            dup_path, "policy.docx", self.store, registry=self.registry
        )
        self.assertEqual(err, "")
        self.assertIn("already registered", warn)
        self.assertEqual(added_dup, 0)
        self.assertTrue(reg_dup["is_duplicate"])
        self.assertEqual(len(self.registry.list_versions("policy.docx")), 1)

        # 4. Upload modified policy.docx v2 -> increments version, updates only policy.docx chunks
        v2_path = self._make_docx("policy_v2.docx", ["Retention period is 365 days for all logs."])
        added_v2, err, warn, reg_v2 = process_uploaded_file_path(
            v2_path, "policy.docx", self.store, registry=self.registry
        )
        self.assertEqual(err, "")
        self.assertEqual(warn, "")
        self.assertGreater(added_v2, 0)
        self.assertEqual(reg_v2["version"], 2)
        self.assertFalse(reg_v2["is_duplicate"])

        # Both v1 and v2 original files remain on disk
        self.assertTrue(Path(reg_v1["file_path"]).exists())
        self.assertTrue(Path(reg_v2["file_path"]).exists())

        # ChromaDB retains other_guide.docx and now holds v2 text for policy.docx
        sources = {s["source"] for s in self.store.list_ingested_sources()}
        self.assertEqual(sources, {"other_guide.docx", "policy.docx"})
        hits = self.store.search("365 days retention", top_k=2, source="policy.docx")
        self.assertTrue(any("365 days" in h["text"] for h in hits))


if __name__ == "__main__":
    unittest.main()
