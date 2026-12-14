"""
tests/test_version_registry.py

Tests for DocumentVersionRegistry:
- Registering new PDF and DOCX documents
- Version increments on modified uploads
- Duplicate upload detection (same content hash)
- Never overwriting previously stored version files
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from versioning.registry import DocumentVersionRegistry


class TestDocumentVersionRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="version_reg_test_")
        self.root = Path(self._tmp.name)
        self.registry = DocumentVersionRegistry(
            db_path=self.root / "version_registry.db",
            versions_dir=self.root / "versions",
        )
        self.uploads = self.root / "uploads"
        self.uploads.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_sample(self, name: str, content: bytes) -> Path:
        path = self.uploads / name
        path.write_bytes(content)
        return path

    def test_register_new_pdf_and_docx(self) -> None:
        pdf_path = self._write_sample("policy.pdf", b"%PDF-1.4\nversion 1\n")
        docx_path = self._write_sample("spec.docx", b"PK\x03\x04docx-v1")

        pdf_rec = self.registry.register_document(pdf_path)
        docx_rec = self.registry.register_document(docx_path)

        self.assertEqual(pdf_rec["doc_id"], "policy.pdf")
        self.assertEqual(pdf_rec["version"], 1)
        self.assertEqual(pdf_rec["filename"], "policy.pdf")
        self.assertFalse(pdf_rec["is_duplicate"])
        self.assertTrue(Path(pdf_rec["file_path"]).exists())
        self.assertEqual(Path(pdf_rec["file_path"]).read_bytes(), b"%PDF-1.4\nversion 1\n")

        self.assertEqual(docx_rec["doc_id"], "spec.docx")
        self.assertEqual(docx_rec["version"], 1)
        self.assertFalse(docx_rec["is_duplicate"])
        self.assertTrue(Path(docx_rec["file_path"]).exists())

        self.assertEqual(len(self.registry.list_documents()), 2)

    def test_version_increments_without_overwriting_previous(self) -> None:
        v1_src = self._write_sample("contract.pdf", b"%PDF-1.4\nclause A\n")
        v1 = self.registry.register_document(v1_src)

        # Modify same filename with new content -> should become v2
        v2_src = self._write_sample("contract.pdf", b"%PDF-1.4\nclause A updated\n")
        v2 = self.registry.register_document(v2_src)

        self.assertEqual(v1["version"], 1)
        self.assertEqual(v2["version"], 2)
        self.assertFalse(v2["is_duplicate"])
        self.assertNotEqual(v1["file_path"], v2["file_path"])
        self.assertNotEqual(v1["sha256_hash"], v2["sha256_hash"])

        # Original v1 file must still exist with its exact original bytes
        self.assertEqual(Path(v1["file_path"]).read_bytes(), b"%PDF-1.4\nclause A\n")
        self.assertEqual(Path(v2["file_path"]).read_bytes(), b"%PDF-1.4\nclause A updated\n")

        versions = self.registry.list_versions("contract.pdf")
        self.assertEqual([v["version"] for v in versions], [1, 2])
        self.assertEqual(self.registry.get_latest_version("contract.pdf")["version"], 2)
        self.assertEqual(self.registry.get_version("contract.pdf", 1)["sha256_hash"], v1["sha256_hash"])

    def test_duplicate_upload_returns_existing_version(self) -> None:
        src1 = self._write_sample("manual.docx", b"PK\x03\x04same-content")
        first = self.registry.register_document(src1)

        # Re-upload identical content
        src2 = self._write_sample("manual_copy.docx", b"PK\x03\x04same-content")
        dup = self.registry.register_document(src2, doc_id="manual.docx", filename="manual.docx")

        self.assertTrue(dup["is_duplicate"])
        self.assertEqual(dup["version"], 1)
        self.assertEqual(dup["file_path"], first["file_path"])
        self.assertEqual(dup["sha256_hash"], first["sha256_hash"])
        self.assertEqual(len(self.registry.list_versions("manual.docx")), 1)

    def test_rejects_unsupported_extension_and_empty_file(self) -> None:
        txt_path = self._write_sample("notes.txt", b"hello")
        with self.assertRaises(ValueError):
            self.registry.register_document(txt_path)

        empty_pdf = self._write_sample("empty.pdf", b"")
        with self.assertRaises(ValueError):
            self.registry.register_document(empty_pdf)

    def test_doc_id_normalization_across_operations(self) -> None:
        src = self._write_sample("Policy.PDF", b"%PDF-1.4\ncase-test\n")
        rec = self.registry.register_document(src)
        self.assertEqual(rec["doc_id"], "policy.pdf")

        # Mixed-case & whitespace lookups must resolve the same document
        latest = self.registry.get_latest_version("  Policy.PDF ")
        self.assertIsNotNone(latest)
        self.assertEqual(latest["version"], 1)

        v1 = self.registry.get_version("POLICY.PDF", 1)
        self.assertIsNotNone(v1)
        self.assertEqual(v1["sha256_hash"], rec["sha256_hash"])

        versions = self.registry.list_versions(" Policy.pdf ")
        self.assertEqual(len(versions), 1)

    def test_persistence_across_registry_reinstantiation(self) -> None:
        db_path = self.root / "version_registry.db"
        versions_dir = self.root / "versions"

        v1_src = self._write_sample("charter_v1.pdf", b"%PDF-1.4\nv1\n")
        v2_src = self._write_sample("charter_v2.pdf", b"%PDF-1.4\nv2\n")
        self.registry.register_document(v1_src, doc_id="charter.pdf")
        self.registry.register_document(v2_src, doc_id="charter.pdf")

        # Re-open a fresh DocumentVersionRegistry pointing at the same SQLite + dir
        reopened = DocumentVersionRegistry(db_path=db_path, versions_dir=versions_dir)
        latest = reopened.get_latest_version("charter.pdf")
        self.assertIsNotNone(latest)
        self.assertEqual(latest["version"], 2)
        self.assertEqual(len(reopened.list_versions("charter.pdf")), 2)
        self.assertEqual(Path(reopened.get_version("charter.pdf", 1)["file_path"]).read_bytes(), b"%PDF-1.4\nv1\n")


if __name__ == "__main__":
    unittest.main()
