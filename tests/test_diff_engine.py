"""
tests/test_diff_engine.py

Tests for analysis/diff_engine.py covering:
- Added, removed, modified, and unchanged content detection
- PDF page number preservation
- DOCX paragraph and table reference preservation
- Integration with DocumentVersionRegistry.compare_versions()
"""

import sys
import tempfile
import unittest
from pathlib import Path

import fitz
from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.diff_engine import compare_documents, compare_versions
from versioning.registry import DocumentVersionRegistry


class TestDiffEngine(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="diff_engine_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_pdf(self, name: str, pages_text: list[str]) -> Path:
        path = self.root / name
        doc = fitz.open()
        for text in pages_text:
            page = doc.new_page()
            # Insert a visible block with enough characters so needs_ocr stays False
            padded = text + "\n" + (" " * 10)
            page.insert_text((72, 72), padded, fontsize=11)
        doc.save(path)
        doc.close()
        return path

    def _make_docx(self, name: str, paragraphs: list[str], table_rows: list[list[str]] | None = None) -> Path:
        path = self.root / name
        doc = Document()
        for p in paragraphs:
            doc.add_paragraph(p)
        if table_rows:
            table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
            for r_idx, row in enumerate(table_rows):
                for c_idx, val in enumerate(row):
                    table.cell(r_idx, c_idx).text = val
        doc.save(path)
        return path

    def test_pdf_detects_all_four_change_types_with_page_numbers(self) -> None:
        old_pdf = self._make_pdf(
            "policy_v1.pdf",
            [
                "Section 1: All employees must wear ID badges inside the facility at all times.",
                "Section 2: Visitors must sign in at the front desk before entering.\n"
                "Section 3: Legacy fax machines must be powered off every Friday evening.",
            ],
        )
        new_pdf = self._make_pdf(
            "policy_v2.pdf",
            [
                "Section 1: All employees must wear ID badges inside the facility at all times.",
                "Section 2: Visitors must sign in at the digital kiosk before entering.\n"
                "Section 4: Remote workers must enable full-disk encryption on company laptops.",
            ],
        )

        result = compare_documents(old_pdf, new_pdf)
        summary = result["summary"]

        self.assertEqual(summary["unchanged"], 1)
        self.assertEqual(summary["modified"], 1)
        self.assertEqual(summary["removed"], 1)
        self.assertEqual(summary["added"], 1)
        self.assertEqual(summary["total_changes"], 3)

        by_type = {c["change_type"]: c for c in result["changes"]}
        self.assertEqual(by_type["unchanged"]["old_location"], "page 1")
        self.assertEqual(by_type["unchanged"]["new_location"], "page 1")

        self.assertEqual(by_type["modified"]["old_location"], "page 2")
        self.assertEqual(by_type["modified"]["new_location"], "page 2")
        self.assertIn("front desk", by_type["modified"]["old_text"])
        self.assertIn("digital kiosk", by_type["modified"]["new_text"])

        self.assertEqual(by_type["removed"]["old_location"], "page 2")
        self.assertIsNone(by_type["removed"]["new_location"])

        self.assertIsNone(by_type["added"]["old_location"])
        self.assertEqual(by_type["added"]["new_location"], "page 2")

    def test_docx_preserves_paragraph_and_table_references(self) -> None:
        old_docx = self._make_docx(
            "spec_v1.docx",
            paragraphs=[
                "Introduction: System overview for warehouse operations.",
                "Retention: Logs are retained for 30 days.",
                "Deprecated: Manual CSV export is supported.",
            ],
            table_rows=[["Role", "Access"], ["Clerk", "Read"]],
        )
        new_docx = self._make_docx(
            "spec_v2.docx",
            paragraphs=[
                "Introduction: System overview for warehouse operations.",
                "Retention: Logs are retained for 90 days.",
                "Audit: All stock updates are recorded automatically.",
            ],
            table_rows=[["Role", "Access"], ["Clerk", "Read/Write"]],
        )

        result = compare_documents(old_docx, new_docx)
        changes = result["changes"]

        self.assertEqual(result["summary"]["unchanged"], 1)
        self.assertGreaterEqual(result["summary"]["modified"], 2)

        table_changes = [
            c for c in changes
            if c["old_content_type"] == "table" or c["new_content_type"] == "table"
        ]
        self.assertEqual(len(table_changes), 1)
        self.assertEqual(table_changes[0]["change_type"], "modified")
        self.assertEqual(table_changes[0]["old_location"], "table 3")
        self.assertEqual(table_changes[0]["new_location"], "table 3")

        para_unchanged = [c for c in changes if c["change_type"] == "unchanged"][0]
        self.assertEqual(para_unchanged["old_location"], "paragraph 0")
        self.assertEqual(para_unchanged["new_location"], "paragraph 0")

    def test_compare_versions_via_registry(self) -> None:
        registry = DocumentVersionRegistry(
            db_path=self.root / "reg.db",
            versions_dir=self.root / "versions",
        )
        v1_pdf = self._make_pdf("guide.pdf", ["Rule A: Backup daily at midnight."])
        registry.register_document(v1_pdf, doc_id="guide.pdf")

        v2_pdf = self._make_pdf("guide.pdf", ["Rule A: Backup hourly to encrypted storage."])
        registry.register_document(v2_pdf, doc_id="guide.pdf")

        diff = compare_versions(registry, "guide.pdf", 1, 2)
        self.assertEqual(diff["doc_id"], "guide.pdf")
        self.assertEqual(diff["old_version"], 1)
        self.assertEqual(diff["new_version"], 2)
        self.assertEqual(diff["summary"]["modified"], 1)

    def test_unrelated_templated_clauses_are_removed_and_added_not_modified(self) -> None:
        old_docx = self._make_docx("clauses_v1.docx", [
            "Clause 1: Employees must badge in at reception.",
            "Clause 3: Legacy fax line 555-0100 is active.",
        ])
        new_docx = self._make_docx("clauses_v2.docx", [
            "Clause 1: Employees must badge in at reception.",
            "Clause 4: Hardware MFA keys are mandatory.",
        ])

        diff = compare_documents(old_docx, new_docx)
        self.assertEqual(diff["summary"]["unchanged"], 1)
        self.assertEqual(diff["summary"]["modified"], 0)
        self.assertEqual(diff["summary"]["removed"], 1)
        self.assertEqual(diff["summary"]["added"], 1)


if __name__ == "__main__":
    unittest.main()
