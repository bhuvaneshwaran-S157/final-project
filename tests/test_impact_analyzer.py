"""
tests/test_impact_analyzer.py

Tests for analysis/impact_analyzer.py covering:
- Affected documents (high/medium/low impact with page/paragraph evidence)
- Unaffected documents
- Uncertain documents (empty target text, ungrounded LLM output)
- Integration with DocumentVersionRegistry via analyze_version_impact()
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import fitz
from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.impact_analyzer import analyze_change_impact, analyze_version_impact
from versioning.registry import DocumentVersionRegistry


class _FakeOllamaClient:
    def __init__(self, payload_by_keyword: dict[str, dict]):
        self._payloads = payload_by_keyword

    def chat(self, model: str, messages: list[dict]) -> dict:
        prompt = messages[0]["content"]
        for key, payload in self._payloads.items():
            if key in prompt:
                return {"message": {"content": json.dumps(payload)}}
        return {
            "message": {
                "content": json.dumps({
                    "status": "unaffected",
                    "impact_level": "none",
                    "reason": "No impact.",
                    "source_evidence": "",
                    "target_evidence": "",
                })
            }
        }


class TestImpactAnalyzer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="impact_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_pdf(self, name: str, text: str) -> Path:
        path = self.root / name
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
        doc.save(path)
        doc.close()
        return path

    def _make_docx(self, name: str, paragraphs: list[str]) -> Path:
        path = self.root / name
        doc = Document()
        for p in paragraphs:
            doc.add_paragraph(p)
        doc.save(path)
        return path

    def test_identifies_affected_unaffected_and_uncertain_documents(self) -> None:
        old_policy = self._make_pdf(
            "retention_v1.pdf",
            "Audit logs must be retained for 90 days in the archive cluster.",
        )
        new_policy = self._make_pdf(
            "retention_v2.pdf",
            "Audit logs must be retained for 365 days in the archive cluster.",
        )

        affected_docx = self._make_docx(
            "backup_runbook.docx",
            ["The archive cluster purges audit logs older than 90 days every Sunday."],
        )
        unaffected_docx = self._make_docx(
            "office_snacks.docx",
            ["Coffee beans are restocked in the kitchen every Monday morning."],
        )
        empty_docx = self._make_docx("empty_appendix.docx", [])

        client = _FakeOllamaClient({
            "backup_runbook.docx": {
                "status": "affected",
                "impact_level": "high",
                "reason": "Backup purge schedule at 90 days violates the new 365-day audit log retention policy.",
                "source_evidence": "Audit logs must be retained for 365 days in the archive cluster.",
                "target_evidence": "The archive cluster purges audit logs older than 90 days every Sunday.",
            }
        })

        report = analyze_change_impact(
            old_policy,
            new_policy,
            [affected_docx, unaffected_docx, empty_docx],
            llm_client=client,
        )

        self.assertEqual(len(report["affected_documents"]), 1)
        aff = report["affected_documents"][0]
        self.assertEqual(aff["document"], "backup_runbook.docx")
        self.assertEqual(aff["impact_level"], "high")
        finding = aff["findings"][0]
        self.assertEqual(finding["changed_new_location"], "page 1")
        self.assertEqual(finding["target_location"], "paragraph 0")
        self.assertIn("365 days", finding["source_evidence"])
        self.assertIn("90 days", finding["target_evidence"])

        self.assertEqual(report["unaffected_documents"], ["office_snacks.docx"])

        self.assertEqual(len(report["uncertain_documents"]), 1)
        self.assertEqual(report["uncertain_documents"][0]["document"], "empty_appendix.docx")
        self.assertEqual(report["uncertain_documents"][0]["status"], "uncertain")

    def test_ungrounded_impact_is_marked_uncertain(self) -> None:
        old_doc = self._make_docx("api_v1.docx", ["API rate limit is 100 requests per minute."])
        new_doc = self._make_docx("api_v2.docx", ["API rate limit is 500 requests per minute."])
        target_doc = self._make_docx("client_sdk.docx", ["Client SDK configures default API rate limit throttling."])

        client = _FakeOllamaClient({
            "client_sdk.docx": {
                "status": "affected",
                "impact_level": "medium",
                "reason": "SDK limit needs updating.",
                "source_evidence": "API rate limit is 500 requests per minute.",
                "target_evidence": "Fabricated quote not present in target doc.",
            }
        })

        report = analyze_change_impact(old_doc, new_doc, [target_doc], llm_client=client)
        self.assertEqual(report["affected_documents"], [])
        self.assertEqual(len(report["uncertain_documents"]), 1)
        self.assertEqual(report["uncertain_documents"][0]["document"], "client_sdk.docx")

    def test_analyze_version_impact_with_registry(self) -> None:
        registry = DocumentVersionRegistry(
            db_path=self.root / "reg.db",
            versions_dir=self.root / "versions",
        )
        v1 = self._make_docx("sla.docx", ["Support response SLA is 24 hours for critical tickets."])
        registry.register_document(v1, doc_id="sla.docx")
        v2 = self._make_docx("sla.docx", ["Support response SLA is 4 hours for critical tickets."])
        registry.register_document(v2, doc_id="sla.docx")

        handbook = self._make_docx("support_handbook.docx", ["Critical tickets follow the 24 hours support response SLA."])
        registry.register_document(handbook, doc_id="support_handbook.docx")

        client = _FakeOllamaClient({
            "support_handbook.docx": {
                "status": "affected",
                "impact_level": "medium",
                "reason": "Handbook still references the old 24-hour critical ticket SLA.",
                "source_evidence": "Support response SLA is 4 hours for critical tickets.",
                "target_evidence": "Critical tickets follow the 24 hours support response SLA.",
            }
        })

        report = analyze_version_impact(registry, "sla.docx", 1, 2, llm_client=client)
        self.assertEqual(report["doc_id"], "sla.docx")
        self.assertEqual(report["old_version"], 1)
        self.assertEqual(report["new_version"], 2)
        self.assertEqual(len(report["affected_documents"]), 1)
        self.assertEqual(report["affected_documents"][0]["impact_level"], "medium")


if __name__ == "__main__":
    unittest.main()
