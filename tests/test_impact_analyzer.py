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
import httpx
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
        self.assertEqual(report["affected_documents"][0]["document"], "support_handbook.docx")
        self.assertEqual(report["affected_documents"][0]["impact_level"], "medium")

    def test_ollama_connect_error_fast_fails_malformed_json_and_missing_target(self) -> None:
        old_doc = self._make_docx("policy.docx", ["Audit logs must be kept for 30 days."])
        new_doc = self._make_docx("policy_v2.docx", ["Audit logs must be kept for 90 days."])
        target_1 = self._make_docx("runbook1.docx", ["Audit logs purge job runs at 30 days."])
        target_2 = self._make_docx("runbook2.docx", ["Audit logs backup job runs at 30 days."])
        missing = self.root / "missing_target.docx"

        class _ConnectFailClient:
            def __init__(self) -> None:
                self.calls = 0

            def chat(self, model: str, messages: list[dict]) -> dict:
                self.calls += 1
                raise httpx.ConnectError("connection refused")

        fail_client = _ConnectFailClient()
        res_fail = analyze_change_impact(
            old_doc, new_doc, [target_1, target_2, missing], llm_client=fail_client
        )
        self.assertEqual(fail_client.calls, 1)
        self.assertEqual(res_fail["affected_documents"], [])
        self.assertEqual(len(res_fail["uncertain_documents"]), 3)

        class _MalformedClient:
            def chat(self, model: str, messages: list[dict]) -> dict:
                return {"message": {"content": "invalid json"}}

        res_bad = analyze_change_impact(old_doc, new_doc, [target_1, missing], llm_client=_MalformedClient())
        self.assertEqual(res_bad["affected_documents"], [])
        self.assertEqual(len(res_bad["uncertain_documents"]), 2)
        self.assertEqual(res_bad["uncertain_documents"][1]["document"], "missing_target.docx")

    def test_low_impact_and_multi_finding_severity_with_citations(self) -> None:
        old_pdf = self._make_pdf(
            "manual_v1.pdf",
            "Section 1: Project Phoenix uses tag PHX-100.\n"
            "Section 2: Maximum payload weight is 50 kg.",
        )
        new_pdf = self._make_pdf(
            "manual_v2.pdf",
            "Section 1: Project Phoenix uses tag PHX-200.\n"
            "Section 2: Maximum payload weight is 25 kg.",
        )
        target_docx = self._make_docx(
            "checklist.docx",
            [
                "Label boxes with Project Phoenix tag PHX-100.",
                "Verify scale alert triggers above 50 kg maximum payload weight.",
            ],
        )

        class _MultiFindingClient:
            def chat(self, model: str, messages: list[dict]) -> dict:
                prompt = messages[0]["content"]
                if "PHX-200" in prompt:
                    return {
                        "message": {
                            "content": json.dumps({
                                "status": "affected",
                                "impact_level": "low",
                                "reason": "Minor tag label update from PHX-100 to PHX-200.",
                                "source_evidence": "Project Phoenix uses tag PHX-200.",
                                "target_evidence": "Label boxes with Project Phoenix tag PHX-100.",
                            })
                        }
                    }
                return {
                    "message": {
                        "content": json.dumps({
                            "status": "affected",
                            "impact_level": "high",
                            "reason": "Safety weight threshold halved from 50 kg to 25 kg.",
                            "source_evidence": "Maximum payload weight is 25 kg.",
                            "target_evidence": "Verify scale alert triggers above 50 kg maximum payload weight.",
                        })
                    }
                }

        report = analyze_change_impact(
            old_pdf, new_pdf, [target_docx], llm_client=_MultiFindingClient()
        )
        self.assertEqual(len(report["affected_documents"]), 1)
        doc_res = report["affected_documents"][0]
        # Highest severity across low + high findings must be high
        self.assertEqual(doc_res["impact_level"], "high")
        levels = {f["impact_level"] for f in doc_res["findings"]}
        self.assertEqual(levels, {"low", "high"})
        for finding in doc_res["findings"]:
            self.assertEqual(finding["changed_new_location"], "page 1")
            self.assertIsNotNone(finding["changed_new_line_number"])
            self.assertTrue(finding["target_location"].startswith("paragraph "))

    def test_medium_and_low_impact_with_json_format_client(self) -> None:
        old_doc = self._make_docx("sla_v1.docx", [
            "Critical incident SLA is 24 hours.",
            "Project tag is PHX-100.",
        ])
        new_doc = self._make_docx("sla_v2.docx", [
            "Critical incident SLA is 4 hours.",
            "Project tag updated to PHX-200.",
        ])
        t_med = self._make_docx("handbook.docx", ["Critical incidents follow the 24 hours SLA."])
        t_low = self._make_docx("labels.docx", ["Boxes use project tag PHX-100."])

        class _JsonClient:
            def __init__(self) -> None:
                self.formats: list[str | None] = []

            def chat(self, model: str, messages: list[dict], **kwargs) -> dict:
                self.formats.append(kwargs.get("format"))
                prompt = messages[0]["content"]
                if "4 hours" in prompt and "24 hours" in prompt:
                    return {"message": {"content": json.dumps({
                        "status": "affected",
                        "impact_level": "medium",
                        "reason": "SLA changed from 24 hours to 4 hours.",
                        "source_evidence": "Critical incident SLA is 4 hours.",
                        "target_evidence": "Critical incidents follow the 24 hours SLA.",
                    })}}
                return {"message": {"content": json.dumps({
                    "status": "affected",
                    "impact_level": "low",
                    "reason": "Tag changed from PHX-100 to PHX-200.",
                    "source_evidence": "Project tag updated to PHX-200.",
                    "target_evidence": "Boxes use project tag PHX-100.",
                })}}

        client = _JsonClient()
        report = analyze_change_impact(old_doc, new_doc, [t_med, t_low], llm_client=client)
        self.assertTrue(all(f == "json" for f in client.formats))
        levels = {d["document"]: d["impact_level"] for d in report["affected_documents"]}
        self.assertEqual(levels, {"handbook.docx": "medium", "labels.docx": "low"})


if __name__ == "__main__":
    unittest.main()
