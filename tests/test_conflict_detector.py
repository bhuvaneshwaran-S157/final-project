"""
tests/test_conflict_detector.py

Tests for analysis/conflict_detector.py covering:
- Genuine cross-document conflicts with evidence & page/paragraph citations from both docs
- Non-conflicts (unrelated and complementary documents)
- Insufficient evidence -> "uncertain"
- Guardrail downgrading LLM conflict claims that lack valid evidence from both documents
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
import httpx
from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.conflict_detector import (
    _content_tokens,
    _is_grounded_quote,
    detect_conflicts,
    detect_conflicts_across_documents,
    detect_conflicts_in_registry,
)
from versioning.registry import DocumentVersionRegistry


class _FakeOllamaClient:
    def __init__(self, payload: dict):
        self._payload = payload

    def chat(self, model: str, messages: list[dict]) -> dict:
        return {"message": {"content": json.dumps(self._payload)}}


class TestConflictDetector(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="conflict_test_")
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

    def test_detects_genuine_conflict_with_both_citations(self) -> None:
        doc_a = self._make_pdf(
            "retention_policy.pdf",
            "Customer financial records must be retained for 7 years after account closure.",
        )
        doc_b = self._make_docx(
            "security_guideline.docx",
            ["Customer financial records must be permanently deleted 90 days after account closure."],
        )

        client = _FakeOllamaClient({
            "verdict": "conflict",
            "claim_a": "Financial records must be retained for 7 years.",
            "claim_b": "Financial records must be deleted after 90 days.",
            "evidence_a": "Customer financial records must be retained for 7 years after account closure.",
            "evidence_b": "Customer financial records must be permanently deleted 90 days after account closure.",
            "confidence": 0.95,
            "explanation": "7-year retention contradicts 90-day permanent deletion.",
        })

        result = detect_conflicts(doc_a, doc_b, llm_client=client)

        self.assertEqual(result["status"], "conflict")
        self.assertEqual(len(result["conflicts"]), 1)
        conflict = result["conflicts"][0]
        self.assertEqual(conflict["doc_a"], "retention_policy.pdf")
        self.assertEqual(conflict["doc_b"], "security_guideline.docx")
        self.assertEqual(conflict["location_a"], "page 1")
        self.assertEqual(conflict["location_b"], "paragraph 0")
        self.assertIn("7 years", conflict["evidence_a"])
        self.assertIn("90 days", conflict["evidence_b"])
        self.assertEqual(conflict["confidence"], 0.95)

    def test_complementary_and_unrelated_documents_return_no_conflict(self) -> None:
        # Case 1: Complementary claims
        doc_a = self._make_docx(
            "hr_remote.docx",
            ["Remote employees must use company VPN when accessing internal dashboards."],
        )
        doc_b = self._make_docx(
            "it_vpn.docx",
            ["Company VPN requires two-factor authentication for all remote employees."],
        )
        client = _FakeOllamaClient({
            "verdict": "no_conflict",
            "claim_a": "Remote employees must use VPN.",
            "claim_b": "VPN requires 2FA.",
            "evidence_a": "Remote employees must use company VPN",
            "evidence_b": "Company VPN requires two-factor authentication",
            "confidence": 0.9,
            "explanation": "Requirements are complementary.",
        })
        res_comp = detect_conflicts(doc_a, doc_b, llm_client=client)
        self.assertEqual(res_comp["status"], "no_conflict")
        self.assertEqual(res_comp["conflicts"], [])

        # Case 2: Completely unrelated topics (no candidate pairs -> no_conflict without LLM)
        doc_c = self._make_docx(
            "cafeteria_menu.docx",
            ["Tuesday lunch features vegetable soup and sourdough bread."],
        )
        res_unrel = detect_conflicts(doc_a, doc_c, llm_client=client)
        self.assertEqual(res_unrel["status"], "no_conflict")
        self.assertEqual(res_unrel["pairs_evaluated"], 0)

    def test_insufficient_evidence_returns_uncertain(self) -> None:
        empty_docx = self._make_docx("empty.docx", [])
        doc_b = self._make_docx("policy.docx", ["Backups run nightly at 02:00 UTC."])

        res = detect_conflicts(empty_docx, doc_b, llm_client=_FakeOllamaClient({}))
        self.assertEqual(res["status"], "uncertain")
        self.assertEqual(res["conflicts"], [])

    def test_ungrounded_llm_conflict_is_downgraded_to_uncertain(self) -> None:
        doc_a = self._make_docx("a.docx", ["Password length must be at least 12 characters."])
        doc_b = self._make_docx("b.docx", ["Password length rotation policy is required every 180 days."])

        # Simulate an LLM hallucinating a conflict with fabricated evidence not in doc_b
        hallucinating_client = _FakeOllamaClient({
            "verdict": "conflict",
            "claim_a": "Passwords must be 12 chars.",
            "claim_b": "Passwords must be 8 chars.",
            "evidence_a": "Password length must be at least 12 characters.",
            "evidence_b": "Passwords must be exactly 8 characters.",  # fabricated!
            "confidence": 0.92,
            "explanation": "Contradictory lengths.",
        })

        res = detect_conflicts(doc_a, doc_b, llm_client=hallucinating_client)
        self.assertEqual(res["status"], "uncertain")
        self.assertEqual(res["conflicts"], [])
        self.assertEqual(len(res["uncertain_pairs"]), 1)
        self.assertEqual(res["uncertain_pairs"][0]["status"], "uncertain")

    def test_multi_doc_extracts_once_and_registry_uses_logical_filenames(self) -> None:
        registry = DocumentVersionRegistry(
            db_path=self.root / "reg.db",
            versions_dir=self.root / "versions",
        )
        a_path = self._make_docx("alpha.docx", ["Backups must run every 24 hours on production servers."])
        b_path = self._make_docx("beta.docx", ["Backups must run every 1 hour on production servers."])
        c_path = self._make_docx("gamma.docx", ["Office plants are watered every Friday morning."])
        registry.register_document(a_path, doc_id="alpha.docx")
        registry.register_document(b_path, doc_id="beta.docx")
        registry.register_document(c_path, doc_id="gamma.docx")

        client = _FakeOllamaClient({
            "verdict": "conflict",
            "claim_a": "Backups every 24 hours.",
            "claim_b": "Backups every 1 hour.",
            "evidence_a": "Backups must run every 24 hours on production servers.",
            "evidence_b": "Backups must run every 1 hour on production servers.",
            "confidence": 0.9,
            "explanation": "Conflicting backup frequency.",
        })

        with patch(
            "analysis.conflict_detector.extract_document_segments",
            wraps=__import__("analysis.diff_engine", fromlist=["extract_document_segments"]).extract_document_segments,
        ) as spy_extract:
            res = detect_conflicts_in_registry(registry, llm_client=client)
            # 3 documents -> extracted 3 times total (not 3*2 = 6)
            self.assertEqual(spy_extract.call_count, 3)

        self.assertEqual(res["status"], "conflict")
        self.assertEqual(len(res["conflicts"]), 1)
        conflict = res["conflicts"][0]
        self.assertEqual(conflict["doc_a"], "alpha.docx")
        self.assertEqual(conflict["doc_b"], "beta.docx")

    def test_ollama_connect_error_fast_fails_and_malformed_json_is_uncertain(self) -> None:
        doc_a = self._make_docx("a.docx", [
            "Server retention policy is 30 days.",
            "Server password policy is 12 characters.",
        ])
        doc_b = self._make_docx("b.docx", [
            "Server retention policy is 90 days.",
            "Server password policy is 16 characters.",
        ])

        class _ConnectFailClient:
            def __init__(self) -> None:
                self.calls = 0

            def chat(self, model: str, messages: list[dict]) -> dict:
                self.calls += 1
                raise httpx.ConnectError("connection refused")

        fail_client = _ConnectFailClient()
        res_fail = detect_conflicts_across_documents([doc_a, doc_b], llm_client=fail_client)
        self.assertEqual(res_fail["status"], "uncertain")
        # Fast-fails after first ConnectError instead of calling for every pair
        self.assertEqual(fail_client.calls, 1)

        class _MalformedClient:
            def chat(self, model: str, messages: list[dict]) -> dict:
                return {"message": {"content": "NOT VALID JSON AT ALL"}}

        res_bad = detect_conflicts(doc_a, doc_b, llm_client=_MalformedClient())
        self.assertEqual(res_bad["status"], "uncertain")
        self.assertEqual(res_bad["conflicts"], [])

    def test_missing_version_file_handled_gracefully(self) -> None:
        doc_a = self._make_docx("a.docx", ["Retention is 30 days."])
        missing = self.root / "deleted_v1.docx"
        res = detect_conflicts(doc_a, missing, llm_client=_FakeOllamaClient({}))
        self.assertEqual(res["status"], "uncertain")
        self.assertEqual(res["conflicts"], [])
        self.assertIn("Could not read", res["reason"])

    def test_json_format_mode_and_single_digit_numeric_grounding(self) -> None:
        self.assertIn("7", _content_tokens("7 years"))
        self.assertTrue(_is_grounded_quote("7 years", "Records retained for 7 years."))
        self.assertFalse(_is_grounded_quote("5 years", "Records retained for 7 years."))

        doc_a = self._make_pdf("ret_a.pdf", "Customer financial records must be retained for 7 years.")
        doc_b = self._make_docx("ret_b.docx", ["Customer financial records must be deleted 90 days after closure."])

        class _StrictJsonKwargsClient:
            def __init__(self) -> None:
                self.kwargs_seen: dict = {}

            def chat(self, model: str, messages: list[dict], **kwargs) -> dict:
                self.kwargs_seen = kwargs
                return {"message": {"content": json.dumps({
                    "verdict": "conflict",
                    "claim_a": "Retained 7 years.",
                    "claim_b": "Deleted 90 days.",
                    "evidence_a": "retained for 7 years",
                    "evidence_b": "deleted 90 days after closure",
                    "confidence": 0.94,
                    "explanation": "7 years contradicts 90 days.",
                })}}

        client = _StrictJsonKwargsClient()
        res = detect_conflicts(doc_a, doc_b, llm_client=client)
        self.assertEqual(client.kwargs_seen.get("format"), "json")
        self.assertEqual(client.kwargs_seen.get("options"), {"temperature": 0})
        self.assertEqual(res["status"], "conflict")


if __name__ == "__main__":
    unittest.main()
