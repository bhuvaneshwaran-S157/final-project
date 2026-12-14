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

import fitz
from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.conflict_detector import detect_conflicts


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


if __name__ == "__main__":
    unittest.main()
