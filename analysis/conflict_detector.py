"""
analysis/conflict_detector.py

Cross-Document Conflict Detection for PDF and DOCX documents.
Reuses `extract_document_segments` from `analysis/diff_engine.py` and the
local Ollama LLM (`OLLAMA_BASE_URL`, `OLLAMA_MODEL` from `config.py`).

Every reported conflict is strictly validated to ensure supporting evidence
from BOTH documents (with page or paragraph/table locations) is present and
grounded in the extracted text. Insufficient or ungrounded cases return
"uncertain" instead of inventing conflicts.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import httpx
import ollama

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.diff_engine import extract_document_segments
from config import OLLAMA_BASE_URL, OLLAMA_MODEL

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
    "was", "were", "will", "with", "this", "these", "those", "must", "shall",
    "should", "can", "may", "not", "all", "any", "each", "per",
}

_VALID_VERDICTS = {"conflict", "no_conflict", "uncertain"}


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if (len(t) > 1 or t.isdigit()) and t not in _STOPWORDS}


def _pair_relevance_score(seg_a: dict[str, Any], seg_b: dict[str, Any]) -> float:
    tokens_a = _content_tokens(seg_a["text"])
    tokens_b = _content_tokens(seg_b["text"])
    if not tokens_a or not tokens_b:
        return 0.0
    overlap = len(tokens_a & tokens_b)
    if overlap == 0:
        return 0.0
    return overlap / min(len(tokens_a), len(tokens_b))


def find_candidate_pairs(
    segments_a: list[dict[str, Any]],
    segments_b: list[dict[str, Any]],
    min_overlap_score: float = 0.25,
    max_pairs: int = 10,
) -> list[tuple[dict[str, Any], dict[str, Any], float]]:
    """Select topically overlapping segment pairs across two documents."""
    scored: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    for seg_a in segments_a:
        for seg_b in segments_b:
            score = _pair_relevance_score(seg_a, seg_b)
            if score >= min_overlap_score:
                scored.append((seg_a, seg_b, round(score, 4)))

    scored.sort(key=lambda item: item[2], reverse=True)
    return scored[:max_pairs]


def _is_grounded_quote(quote: str, source_text: str) -> bool:
    """Verify that an LLM-supplied evidence quote is grounded in source_text."""
    q_clean = " ".join(str(quote or "").split()).lower()
    s_clean = " ".join(str(source_text or "").split()).lower()
    if not q_clean or not s_clean:
        return False
    if q_clean in s_clean:
        return True
    q_tokens = _content_tokens(q_clean)
    s_tokens = _content_tokens(s_clean)
    if not q_tokens:
        return False
    return (len(q_tokens & s_tokens) / len(q_tokens)) >= 0.75


def _parse_llm_json(raw_text: str) -> dict[str, Any] | None:
    """Extract a JSON object from an LLM response string."""
    text = (raw_text or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _build_conflict_prompt(
    doc_a_name: str,
    seg_a: dict[str, Any],
    doc_b_name: str,
    seg_b: dict[str, Any],
) -> str:
    return (
        "You are a strict document-audit assistant checking two excerpts for factual or policy contradictions.\n"
        "Classify the relationship between Excerpt A and Excerpt B into exactly one verdict:\n"
        '- "conflict": Both excerpts make directly contradictory claims about the same rule, policy, number, duration, or fact that cannot both be true (for example, different retention periods or minimum lengths for the same item).\n'
        '- "no_conflict": The excerpts are consistent, complementary (adding detail without contradicting), or about unrelated subjects.\n'
        '- "uncertain": Evidence is incomplete, ambiguous, or insufficient to decide.\n\n'
        "Rules:\n"
        "1. NEVER report 'conflict' unless you copy verbatim supporting quotes from BOTH Excerpt A and Excerpt B.\n"
        "2. Copy 'evidence_a' word-for-word from Excerpt A and 'evidence_b' word-for-word from Excerpt B (do not paraphrase).\n"
        "3. Do NOT treat complementary or unrelated details as a conflict.\n"
        "4. Respond ONLY with a valid JSON object having keys:\n"
        '   "verdict" ("conflict" | "no_conflict" | "uncertain"),\n'
        '   "claim_a" (string),\n'
        '   "claim_b" (string),\n'
        '   "evidence_a" (verbatim quote from Excerpt A),\n'
        '   "evidence_b" (verbatim quote from Excerpt B),\n'
        '   "confidence" (number between 0.0 and 1.0),\n'
        '   "explanation" (short string).\n\n'
        f"Excerpt A ({doc_a_name}, {seg_a['location']}):\n{seg_a['text']}\n\n"
        f"Excerpt B ({doc_b_name}, {seg_b['location']}):\n{seg_b['text']}\n"
    )


def _chat_json(client: Any, model: str, prompt: str) -> str:
    """Call Ollama chat with JSON format mode, falling back for minimal mock clients."""
    messages = [{"role": "user", "content": prompt}]
    try:
        response = client.chat(
            model=model,
            messages=messages,
            format="json",
            options={"temperature": 0},
        )
    except TypeError:
        response = client.chat(model=model, messages=messages)
    return response["message"]["content"]


def _default_ollama_client() -> ollama.Client:
    return ollama.Client(host=OLLAMA_BASE_URL)


def _evaluate_pair(
    doc_a_name: str,
    seg_a: dict[str, Any],
    doc_b_name: str,
    seg_b: dict[str, Any],
    model: str | None = None,
    llm_client: Any = None,
) -> dict[str, Any]:
    """Evaluate a single candidate pair with Ollama and enforce grounding checks."""
    prompt = _build_conflict_prompt(doc_a_name, seg_a, doc_b_name, seg_b)
    client = llm_client or _default_ollama_client()
    active_model = model or OLLAMA_MODEL

    try:
        raw_content = _chat_json(client, active_model, prompt)
    except httpx.ConnectError as exc:
        return {
            "status": "uncertain",
            "doc_a": doc_a_name,
            "doc_b": doc_b_name,
            "location_a": seg_a["location"],
            "location_b": seg_b["location"],
            "line_a": seg_a.get("line_number"),
            "line_b": seg_b.get("line_number"),
            "claim_a": "",
            "claim_b": "",
            "evidence_a": seg_a["text"],
            "evidence_b": seg_b["text"],
            "confidence": 0.0,
            "explanation": f"Ollama server unreachable: {exc}",
            "_connect_error": True,
        }
    except (ollama.ResponseError, Exception) as exc:
        return {
            "status": "uncertain",
            "doc_a": doc_a_name,
            "doc_b": doc_b_name,
            "location_a": seg_a["location"],
            "location_b": seg_b["location"],
            "line_a": seg_a.get("line_number"),
            "line_b": seg_b.get("line_number"),
            "claim_a": "",
            "claim_b": "",
            "evidence_a": seg_a["text"],
            "evidence_b": seg_b["text"],
            "confidence": 0.0,
            "explanation": f"LLM evaluation unavailable: {exc}",
        }

    parsed = _parse_llm_json(raw_content)
    if not parsed:
        return {
            "status": "uncertain",
            "doc_a": doc_a_name,
            "doc_b": doc_b_name,
            "location_a": seg_a["location"],
            "location_b": seg_b["location"],
            "line_a": seg_a.get("line_number"),
            "line_b": seg_b.get("line_number"),
            "claim_a": "",
            "claim_b": "",
            "evidence_a": "",
            "evidence_b": "",
            "confidence": 0.0,
            "explanation": "LLM returned unparseable output; marked uncertain.",
        }

    verdict = str(parsed.get("verdict", "uncertain")).strip().lower()
    if verdict not in _VALID_VERDICTS:
        verdict = "uncertain"

    evidence_a = str(parsed.get("evidence_a") or "").strip()
    evidence_b = str(parsed.get("evidence_b") or "").strip()
    claim_a = str(parsed.get("claim_a") or "").strip()
    claim_b = str(parsed.get("claim_b") or "").strip()
    explanation = str(parsed.get("explanation") or "").strip()

    try:
        confidence = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = round(max(0.0, min(1.0, confidence)), 4)

    # Strict guardrail: a conflict MUST have grounded evidence from BOTH documents.
    if verdict == "conflict":
        if not (
            _is_grounded_quote(evidence_a, seg_a["text"])
            and _is_grounded_quote(evidence_b, seg_b["text"])
            and seg_a.get("location")
            and seg_b.get("location")
        ):
            verdict = "uncertain"
            confidence = min(confidence, 0.3)
            explanation = (
                "Downgraded to uncertain: reported conflict lacked verifiable "
                "supporting evidence from both documents."
            )

    return {
        "status": verdict,
        "doc_a": doc_a_name,
        "doc_b": doc_b_name,
        "location_a": seg_a["location"],
        "location_b": seg_b["location"],
        "line_a": seg_a.get("line_number"),
        "line_b": seg_b.get("line_number"),
        "claim_a": claim_a,
        "claim_b": claim_b,
        "evidence_a": evidence_a,
        "evidence_b": evidence_b,
        "confidence": confidence,
        "explanation": explanation,
    }


def _safe_extract_segments(doc_path: Path) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Extract document segments, returning an error reason instead of raising on missing files."""
    try:
        return extract_document_segments(doc_path), None
    except (FileNotFoundError, OSError, ValueError) as exc:
        return None, str(exc)


def _detect_conflicts_from_segments(
    doc_a_name: str,
    segments_a: list[dict[str, Any]] | None,
    doc_b_name: str,
    segments_b: list[dict[str, Any]] | None,
    model: str | None = None,
    llm_client: Any = None,
    min_overlap_score: float = 0.25,
    max_pairs: int = 10,
    extract_error: str | None = None,
) -> dict[str, Any]:
    if extract_error:
        return {
            "documents": [doc_a_name, doc_b_name],
            "status": "uncertain",
            "conflicts": [],
            "uncertain_pairs": [],
            "pairs_evaluated": 0,
            "reason": f"Could not read document(s): {extract_error}",
        }

    if not segments_a or not segments_b:
        return {
            "documents": [doc_a_name, doc_b_name],
            "status": "uncertain",
            "conflicts": [],
            "uncertain_pairs": [],
            "pairs_evaluated": 0,
            "reason": "Insufficient extracted text in one or both documents.",
        }

    pairs = find_candidate_pairs(
        segments_a,
        segments_b,
        min_overlap_score=min_overlap_score,
        max_pairs=max_pairs,
    )

    if not pairs:
        return {
            "documents": [doc_a_name, doc_b_name],
            "status": "no_conflict",
            "conflicts": [],
            "uncertain_pairs": [],
            "pairs_evaluated": 0,
            "reason": "No topically overlapping claims found between documents.",
        }

    conflicts: list[dict[str, Any]] = []
    uncertain_pairs: list[dict[str, Any]] = []
    llm_unreachable = False

    for seg_a, seg_b, _ in pairs:
        verdict = _evaluate_pair(
            doc_a_name,
            seg_a,
            doc_b_name,
            seg_b,
            model=model,
            llm_client=llm_client,
        )
        connect_failed = bool(verdict.pop("_connect_error", False))
        if verdict["status"] == "conflict":
            conflicts.append(verdict)
        elif verdict["status"] == "uncertain":
            uncertain_pairs.append(verdict)

        if connect_failed:
            llm_unreachable = True
            break

    if conflicts:
        overall_status = "conflict"
    elif uncertain_pairs:
        overall_status = "uncertain"
    else:
        overall_status = "no_conflict"

    report: dict[str, Any] = {
        "documents": [doc_a_name, doc_b_name],
        "status": overall_status,
        "conflicts": conflicts,
        "uncertain_pairs": uncertain_pairs,
        "pairs_evaluated": len(conflicts) + len(uncertain_pairs) if llm_unreachable else len(pairs),
    }
    if llm_unreachable:
        report["llm_unreachable"] = True
        report["reason"] = "Ollama server unreachable; stopped evaluating remaining pairs."
    return report


def detect_conflicts(
    doc_a_path: str | Path,
    doc_b_path: str | Path,
    doc_a_name: str | None = None,
    doc_b_name: str | None = None,
    model: str | None = None,
    llm_client: Any = None,
    min_overlap_score: float = 0.25,
    max_pairs: int = 10,
) -> dict[str, Any]:
    """Detect conflicting claims between two PDF/DOCX documents."""
    path_a = Path(doc_a_path)
    path_b = Path(doc_b_path)
    name_a = doc_a_name or path_a.name
    name_b = doc_b_name or path_b.name

    segments_a, err_a = _safe_extract_segments(path_a)
    segments_b, err_b = _safe_extract_segments(path_b)
    err = "; ".join(e for e in (err_a, err_b) if e) or None

    return _detect_conflicts_from_segments(
        name_a,
        segments_a,
        name_b,
        segments_b,
        model=model,
        llm_client=llm_client,
        min_overlap_score=min_overlap_score,
        max_pairs=max_pairs,
        extract_error=err,
    )


def detect_conflicts_across_documents(
    doc_paths: list[str | Path],
    doc_names: dict[str, str] | None = None,
    model: str | None = None,
    llm_client: Any = None,
    min_overlap_score: float = 0.25,
    max_pairs: int = 10,
) -> dict[str, Any]:
    """Run pairwise conflict detection across documents, extracting each document once."""
    if len(doc_paths) < 2:
        return {
            "status": "uncertain",
            "conflicts": [],
            "uncertain_pairs": [],
            "pair_reports": [],
            "reason": "At least two documents are required for cross-document conflict detection.",
        }

    # Pre-extract each document once so N documents incur N extractions instead of N*(N-1).
    extracted: list[tuple[str, list[dict[str, Any]] | None, str | None]] = []
    for raw_path in doc_paths:
        path = Path(raw_path)
        display_name = (doc_names or {}).get(str(raw_path)) or (doc_names or {}).get(str(path)) or path.name
        segs, err = _safe_extract_segments(path)
        extracted.append((display_name, segs, err))

    pair_reports: list[dict[str, Any]] = []
    all_conflicts: list[dict[str, Any]] = []
    all_uncertain: list[dict[str, Any]] = []
    llm_unreachable = False

    for i in range(len(extracted)):
        if llm_unreachable:
            break
        name_a, segs_a, err_a = extracted[i]
        for j in range(i + 1, len(extracted)):
            name_b, segs_b, err_b = extracted[j]
            err = "; ".join(e for e in (err_a, err_b) if e) or None
            report = _detect_conflicts_from_segments(
                name_a,
                segs_a,
                name_b,
                segs_b,
                model=model,
                llm_client=llm_client,
                min_overlap_score=min_overlap_score,
                max_pairs=max_pairs,
                extract_error=err,
            )
            pair_reports.append(report)
            all_conflicts.extend(report["conflicts"])
            all_uncertain.extend(report["uncertain_pairs"])
            if report.get("llm_unreachable"):
                llm_unreachable = True
                break

    if all_conflicts:
        status = "conflict"
    elif any(r["status"] == "uncertain" for r in pair_reports):
        status = "uncertain"
    else:
        status = "no_conflict"

    result: dict[str, Any] = {
        "status": status,
        "conflicts": all_conflicts,
        "uncertain_pairs": all_uncertain,
        "pair_reports": pair_reports,
    }
    if llm_unreachable:
        result["reason"] = "Ollama server unreachable; stopped evaluating remaining document pairs."
    return result


def detect_conflicts_in_registry(
    registry: Any,
    doc_ids: list[str] | None = None,
    model: str | None = None,
    llm_client: Any = None,
    min_overlap_score: float = 0.25,
    max_pairs: int = 10,
) -> dict[str, Any]:
    """Check latest registered versions in DocumentVersionRegistry for conflicts."""
    docs = registry.list_documents()
    if doc_ids is not None:
        wanted = {d.strip().lower() for d in doc_ids}
        docs = [d for d in docs if d["doc_id"].strip().lower() in wanted]

    paths = [d["file_path"] for d in docs]
    doc_names = {d["file_path"]: d["filename"] for d in docs}
    return detect_conflicts_across_documents(
        paths,
        doc_names=doc_names,
        model=model,
        llm_client=llm_client,
        min_overlap_score=min_overlap_score,
        max_pairs=max_pairs,
    )
