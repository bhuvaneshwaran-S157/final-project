"""
analysis/impact_analyzer.py

Change Impact Analysis for PDF and DOCX document updates.
Reuses `compare_documents` / `extract_document_segments` from
`analysis/diff_engine.py` and the local Ollama LLM (`OLLAMA_BASE_URL`,
`OLLAMA_MODEL` from `config.py`).

When a document version changes, identifies other documents potentially affected
by changes to facts, policies, dates, requirements, or entities, classifies
impact as high/medium/low, and marks uncertain cases instead of inventing impacts.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import httpx
import ollama

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.conflict_detector import (
    _chat_json,
    _content_tokens,
    _default_ollama_client,
    _is_grounded_quote,
    _parse_llm_json,
)
from analysis.diff_engine import (
    compare_documents,
    extract_document_segments,
)
from config import OLLAMA_MODEL

_IMPACT_RANK = {"high": 3, "medium": 2, "low": 1}
_VALID_STATUSES = {"affected", "unaffected", "uncertain"}


def _entity_or_date_tokens(text: str) -> set[str]:
    """Extract numbers, dates, percentages, and capitalized entity-like tokens."""
    nums_dates = set(re.findall(r"\b\d+(?:[./:-]\d+)*%?\b", text))
    entities = {
        tok.lower()
        for tok in re.findall(r"\b[A-Z][A-Za-z0-9_-]{2,}\b", text)
    }
    return nums_dates | entities


def _change_text(change: dict[str, Any]) -> str:
    parts = [change.get("old_text") or "", change.get("new_text") or ""]
    return " ".join(p for p in parts if p).strip()


def _change_target_score(change: dict[str, Any], target_seg: dict[str, Any]) -> float:
    c_text = _change_text(change)
    t_text = target_seg["text"]

    c_tokens = _content_tokens(c_text)
    t_tokens = _content_tokens(t_text)
    if not c_tokens or not t_tokens:
        return 0.0

    overlap = len(c_tokens & t_tokens)
    if overlap == 0:
        return 0.0

    base = overlap / min(len(c_tokens), len(t_tokens))
    # Small boost when specific dates, numbers, or named entities also match
    c_special = _entity_or_date_tokens(c_text)
    t_special = _entity_or_date_tokens(t_text)
    special_overlap = len(c_special & t_special)
    return round(min(1.0, base + 0.1 * special_overlap), 4)


def _find_impact_candidates(
    changes: list[dict[str, Any]],
    target_segments: list[dict[str, Any]],
    min_overlap_score: float = 0.20,
    max_pairs: int = 10,
) -> list[tuple[dict[str, Any], dict[str, Any], float]]:
    scored: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    for change in changes:
        for seg in target_segments:
            score = _change_target_score(change, seg)
            if score >= min_overlap_score:
                scored.append((change, seg, score))
    scored.sort(key=lambda item: item[2], reverse=True)
    return scored[:max_pairs]


def _build_impact_prompt(
    changed_doc_name: str,
    change: dict[str, Any],
    target_doc_name: str,
    target_seg: dict[str, Any],
) -> str:
    return (
        "You are a document change-impact analyst.\n"
        "A section in Document A changed. Determine whether Target Excerpt in Document B is affected.\n"
        "Classify into exactly one status:\n"
        '- "affected": Target Excerpt references, depends on, or now conflicts with the changed fact, policy, SLA, date, threshold, requirement, tag, or entity.\n'
        '- "unaffected": Target Excerpt is unrelated or not impacted by this change.\n'
        '- "uncertain": Evidence is ambiguous or insufficient to determine impact.\n\n'
        "Impact levels (when status is 'affected'):\n"
        '- "high": Critical compliance, retention, security, or breaking policy mismatch.\n'
        '- "medium": Operational, SLA, or process reference that now needs updating.\n'
        '- "low": Minor identifier, tag, label, or terminology reference that needs updating.\n\n'
        "Rules:\n"
        "1. Only report 'affected' if you copy verbatim supporting quotes from BOTH Old/New text and Target Excerpt.\n"
        "2. Copy 'source_evidence' word-for-word from Old or New text, and 'target_evidence' word-for-word from Target Excerpt (do not paraphrase).\n"
        "3. Respond ONLY with valid JSON having keys:\n"
        '   "status" ("affected" | "unaffected" | "uncertain"),\n'
        '   "impact_level" ("high" | "medium" | "low" | "none"),\n'
        '   "reason" (concise explanation),\n'
        '   "source_evidence" (verbatim quote from Old or New text),\n'
        '   "target_evidence" (verbatim quote from Target Excerpt).\n\n'
        f"Changed Document ({changed_doc_name}) — {change['change_type'].upper()}:\n"
        f"Old ({change.get('old_location') or 'n/a'}): {change.get('old_text') or '[none]'}\n"
        f"New ({change.get('new_location') or 'n/a'}): {change.get('new_text') or '[none]'}\n\n"
        f"Target Excerpt ({target_doc_name}, {target_seg['location']}):\n"
        f"{target_seg['text']}\n"
    )


def _evaluate_impact_pair(
    changed_doc_name: str,
    change: dict[str, Any],
    target_doc_name: str,
    target_seg: dict[str, Any],
    model: str | None = None,
    llm_client: Any = None,
) -> dict[str, Any]:
    prompt = _build_impact_prompt(changed_doc_name, change, target_doc_name, target_seg)
    client = llm_client or _default_ollama_client()
    active_model = model or OLLAMA_MODEL

    try:
        raw_content = _chat_json(client, active_model, prompt)
    except httpx.ConnectError as exc:
        return {
            "status": "uncertain",
            "impact_level": "none",
            "change_type": change["change_type"],
            "changed_old_location": change.get("old_location"),
            "changed_new_location": change.get("new_location"),
            "changed_old_line_number": change.get("old_line_number"),
            "changed_new_line_number": change.get("new_line_number"),
            "target_document": target_doc_name,
            "target_location": target_seg["location"],
            "target_line_number": target_seg.get("line_number"),
            "reason": f"Ollama server unreachable: {exc}",
            "source_evidence": _change_text(change),
            "target_evidence": target_seg["text"],
            "_connect_error": True,
        }
    except (ollama.ResponseError, Exception) as exc:
        return {
            "status": "uncertain",
            "impact_level": "none",
            "change_type": change["change_type"],
            "changed_old_location": change.get("old_location"),
            "changed_new_location": change.get("new_location"),
            "changed_old_line_number": change.get("old_line_number"),
            "changed_new_line_number": change.get("new_line_number"),
            "target_document": target_doc_name,
            "target_location": target_seg["location"],
            "target_line_number": target_seg.get("line_number"),
            "reason": f"LLM evaluation unavailable: {exc}",
            "source_evidence": _change_text(change),
            "target_evidence": target_seg["text"],
        }

    parsed = _parse_llm_json(raw_content)
    if not parsed:
        return {
            "status": "uncertain",
            "impact_level": "none",
            "change_type": change["change_type"],
            "changed_old_location": change.get("old_location"),
            "changed_new_location": change.get("new_location"),
            "changed_old_line_number": change.get("old_line_number"),
            "changed_new_line_number": change.get("new_line_number"),
            "target_document": target_doc_name,
            "target_location": target_seg["location"],
            "target_line_number": target_seg.get("line_number"),
            "reason": "LLM returned unparseable output; marked uncertain.",
            "source_evidence": "",
            "target_evidence": "",
        }

    status = str(parsed.get("status", "uncertain")).strip().lower()
    if status not in _VALID_STATUSES:
        status = "uncertain"

    impact_level = str(parsed.get("impact_level", "none")).strip().lower()
    reason = str(parsed.get("reason") or "").strip()
    source_evidence = str(parsed.get("source_evidence") or "").strip()
    target_evidence = str(parsed.get("target_evidence") or "").strip()

    if status == "affected":
        if impact_level not in _IMPACT_RANK:
            status = "uncertain"
            impact_level = "none"
            reason = "Downgraded to uncertain: missing valid impact_level (high/medium/low)."
        elif not (
            _is_grounded_quote(source_evidence, _change_text(change))
            and _is_grounded_quote(target_evidence, target_seg["text"])
            and target_seg.get("location")
        ):
            status = "uncertain"
            impact_level = "none"
            reason = (
                "Downgraded to uncertain: reported impact lacked verifiable "
                "supporting evidence in both the changed text and target excerpt."
            )

    return {
        "status": status,
        "impact_level": impact_level if status == "affected" else "none",
        "change_type": change["change_type"],
        "changed_old_location": change.get("old_location"),
        "changed_new_location": change.get("new_location"),
        "changed_old_line_number": change.get("old_line_number"),
        "changed_new_line_number": change.get("new_line_number"),
        "target_document": target_doc_name,
        "target_location": target_seg["location"],
        "target_line_number": target_seg.get("line_number"),
        "reason": reason,
        "source_evidence": source_evidence,
        "target_evidence": target_evidence,
    }


def analyze_change_impact(
    changed_old_path: str | Path,
    changed_new_path: str | Path,
    target_doc_paths: list[str | Path],
    changed_doc_name: str | None = None,
    doc_names: dict[str, str] | None = None,
    model: str | None = None,
    llm_client: Any = None,
    min_overlap_score: float = 0.20,
    max_pairs_per_doc: int = 10,
) -> dict[str, Any]:
    """Identify other documents potentially affected when a document changes."""
    old_path = Path(changed_old_path)
    new_path = Path(changed_new_path)
    doc_label = changed_doc_name or new_path.name

    def _display_name(raw_p: str | Path) -> str:
        p = Path(raw_p)
        return (doc_names or {}).get(str(raw_p)) or (doc_names or {}).get(str(p)) or p.name

    try:
        diff = compare_documents(old_path, new_path)
    except (FileNotFoundError, OSError, ValueError) as exc:
        return {
            "changed_document": doc_label,
            "diff_summary": {"added": 0, "removed": 0, "modified": 0, "unchanged": 0, "total_changes": 0},
            "affected_documents": [],
            "uncertain_documents": [
                {
                    "document": _display_name(raw_t),
                    "status": "uncertain",
                    "reason": f"Could not compare changed document versions: {exc}",
                    "findings": [],
                }
                for raw_t in target_doc_paths
            ],
            "unaffected_documents": [],
        }

    actual_changes = [
        c for c in diff["changes"]
        if c["change_type"] in {"added", "removed", "modified"}
    ]

    if not actual_changes:
        return {
            "changed_document": doc_label,
            "diff_summary": diff["summary"],
            "affected_documents": [],
            "uncertain_documents": [],
            "unaffected_documents": [_display_name(p) for p in target_doc_paths],
        }

    affected_documents: list[dict[str, Any]] = []
    uncertain_documents: list[dict[str, Any]] = []
    unaffected_documents: list[str] = []
    llm_unreachable = False

    for raw_target in target_doc_paths:
        target_path = Path(raw_target)
        target_name = _display_name(raw_target)

        if llm_unreachable:
            uncertain_documents.append({
                "document": target_name,
                "status": "uncertain",
                "reason": "Ollama server unreachable; skipped remaining targets.",
                "findings": [],
            })
            continue

        try:
            target_segments = extract_document_segments(target_path)
        except (FileNotFoundError, OSError, ValueError) as exc:
            uncertain_documents.append({
                "document": target_name,
                "status": "uncertain",
                "reason": f"Could not read target document: {exc}",
                "findings": [],
            })
            continue

        if not target_segments:
            uncertain_documents.append({
                "document": target_name,
                "status": "uncertain",
                "reason": "Insufficient extracted text in target document.",
                "findings": [],
            })
            continue

        candidates = _find_impact_candidates(
            actual_changes,
            target_segments,
            min_overlap_score=min_overlap_score,
            max_pairs=max_pairs_per_doc,
        )

        if not candidates:
            unaffected_documents.append(target_name)
            continue

        doc_affected: list[dict[str, Any]] = []
        doc_uncertain: list[dict[str, Any]] = []

        for change, target_seg, _ in candidates:
            verdict = _evaluate_impact_pair(
                doc_label,
                change,
                target_name,
                target_seg,
                model=model,
                llm_client=llm_client,
            )
            connect_failed = bool(verdict.pop("_connect_error", False))
            if verdict["status"] == "affected":
                doc_affected.append(verdict)
            elif verdict["status"] == "uncertain":
                doc_uncertain.append(verdict)

            if connect_failed:
                llm_unreachable = True
                break

        if doc_affected:
            highest_level = max(
                doc_affected,
                key=lambda item: _IMPACT_RANK[item["impact_level"]],
            )["impact_level"]
            affected_documents.append({
                "document": target_name,
                "impact_level": highest_level,
                "findings": doc_affected,
            })
        elif doc_uncertain:
            uncertain_documents.append({
                "document": target_name,
                "status": "uncertain",
                "reason": doc_uncertain[0]["reason"],
                "findings": doc_uncertain,
            })
        else:
            unaffected_documents.append(target_name)

    return {
        "changed_document": doc_label,
        "diff_summary": diff["summary"],
        "affected_documents": affected_documents,
        "uncertain_documents": uncertain_documents,
        "unaffected_documents": unaffected_documents,
    }


def analyze_version_impact(
    registry: Any,
    doc_id: str,
    old_version: int,
    new_version: int,
    target_doc_ids: list[str] | None = None,
    model: str | None = None,
    llm_client: Any = None,
    min_overlap_score: float = 0.20,
    max_pairs_per_doc: int = 10,
) -> dict[str, Any]:
    """Run change impact analysis using registered versions from DocumentVersionRegistry."""
    old_rec = registry.get_version(doc_id, old_version)
    if old_rec is None:
        raise ValueError(f"Version {old_version} not found for doc_id '{doc_id}'.")

    new_rec = registry.get_version(doc_id, new_version)
    if new_rec is None:
        raise ValueError(f"Version {new_version} not found for doc_id '{doc_id}'.")

    norm_changed = doc_id.strip().lower()
    all_docs = registry.list_documents()
    wanted = {d.strip().lower() for d in target_doc_ids} if target_doc_ids is not None else None
    target_docs = [
        d for d in all_docs
        if d["doc_id"].strip().lower() != norm_changed
        and (wanted is None or d["doc_id"].strip().lower() in wanted)
    ]
    target_paths = [d["file_path"] for d in target_docs]
    doc_names = {d["file_path"]: d["filename"] for d in target_docs}

    report = analyze_change_impact(
        old_rec["file_path"],
        new_rec["file_path"],
        target_paths,
        changed_doc_name=new_rec["filename"],
        doc_names=doc_names,
        model=model,
        llm_client=llm_client,
        min_overlap_score=min_overlap_score,
        max_pairs_per_doc=max_pairs_per_doc,
    )
    return {
        "doc_id": new_rec["doc_id"],
        "old_version": old_version,
        "new_version": new_version,
        **report,
    }
