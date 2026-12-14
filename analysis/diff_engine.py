"""
analysis/diff_engine.py

Deterministic PDF/DOCX Document Comparison Engine.
Compares two document versions using extracted text (no LLM summaries),
detecting added, removed, modified, and unchanged segments while preserving
page numbers for PDFs and paragraph/table references for DOCX.
"""

from __future__ import annotations

import difflib
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingestion.docx_extractor import extract_docx
from ingestion.ingest import _clean, _ocr_pdf_page
from ingestion.pdf_extractor import extract_pdf

SUPPORTED_DIFF_EXTENSIONS = {".pdf", ".docx"}
_MODIFIED_SIMILARITY_THRESHOLD = 0.60
_RELAXED_SIMILARITY_THRESHOLD = 0.45
_MIN_CONTENT_OVERLAP = 0.30
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
    "was", "were", "will", "with", "this", "these", "those",
}


def _normalize_for_match(text: str) -> str:
    return " ".join(text.split()).lower()


def _content_tokens(text: str) -> set[str]:
    return {
        tok for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    }


def _is_modified_pair(old_text: str, new_text: str, ratio: float, threshold: float) -> bool:
    """Require strong character similarity or meaningful content-word overlap."""
    if ratio >= max(threshold, _MODIFIED_SIMILARITY_THRESHOLD):
        return True
    if ratio < threshold:
        return False
    old_tokens = _content_tokens(old_text)
    new_tokens = _content_tokens(new_text)
    if not old_tokens or not new_tokens:
        return False
    shared = len(old_tokens & new_tokens)
    overlap = shared / min(len(old_tokens), len(new_tokens))
    return overlap >= _MIN_CONTENT_OVERLAP and shared >= 2


def extract_document_segments(file_path: str | Path) -> list[dict[str, Any]]:
    """Extract ordered, location-tagged text segments from a PDF or DOCX file."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_DIFF_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported types for comparison: {sorted(SUPPORTED_DIFF_EXTENSIONS)}"
        )

    segments: list[dict[str, Any]] = []

    if ext == ".pdf":
        pages = extract_pdf(str(path))
        for page in pages:
            page_num = page["page_number"]
            raw_text = page["text"]
            if page["needs_ocr"] or not raw_text.strip():
                raw_text = _ocr_pdf_page(str(path), page_num)

            cleaned = _clean(raw_text)
            if not cleaned:
                continue

            for line_idx, line in enumerate(cleaned.splitlines(), start=1):
                line_text = line.strip()
                if not line_text:
                    continue
                segments.append({
                    "text": line_text,
                    "location": f"page {page_num}",
                    "page_number": page_num,
                    "line_number": line_idx,
                    "content_type": "page_text",
                })

    elif ext == ".docx":
        blocks = extract_docx(str(path))
        for block in blocks:
            cleaned = _clean(block["text"])
            if not cleaned:
                continue
            idx = block["paragraph_index"]
            ctype = block["content_type"]
            segments.append({
                "text": cleaned,
                "location": f"{ctype} {idx}",
                "paragraph_index": idx,
                "content_type": ctype,
            })

    return segments


def _pair_replace_block(
    old_block: list[dict[str, Any]],
    new_block: list[dict[str, Any]],
    similarity_threshold: float,
) -> list[dict[str, Any]]:
    """Pair replaced segments into modified vs removed/added entries."""
    results: list[dict[str, Any]] = []
    used_new: set[int] = set()
    paired_old: dict[int, tuple[int, float]] = {}

    # Greedy best-match pairing within the replace hunk
    candidates: list[tuple[float, int, int]] = []
    for oi, oseg in enumerate(old_block):
        onorm = _normalize_for_match(oseg["text"])
        for ni, nseg in enumerate(new_block):
            nnorm = _normalize_for_match(nseg["text"])
            ratio = difflib.SequenceMatcher(None, onorm, nnorm).ratio()
            if _is_modified_pair(onorm, nnorm, ratio, similarity_threshold):
                candidates.append((ratio, oi, ni))

    candidates.sort(key=lambda item: item[0], reverse=True)
    for ratio, oi, ni in candidates:
        if oi in paired_old or ni in used_new:
            continue
        paired_old[oi] = (ni, ratio)
        used_new.add(ni)

    for oi, oseg in enumerate(old_block):
        if oi in paired_old:
            ni, ratio = paired_old[oi]
            nseg = new_block[ni]
            results.append({
                "change_type": "modified",
                "old_location": oseg["location"],
                "new_location": nseg["location"],
                "old_line_number": oseg.get("line_number"),
                "new_line_number": nseg.get("line_number"),
                "old_content_type": oseg.get("content_type"),
                "new_content_type": nseg.get("content_type"),
                "old_text": oseg["text"],
                "new_text": nseg["text"],
                "similarity": round(ratio, 4),
            })
        else:
            results.append({
                "change_type": "removed",
                "old_location": oseg["location"],
                "new_location": None,
                "old_line_number": oseg.get("line_number"),
                "new_line_number": None,
                "old_content_type": oseg.get("content_type"),
                "new_content_type": None,
                "old_text": oseg["text"],
                "new_text": None,
                "similarity": 0.0,
            })

    for ni, nseg in enumerate(new_block):
        if ni not in used_new:
            results.append({
                "change_type": "added",
                "old_location": None,
                "new_location": nseg["location"],
                "old_line_number": None,
                "new_line_number": nseg.get("line_number"),
                "old_content_type": None,
                "new_content_type": nseg.get("content_type"),
                "old_text": None,
                "new_text": nseg["text"],
                "similarity": 0.0,
            })

    return results


def compare_segments(
    old_segments: list[dict[str, Any]],
    new_segments: list[dict[str, Any]],
    similarity_threshold: float = _RELAXED_SIMILARITY_THRESHOLD,
) -> dict[str, Any]:
    """Compare two lists of location-tagged segments."""
    old_keys = [_normalize_for_match(s["text"]) for s in old_segments]
    new_keys = [_normalize_for_match(s["text"]) for s in new_segments]

    matcher = difflib.SequenceMatcher(None, old_keys, new_keys)
    changes: list[dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for oi, ni in zip(range(i1, i2), range(j1, j2)):
                oseg = old_segments[oi]
                nseg = new_segments[ni]
                changes.append({
                    "change_type": "unchanged",
                    "old_location": oseg["location"],
                    "new_location": nseg["location"],
                    "old_line_number": oseg.get("line_number"),
                    "new_line_number": nseg.get("line_number"),
                    "old_content_type": oseg.get("content_type"),
                    "new_content_type": nseg.get("content_type"),
                    "old_text": oseg["text"],
                    "new_text": nseg["text"],
                    "similarity": 1.0,
                })
        elif tag == "delete":
            for oi in range(i1, i2):
                oseg = old_segments[oi]
                changes.append({
                    "change_type": "removed",
                    "old_location": oseg["location"],
                    "new_location": None,
                    "old_line_number": oseg.get("line_number"),
                    "new_line_number": None,
                    "old_content_type": oseg.get("content_type"),
                    "new_content_type": None,
                    "old_text": oseg["text"],
                    "new_text": None,
                    "similarity": 0.0,
                })
        elif tag == "insert":
            for ni in range(j1, j2):
                nseg = new_segments[ni]
                changes.append({
                    "change_type": "added",
                    "old_location": None,
                    "new_location": nseg["location"],
                    "old_line_number": None,
                    "new_line_number": nseg.get("line_number"),
                    "old_content_type": None,
                    "new_content_type": nseg.get("content_type"),
                    "old_text": None,
                    "new_text": nseg["text"],
                    "similarity": 0.0,
                })
        elif tag == "replace":
            changes.extend(
                _pair_replace_block(
                    old_segments[i1:i2],
                    new_segments[j1:j2],
                    similarity_threshold=similarity_threshold,
                )
            )

    counts = {"added": 0, "removed": 0, "modified": 0, "unchanged": 0}
    for entry in changes:
        counts[entry["change_type"]] += 1

    return {
        "summary": {
            **counts,
            "total_changes": counts["added"] + counts["removed"] + counts["modified"],
        },
        "changes": changes,
    }


def compare_documents(
    old_file_path: str | Path,
    new_file_path: str | Path,
    similarity_threshold: float = _RELAXED_SIMILARITY_THRESHOLD,
) -> dict[str, Any]:
    """Compare two PDF or DOCX files using extracted text."""
    old_path = Path(old_file_path)
    new_path = Path(new_file_path)

    old_segments = extract_document_segments(old_path)
    new_segments = extract_document_segments(new_path)
    diff = compare_segments(old_segments, new_segments, similarity_threshold=similarity_threshold)

    return {
        "old_file": str(old_path),
        "new_file": str(new_path),
        **diff,
    }


def compare_versions(
    registry: Any,
    doc_id: str,
    old_version: int,
    new_version: int,
    similarity_threshold: float = _RELAXED_SIMILARITY_THRESHOLD,
) -> dict[str, Any]:
    """Compare two registered versions of a document from DocumentVersionRegistry."""
    old_rec = registry.get_version(doc_id, old_version)
    if old_rec is None:
        raise ValueError(f"Version {old_version} not found for doc_id '{doc_id}'.")

    new_rec = registry.get_version(doc_id, new_version)
    if new_rec is None:
        raise ValueError(f"Version {new_version} not found for doc_id '{doc_id}'.")

    result = compare_documents(
        old_rec["file_path"],
        new_rec["file_path"],
        similarity_threshold=similarity_threshold,
    )
    return {
        "doc_id": doc_id,
        "old_version": old_version,
        "new_version": new_version,
        **result,
    }
