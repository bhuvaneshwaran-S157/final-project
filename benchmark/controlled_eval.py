"""
benchmark/controlled_eval.py

Controlled Phase 6 evaluation harness for:
1. Document comparison (diff engine) — Precision, Recall, F1, latency
2. Cross-document conflict detection — Precision, Recall, F1, latency
3. Change impact analysis — Precision, Recall, F1, latency
4. Multimodal RAG retrieval (test_data/test_knowledge_base + query_set_ground_truth.csv)
   in an isolated ephemeral ChromaDB — Precision@K, Recall@K, F1@K, Hit@K, MRR, latency

Usage:
    venv\\Scripts\\python.exe benchmark/controlled_eval.py
    venv\\Scripts\\python.exe benchmark/controlled_eval.py --live-ollama
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import chromadb
import fitz
from docx import Document
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import config
from analysis.conflict_detector import detect_conflicts
from analysis.diff_engine import compare_documents
from analysis.impact_analyzer import analyze_change_impact
from ingestion.chunker import chunk_text
from ingestion.ingest import ingest_file
from retrieval.vector_store import COLLECTION_NAME, VectorStore

KB_DIR = PROJECT_ROOT / "test_data" / "test_knowledge_base"
GT_CSV = PROJECT_ROOT / "query_set_ground_truth.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "benchmark" / "controlled_eval_report.json"

_DOC_EXTENSIONS = {".pdf", ".docx", ".png", ".jpg", ".jpeg", ".wav", ".mp3"}


def compute_prf1(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Compute Precision, Recall, and F1-score safely."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _make_pdf(path: Path, text: str) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def _make_docx(path: Path, paragraphs: list[str]) -> Path:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    doc.save(path)
    return path


class _ControlledMockOllama:
    """Deterministic local evaluator used when --live-ollama is not requested."""

    def chat(self, model: str, messages: list[dict]) -> dict:
        prompt = messages[0]["content"]

        # Conflict detection prompts
        if "contradictions" in prompt:
            if "retained for 7 years" in prompt and "deleted 90 days" in prompt:
                return {"message": {"content": json.dumps({
                    "verdict": "conflict",
                    "claim_a": "Records retained 7 years.",
                    "claim_b": "Records deleted after 90 days.",
                    "evidence_a": "Customer financial records must be retained for 7 years.",
                    "evidence_b": "Customer financial records must be deleted 90 days after closure.",
                    "confidence": 0.95,
                    "explanation": "7-year retention contradicts 90-day deletion.",
                })}}
            if "minimum password length is 12" in prompt and "minimum password length is 8" in prompt:
                return {"message": {"content": json.dumps({
                    "verdict": "conflict",
                    "claim_a": "Minimum password length is 12.",
                    "claim_b": "Minimum password length is 8.",
                    "evidence_a": "The minimum password length is 12 characters.",
                    "evidence_b": "The minimum password length is 8 characters.",
                    "confidence": 0.96,
                    "explanation": "12 characters contradicts 8 characters.",
                })}}
            return {"message": {"content": json.dumps({
                "verdict": "no_conflict",
                "claim_a": "",
                "claim_b": "",
                "evidence_a": "",
                "evidence_b": "",
                "confidence": 0.9,
                "explanation": "Consistent or complementary.",
            })}}

        # Impact analysis prompts
        if "change-impact analyst" in prompt:
            if "365 days" in prompt and "90 days" in prompt:
                return {"message": {"content": json.dumps({
                    "status": "affected",
                    "impact_level": "high",
                    "reason": "Purge job at 90 days violates new 365-day retention.",
                    "source_evidence": "Audit logs must be retained for 365 days.",
                    "target_evidence": "The purge job deletes audit logs older than 90 days.",
                })}}
            if "4 hours" in prompt and "24 hours" in prompt:
                return {"message": {"content": json.dumps({
                    "status": "affected",
                    "impact_level": "medium",
                    "reason": "Support handbook still references 24-hour SLA.",
                    "source_evidence": "Critical incident SLA is 4 hours.",
                    "target_evidence": "Critical incidents follow the 24 hours SLA.",
                })}}
            if "PHX-200" in prompt and "PHX-100" in prompt:
                return {"message": {"content": json.dumps({
                    "status": "affected",
                    "impact_level": "low",
                    "reason": "Minor tag label update.",
                    "source_evidence": "Project tag updated to PHX-200.",
                    "target_evidence": "Boxes use project tag PHX-100.",
                })}}
            return {"message": {"content": json.dumps({
                "status": "unaffected",
                "impact_level": "none",
                "reason": "No impact.",
                "source_evidence": "",
                "target_evidence": "",
            })}}

        return {"message": {"content": "{}"}}


def eval_diff_engine(root: Path) -> dict[str, Any]:
    old_doc = _make_docx(root / "diff_v1.docx", [
        "Clause 1: Employees must badge in at reception.",
        "Clause 2: Passwords expire every 90 days.",
        "Clause 3: Legacy fax line 555-0100 is active.",
    ])
    new_doc = _make_docx(root / "diff_v2.docx", [
        "Clause 1: Employees must badge in at reception.",
        "Clause 2: Passwords expire every 180 days.",
        "Clause 4: Hardware MFA keys are mandatory.",
    ])
    expected = {
        ("unchanged", "Clause 1: Employees must badge in at reception."),
        ("modified", "Clause 2: Passwords expire every 180 days."),
        ("removed", "Clause 3: Legacy fax line 555-0100 is active."),
        ("added", "Clause 4: Hardware MFA keys are mandatory."),
    }

    t0 = time.perf_counter()
    res = compare_documents(old_doc, new_doc)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    predicted = set()
    for c in res["changes"]:
        text = c["new_text"] if c["new_text"] is not None else c["old_text"]
        predicted.add((c["change_type"], text))

    tp = len(predicted & expected)
    fp = len(predicted - expected)
    fn = len(expected - predicted)
    return {
        "metrics": compute_prf1(tp, fp, fn),
        "summary": res["summary"],
        "latency_ms": elapsed_ms,
    }


def eval_conflict_detector(root: Path, llm_client: Any) -> dict[str, Any]:
    cases = [
        (
            "C1_positive_retention",
            _make_pdf(root / "c1_a.pdf", "Customer financial records must be retained for 7 years."),
            _make_docx(root / "c1_b.docx", ["Customer financial records must be deleted 90 days after closure."]),
            "conflict",
        ),
        (
            "C2_positive_password",
            _make_docx(root / "c2_a.docx", ["The minimum password length is 12 characters."]),
            _make_docx(root / "c2_b.docx", ["The minimum password length is 8 characters."]),
            "conflict",
        ),
        (
            "C3_negative_complementary",
            _make_docx(root / "c3_a.docx", ["Remote employees must use company VPN."]),
            _make_docx(root / "c3_b.docx", ["Company VPN requires MFA for remote employees."]),
            "no_conflict",
        ),
        (
            "C4_negative_unrelated",
            _make_docx(root / "c4_a.docx", ["Database backups run nightly at midnight."]),
            _make_docx(root / "c4_b.docx", ["Cafeteria serves soup on Tuesdays."]),
            "no_conflict",
        ),
    ]

    tp = fp = fn = 0
    latencies: list[float] = []
    details: list[dict[str, Any]] = []

    for cid, pa, pb, expected in cases:
        t0 = time.perf_counter()
        res = detect_conflicts(pa, pb, llm_client=llm_client)
        dt = round((time.perf_counter() - t0) * 1000, 2)
        latencies.append(dt)

        pred = res["status"]
        if expected == "conflict" and pred == "conflict":
            tp += 1
        elif expected != "conflict" and pred == "conflict":
            fp += 1
        elif expected == "conflict" and pred != "conflict":
            fn += 1

        details.append({"case_id": cid, "expected": expected, "predicted": pred, "latency_ms": dt})

    return {
        "metrics": compute_prf1(tp, fp, fn),
        "avg_latency_ms": round(statistics.mean(latencies), 2),
        "cases": details,
    }


def eval_impact_analyzer(root: Path, llm_client: Any) -> dict[str, Any]:
    old_doc = _make_docx(root / "imp_v1.docx", [
        "Audit logs must be retained for 90 days.",
        "Critical incident SLA is 24 hours.",
        "Project tag is PHX-100.",
    ])
    new_doc = _make_docx(root / "imp_v2.docx", [
        "Audit logs must be retained for 365 days.",
        "Critical incident SLA is 4 hours.",
        "Project tag updated to PHX-200.",
    ])

    targets = [
        (_make_docx(root / "t_high.docx", ["The purge job deletes audit logs older than 90 days."]), "high"),
        (_make_docx(root / "t_med.docx", ["Critical incidents follow the 24 hours SLA."]), "medium"),
        (_make_docx(root / "t_low.docx", ["Boxes use project tag PHX-100."]), "low"),
        (_make_docx(root / "t_none.docx", ["Kitchen coffee machine is cleaned Fridays."]), "unaffected"),
    ]

    t0 = time.perf_counter()
    report = analyze_change_impact(
        old_doc,
        new_doc,
        [t[0] for t in targets],
        llm_client=llm_client,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    pred_by_doc = {d["document"]: d["impact_level"] for d in report["affected_documents"]}
    for name in report["unaffected_documents"]:
        pred_by_doc[name] = "unaffected"
    for item in report["uncertain_documents"]:
        pred_by_doc[item["document"]] = "uncertain"

    tp = fp = fn = 0
    details: list[dict[str, Any]] = []
    for path, exp_level in targets:
        pred_level = pred_by_doc.get(path.name, "missing")
        exp_affected = exp_level != "unaffected"
        pred_affected = pred_level in {"high", "medium", "low"}
        if exp_affected and pred_affected:
            tp += 1
        elif not exp_affected and pred_affected:
            fp += 1
        elif exp_affected and not pred_affected:
            fn += 1
        details.append({
            "document": path.name,
            "expected_level": exp_level,
            "predicted_level": pred_level,
        })

    return {
        "metrics": compute_prf1(tp, fp, fn),
        "latency_ms": elapsed_ms,
        "cases": details,
    }


def eval_multimodal_rag(k: int = 4) -> dict[str, Any]:
    store = object.__new__(VectorStore)
    store._embedder = VectorStore._load_embedder()
    store._reranker = None
    store._client = chromadb.Client()
    store._collection = store._client.get_or_create_collection(COLLECTION_NAME)

    t_ingest_start = time.perf_counter()
    doc_timings: list[dict[str, Any]] = []
    for path in sorted(KB_DIR.iterdir()):
        if not path.is_file() or path.suffix.lower() not in _DOC_EXTENSIONS:
            continue
        t0 = time.perf_counter()
        pages = ingest_file(str(path))
        chunks = []
        for page in pages:
            meta = {**page["metadata"], "source": path.name}
            chunks.extend(chunk_text(page["text"], meta))
        added = store.store_chunks(chunks)
        doc_timings.append({
            "file": path.name,
            "chunks": added,
            "ingest_ms": round((time.perf_counter() - t0) * 1000, 2),
        })
    total_ingest_ms = round((time.perf_counter() - t_ingest_start) * 1000, 2)

    with GT_CSV.open("r", encoding="utf-8", newline="") as fh:
        queries = list(csv.DictReader(fh))

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    hits_at_k: list[int] = []
    rrs: list[float] = []
    latencies: list[float] = []

    for row in queries:
        gt_stem = Path(row["ground_truth_doc"].strip().lower()).stem
        t0 = time.perf_counter()
        results = store.search(row["query"].strip(), top_k=k)
        latencies.append((time.perf_counter() - t0) * 1000)

        top_hits = results[:k]
        rel_chunks = 0
        first_rank = None
        for rank, h in enumerate(top_hits, start=1):
            src_stem = Path(h["metadata"].get("source", "").lower()).stem
            if src_stem == gt_stem:
                rel_chunks += 1
                if first_rank is None:
                    first_rank = rank

        p = rel_chunks / k
        r = 1.0 if first_rank is not None else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
        hits_at_k.append(1 if first_rank is not None else 0)
        rrs.append((1.0 / first_rank) if first_rank is not None else 0.0)

    return {
        "k": k,
        "num_queries": len(queries),
        "total_ingest_ms": total_ingest_ms,
        "docs_ingested": doc_timings,
        "hit_rate_at_k": round(statistics.mean(hits_at_k), 4),
        "precision_at_k": round(statistics.mean(precisions), 4),
        "recall_at_k": round(statistics.mean(recalls), 4),
        "f1_at_k": round(statistics.mean(f1s), 4),
        "mrr": round(statistics.mean(rrs), 4),
        "avg_search_ms": round(statistics.mean(latencies), 2),
        "p95_search_ms": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 controlled evaluation.")
    parser.add_argument("--live-ollama", action="store_true", help="Use live local Ollama instead of deterministic mock.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    llm_client = None if args.live_ollama else _ControlledMockOllama()

    with tempfile.TemporaryDirectory(prefix="phase6_eval_") as tmp:
        root = Path(tmp)
        report = {
            "mode": "live_ollama" if args.live_ollama else "deterministic_mock_llm",
            "diff_engine": eval_diff_engine(root),
            "conflict_detector": eval_conflict_detector(root, llm_client=llm_client),
            "impact_analyzer": eval_impact_analyzer(root, llm_client=llm_client),
            "multimodal_rag_retrieval": eval_multimodal_rag(k=4),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Phase 6 Controlled Evaluation ===")
    print(f"Diff Engine       -> P={report['diff_engine']['metrics']['precision']:.4f} R={report['diff_engine']['metrics']['recall']:.4f} F1={report['diff_engine']['metrics']['f1']:.4f} ({report['diff_engine']['latency_ms']} ms)")
    print(f"Conflict Detector -> P={report['conflict_detector']['metrics']['precision']:.4f} R={report['conflict_detector']['metrics']['recall']:.4f} F1={report['conflict_detector']['metrics']['f1']:.4f} ({report['conflict_detector']['avg_latency_ms']} ms avg)")
    print(f"Impact Analyzer   -> P={report['impact_analyzer']['metrics']['precision']:.4f} R={report['impact_analyzer']['metrics']['recall']:.4f} F1={report['impact_analyzer']['metrics']['f1']:.4f} ({report['impact_analyzer']['latency_ms']} ms)")
    rag = report["multimodal_rag_retrieval"]
    print(f"Multimodal RAG    -> Hit@4={rag['hit_rate_at_k']:.4f} P@4={rag['precision_at_k']:.4f} R@4={rag['recall_at_k']:.4f} F1@4={rag['f1_at_k']:.4f} MRR={rag['mrr']:.4f} (ingest={rag['total_ingest_ms']} ms, search_avg={rag['avg_search_ms']} ms)")
    print(f"Saved report to   : {args.output}")


if __name__ == "__main__":
    main()
