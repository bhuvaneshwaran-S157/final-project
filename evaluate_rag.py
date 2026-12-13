"""Standalone evaluation for the hybrid + reranked local RAG pipeline.

Usage examples:
    python evaluate_rag.py --input test_data/eval_questions.json
    python evaluate_rag.py --input eval_questions.json --output eval_results.json
    python evaluate_rag.py --input eval_questions.json --docs-dir test_data/test_knowledge_base
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.rag_pipeline import generate_answer
from retrieval.vector_store import VectorStore

DEFAULT_INPUT = PROJECT_ROOT / "eval_questions.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "eval_results.json"


def normalize_name(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower()
    text = text.replace("\\", "/")
    text = Path(text).stem if "." in text else text
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).lower()
    text = re.sub(r"\[[^\]]+\]", " ", text)
    text = re.sub(r"[`*_#>\-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def token_overlap_ratio(a: str, b: str) -> float:
    set_a = set(normalize_text(a).split())
    set_b = set(normalize_text(b).split())
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / max(1, min(len(set_a), len(set_b)))


def load_test_cases(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Test set not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        if "tests" in payload and isinstance(payload["tests"], list):
            return payload["tests"]
        if "questions" in payload and isinstance(payload["questions"], list):
            return payload["questions"]
    raise ValueError(
        "Expected a JSON array of test objects or a dictionary with a 'tests' list."
    )


def _ingest_document_set(store: VectorStore, docs_dir: Path | None) -> None:
    if not docs_dir or not docs_dir.exists():
        return

    for file_path in sorted(docs_dir.iterdir()):
        if file_path.is_file():
            try:
                from ingestion.ingest import ingest_file
                from ingestion.chunker import chunk_text

                pages = ingest_file(str(file_path))
                all_chunks = []
                for page in pages:
                    meta = {**page["metadata"], "source": file_path.name}
                    all_chunks.extend(chunk_text(page["text"], meta))
                if all_chunks:
                    store.store_chunks(all_chunks)
            except Exception:
                continue


def retrieval_metrics(expected_source: str, chunks: list[dict]) -> dict:
    expected_norm = normalize_name(expected_source)
    if not chunks:
        return {"precision": 0.0, "recall": 0.0, "hit": 0, "top1_hit": 0}

    retrieved_sources = [normalize_name(chunk.get("metadata", {}).get("source", "")) for chunk in chunks]
    relevant = sum(1 for src in retrieved_sources if src == expected_norm)
    precision = relevant / len(retrieved_sources)
    recall = relevant / 1.0 if expected_norm else 0.0
    hit = 1 if expected_norm in retrieved_sources else 0
    top1_hit = 1 if retrieved_sources and retrieved_sources[0] == expected_norm else 0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "hit": hit,
        "top1_hit": top1_hit,
    }


def answer_faithfulness(expected_source: str, ground_truth_answer: str, answer: str, chunks: list[dict]) -> dict:
    normalized_answer = normalize_text(answer)
    normalized_truth = normalize_text(ground_truth_answer)
    expected_norm = normalize_name(expected_source)
    retrieved_sources = [normalize_name(chunk.get("metadata", {}).get("source", "")) for chunk in chunks]
    context_support = expected_norm in retrieved_sources or any(
        token_overlap_ratio(ground_truth_answer, chunk.get("text", "")) > 0.15 for chunk in chunks
    )

    false_refusal = any(
        phrase in normalized_answer
        for phrase in [
            "i do not have enough information",
            "i don't have enough information",
            "i cannot answer",
            "i can't answer",
            "unable to answer",
            "not enough information",
            "i do not know",
        ]
    )

    citation_match = re.search(r"\[[^\]]*[,\s]*Page\s*\d+\]", answer, flags=re.IGNORECASE)
    citation_match_source = any(
        expected_norm in normalize_name(match) for match in re.findall(r"\[([^\]]+)\]", answer)
    )

    if context_support:
        alignment = 1 if (not false_refusal) and (citation_match or citation_match_source) else 0
        return {
            "alignment": alignment,
            "faithful": bool(alignment),
            "context_supported": True,
            "citation_found": bool(citation_match or citation_match_source),
            "fallback_used": False,
            "false_refusal": false_refusal,
            "similarity": round(token_overlap_ratio(ground_truth_answer, answer), 4),
        }

    fallback_note = "answered from general knowledge" in normalized_answer
    fallback_accuracy = (
        not false_refusal
        and fallback_note
        and token_overlap_ratio(ground_truth_answer, answer) >= 0.15
    )

    return {
        "alignment": 1 if fallback_accuracy else 0,
        "faithful": bool(fallback_accuracy),
        "context_supported": False,
        "citation_found": False,
        "fallback_used": fallback_note,
        "false_refusal": false_refusal,
        "similarity": round(token_overlap_ratio(ground_truth_answer, answer), 4),
    }


def _run_for_case(store: VectorStore, case: dict) -> dict:
    question = str(case.get("question") or case.get("query") or "").strip()
    ground_truth_answer = str(case.get("ground_truth_answer") or case.get("answer") or "").strip()
    expected_source = str(case.get("expected_source") or case.get("source") or case.get("expected_file") or "").strip()

    start = time.perf_counter()
    chunks = store.search(question, top_k=4)
    retrieval_time = time.perf_counter() - start

    start = time.perf_counter()
    result = generate_answer(question, chunks, model=None)
    generation_time = time.perf_counter() - start

    retrieval = retrieval_metrics(expected_source, chunks)
    answer_eval = answer_faithfulness(expected_source, ground_truth_answer, result.get("answer", ""), chunks)

    return {
        "question": question,
        "expected_source": expected_source,
        "ground_truth_answer": ground_truth_answer,
        "retrieved_chunks": [
            {
                "text": c.get("text", ""),
                "source": c.get("metadata", {}).get("source", ""),
                "page_or_timestamp": c.get("metadata", {}).get("page_or_timestamp", ""),
                "score": c.get("score", 0),
            }
            for c in chunks
        ],
        "retrieval": retrieval,
        "answer": result.get("answer", ""),
        "answer_alignment": answer_eval["alignment"],
        "faithful": answer_eval["faithful"],
        "context_supported": answer_eval["context_supported"],
        "fallback_used": answer_eval["fallback_used"],
        "citation_found": answer_eval["citation_found"],
        "false_refusal": answer_eval["false_refusal"],
        "similarity": answer_eval["similarity"],
        "latency_ms": round((retrieval_time + generation_time) * 1000, 2),
        "retrieval_ms": round(retrieval_time * 1000, 2),
        "generation_ms": round(generation_time * 1000, 2),
    }


def print_summary_table(results: list[dict]) -> None:
    avg_precision = statistics.mean(r["retrieval"]["precision"] for r in results) if results else 0.0
    avg_recall = statistics.mean(r["retrieval"]["recall"] for r in results) if results else 0.0
    avg_alignment = statistics.mean(r["answer_alignment"] for r in results) if results else 0.0
    avg_latency = statistics.mean(r["latency_ms"] for r in results) if results else 0.0
    p95_latency = statistics.quantiles([r["latency_ms"] for r in results], n=100)[94] if len(results) >= 2 else avg_latency

    print("\n=== RAG Evaluation Summary ===")
    print(f"{'Metric':<28} {'Value':>12}")
    print(f"{'-' * 40}")
    print(f"{'Retrieval precision':<28} {avg_precision:>12.4f}")
    print(f"{'Retrieval recall':<28} {avg_recall:>12.4f}")
    print(f"{'Answer alignment':<28} {avg_alignment:>12.4f}")
    print(f"{'Avg latency (ms)':<28} {avg_latency:>12.2f}")
    print(f"{'P95 latency (ms)':<28} {p95_latency:>12.2f}")
    print(f"{'Queries':<28} {len(results):>12}")

    print("\nPer-query details:")
    print(f"{'Query':<20} {'Prec':>6} {'Rec':>6} {'Align':>6} {'Lat(ms)':>8}")
    print(f"{'-' * 52}")
    for r in results:
        q = r["question"][:18]
        print(
            f"{q:<20} {r['retrieval']['precision']:>6.2f} {r['retrieval']['recall']:>6.2f} "
            f"{r['answer_alignment']:>6} {r['latency_ms']:>8.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the local hybrid + reranked RAG pipeline.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="JSON file with question/ground_truth_answer/expected_source cases.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Where to write the evaluation JSON report.")
    parser.add_argument("--docs-dir", type=Path, default=None, help="Optional directory of source documents to ingest before evaluation.")
    args = parser.parse_args()

    test_cases = load_test_cases(args.input)
    store = VectorStore()
    _ingest_document_set(store, args.docs_dir)

    results = [_run_for_case(store, case) for case in test_cases]

    summary = {
        "num_queries": len(results),
        "avg_retrieval_precision": round(statistics.mean(r["retrieval"]["precision"] for r in results), 4) if results else 0.0,
        "avg_retrieval_recall": round(statistics.mean(r["retrieval"]["recall"] for r in results), 4) if results else 0.0,
        "answer_alignment_accuracy": round(statistics.mean(r["answer_alignment"] for r in results), 4) if results else 0.0,
        "avg_latency_ms": round(statistics.mean(r["latency_ms"] for r in results), 2) if results else 0.0,
        "p95_latency_ms": round(
            statistics.quantiles([r["latency_ms"] for r in results], n=100)[94], 2
        ) if len(results) >= 2 else (statistics.mean(r["latency_ms"] for r in results) if results else 0.0),
        "queries": results,
    }

    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_summary_table(results)
    print(f"\nSaved detailed evaluation report to: {args.output}")


if __name__ == "__main__":
    main()
