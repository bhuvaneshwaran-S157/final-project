"""
ingestion/chunker.py

Splits text into overlapping character-based chunks and attaches metadata to each.
"""

import os
import sys

from langchain_text_splitters import RecursiveCharacterTextSplitter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_text(text: str, metadata: dict) -> list[dict]:
    """
    Split text into overlapping chunks using a recursive character splitter.

    Args:
        text:     The full text to chunk.
        metadata: Arbitrary metadata (e.g. source filename, page number)
                  attached to every produced chunk.

    Returns:
        List of {"text": <chunk_text>, "metadata": <metadata + chunk_index>}
    """
    if not text or not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for i, chunk in enumerate(splitter.split_text(text)):
        cleaned = chunk.strip()
        if not cleaned:
            continue
        chunks.append({
            "text": cleaned,
            "metadata": {**metadata, "chunk_index": i},
        })

    return chunks


if __name__ == "__main__":
    sample = (
        "The quick brown fox jumps over the lazy dog. " * 60  # ~480 words
    )

    meta = {"source": "sample.txt", "page_or_timestamp": "page 1"}
    results = chunk_text(sample, meta)

    print(f"Total chunks: {len(results)}\n")
    for chunk in results:
        print(f"  chunk_index={chunk['metadata']['chunk_index']}  chars={len(chunk['text'])}")
        print(f"  preview: {chunk['text'][:80]}")
        print()
