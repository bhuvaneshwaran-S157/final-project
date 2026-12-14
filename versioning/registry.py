"""
versioning/registry.py

SQLite-backed Document Version Registry for storing original PDF/DOCX files
in `data/versions/` without overwriting previously stored versions.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import sqlite3
import sys
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import VERSION_REGISTRY_DB, VERSIONS_DIR

SUPPORTED_VERSIONED_EXTENSIONS = {".pdf", ".docx"}


def _compute_sha256(file_path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sanitize_segment(value: str) -> str:
    """Return a filesystem-safe directory/file segment."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("._") or "document"


def _normalize_doc_id(value: str) -> str:
    """Normalize a document ID consistently across read and write paths."""
    return value.strip().lower()


class DocumentVersionRegistry:
    """Manages immutable original document versions and their SQLite metadata."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        versions_dir: str | Path | None = None,
    ) -> None:
        self.db_path = Path(db_path or VERSION_REGISTRY_DB)
        self.versions_dir = Path(versions_dir or VERSIONS_DIR)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    sha256_hash TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    UNIQUE(doc_id, version)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_doc_versions_doc_hash
                ON document_versions (doc_id, sha256_hash)
                """
            )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row, is_duplicate: bool = False) -> dict[str, Any]:
        return {
            "doc_id": row["doc_id"],
            "version": row["version"],
            "filename": row["filename"],
            "file_path": row["file_path"],
            "sha256_hash": row["sha256_hash"],
            "uploaded_at": row["uploaded_at"],
            "is_duplicate": is_duplicate,
        }

    def register_document(
        self,
        file_path: str | Path,
        doc_id: str | None = None,
        filename: str | None = None,
    ) -> dict[str, Any]:
        """Register a PDF or DOCX file, storing an immutable copy in versions_dir.

        If the same ``doc_id`` already has a version with the exact same SHA-256
        hash, no new version or file copy is created; the existing version record
        is returned with ``is_duplicate=True``.
        """
        src_path = Path(file_path)
        if not src_path.exists() or not src_path.is_file():
            raise FileNotFoundError(f"File not found: {src_path}")

        resolved_name = Path(filename).name if filename else src_path.name
        ext = Path(resolved_name).suffix.lower()
        if ext not in SUPPORTED_VERSIONED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. "
                f"Supported types for versioning: {sorted(SUPPORTED_VERSIONED_EXTENSIONS)}"
            )

        if src_path.stat().st_size == 0:
            raise ValueError(f"'{resolved_name}' is empty (0 bytes).")

        resolved_doc_id = _normalize_doc_id(doc_id if doc_id else resolved_name)
        if not resolved_doc_id:
            raise ValueError("doc_id cannot be empty.")

        sha256_hash = _compute_sha256(src_path)

        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT doc_id, version, filename, file_path, sha256_hash, uploaded_at
                FROM document_versions
                WHERE doc_id = ? AND sha256_hash = ?
                ORDER BY version DESC
                LIMIT 1
                """,
                (resolved_doc_id, sha256_hash),
            ).fetchone()

            if existing is not None:
                return self._row_to_dict(existing, is_duplicate=True)

            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_ver FROM document_versions WHERE doc_id = ?",
                (resolved_doc_id,),
            ).fetchone()
            next_version = int(row["max_ver"]) + 1

            doc_folder = self.versions_dir / _sanitize_segment(resolved_doc_id)
            doc_folder.mkdir(parents=True, exist_ok=True)
            dest_name = f"v{next_version}_{_sanitize_segment(resolved_name)}"
            dest_path = doc_folder / dest_name

            if dest_path.exists():
                raise FileExistsError(
                    f"Version file already exists and will not be overwritten: {dest_path}"
                )

            shutil.copy2(src_path, dest_path)
            uploaded_at = datetime.now(timezone.utc).isoformat()

            conn.execute(
                """
                INSERT INTO document_versions
                    (doc_id, version, filename, file_path, sha256_hash, uploaded_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_doc_id,
                    next_version,
                    resolved_name,
                    str(dest_path),
                    sha256_hash,
                    uploaded_at,
                ),
            )

            created = conn.execute(
                """
                SELECT doc_id, version, filename, file_path, sha256_hash, uploaded_at
                FROM document_versions
                WHERE doc_id = ? AND version = ?
                """,
                (resolved_doc_id, next_version),
            ).fetchone()
            return self._row_to_dict(created, is_duplicate=False)

    def get_latest_version(self, doc_id: str) -> dict[str, Any] | None:
        """Return the latest version record for ``doc_id``, or None."""
        norm_id = _normalize_doc_id(doc_id)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT doc_id, version, filename, file_path, sha256_hash, uploaded_at
                FROM document_versions
                WHERE doc_id = ?
                ORDER BY version DESC
                LIMIT 1
                """,
                (norm_id,),
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def get_version(self, doc_id: str, version: int) -> dict[str, Any] | None:
        """Return a specific version record for ``doc_id``, or None."""
        norm_id = _normalize_doc_id(doc_id)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT doc_id, version, filename, file_path, sha256_hash, uploaded_at
                FROM document_versions
                WHERE doc_id = ? AND version = ?
                """,
                (norm_id, version),
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def list_versions(self, doc_id: str | None = None) -> list[dict[str, Any]]:
        """List all stored versions, optionally filtered by ``doc_id``."""
        with self._connect() as conn:
            if doc_id is not None:
                norm_id = _normalize_doc_id(doc_id)
                rows = conn.execute(
                    """
                    SELECT doc_id, version, filename, file_path, sha256_hash, uploaded_at
                    FROM document_versions
                    WHERE doc_id = ?
                    ORDER BY version ASC
                    """,
                    (norm_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT doc_id, version, filename, file_path, sha256_hash, uploaded_at
                    FROM document_versions
                    ORDER BY doc_id ASC, version ASC
                    """
                ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def list_documents(self) -> list[dict[str, Any]]:
        """Return the latest version record for each registered document."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT dv.doc_id, dv.version, dv.filename, dv.file_path, dv.sha256_hash, dv.uploaded_at
                FROM document_versions dv
                INNER JOIN (
                    SELECT doc_id, MAX(version) AS max_ver
                    FROM document_versions
                    GROUP BY doc_id
                ) latest
                ON dv.doc_id = latest.doc_id AND dv.version = latest.max_ver
                ORDER BY dv.doc_id ASC
                """
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]
