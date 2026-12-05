"""Incremental SQLite cache stored on the configured SSD workspace."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class AuditCache:
    """Cache per-image inspection using path, size, mtime, and config signatures."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS image_cache (
                dataset_id TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                config_fingerprint TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                seen_run TEXT NOT NULL,
                PRIMARY KEY (dataset_id, relative_path)
            )
            """
        )
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS dataset_cache (
                dataset_id TEXT PRIMARY KEY,
                source_fingerprint TEXT NOT NULL,
                config_fingerprint TEXT NOT NULL,
                audited_at_utc TEXT NOT NULL
            )
            """
        )
        self.connection.commit()

    def get_image(
        self,
        dataset_id: str,
        relative_path: str,
        size_bytes: int,
        mtime_ns: int,
        config_fingerprint: str,
        run_id: str,
    ) -> dict[str, Any] | None:
        row = self.connection.execute(
            """
            SELECT payload_json FROM image_cache
            WHERE dataset_id = ? AND relative_path = ? AND size_bytes = ?
              AND mtime_ns = ? AND config_fingerprint = ?
            """,
            (
                dataset_id,
                relative_path,
                size_bytes,
                mtime_ns,
                config_fingerprint,
            ),
        ).fetchone()
        if row is None:
            return None
        self.connection.execute(
            """
            UPDATE image_cache SET seen_run = ?
            WHERE dataset_id = ? AND relative_path = ?
            """,
            (run_id, dataset_id, relative_path),
        )
        return json.loads(row[0])

    def put_image(
        self,
        dataset_id: str,
        relative_path: str,
        size_bytes: int,
        mtime_ns: int,
        config_fingerprint: str,
        payload: dict[str, Any],
        run_id: str,
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO image_cache
                (dataset_id, relative_path, size_bytes, mtime_ns,
                 config_fingerprint, payload_json, seen_run)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(dataset_id, relative_path) DO UPDATE SET
                size_bytes = excluded.size_bytes,
                mtime_ns = excluded.mtime_ns,
                config_fingerprint = excluded.config_fingerprint,
                payload_json = excluded.payload_json,
                seen_run = excluded.seen_run
            """,
            (
                dataset_id,
                relative_path,
                size_bytes,
                mtime_ns,
                config_fingerprint,
                json.dumps(payload, separators=(",", ":"), sort_keys=True),
                run_id,
            ),
        )

    def finalize_dataset(
        self,
        dataset_id: str,
        source_fingerprint: str,
        config_fingerprint: str,
        audited_at_utc: str,
        run_id: str,
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO dataset_cache
                (dataset_id, source_fingerprint, config_fingerprint, audited_at_utc)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(dataset_id) DO UPDATE SET
                source_fingerprint = excluded.source_fingerprint,
                config_fingerprint = excluded.config_fingerprint,
                audited_at_utc = excluded.audited_at_utc
            """,
            (dataset_id, source_fingerprint, config_fingerprint, audited_at_utc),
        )
        self.connection.execute(
            "DELETE FROM image_cache WHERE dataset_id = ? AND seen_run != ?",
            (dataset_id, run_id),
        )
        self.connection.commit()

    def dataset_signature(self, dataset_id: str) -> tuple[str, str] | None:
        row = self.connection.execute(
            """
            SELECT source_fingerprint, config_fingerprint
            FROM dataset_cache WHERE dataset_id = ?
            """,
            (dataset_id,),
        ).fetchone()
        return (str(row[0]), str(row[1])) if row else None

    def commit(self) -> None:
        self.connection.commit()

    def close(self) -> None:
        self.connection.commit()
        self.connection.close()

    def __enter__(self) -> "AuditCache":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()
