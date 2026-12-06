"""Bounded SQLite storage for crop-local OCR observations."""

import json
from pathlib import Path
import sqlite3
from time import time_ns

from .ocr_contract import CACHE_METRICS, OBSERVATION, canonical, validate


class ObservationCache:
    def __init__(self, configuration):
        self.configuration = configuration
        self.counts = dict.fromkeys(CACHE_METRICS["required"], 0)
        self.path = None
        self.connection = None
        if configuration["enabled"]:
            self.path = Path(configuration["directory"]) / "observations-v1.sqlite3"
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.path, timeout=2)
            try:
                self.connection.execute("PRAGMA auto_vacuum=FULL")
                self.connection.execute(
                    "CREATE TABLE IF NOT EXISTS observations (crop TEXT, signature TEXT, payload BLOB, "
                    "touched INTEGER NOT NULL, PRIMARY KEY (crop, signature))")
                self.connection.execute("CREATE INDEX IF NOT EXISTS observations_lru ON observations(touched)")
                page_size = self.connection.execute("PRAGMA page_size").fetchone()[0]
                pages = configuration["max_bytes"] // page_size + 16
                self.connection.execute(f"PRAGMA max_page_count={pages}")
                with self.connection:
                    self._trim()
            except sqlite3.Error:
                self.connection.close()
                raise

    def close(self):
        if self.connection is not None:
            self.connection.close()

    def _trim(self):
        count, size = self.connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(length(payload)), 0) FROM observations").fetchone()
        while count > self.configuration["max_entries"] or size > self.configuration["max_bytes"]:
            rowid, length = self.connection.execute(
                "SELECT rowid, length(payload) FROM observations ORDER BY touched, rowid LIMIT 1").fetchone()
            self.connection.execute("DELETE FROM observations WHERE rowid=?", (rowid,))
            self.counts["evictions"] += 1
            count -= 1
            size -= length

    def get(self, crop, signature):
        if self.connection is None:
            return None
        with self.connection:
            dropped = self.connection.execute(
                "DELETE FROM observations WHERE crop=? AND signature<>?", (crop, signature))
            self.counts["invalidations"] += dropped.rowcount
            row = self.connection.execute("SELECT payload FROM observations WHERE crop=? AND signature=?",
                                          (crop, signature)).fetchone()
            if row:
                try:
                    observation = json.loads(row[0])
                    validate(observation, OBSERVATION)
                    if any("polygon_source_xy_pixels" in region for candidate in observation["candidates"]
                           for region in candidate["regions"]):
                        raise ValueError("Cached observation contains source-context polygons")
                except (TypeError, ValueError):
                    self.connection.execute("DELETE FROM observations WHERE crop=? AND signature=?", (crop, signature))
                    self.counts["invalidations"] += 1
                else:
                    self.connection.execute("UPDATE observations SET touched=? WHERE crop=? AND signature=?",
                                            (time_ns(), crop, signature))
                    self.counts["hits"] += 1
                    self.counts["calls_avoided"] += observation["ocr_calls"]
                    return observation
        self.counts["misses"] += 1
        return None

    def put(self, crop, signature, observation):
        if self.connection is None:
            return
        payload = canonical(observation)
        limit = self.configuration["max_bytes"]
        if len(payload) > limit:
            self.counts["write_failures"] += 1
            return
        evictions = 0
        try:
            with self.connection:
                self.connection.execute("BEGIN IMMEDIATE")
                self.connection.execute("DELETE FROM observations WHERE crop=? AND signature=?", (crop, signature))
                count, size = self.connection.execute(
                    "SELECT COUNT(*), COALESCE(SUM(length(payload)), 0) FROM observations").fetchone()
                while count >= self.configuration["max_entries"] or size + len(payload) > limit:
                    rowid, length = self.connection.execute(
                        "SELECT rowid, length(payload) FROM observations ORDER BY touched, rowid LIMIT 1").fetchone()
                    self.connection.execute("DELETE FROM observations WHERE rowid=?", (rowid,))
                    evictions += 1
                    count -= 1
                    size -= length
                self.connection.execute("INSERT INTO observations VALUES (?, ?, ?, ?)",
                                        (crop, signature, payload, time_ns()))
        except sqlite3.Error:
            self.counts["write_failures"] += 1
        else:
            self.counts["evictions"] += evictions

    def metrics(self, previous):
        result = {key: value - previous[key] for key, value in self.counts.items()}
        if self.connection is not None:
            result["entries"], result["payload_bytes"] = self.connection.execute(
                "SELECT COUNT(*), COALESCE(SUM(length(payload)), 0) FROM observations").fetchone()
            result["storage_bytes"] = self.path.stat().st_size
        return result
