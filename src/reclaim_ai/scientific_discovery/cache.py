"""Transactional cache with versioned requests and persistent daily quotas."""

import json
import sqlite3
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone

from .schemas import identifier


class Cache:
    def __init__(self, path, version, ttl, refresh=False, offline=False):
        self.path = path
        self.version = version
        self.ttl = ttl
        self.refresh = refresh and not offline
        self.offline = offline
        self.stats = Counter()
        self.db = None
        self.saved_at = None

    def __enter__(self):
        if self.offline and not self.path.exists():
            return self
        if self.offline:
            self.db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=30)
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, saved REAL, data TEXT)")
            self.db.execute("CREATE TABLE IF NOT EXISTS quotas (day INTEGER, provider TEXT, used INTEGER,"
                            " PRIMARY KEY (day, provider))")
        return self

    def __exit__(self, *exc):
        if self.db is not None:
            self.db.close()

    def key(self, namespace, request):
        return identifier(json.dumps([self.version, namespace, request], sort_keys=True))

    def get(self, namespace, request, *, durable=False, ttl=None):
        self.saved_at = None
        row = None
        if self.db is not None and (durable or not self.refresh):
            row = self.db.execute("SELECT saved, data FROM entries WHERE key=?",
                                  (self.key(namespace, request),)).fetchone()
        if row and (durable or time.time() - row[0] <= (self.ttl if ttl is None else min(ttl, self.ttl))):
            self.stats["hits"] += 1
            self.saved_at = datetime.fromtimestamp(row[0], timezone.utc).isoformat(timespec="seconds")
            return json.loads(row[1])
        if row:
            self.stats["expired"] += 1
        self.stats["misses"] += 1
        return None

    def put(self, namespace, request, value):
        if self.offline:
            return
        saved = time.time()
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO entries VALUES (?, ?, ?)",
                            (self.key(namespace, request), saved, json.dumps(value)))
        self.saved_at = datetime.fromtimestamp(saved, timezone.utc).isoformat(timespec="seconds")

    def reserve(self, provider, maximum):
        if not maximum:
            return True
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO quotas VALUES (?, ?, 1) ON CONFLICT(day, provider)"
                " DO UPDATE SET used=used+1 WHERE used < ?",
                (int(time.time() // 86400), provider, maximum))
            return cursor.rowcount == 1

    @contextmanager
    def download_lock(self):
        """Serialize file publication and temporary-file recovery across runs."""
        lock = sqlite3.connect(self.path.with_name("downloads.sqlite3"), timeout=30)
        try:
            lock.execute("BEGIN EXCLUSIVE")
            yield
        finally:
            lock.close()

