"""Pinned local BGE-M3 inference and bounded persistent dense/sparse caching."""

from importlib.metadata import version
import json
import os
from pathlib import Path
import sqlite3
from time import perf_counter, time_ns

import numpy as np

from .common import ROOT, canonical, file_sha, key, read_json


def validate_embedding(dense, sparse, dimension, *, vocab_size=None):
    dense = np.asarray(dense, dtype=np.float32)
    if dense.shape != (dimension,) or not np.isfinite(dense).all() or not .995 <= np.linalg.norm(dense) <= 1.005:
        raise ValueError("Dense embedding is non-finite, unnormalized or wrong dimension")
    indices, weights = sparse["indices"], sparse["values"]
    if (len(indices) != len(weights) or len(set(indices)) != len(indices)
            or any(type(index) is not int or not 0 <= index < (vocab_size or 2**32) for index in indices)
            or not all(np.isfinite(weight) and weight > 0 for weight in weights)):
        raise ValueError("Sparse embedding has invalid indices or lexical weights")
    return {"dense": dense.tolist(), "sparse": {"indices": list(indices), "values": list(weights)}}


class BGE:
    def __init__(self, settings):
        import torch

        started = perf_counter()
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from FlagEmbedding import BGEM3FlagModel

        self.torch = torch
        self.settings = settings
        device = settings["device"]
        if not device.startswith("cuda") or not torch.cuda.is_available():
            if settings["precision"] != "fp32" or device != "cpu":
                raise RuntimeError("CUDA is required for the configured FP16 device")
        folder = ROOT / settings["path"]
        receipt = read_json(folder / "model_receipt.json")
        if receipt["model_id"] != settings["model"] or receipt["revision"] != settings["revision"]:
            raise ValueError("BGE-M3 checkpoint receipt differs from configuration")
        for name, item in receipt["files"].items():
            if Path(name).name != name or file_sha(folder / name) != item["sha256"]:
                raise ValueError(f"BGE-M3 artifact fingerprint mismatch: {name}")
        if settings["colbert"] or not settings["sparse"] or not settings["dense_normalized"]:
            raise ValueError("Phase 6.1 requires normalized dense and lexical sparse encodings only")
        torch.set_num_threads(4)
        self.model = BGEM3FlagModel(str(folder), use_fp16=settings["precision"] == "fp16",
                                   devices=[device], normalize_embeddings=True,
                                   return_dense=True, return_sparse=True, return_colbert_vecs=False,
                                   trust_remote_code=False)
        self.vocab = len(self.model.tokenizer)
        dimension = self.model.model.model.config.hidden_size
        if dimension != settings["dense_dimension"]:
            raise ValueError("Loaded BGE-M3 dense dimension differs from configuration")
        self.metadata = {
            **receipt, "model_path": str(folder), "device": device, "precision": settings["precision"],
            "dense_dimension": dimension, "sparse_vocabulary_size": self.vocab, "max_length": settings["max_length"],
            "dense_normalized": True, "sparse": True, "colbert_indexed": False,
            "hardware": torch.cuda.get_device_name(device) if device.startswith("cuda") else "CPU",
            "cuda_build": torch.version.cuda, "runtime_versions": {
                name: version(name) for name in ("torch", "FlagEmbedding", "transformers", "tokenizers", "numpy")},
            "initialization_seconds": perf_counter() - started,
        }
        self.signature = key({k: v for k, v in self.metadata.items() if k not in
                              {"initialization_seconds", "setup_seconds", "model_path"}})
        self.backbone_token_limit = self.model.tokenizer.model_max_length
        if self.metadata["max_length"] > self.backbone_token_limit:
            raise ValueError("Configured maximum input exceeds tokenizer limit")

    def token_count(self, text):
        return len(self.model.tokenizer.encode(text, add_special_tokens=True, verbose=False))

    def encode(self, texts, batch):
        if not texts:
            return []
        if any(not text.strip() or self.token_count(text) > self.settings["max_length"] for text in texts):
            raise ValueError("Empty text or input above tokenizer budget")
        result = self.model.encode(texts, batch_size=batch, max_length=self.settings["max_length"],
                                   return_dense=True, return_sparse=True, return_colbert_vecs=False)
        vectors = []
        for dense, lexical in zip(result["dense_vecs"], result["lexical_weights"], strict=True):
            terms = sorted((int(token), float(weight)) for token, weight in lexical.items())
            vectors.append(validate_embedding(dense, {"indices": [t for t, _ in terms],
                                                      "values": [w for _, w in terms]},
                                              self.settings["dense_dimension"], vocab_size=self.vocab))
        if len(vectors) != len(texts):
            raise ValueError("Embedding result count differs from inputs")
        return vectors

    def memory(self):
        if not self.settings["device"].startswith("cuda"):
            return {}
        device = self.settings["device"]
        return {"peak_allocated_bytes": self.torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": self.torch.cuda.max_memory_reserved(device),
                "device_total_bytes": self.torch.cuda.get_device_properties(device).total_memory}


class EmbeddingCache:
    FORMAT = 1

    def __init__(self, path, setting, dimension):
        self.connection = sqlite3.connect(path, timeout=10)
        self.path, self.setting, self.dimension = Path(path), setting, dimension
        self.hits = self.misses = self.corrupt = self.evictions = 0
        self.connection.execute("PRAGMA auto_vacuum=FULL")
        self.connection.execute("CREATE TABLE IF NOT EXISTS embeddings (identity TEXT PRIMARY KEY, data BLOB, touched INTEGER)")
        self.connection.execute("CREATE INDEX IF NOT EXISTS embedding_lru ON embeddings(touched)")
        page = self.connection.execute("PRAGMA page_size").fetchone()[0]
        self.connection.execute(f"PRAGMA max_page_count={setting['max_bytes']//page+32}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.connection.close()

    def identity(self, fingerprint, signature):
        return key([self.FORMAT, fingerprint, signature])

    def get(self, fingerprint, signature):
        identity = self.identity(fingerprint, signature)
        with self.connection:
            row = self.connection.execute("SELECT data FROM embeddings WHERE identity=?", (identity,)).fetchone()
            if row:
                try:
                    payload = json.loads(row[0])
                    result = validate_embedding(payload["dense"], payload["sparse"], self.dimension)
                except (ValueError, TypeError, KeyError):
                    self.corrupt += 1
                    self.connection.execute("DELETE FROM embeddings WHERE identity=?", (identity,))
                else:
                    self.connection.execute("UPDATE embeddings SET touched=? WHERE identity=?", (time_ns(), identity))
                    self.hits += 1
                    return result
        self.misses += 1
        return None

    def put_batch(self, entries, signature):
        prepared = []
        for fingerprint, value in entries:
            validate_embedding(value["dense"], value["sparse"], self.dimension)
            prepared.append((self.identity(fingerprint, signature), canonical(value).encode("ascii"), time_ns()))
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            count, total = self.connection.execute("SELECT COUNT(*),COALESCE(SUM(length(data)),0) FROM embeddings").fetchone()
            for identity, payload, touched in prepared:
                if len(payload) > self.setting["max_bytes"]:
                    continue
                old = self.connection.execute("SELECT length(data) FROM embeddings WHERE identity=?", (identity,)).fetchone()
                if old:
                    self.connection.execute("DELETE FROM embeddings WHERE identity=?", (identity,))
                    total -= old[0]
                    count -= 1
                while count >= self.setting["max_entries"] or total + len(payload) > self.setting["max_bytes"]:
                    stale, length = self.connection.execute("SELECT identity,length(data) FROM embeddings ORDER BY touched,identity LIMIT 1").fetchone()
                    self.connection.execute("DELETE FROM embeddings WHERE identity=?", (stale,))
                    self.evictions += 1
                    count -= 1
                    total -= length
                self.connection.execute("INSERT INTO embeddings VALUES (?,?,?)", (identity, payload, touched))
                total += len(payload)
                count += 1

    def statistics(self):
        entries, payload = self.connection.execute("SELECT COUNT(*),COALESCE(SUM(length(data)),0) FROM embeddings").fetchone()
        return {"hits": self.hits, "misses": self.misses, "invalid_rows": self.corrupt,
                "evictions": self.evictions, "entries": entries, "payload_bytes": payload,
                "storage_bytes": self.path.stat().st_size}


def benchmark(backend, sample):
    """One matched 16-chunk corpus slice, with no repeated benchmark on cached runs."""
    timings, vectors = [], None
    for batch in (8, 16):
        if backend.settings["device"].startswith("cuda"):
            backend.torch.cuda.reset_peak_memory_stats(backend.settings["device"])
        started = perf_counter()
        try:
            result = backend.encode(sample, batch)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or vectors is None:
                raise
            timings.append({"batch_size": batch, "status": "out_of_memory"})
            backend.torch.cuda.empty_cache()
            continue
        seconds = perf_counter() - started
        memory = backend.memory()
        timings.append({"batch_size": batch, "status": "passed", "chunks": len(sample),
                        "seconds": seconds, "chunks_per_second": len(sample) / seconds, **memory})
        if vectors is None or timings[-1]["chunks_per_second"] > timings[0]["chunks_per_second"]:
            vectors = result
    chosen = max((item for item in timings if item["status"] == "passed"), key=lambda item: item["chunks_per_second"])
    return chosen["batch_size"], vectors, timings
