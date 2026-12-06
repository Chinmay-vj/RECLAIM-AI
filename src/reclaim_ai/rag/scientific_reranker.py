"""Pinned local cross-encoder with batched inference and bounded caching."""

from importlib.metadata import version as installed_version
import math
from pathlib import Path
from time import perf_counter

from .hybrid_retrieval import release_cuda

FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def snapshot(settings, *, fetch=False):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(settings["model"], revision=settings["revision"],
                                  cache_dir=settings["cache_dir"], allow_patterns=list(FILES),
                                  local_files_only=not fetch, max_workers=2))


def score_pairs(settings, query, passages, device, progress):
    import psutil
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    started = perf_counter()
    path = snapshot(settings)
    progress(f"Initializing BGE reranker on {device}")
    gpu = device.startswith("cuda")
    if gpu:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    else:
        torch.set_num_threads(4)
    model = inputs = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.float16 if gpu else torch.float32).eval().to(device)
        scores = []
        batch = settings["batch_size"]
        with torch.inference_mode():
            for start in range(0, len(passages), batch):
                texts = passages[start:start+batch]
                inputs = tokenizer([query] * len(texts), texts, return_tensors="pt", padding=True,
                                   truncation=True, max_length=settings["max_length"]).to(device)
                scores.extend(model(**inputs).logits.float().flatten().cpu().tolist())
                progress(f"Reranked {len(scores)}/{len(passages)} candidates")
        if len(scores) != len(passages) or not all(map(math.isfinite, scores)):
            raise ValueError("Invalid cross-encoder scores")
        process_memory = psutil.Process().memory_info()
        return scores, {
            "device": device, "elapsed_seconds": perf_counter() - started,
            "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if gpu else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if gpu else None,
            "host_working_set_bytes": process_memory.rss,
            "host_process_peak_working_set_bytes": getattr(process_memory, "peak_wset", None),
        }
    finally:
        del model, inputs
        release_cuda(torch)
        if gpu:
            progress(f"BGE reranker post-release allocated bytes {torch.cuda.memory_allocated(device)}, "
                     f"reserved bytes {torch.cuda.memory_reserved(device)}")


def rerank(query, hits, settings, result_limit, version, cache, progress):
    if not hits:
        return [], None
    import torch

    device = settings["device"] if torch.cuda.is_available() else "cpu"
    identity = [version, settings, query, [(hit["point_id"], hit["text"]) for hit in hits],
                [installed_version(name) for name in ("transformers", "torch", "tokenizers")]]
    scores = cache.get("rerank", [identity, device])
    metrics = None
    if scores is None:
        try:
            scores, metrics = score_pairs(settings, query, [hit["text"] for hit in hits], device, progress)
        except torch.cuda.OutOfMemoryError:
            progress("Reranker GPU allocation failed. Retrying on CPU.")
        if scores is None:
            release_cuda(torch)
            device = "cpu"
            scores = cache.get("rerank", [identity, device])
            if scores is None:
                scores, metrics = score_pairs(settings, query, [hit["text"] for hit in hits], device, progress)
        cache.put("rerank", [identity, device], scores)
    if metrics:
        progress(f"Reranker performance {metrics}")
    ranked = [{**hit, "reranker_score": score} for hit, score in zip(hits, scores, strict=True)]
    ranked.sort(key=lambda hit: (-hit["reranker_score"], -hit["rrf_score"], hit["point_id"]))
    return ranked[:result_limit], metrics
