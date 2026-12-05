import math
from pathlib import Path

from reclaim_ai.config import _read_yaml

PROVIDERS = ("openalex", "crossref", "semantic_scholar", "europe_pmc", "unpaywall")
MIB = 1024 ** 2


def read_settings(project, path, args):
    settings = dict(_read_yaml(path))
    settings["limits"] = limits = dict(settings["limits"])
    smoke = dict(max_queries=3, max_results_per_provider=5, max_downloads=3, max_download_mb=30)
    for name, cap in smoke.items():
        override = getattr(args, name)
        value = limits[name] if override is None else override
        if type(value) is not int or value < (0 if name in {"max_downloads", "max_download_mb"} else 1):
            raise ValueError(f"Invalid limit: {name}")
        limits[name] = min(value, cap) if args.smoke_test else value
    for name in ("max_pages", "page_size", "max_file_mb"):
        if type(limits[name]) is not int or limits[name] < 1:
            raise ValueError(f"Invalid limit: {name}")
    if args.smoke_test:
        limits["max_pages"] = 1
        limits["max_file_mb"] = min(limits["max_file_mb"], 30)
    selected = set(args.providers or PROVIDERS)
    if selected.difference(PROVIDERS):
        raise ValueError("Unknown scientific provider")
    for name in PROVIDERS:
        options = settings["providers"][name]
        options["enabled"] = options["enabled"] and name in selected
        if (not math.isfinite(options["interval"]) or options["interval"] < 1
                or type(options["concurrency"]) is not int or options["concurrency"] != 1):
            raise ValueError(f"{name} requires sequential requests spaced at least one second apart")
        if "daily_requests" in options and (type(options["daily_requests"]) is not int
                                            or options["daily_requests"] < 1):
            raise ValueError(f"Invalid daily request budget for {name}")
    for group in ("http", "ollama"):
        options = settings[group]
        if type(options["retries"]) is not int or not 0 <= options["retries"] <= 5:
            raise ValueError(f"Invalid retry count for {group}")
        if not math.isfinite(options["timeout"]) or options["timeout"] <= 0:
            raise ValueError(f"Invalid timeout for {group}")
    for limit in ("num_ctx", "num_predict"):
        value = settings["ollama"][limit]
        if type(value) is not int or value < 1:
            raise ValueError(f"Invalid Ollama setting: {limit}")
    for group, key in (("http", "max_retry_wait"), ("ollama", "temperature")):
        value = settings[group][key]
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid setting: {group}.{key}")
    if not math.isfinite(settings["cache_ttl_hours"]) or settings["cache_ttl_hours"] < 0:
        raise ValueError("Invalid cache TTL")
    root = project.project_root
    paths = settings["paths"]
    settings["knowledge_base"] = (root / paths["knowledge_base"]).resolve()
    settings["cache_path"] = ((project.workspace_root or root / ".cache") / Path(paths["cache"])).resolve()
    return settings

