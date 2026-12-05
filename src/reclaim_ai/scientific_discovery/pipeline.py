from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import os
import time

from reclaim_ai.logging_utils import flush_logger

from .cache import Cache
from .config import MIB
from .deepseek_client import DeepSeekClient
from .doi_verification import deduplicate, verify
from .downloader import DownloadError, Downloader
from .inventory import write_inventory
from .open_access import resolve
from .providers import ADAPTERS
from .providers.base import Transport
from .query_generator import generate_queries
from .ranking import rank
from .search_manager import discover


def run(settings, args, logger, environ=None):
    start = time.monotonic()
    environ = os.environ if environ is None else environ
    root = settings["knowledge_base"]
    limits = settings["limits"]

    @contextmanager
    def stage(name):
        begin = time.monotonic()
        logger.info("Stage started %s at %.2fs elapsed", name, begin - start)
        flush_logger(logger)
        yield
        now = time.monotonic()
        logger.info("Stage completed %s in %.2fs, total %.2fs", name, now - begin, now - start)
        flush_logger(logger)

    with ExitStack() as stack:
        cache = stack.enter_context(Cache(settings["cache_path"], settings["schema_version"],
                                          settings["cache_ttl_hours"] * 3600, args.refresh_cache, args.offline))
        transport = Transport(cache, logger, settings["http"], args.offline)
        stack.callback(transport.session.close)
        client = DeepSeekClient(transport, settings["ollama"])
        providers = {name: ADAPTERS[name](transport, policy, environ)
                     for name, policy in settings["providers"].items() if policy["enabled"]}
        for name, provider in providers.items():
            if provider.missing:
                logger.warning("%s missing %s", name, provider.missing)

        with stage("Generate queries"):
            queries, query_source = generate_queries(client, cache, limits["max_queries"], args.skip_llm)
            logger.info("Selected %d queries from %s", len(queries), query_source)
        with stage("Search metadata"):
            records, provider_results = discover(providers, queries, limits, logger)
            publications = deduplicate(records)
            duplicates = len(records) - len(publications)
            logger.info("Discovered %d unique publications; removed %d duplicate records",
                        len(publications), duplicates)

        with stage("Verify DOI metadata and resolve open access"):
            begun = time.monotonic()
            for index, publication in enumerate(publications, 1):
                logger.info("DOI verification %d/%d %s", index, len(publications), publication.doi or "(missing DOI)")
                verify(publication, providers.get("crossref"), logger)
                logger.info("Open-access lookup %d/%d", index, len(publications))
                publication.candidates = resolve(publication, providers.get("unpaywall"), logger)
                if any(c.kind == "paper" for c in publication.candidates):
                    publication.full_text_availability = "candidate"
                rank(publication, settings["ranking"])
                if 3 <= index < len(publications):
                    eta = (time.monotonic() - begun) / index * (len(publications) - index)
                    logger.info("DOI and open-access stage estimated remaining time %.1fs", eta)
            publications.sort(key=lambda p: (-p.relevance_score, p.publication_id))

        with stage("Retrieve documents"):
            network = not (args.offline or args.dry_run or args.skip_download)
            downloader = Downloader(root, cache, transport, limits["max_file_mb"] * MIB,
                                    limits["max_download_mb"] * MIB)
            stack.callback(downloader.close)
            documents = []
            attempts = 0
            failed = {}
            downloaded = set()
            with ExitStack() as retrieval:
                if network:
                    retrieval.enter_context(cache.download_lock())
                    if args.resume:
                        downloader.recover()
                for publication in publications:
                    restricted = False
                    usable = False
                    deferred = False
                    for candidate in publication.candidates:
                        if candidate.kind == "paper" and publication.full_text_availability == "downloaded":
                            continue
                        row = {**asdict(candidate), "publication_id": publication.publication_id,
                               "doi": publication.doi, "access_status": "candidate"}
                        previous_failure = None
                        try:
                            record = downloader.known(candidate)
                            if record is None and publication.metadata_verification == "conflicting_metadata":
                                row.update(access_status="deferred", failure="conflicting publication metadata")
                            elif record is None and network:
                                if candidate.url in failed:
                                    raise DownloadError(failed[candidate.url])
                                previous_failure = cache.get("download_failure", candidate.url, ttl=3600)
                                if previous_failure:
                                    transport.avoided["downloads"] += 1
                                    raise DownloadError(previous_failure)
                                if attempts < limits["max_downloads"] and downloader.bytes < downloader.budget:
                                    attempts += 1
                                    logger.info("Download %d/%d %s %s", attempts, limits["max_downloads"],
                                                publication.publication_id, candidate.provider)
                                    record = downloader.download(candidate, publication.category)
                                    downloaded.add(record["path"])
                            if record:
                                row.update({key: value for key, value in record.items()
                                            if key not in {"kind", "provider", "license", "version", "priority"}})
                                if candidate.kind == "paper":
                                    publication.full_text_availability = "downloaded"
                            elif candidate.kind == "paper":
                                deferred = True
                        except DownloadError as exc:
                            failed[candidate.url] = str(exc)
                            if network and str(exc) in {"HTTP 403", "HTTP 404", "HTTP 410"} and not previous_failure:
                                cache.put("download_failure", candidate.url, str(exc))
                            restricted |= candidate.kind == "paper" and str(exc) in {"HTTP 401", "HTTP 403"}
                            usable |= candidate.kind == "paper"
                            row.update(access_status="restricted" if str(exc) in {"HTTP 401", "HTTP 403"}
                                       else "unavailable", failure=str(exc))
                            logger.warning("Document %s failed (%s)", candidate.provider, exc)
                        documents.append(row)
                    if publication.full_text_availability != "downloaded" and not deferred:
                        if restricted:
                            publication.full_text_availability = "restricted"
                        elif usable or (not args.offline and publication.full_text_availability == "unknown"):
                            publication.full_text_availability = "unavailable"

        with stage("Write inventories"):
            if not args.dry_run:
                write_inventory(root / "metadata", publications, documents)
        result = {
            "query_source": query_source, "queries": queries, "providers": provider_results,
            "unique_publications": len(publications), "duplicates_removed": duplicates,
            "verification": dict(Counter(p.metadata_verification for p in publications)),
            "full_text_availability": dict(Counter(p.full_text_availability for p in publications)),
            "supplementary_candidates": sum(d["kind"] == "supplement" for d in documents),
            "download_attempts": attempts, "downloaded_files": len(downloaded),
            "validated_files": len({d["path"] for d in documents if d.get("path")}),
            "downloaded_bytes": downloader.bytes,
            "cache": {key: cache.stats[key] for key in ("hits", "misses", "expired")},
            "network_requests": dict(transport.calls), "network_calls_avoided": dict(transport.avoided),
            "llm_metrics": client.metrics, "elapsed_seconds": round(time.monotonic() - start, 3),
        }
        logger.info("Cache results %s", dict(cache.stats))
        return result

