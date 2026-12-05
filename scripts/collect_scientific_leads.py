"""Retrieve explicitly open-access PDFs for a bounded list of DOI leads."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reclaim_ai.config import load_config, _read_yaml
from reclaim_ai.logging_utils import configure_logging
from reclaim_ai.scientific_discovery.cache import Cache
from reclaim_ai.scientific_discovery.doi_verification import deduplicate, normalize_doi, contradictory
from reclaim_ai.scientific_discovery.downloader import Downloader, DownloadError
from reclaim_ai.scientific_discovery.inventory import atomic_write, write_inventory
from reclaim_ai.scientific_discovery.open_access import resolve
from reclaim_ai.scientific_discovery.providers import ADAPTERS
from reclaim_ai.scientific_discovery.providers.base import Transport, RequestFailure
from reclaim_ai.scientific_discovery.ranking import rank
from reclaim_ai.scientific_discovery.schemas import Candidate, Publication
from reclaim_ai.scientific_evidence.pipeline import read_inventory


def collect(project, leads, logger, locations=None):
    import os
    start = time.monotonic()
    settings = _read_yaml(project.project_root / "configs/scientific_discovery.yaml")
    root = (project.project_root / settings["paths"]["knowledge_base"]).resolve()
    cache_path = ((project.workspace_root or project.project_root / ".cache") / settings["paths"]["cache"]).resolve()
    metadata = root / "metadata"
    publications = {p["publication_id"]: p for p in read_inventory(metadata / "scientific_publications.jsonl")}
    documents = {(d["publication_id"], d["url"]): d for name in ("document_inventory.jsonl", "supplementary_inventory.jsonl")
                 for d in read_inventory(metadata / name)}
    outcomes = []
    locations = locations or {}
    with Cache(cache_path, settings["schema_version"], settings["cache_ttl_hours"]*3600) as cache:
        transport = Transport(cache, logger, settings["http"], False)
        adapters = {name: ADAPTERS[name](transport, settings["providers"][name], os.environ)
                    for name in ("crossref", "openalex", "unpaywall") if settings["providers"][name]["enabled"]}
        downloader = Downloader(root, cache, transport, 30*1024**2, 100*1024**2)
        downloaded = 0
        try:
            with cache.download_lock():
                for index, doi in enumerate(leads, 1):
                    logger.info("DOI lead %d/%d %s", index, len(leads), doi)
                    records = []
                    errors = []
                    for name in ("crossref", "openalex"):
                        provider = adapters.get(name)
                        if not provider:
                            continue
                        try:
                            if name == "crossref":
                                record = provider.lookup(doi)
                            else:
                                raw = provider.get("/works/https://doi.org/" + quote(doi, safe="/"))
                                record = None if raw.get("_not_found") else provider.normalize(raw, "DOI lead")
                            if record and normalize_doi(record.doi) == doi and record.title:
                                records.append(record)
                        except (RequestFailure, ValueError, KeyError, TypeError) as exc:
                            errors.append(f"{name}: {exc}")
                    result = {"doi": doi, "errors": errors}
                    outcomes.append(result)
                    if not records:
                        result["access"] = "metadata unresolved"
                        continue
                    publication, = deduplicate(records)
                    if len(records) > 1 and contradictory(*records):
                        result["access"] = "conflicting metadata"
                        continue
                    publication.metadata_verification = "verified" if len(records) > 1 else "partially_verified"
                    publication.candidates.extend(Candidate(url, "documented_oa_location", priority=5)
                                                  for url in locations.get(doi, []))
                    publication.candidates = resolve(publication, None if not adapters.get("unpaywall")
                                                     or adapters["unpaywall"].missing else adapters["unpaywall"], logger)
                    rank(publication, settings["ranking"])
                    result.update(title=publication.title, metadata=publication.metadata_verification)
                    result["access"] = ("downloaded" if any(key[0] == publication.publication_id
                                                           and item.get("integrity") == "validated"
                                                           for key, item in documents.items()) else "unavailable")
                    for candidate in publication.candidates:
                        if candidate.kind != "paper":
                            continue
                        key = publication.publication_id, candidate.url
                        try:
                            receipt = downloader.known(candidate)
                            if receipt is None and downloaded < 10:
                                receipt = downloader.download(candidate, publication.category)
                                downloaded += 1
                            if receipt:
                                documents[key] = {**receipt, "publication_id": key[0], "doi": doi}
                                result.update(access="downloaded", path=receipt["path"])
                                break
                        except DownloadError as exc:
                            errors.append(f"{candidate.provider}: {exc}")
                    publication.full_text_availability = result["access"]
                    stored = asdict(publication)
                    original = publications.get(publication.publication_id)
                    if original:
                        stored["provenance"] = original["provenance"] + [
                            item for item in stored["provenance"] if item not in original["provenance"]]
                    publications[publication.publication_id] = stored
                    logger.info("DOI %s %s", doi, result["access"])
        finally:
            downloader.close()
            transport.session.close()
        summary = {"leads": outcomes, "api_requests": dict(transport.calls),
                   "bytes": downloader.bytes, "new_pdfs": downloaded, "cache": dict(cache.stats)}
    write_inventory(metadata, [Publication(**row) for row in publications.values()], list(documents.values()))
    summary["elapsed_seconds"] = round(time.monotonic() - start, 3)
    history = metadata / "targeted_collection.json"
    previous = json.loads(history.read_text(encoding="utf-8")) if history.is_file() else []
    if isinstance(previous, dict):
        previous = [previous]
    atomic_write(history, lambda stream: json.dump([*previous, summary], stream, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("doi", nargs="+")
    parser.add_argument("--locations", type=Path, help="YAML mapping of DOI to explicitly open publisher or repository PDF URLs")
    args = parser.parse_args()
    leads = list(dict.fromkeys(normalize_doi(doi) for doi in args.doi))
    if None in leads or len(leads) > 10:
        parser.error("Supply at most ten valid DOI identifiers")
    project = load_config()
    locations = _read_yaml(args.locations) if args.locations else {}
    print(json.dumps(collect(project, leads, configure_logging(project), locations), indent=2), flush=True)

