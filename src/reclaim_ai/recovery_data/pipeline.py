"""Apply audited source locators to local PDFs and build recovery inventories."""

from collections import Counter
import json
import re
import time

import pymupdf

from reclaim_ai.logging_utils import flush_logger
from reclaim_ai.scientific_discovery.cache import Cache
from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.scientific_discovery.schemas import identifier
from reclaim_ai.scientific_evidence.pipeline import read_inventory, source_path
from .inventory import coverage, write_outputs
from .validation import validate, validate_processes


def extract_page(text, recipe):
    page = " ".join(text.replace("\u00ad", "").split())
    headers = recipe.get("headers")
    if headers and headers not in page:
        return None, "Expected table headers were not found"
    matches = list(re.finditer(recipe["pattern"], page))
    if len(matches) != 1:
        return None, f"Expected one source anchor, found {len(matches)}"
    match = matches[0]
    return (match.group("value"), match.group()), None


def assemble(root, reports, cache_path, settings, specs, logger, *, cache_read_only=False, output_dir=None):
    start = time.monotonic()
    processes = settings["processes"]
    validate_processes(processes)
    assumptions = []
    for entry in settings.get("scenario_inputs", []):
        if "validation_status" in entry or not entry.get("id") or not entry.get("unit"):
            raise ValueError("Invalid scenario assumption")
        assumptions.append({**entry, "classification": "user_assumption", "purpose": "software_testing_only"})
    if len({item["id"] for item in assumptions}) != len(assumptions):
        raise ValueError("Duplicate scenario assumption ID")
    publications = {p.get("doi"): p for p in read_inventory(root / "metadata/scientific_publications.jsonl")}
    documents = {}
    for item in read_inventory(root / "metadata/document_inventory.jsonl"):
        if item.get("kind") == "paper" and item.get("integrity") == "validated" and item.get("path"):
            documents.setdefault(item.get("doi"), item)
    references = root / "metadata/recovery_reference_documents.json"
    local = json.loads(references.read_text(encoding="utf-8")) if references.is_file() else {}
    source_rows, records, duplicates = [], {}, 0
    logger.info("Stage started: source inspection and evidence validation")
    flush_logger(logger)
    with Cache(cache_path, 1, settings["cache_ttl_hours"]*3600, offline=cache_read_only) as cache:
        for index, (name, spec) in enumerate(sorted(specs.items()), 1):
            logger.info("Source %d/%d %s", index, len(specs), name)
            reference = spec.get("reference_report", False)
            document = local.get(name) if reference else documents.get(name)
            publication = publications.get(name, {})
            source = {
                "source": name, "doi": None if reference else name,
                "source_url": (document or {}).get("final_url") or spec.get("url") or publication.get("landing_url"),
                "title": publication.get("title") or spec["title"], "publication_year": spec["year"],
                "metadata_status": "official_report" if reference else publication.get("metadata_verification"),
                "sha256": (document or {}).get("sha256"),
                "local_path": (document or {}).get("path"),
                "retrieved_at": (document or {}).get("retrieved_at"),
                "license": (document or {}).get("license"),
                "access": "unavailable", "recipes": len(spec["recipes"]),
            }
            source_rows.append(source)
            pages = {}
            if document:
                try:
                    path = source_path(root, document["path"], "research_papers")
                    if file_hash(path) != source["sha256"]:
                        raise ValueError("Source hash differs from the document inventory")
                    page_numbers = sorted({recipe["page"] for recipe in spec["recipes"]} or {1})
                    cache_key = [source["sha256"], page_numbers, pymupdf.VersionBind, 1]
                    pages = cache.get("recovery_source_pages", cache_key)
                    logger.info("PDF page cache %s", "hit" if pages is not None else "miss")
                    if pages is None:
                        with pymupdf.open(path) as pdf:
                            pages = {str(n): pdf[n-1].get_text() for n in page_numbers if 1 <= n <= len(pdf)}
                        cache.put("recovery_source_pages", cache_key, pages)
                    source["access"] = "hash_verified_pdf"
                except (ValueError, OSError, RuntimeError) as exc:
                    source["access"] = "invalid_local_document"
                    logger.warning("Source %s: %s", name, exc)
                    pages = {}
            else:
                logger.info("Source full text unavailable; review publication/source metadata")
            for recipe in spec["recipes"]:
                if not pages:
                    continue
                metadata = {k: v for k, v in recipe.items() if k not in {"pattern", "review"}}
                key = [name, *(recipe.get(field) for field in (
                    "page", "table", "metric", "process", "run", "target_metal", "price_year", "price_date",
                    "functional_unit", "measurement_basis"))]
                ident = identifier(stable_key(key))
                if ident in records:
                    duplicates += 1
                    if recipe["pattern"] != records[ident]["source_pattern"]:
                        raise ValueError(f"Conflicting observation locators for {name}: {key}")
                    continue
                extracted, reason = extract_page(pages.get(str(recipe["page"]), ""), recipe)
                value, excerpt = extracted or (None, None)
                candidate = {**metadata, "id": ident, "source": name, "source_doi": source["doi"],
                             "source_url": source["source_url"], "source_sha256": source["sha256"],
                             "publication_year": spec["year"], "original_value": value, "excerpt": excerpt,
                             "citation_match": extracted is not None, "source_pattern": recipe["pattern"]}
                if candidate.get("process"):
                    candidate["category"] = processes.get(candidate["process"], {}).get("category")
                row = validate(candidate, processes)
                if reason or (recipe.get("review") and row["validation_status"] == "validation_passed"):
                    row.update(validation_status="manual_review_required", review_reason=reason or recipe["review"],
                               normalized_value=None, normalized_unit=None)
                records[ident] = row
            logger.info("Extracted %d observations; validated %d; manual review %d",
                        len(records), sum(r["validation_status"] == "validation_passed" for r in records.values()),
                        sum(r["validation_status"] == "manual_review_required" for r in records.values()))
            flush_logger(logger)
        stats = {name: cache.stats[name] for name in ("hits", "misses", "expired")}
    rows = [records[key] for key in sorted(records)]
    for row in rows:
        row.pop("source_pattern")
    summary = {
        "sources_inspected": len(source_rows), "documents_inspected": sum(
            row["access"] == "hash_verified_pdf" for row in source_rows),
        "records_by_domain": dict(Counter(row["domain"] for row in rows)),
        "states": dict(Counter(row["validation_status"] for row in rows)), "independently_verified": 0,
        "duplicates_prevented": duplicates, "deepseek_calls": 0, "generated_tokens": 0,
        "optimization_readiness": coverage(processes, rows)["optimization_readiness"],
    }
    write_outputs(output_dir or root / "recovery_data", reports, processes, source_rows, rows, assumptions, summary)
    elapsed = round(time.monotonic()-start, 3)
    logger.info("Stage complete in %.3fs; cache %s; DeepSeek calls 0, tokens 0, inference 0s; states %s",
                elapsed, stats, summary["states"])
    flush_logger(logger)
    return {**summary, "cache": stats, "elapsed_seconds": elapsed}


def stable_key(parts):
    return json.dumps(parts, separators=(",", ":"), ensure_ascii=True)

