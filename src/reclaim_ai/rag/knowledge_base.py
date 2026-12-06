"""Compile the bounded evidence and document inventory from read-only historical inputs."""

from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from .common import canonical, config, key
from .documents import PARSER_VERSION, load_document
from .evidence_verification import composition, new_measurements, recovery_domain
from .source_registry import canonical_identifier, legacy_rows, load_registry


def inventory(root):
    sources, discovered = load_registry(root)
    by_id = {entry["source_key"]: entry for entry in sources}
    declarations = (
        (root / "metadata/scientific_evidence.sqlite3", composition,
         lambda raw: canonical_identifier(raw["doi"])),
        (root / "recovery_data/recovery.sqlite3", recovery_domain,
         lambda raw: canonical_identifier(raw["source_doi"]) if raw.get("source_doi")
         else f"usgs:mcs2026:{raw['source']}"),
    )
    rows, rejected = [], []
    counts = {}
    for path, convert, identifier in declarations:
        count = 0
        for original in legacy_rows(path):
            count += 1
            try:
                source = by_id[identifier(original)]
                rows.append(convert(original, source))
            except (KeyError, ValueError) as exc:
                rejected.append({"reason": str(exc), "legacy_store": path.name, "original": original})
        counts[path.name] = count
    new_counts = {}
    for source in sources:
        if source["source_key"] in {"10.3390/min13030321", "jestec:2024:19:5:2038"}:
            try:
                additions = new_measurements(source)
            except (ValueError, TypeError) as exc:
                rejected.append({"source_key": source["source_key"], "reason": str(exc)})
                additions = []
            new_counts[source["source_key"]] = len(additions)
            rows.extend(additions)
    return sources, rows, {"legacy_source_counts": counts, "new_primary_evidence_counts": new_counts,
                           "import_validation_rejections": rejected, "new_source_attempts": discovered}


def coverage(rows):
    groups = {
        "copper": [row for row in rows if row["material"] == "Cu"],
        "gold": [row for row in rows if row["material"] == "Au"],
        "silver": [row for row in rows if row["material"] == "Ag"],
        "pcb_concentration": [row for row in rows if row["measurement_basis"] in
                              {"whole_board", "bare_substrate", "assayed_waste_pcb_feedstock"}],
        "mixed_component_fraction": [row for row in rows if row["measurement_basis"] == "component_composition"],
        "named_component_composition": [row for row in rows if row["evidence_category"] == "material_composition"
                                        and row["component_category"]],
        "absolute_material_mass": [row for row in rows if row["dimension"] == "absolute_material_mass"],
        "concentration": [row for row in rows if row["dimension"] == "concentration"],
        "measurement_uncertainty": [row for row in rows if row["uncertainty_type"]],
        "stage_extraction_efficiency": [row for row in rows if row["dimension"] == "leaching_efficiency"],
        "comparable_final_recovery_yield": [row for row in rows if row["dimension"] == "route_recovery_yield"],
        "economic": [row for row in rows if row["evidence_category"] == "economic"],
        "environmental": [row for row in rows if row["evidence_category"] == "environmental"],
    }
    result = {}
    for name, data in groups.items():
        qualified = [r for r in data if r["normalized_value"] is not None
                     and r["verification_status"] not in {"rejected", "unresolved"}]
        status = Counter(r["verification_status"] for r in data)
        primary = {r["independent_study_group"] for r in qualified if r["source_type"] == "primary_research"
                   and r["independent_study_group"]}
        category_values = defaultdict(list)
        for row in qualified:
            if row["material"]:
                category_values[":".join([row["material"], row["dimension"],
                                          str(row["normalized_unit"])])].append(row["normalized_value"])
        # Different point values are preserved; heterogeneous sample differences are not contradictions.
        result[name] = {
            "records": len(data), "quantitatively_available": len(qualified),
            "distinct_sources": len({r["source_id"] for r in data}),
            "primary_study_groups": len(primary), "primary_study_group_ids": sorted(primary),
            "study_group_independence": "provisional by named original publication; not independently established",
            "source_checked": status["source_checked"], "independently_corroborated": status["independently_corroborated"],
            "human_reviewed": status["human_reviewed"], "verification_status": dict(status),
            "waste_categories": sorted({r["waste_category"] for r in qualified if r["waste_category"]}),
            "component_categories": sorted({r["component_category"] for r in qualified if r["component_category"]}),
            "units": sorted({r["normalized_unit"] for r in qualified if r["normalized_unit"]}),
            "missing_sample_size": sum(r["sample_size"] is None for r in qualified),
            "missing_uncertainty_type": sum(r["uncertainty_type"] is None for r in qualified),
            "different_observed_values_by_dimension": {k: len(set(v)) for k, v in category_values.items() if len(set(v)) > 1},
        }
    return result


def ingest(store, sources, rows, *, progress=print):
    started = perf_counter()
    migration = Counter()
    with store.transaction():
        for source in sources:
            store.put_source(source)
        seen = set()
        for row in rows:
            already_seen = row["evidence_id"] in seen
            if already_seen:
                migration["duplicate_in_input"] += 1
            seen.add(row["evidence_id"])
            result = store.put_evidence(row)
            migration[result] += not already_seen
        ingestion_id = "ing-" + key([sorted(seen), sorted(entry["source_id"] for entry in sources)])
        store.insert("ingestion_runs", {"run_id": ingestion_id, "status": "committed", "data": canonical(dict(migration))},
                     ("run_id",))
    progress(f"Evidence imported from {len(sources)} source identities: {dict(migration)}")
    limits = config("rag_knowledge_base")["documents"]
    documents = Counter()
    details = []
    for source in [item for item in sources if item["document"]][:limits["max_sources"]]:
        try:
            raw = source["document"]
            document_id = "doc-" + raw["sha256"]
            existing = store.payload("documents", "document_id", document_id)
            if existing and existing["parsed"]["parser_version"] == PARSER_VERSION:
                with store.transaction():
                    store.link_document(document_id, source["source_id"])
                documents["reused"] += 1
                details.append({"source_id": source["source_id"], "status": "reused", "document_id": document_id})
                continue
            parsed = load_document(raw["path"], max_pages=limits["max_pages"], max_bytes=limits["max_document_bytes"])
            payload = {"document_id": document_id, "source_id": source["source_id"], "content_fingerprint": raw["sha256"],
                       "raw": raw, "parsed": parsed}
            with store.transaction():
                store.put_document(payload)
            documents["processed"] += 1
            details.append({"source_id": source["source_id"], "status": "processed", "document_id": document_id,
                            "pages": parsed["page_count"], "blocks": len(parsed["blocks"]),
                            "tables": sum(block["kind"] == "table" for block in parsed["blocks"]),
                            "flags": parsed["quality_flags"]})
            progress(f"Document {documents['processed'] + documents['reused']}: {source['source_key']} "
                     f"({parsed['page_count']} pages, elapsed {perf_counter()-started:.1f}s)")
        except (OSError, ValueError, RuntimeError) as exc:
            documents["failed"] += 1
            details.append({"source_id": source["source_id"], "status": "failed", "error": str(exc)})
    return dict(migration), {"counts": dict(documents), "documents": details, "elapsed_seconds": perf_counter()-started}
