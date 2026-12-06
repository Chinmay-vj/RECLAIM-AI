"""Import the historical source registry and bounded new publisher acquisitions."""

from pathlib import Path

from .common import file_sha, key, read_json, read_jsonl

PRIMARY = {"10.13044/j.sdewes.d7.0312", "10.1007/s40831-024-00850-1",
           "10.3390/min13030321", "jestec:2024:19:5:2038"}
SECONDARY = {"10.30955/gnj.002672", "10.3390/su12010074"}
MODELED = {"10.1038/s41598-026-60356-6"}


def canonical_identifier(value):
    return str(value).strip().lower().removeprefix("https://doi.org/").removeprefix("doi:")


def legacy_rows(path):
    import sqlite3

    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as con:
        import json
        for (payload,) in con.execute("SELECT payload FROM evidence ORDER BY rowid"):
            yield json.loads(payload)


def load_registry(root):
    sources = {}
    documents = {}
    for row in read_jsonl(root / "metadata/scientific_publications.jsonl"):
        identifier = canonical_identifier(row.get("doi") or row["publication_id"])
        sources[identifier] = {
            "doi": row.get("doi"), "title": row.get("title"), "authors": row.get("authors") or [],
            "publication_year": row.get("year"), "publisher": (row.get("provenance") or {}).get("publisher")
            if isinstance(row.get("provenance"), dict) else None,
            "venue": row.get("venue"), "url": row.get("landing_url"), "license": row.get("license"),
            "access_status": "metadata_only", "discovered_at": row.get("discovered_at"),
            "metadata_provenance": row.get("provider"), "legacy_publication_id": row["publication_id"],
        }
    for row in read_jsonl(root / "metadata/document_inventory.jsonl"):
        identifier = canonical_identifier(row.get("doi") or row["publication_id"])
        entry = sources.setdefault(identifier, {})
        entry.update({name: row[name] for name in ("access_status", "retrieved_at") if row.get(name)})
        if not entry.get("license") and row.get("license"):
            entry["license"] = row["license"]
        if row.get("path"):
            documents[identifier] = row
    for metal, row in read_json(root / "metadata/recovery_reference_documents.json").items():
        identifier = f"usgs:mcs2026:{metal}"
        documents[identifier] = row
        sources[identifier] = {
            "doi": None, "title": f"Mineral Commodity Summaries 2026: {metal.title()}",
            "authors": ["U.S. Geological Survey"], "publication_year": 2026, "publisher": "U.S. Geological Survey",
            "url": row.get("url"), "license": row.get("license"), "access_status": row["access_status"],
            "retrieved_at": row.get("retrieved_at"),
        }
    new_path = root / "research_papers/phase_6_1/source_inventory.json"
    new = read_json(new_path) if new_path.exists() else []
    for row in new:
        identifier = canonical_identifier(row["source_key"])
        sources[identifier] = {name: value for name, value in row.items() if name not in ("file", "locations", "path")}
        if row.get("path"):
            documents[identifier] = row
    output = []
    for identifier, metadata in sorted(sources.items()):
        source_type = ("primary_research" if identifier in PRIMARY else "secondary_review" if identifier in SECONDARY
                       else "modeled_inventory" if identifier in MODELED else "institutional_statistics"
                       if identifier.startswith("usgs:") else "unclassified")
        locator = documents.get(identifier)
        document = None
        if locator:
            path = (root / locator["path"]).resolve()
            valid_location = path.is_relative_to(root.resolve())
            present = valid_location and path.is_file()
            if present and file_sha(path) == locator.get("sha256"):
                document = {"path": str(path), "sha256": locator["sha256"],
                            "bytes": path.stat().st_size, "version": locator.get("version"),
                            "url": locator.get("final_url") or locator.get("url")}
            else:
                metadata["access_status"] = "local_file_missing_or_fingerprint_mismatch"
        output.append({**metadata, "source_key": identifier, "source_id": "src-" + key(identifier),
                       "source_type": source_type,
                       "study_group": ("study:" + identifier) if source_type == "primary_research" else None,
                       "study_group_basis": "Named primary publication; sample overlap across publications unestablished"
                       if source_type == "primary_research" else None,
                       "document": document, "source_fingerprint": document["sha256"] if document else None})
    return output, new
