import csv
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

from .schemas import Publication


def atomic_write(path, write):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                                         newline="", delete=False) as stream:
            temp = Path(stream.name)
            write(stream)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def write_inventory(root, publications, documents):
    root.mkdir(parents=True, exist_ok=True)
    rows = [asdict(p) for p in sorted(publications, key=lambda p: p.publication_id)]
    documents = sorted(documents, key=lambda d: (d["publication_id"], d["url"]))
    unavailable = [{"publication_id": row["publication_id"], "doi": row["doi"],
                    "title": row["title"], "full_text_availability": row["full_text_availability"]}
                   for row in rows if row["full_text_availability"] in {"unavailable", "restricted"}]

    def jsonl(name, data):
        def write(stream):
            for record in data:
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        atomic_write(root / name, write)

    def spreadsheet(name, data, fields):
        def write(stream):
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for record in data:
                row = {}
                for key in fields:
                    value = record[key]
                    if isinstance(value, (list, dict)):
                        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
                    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                        value = "'" + value
                    row[key] = value
                writer.writerow(row)
        atomic_write(root / name, write)

    jsonl("scientific_publications.jsonl", rows)
    jsonl("document_inventory.jsonl", [d for d in documents if d["kind"] == "paper"])
    jsonl("supplementary_inventory.jsonl", [d for d in documents if d["kind"] == "supplement"])
    spreadsheet("scientific_publications.csv", rows, list(Publication.__dataclass_fields__))
    spreadsheet("unavailable_sources.csv", unavailable,
                ["publication_id", "doi", "title", "full_text_availability"])

