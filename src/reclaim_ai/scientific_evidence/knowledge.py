"""Persistent evidence records and deterministic, parameterized queries."""

from contextlib import closing
import csv
import json
import sqlite3

from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.scientific_discovery.schemas import identifier
from . import primary_tables
from .pipeline import read_inventory, source_path

FIELDS = {
    "metal": "target_metal", "component": "component_class", "part": "exact_part_number",
    "pcb_type": "equipment_type", "basis": "measurement_basis", "publication": "doi",
    "status": "validation_status",
}
STATES = {"candidate", "manual_review_required", "rejected", "validation_passed", "independently_verified"}


def sync(path, records):
    if path.resolve() != path:
        raise ValueError("Unsafe evidence inventory path")
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS evidence (
            evidence_id TEXT PRIMARY KEY, metal TEXT, component TEXT, part TEXT, pcb_type TEXT,
            basis TEXT, publication TEXT, status TEXT NOT NULL, source_id TEXT NOT NULL, payload TEXT NOT NULL
        )""")
        for column in (*FIELDS, "source_id"):
            conn.execute(f"CREATE INDEX IF NOT EXISTS evidence_{column} ON evidence({column})")
        for row in records:
            if row["validation_status"] not in STATES:
                raise ValueError("Unknown evidence state")
            if row["validation_status"] == "independently_verified" and not all(
                    row.get(field) for field in ("reviewer", "reviewed_at", "review_reference")):
                raise ValueError("Independent verification requires reviewer provenance")
            conn.execute("""INSERT INTO evidence VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                          ON CONFLICT(evidence_id) DO UPDATE SET metal=excluded.metal,
                          component=excluded.component, part=excluded.part, pcb_type=excluded.pcb_type,
                          basis=excluded.basis, publication=excluded.publication, status=excluded.status,
                          source_id=excluded.source_id, payload=excluded.payload
                          WHERE evidence.status != 'independently_verified'
                             OR excluded.status = 'independently_verified'""",
                         (row["evidence_id"], *(row.get(key) for key in FIELDS.values()), row["source_id"],
                          json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)))


def query(path, filters):
    clauses = []
    args = []
    for key, value in filters.items():
        if key not in FIELDS:
            raise ValueError(f"Unknown filter {key}")
        if value is not None:
            if key == "publication":
                clauses.append("(publication = ? COLLATE NOCASE OR source_id = ?)")
                args.extend((value, value))
            else:
                clauses.append(f"{key} = ? COLLATE NOCASE")
                args.append(value)
    predicate = " WHERE " + " AND ".join(clauses) if clauses else ""
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        return [json.loads(row[0]) for row in conn.execute(
            "SELECT payload FROM evidence" + predicate + " ORDER BY evidence_id", args)]


def coverage(records):
    def count(field, names):
        return {name: sum(row.get(field) == name for row in records) for name in names}
    usable = [row for row in records if row["validation_status"] in {"validation_passed", "independently_verified"}]
    components = ("integrated_circuit", "connector", "capacitor", "resistor", "transistor",
                  "inductor", "diode", "oscillator", "switch", "relay", "led", "fuse", "transformer")
    bases = ("whole_board", "bare_substrate", "component_composition", "homogeneous_material",
             "metal_mass_per_component", "recovery_yield")
    return {
        "statuses": count("validation_status", sorted(STATES)),
        "candidate_metals_all_states": count("target_metal", ("Cu", "Au", "Ag")),
        "usable_metals": {metal: sum(row["target_metal"] == metal for row in usable) for metal in ("Cu", "Au", "Ag")},
        "usable_bases": {basis: sum(row["measurement_basis"] == basis for row in usable) for basis in bases},
        "usable_component_classes": {name: sum(row.get("component_class") == name for row in usable)
                                     for name in components},
    }



def evidence_outputs(root):
    folder = root / "composition_data"
    rows = {item["evidence_id"]: item for item in read_inventory(folder / "extracted/candidate_evidence.jsonl")}
    for name in ("validated", "rejected"):
        rows.update({item["evidence_id"]: item for item in read_inventory(folder / name / (name + "_evidence.jsonl"))})
    queue = root / "metadata/evidence_review_queue.csv"
    if queue.is_file():
        with queue.open(encoding="utf-8", newline="") as stream:
            for item in csv.DictReader(stream):
                if item["evidence_id"] in rows and rows[item["evidence_id"]]["validation_status"] == "candidate":
                    rows[item["evidence_id"]].update(validation_status="manual_review_required",
                                                     review_reason=item["review_reason"])
    return list(rows.values())


def review_legacy(rows, root):
    """Revisit the two Batch 2 claims against the exact ingested 12-page PDF."""
    source_hash = "d013904b29279bdbb58e7c56499545a97eeecbc09407024412e722ee307dde59"
    for row in rows:
        if row["sha256"] != source_hash or row.get("extraction_method") != "deepseek":
            yield row
            continue
        path = source_path(root, row["path"], "research_papers")
        if file_hash(path) != source_hash:
            raise ValueError("Batch 2 source checksum mismatch")
        with primary_tables.pymupdf.open(path) as document:
            content = " ".join(document[row["page_number"] - 1].get_text().split())
        quote = " ".join(row["excerpt"].split())
        if quote not in content:
            yield row
            continue
        if row["target_metal"] == "Au" and row["original_unit"] == "ppm" and "mean value" in quote:
            rejected = {**row, "validation_status": "rejected", "review_code": "incompatible_mass_basis",
                        "review_reason": "The excerpt reports a concentration in mobile-phone PCBs; "
                                         "it does not report an absolute mass per component."}
            yield rejected
            yield {**row, "evidence_id": identifier(row["evidence_id"] + ":concentration-review-v1"),
                   "supersedes": row["evidence_id"], "measurement_basis": None,
                   "measurement_context": "concentration in mobile-phone PCBs",
                   "equipment_type": "mobile phone",
                   "validation_status": "manual_review_required", "review_code": "denominator_unverified",
                   "review_reason": "The review reports a concentration; sample preparation, the ppm mass "
                                    "basis and the original measurement require a primary-source check."}
        elif row["target_metal"] == "Cu" and "exceeding" in quote:
            yield {**row, "validation_status": "manual_review_required", "review_code": "denominator_unverified",
                   "review_reason": "The secondary source states a lower bound, not an exact mean; "
                                    "check the primary measurement and assembly basis."}
        else:
            yield row
