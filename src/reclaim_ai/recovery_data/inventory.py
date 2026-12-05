"""SQLite evidence inventory with independent scenario storage."""

from collections import Counter
from contextlib import closing
import csv
import itertools
import json
import sqlite3

from reclaim_ai.scientific_discovery.inventory import atomic_write
from .validation import compatible_environment

FILTERS = ("domain", "process", "stage", "target_metal", "feedstock", "metric", "functional_unit",
           "source", "validation_status")


def stable_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def sync(path, processes, sources, rows, assumptions):
    if path.resolve() != path:
        raise ValueError("Unsafe recovery inventory path")
    with closing(sqlite3.connect(path)) as conn, conn:
        fields = ", ".join(f"{field} TEXT" for field in FILTERS)
        conn.execute(f"CREATE TABLE IF NOT EXISTS evidence (id TEXT PRIMARY KEY, {fields}, payload TEXT NOT NULL)")
        for field in FILTERS:
            conn.execute(f"CREATE INDEX IF NOT EXISTS recovery_{field} ON evidence({field})")
        # This is a reproducible inventory, scoped to the currently selected source snapshot.
        conn.execute("DELETE FROM evidence")
        conn.executemany("INSERT INTO evidence VALUES (" + ",".join("?" for _ in range(len(FILTERS)+2)) + ")",
                         [(row["id"], *(row.get(field) for field in FILTERS), stable_json(row)) for row in rows])
        for table, entries in (("processes", sorted(processes.items())),
                               ("sources", [(source["source"], source) for source in sources]),
                               ("assumptions", [(item["id"], item) for item in assumptions])):
            conn.execute(f"CREATE TABLE IF NOT EXISTS {table} (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            conn.execute(f"DELETE FROM {table}")
            conn.executemany(f"INSERT INTO {table} VALUES (?, ?)",
                             [(key, stable_json(value)) for key, value in entries])
        conn.execute("""CREATE VIEW IF NOT EXISTS review_queue AS SELECT * FROM evidence
                       WHERE validation_status IN ('candidate','manual_review_required','rejected')""")


def query(path, filters, *, assumptions=False):
    clauses, parameters = [], []
    for field, value in filters.items():
        if field not in FILTERS:
            raise ValueError(f"Unknown filter {field}")
        if value is not None:
            clauses.append(f"{field} = ? COLLATE NOCASE")
            parameters.append(value)
    if assumptions and clauses:
        raise ValueError("Evidence filters do not apply to assumptions")
    predicate = " WHERE " + " AND ".join(clauses) if clauses else ""
    table = "assumptions" if assumptions else "evidence"
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        return [json.loads(row[0]) for row in conn.execute(
            f"SELECT payload FROM {table}" + predicate + " ORDER BY id", parameters)]


def route_pairs(processes, usable):
    routes = sorted(key for key, item in processes.items() if item["stage"] == "complete_route")
    pairs = []
    for left, right in itertools.combinations(routes, 2):
        lhs = [row for row in usable if row.get("process") == left]
        rhs = [row for row in usable if row.get("process") == right]
        supported = []
        for metal in ("Cu", "Au", "Ag"):
            for feedstock in set(processes[left]["feedstocks"]) & set(processes[right]["feedstocks"]):
                relevant = [
                    [row for row in side if row.get("feedstock") == feedstock
                     and row.get("target_metal") in {metal, None}] for side in (lhs, rhs)
                ]
                la, rb = relevant
                def same_pair(metric, equal_fields):
                    def cost_basis(row):
                        return row.get("domain") != "economic" or row.get("normalized_unit", "").endswith("/kg_feedstock")
                    return any(a["metric"] == b["metric"] == metric and cost_basis(a) and cost_basis(b)
                               and a.get("scale") == b.get("scale") and all(a.get(k) is not None and a[k] == b.get(k)
                                                                         for k in equal_fields)
                               for a in la for b in rb)
                recovery = same_pair("final_recovery_yield", ("measurement_basis", "scale", "feedstock_description"))
                economic = same_pair("processing_cost", ("currency", "price_year", "region", "normalized_unit", "system_boundary"))
                environmental = any(a["domain"] == b["domain"] == "environmental" and compatible_environment(a, b)
                                    for a in la for b in rb)
                if recovery and economic and environmental:
                    supported.append({"metal": metal, "feedstock": feedstock})
        pairs.append({"left": left, "right": right, "compatible_cases": sorted(
            supported, key=lambda case: (case["metal"], case["feedstock"]))})
    return pairs


def coverage(processes, rows):
    usable = [row for row in rows if row["validation_status"] in {"validation_passed", "independently_verified"}]
    cells = Counter((row.get("process"), row.get("stage"), row.get("feedstock"), row.get("target_metal"),
                     row["domain"], row["metric"], row.get("functional_unit")) for row in usable)
    fields = ("process", "stage", "feedstock", "target_metal", "domain", "metric", "functional_unit", "records")
    pairs = route_pairs(processes, usable)
    return {"compatibility": processes, "validated_coverage": [
        dict(zip(fields, (*key, count))) for key, count in sorted(cells.items(), key=lambda pair: str(pair[0]))
    ], "complete_route_pairs": pairs, "optimization_readiness": (
        "compatible_cases_found" if any(pair["compatible_cases"] for pair in pairs) else "pending")}


def write_csv(path, rows, required):
    fields = [*required, *sorted({key for row in rows for key in row} - set(required))]
    def write(stream):
        serializer = csv.DictWriter(stream, fields)
        serializer.writeheader()
        for row in rows:
            serializer.writerow({key: ("'" + val if isinstance(val, str)
                                        and val.lstrip().startswith(("=", "+", "-", "@"))
                                        and key not in {"original_value", "normalized_value", "minimum", "maximum"}
                                        else stable_json(val) if isinstance(val, (dict, list)) else val)
                                 for key, val in row.items()})
    atomic_write(path, write)


def write_outputs(root, report_dir, processes, sources, rows, assumptions, summary):
    for directory in (root, report_dir):
        if directory.resolve() != directory:
            raise ValueError("Unsafe output directory")
        directory.mkdir(parents=True, exist_ok=True)
    def json_file(path, content):
        atomic_write(path, lambda stream: json.dump(content, stream, sort_keys=True, indent=2, ensure_ascii=False))
    json_file(root / "recovery_processes.json", processes)
    json_file(root / "scenario_assumptions.json", assumptions)
    json_file(root / "coverage_matrix.json", coverage(processes, rows))
    for domain, file in (("recovery", "recovery_efficiency.csv"), ("economic", "economic_evidence.csv"),
                         ("environmental", "environmental_evidence.csv")):
        write_csv(root / file, [row for row in rows if row["domain"] == domain],
                  ["id", "process", "stage", "target_metal", "metric", "validation_status"])
    write_csv(root / "evidence_review_queue.csv",
              [row for row in rows if row["validation_status"] in {"candidate", "manual_review_required", "rejected"}],
              ["id", "domain", "metric", "validation_status", "review_reason"])
    write_csv(report_dir / "source_inventory.csv", sources, ["source", "title", "access", "sha256"])
    json_file(report_dir / "validation_summary.json", summary)
    sync(root / "recovery.sqlite3", processes, sources, rows, assumptions)

