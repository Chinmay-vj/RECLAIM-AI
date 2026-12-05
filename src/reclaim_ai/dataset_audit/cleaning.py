"""Conservative cleaning decisions derived from audited fingerprints."""

from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation, localcontext
from itertools import combinations


def sample_key(row):
    return row["dataset_id"], row["relative_source_path"]


def exact_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["sha256"]:
            groups[row["sha256"]].append(row)
    return {digest: group for digest, group in sorted(groups.items()) if len(group) > 1}


def apply_exact_groups(rows, priority, *, detection=False):
    """Group transitive byte identity only. Hold incompatible labels as a group."""
    records = []
    for digest, group in exact_groups(rows).items():
        signatures = {row.get("_signature" if detection else "target_class_id") for row in group}
        conflict = len(signatures) > 1
        eligible = [row for row in group if row["status"] == "accepted"]
        representative = None
        if conflict:
            for row in group:
                row.update(status="held", reason="exact_duplicate_annotation_conflict" if detection else "exact_duplicate_class_conflict")
        elif eligible:
            representative = min(eligible, key=lambda row: (
                -int(row["image_width"]) * int(row["image_height"]),
                priority.get(row["dataset_id"], len(priority)), sample_key(row),
            ))
            for row in eligible:
                if row is not representative:
                    row.update(status="excluded", reason="byte_identical_to_representative")
        for row in sorted(group, key=sample_key):
            row["exact_group_id"] = digest
            records.append({
                "group_id": digest, "dataset_id": row["dataset_id"],
                "relative_source_path": row["relative_source_path"],
                "target_class_id": row.get("target_class_id", ""),
                "representative_dataset": representative["dataset_id"] if representative else "",
                "representative_path": representative["relative_source_path"] if representative else "",
                "status": row["status"],
                "selection_rationale": "equal labels and quality; source priority then path" if representative else row["reason"],
                "decision_reason": row["reason"],
            })
    return records


def correct_box(line, class_ids, tolerance):
    """Return serialized YOLO fields, original fields, and normalized edge movement."""
    tokens = line.split()
    if len(tokens) != 5 or not tokens[0].isascii() or not tokens[0].isdecimal():
        raise ValueError("malformed annotation row")
    class_id = int(tokens[0])
    if class_id not in class_ids:
        raise ValueError("unknown class ID")
    try:
        values = tuple(Decimal(token) for token in tokens[1:])
    except InvalidOperation as exc:
        raise ValueError("invalid coordinates") from exc
    if any(not value.is_finite() or abs(value) > 2 for value in values):
        raise ValueError("nonfinite or out-of-range coordinates")
    with localcontext() as context:
        context.prec = 64
        x, y, w, h = values
        if w <= 0 or h <= 0:
            raise ValueError("nonpositive box")
        corners = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        clipped = tuple(min(Decimal(1), max(Decimal(0), value)) for value in corners)
        movement = max(abs(old - new) for old, new in zip(corners, clipped, strict=True))
        if movement > tolerance:
            raise ValueError("boundary violation exceeds tolerance")
        if movement:
            left, top, right, bottom = clipped
            values = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
        encoded = [str(class_id), *(format(value.normalize(), "f") for value in values)]
        x, y, w, h = map(Decimal, encoded[1:])
        if not (w > 0 and h > 0 and 0 <= x-w/2 <= x+w/2 <= 1 and 0 <= y-h/2 <= y+h/2 <= 1):
            raise ValueError("serialized box fails strict validation")
    return " ".join(encoded), " ".join(tokens), movement


def source_groups(rows):
    """Link filename aliases only with repeated, byte-identical corresponding crops."""
    aliases = defaultdict(set)
    for group in exact_groups(rows).values():
        for left, right in combinations(group, 2):
            a, b = sorted([left["source_photo_key"], right["source_photo_key"]])
            origin = left["tile_x"], left["tile_y"]
            if a and a != b and a.partition("__")[2] and (
                a.partition("__")[2] == b.partition("__")[2]
                and origin == (right["tile_x"], right["tile_y"])
            ):
                aliases[a, b].add(origin)
    parent = {}

    def canonical(key):
        while key in parent:
            key = parent[key]
        return key

    evidence = []
    for (a, b), origins in sorted(aliases.items()):
        if len(origins) >= 2:
            first, second = sorted((canonical(a), canonical(b)))
            if first != second:
                parent[second] = first
            evidence.append({"alias_a": a, "alias_b": b, "matching_origins": len(origins)})
    for row in rows:
        key = row["source_photo_key"]
        row["source_group_id"] = f'{row["dataset_id"]}:{canonical(key)}' if key else ""
    return evidence


def near_disposition(*, classification, cross, detection, pixel_evidence=""):
    if pixel_evidence == "identical_decoded_rgb_same_dimensions":
        return "confirmed_identical_decoded_pixels_review_only"
    if cross:
        return "unresolved_cross_dataset"
    if classification:
        return "unresolved_classification"
    if detection:
        return "unresolved_detection"
    return "out_of_scope"


def distribution(rows):
    return dict(Counter(row["status"] for row in rows))
