"""Deterministic group construction and balanced, leakage-checked assignment."""

from collections import Counter, defaultdict
from hashlib import sha256
import math


SPLITS = ("train", "val", "test")


class Groups:
    def __init__(self, keys):
        self.parent = {key: key for key in keys}
        self.size = dict.fromkeys(self.parent, 1)

    def find(self, key):
        while key != self.parent[key]:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            a, b = sorted((a, b), key=lambda key: (-self.size[key], key))
            self.parent[b] = a
            self.size[a] += self.size[b]


def stable_id(*parts):
    return sha256("\0".join(parts).encode()).hexdigest()


def require_accepted(row, audited, disallowed):
    key = row["dataset_id"], row["relative_source_path"]
    if (key in disallowed or row["status"] != "accepted"
            or audited["is_readable"] != "True" or not row["sha256"]
            or row["sha256"] != audited["sha256"] or row["image_type"] != audited["image_type"]):
        raise ValueError(f"Accepted manifest disagrees with audit or review status: {key}")
    if row["image_type"] not in {"photograph", "detection_image"}:
        raise ValueError(f"Disallowed image type for {key}")
    if row["image_type"] == "photograph" and audited["eligible_for_classification_training"] != "True":
        raise ValueError(f"Ineligible classification original: {key}")


def join_features(groups, samples, fields):
    indexes = {}
    for key, sample in sorted(samples.items()):
        for field in fields:
            value = sample.get(field)
            if value:
                previous = indexes.setdefault((field, value), key)
                groups.join(key, previous)


def group_features(members, samples):
    result = Counter()
    source_groups = defaultdict(set)
    for key in members:
        row = samples[key]
        task = row["task"]
        result[task, "images"] += 1
        if task == "classification":
            label = int(row["target_class_id"])
            result[task, "class", label] += 1
            result[task, "source", row["dataset_id"]] += 1
            result[task, "class_source", label, row["dataset_id"]] += 1
        else:
            for label, count in row["_boxes"].items():
                result[task, "boxes", label] += count
                result[task, "class", label] += 1
                source_groups[label].add(row["source_group_id"])
    for label, sources in source_groups.items():
        result["detection", "sources", label] = len(sources)
        result["detection", "groups", label] = 1
    return result


def assign(features, ratios, seed, rare, progress=None):
    """Balance weighted feature deviations with an explicit feasible coverage repair."""
    if (set(ratios) != set(SPLITS) or any(not math.isfinite(value) or value <= 0 for value in ratios.values())
            or not math.isclose(sum(ratios.values()), 1.0, abs_tol=1e-8)):
        raise ValueError("Split ratios must be positive and sum to one.")
    total = Counter()
    providers = defaultdict(list)
    for group, vector in features.items():
        total.update(vector)
        for feature in vector:
            if feature[1] == "class":
                providers[feature].append(group)
    targets = {
        name: {feature: max(value * ratios[name], 1.0) for feature, value in total.items()}
        for name in SPLITS
    }
    weights = {}
    for feature in total:
        metric = feature[1]
        weight = {"images": 8, "class": 4, "source": 2, "class_source": 1,
                  "boxes": 2, "sources": 3, "groups": 2}[metric]
        if feature[0] == "detection" and len(feature) > 2 and feature[2] in rare:
            weight *= 2
        weights[feature] = weight
    balances = {name: Counter() for name in SPLITS}
    assigned = {}
    coverage = {name: Counter() for name in SPLITS}

    def delta(group, name, direction):
        return sum(
            weights[feature] * (
                ((balances[name][feature] + direction * count - target) / target) ** 2
                - ((balances[name][feature] - target) / target) ** 2
            )
            for feature, count in features[group].items() for target in (targets[name][feature],)
        )

    order = sorted(features, key=lambda group: (
        -max(value / total[feature] for feature, value in features[group].items()),
        -sum(value for feature, value in features[group].items() if feature[1] == "images"),
        stable_id(str(seed), group),
    ))
    for index, group in enumerate(order, 1):
        name = min(SPLITS, key=lambda split: (delta(group, split, 1), SPLITS.index(split)))
        assigned[group] = name
        balances[name].update(features[group])
        coverage[name].update(feature for feature in features[group] if feature[1] == "class")
        if progress:
            progress(index)

    def move(group, name):
        previous = assigned[group]
        assigned[group] = name
        balances[previous].subtract(features[group])
        balances[name].update(features[group])
        labels = [feature for feature in features[group] if feature[1] == "class"]
        coverage[previous].subtract(labels)
        coverage[name].update(labels)

    def preserves_coverage(group):
        return all(
            coverage[assigned[group]][feature] > 1 or len(providers[feature]) < len(SPLITS)
            for feature in features[group] if feature[1] == "class"
        )

    for feature, candidates in sorted(providers.items(), key=lambda item: (len(item[1]), item[0])):
        if len(candidates) < len(SPLITS):
            continue
        for name in SPLITS:
            if coverage[name][feature]:
                continue
            movable = [group for group in candidates if preserves_coverage(group)]
            if movable:
                group = min(movable, key=lambda item: (delta(item, assigned[item], -1) + delta(item, name, 1), item))
                move(group, name)
    for _ in range(2):
        for group in order:
            previous = assigned[group]
            if not preserves_coverage(group):
                continue
            options = [(delta(group, previous, -1) + delta(group, name, 1), name)
                       for name in SPLITS if name != previous]
            improvement, name = min(options)
            if improvement < -1e-12:
                move(group, name)
    gaps = [
        {"task": feature[0], "class_id": feature[2], "split": name,
         "available_groups": len(candidates)}
        for feature, candidates in sorted(providers.items()) for name in SPLITS
        if not coverage[name][feature]
    ]
    return assigned, gaps


def validate_assignments(rows, disallowed):
    """Fail closed when a known identity spans multiple splits."""
    fields = ("image_sha256", "exact_group_id", "source_group_id", "physical_board_group_id", "group_id")
    seen = set()
    owners = {}
    for row in rows:
        key = row["dataset_id"], row["relative_source_path"]
        if key in disallowed or row["sample_id"] in seen or row["split"] not in SPLITS:
            raise ValueError(f"Duplicate, forbidden, or invalid assignment: {key}")
        seen.add(row["sample_id"])
        for field in fields:
            if value := row.get(field):
                tag = field, value
                if owners.setdefault(tag, row["split"]) != row["split"]:
                    raise ValueError(f"Cross-split {field}: {value}")
    return {"assigned_sample_ids": len(seen), **{f"cross_split_{field}": 0 for field in fields}}


def recording_board(audited, key):
    row = audited.get(key)
    if key[0] != "pcb_dslr" or not row or row["image_type"] != "photograph":
        raise ValueError(f"Invalid DSLR recording link: {key}")
    board = row["physical_board_id"]
    if not board.isdecimal() or key[1].split("/")[-2].casefold() != f"pcb{int(board)}":
        raise ValueError(f"DSLR board metadata disagrees with path: {key}")
    return f"pcb_dslr:{int(board)}"
