"""Exact and near-duplicate candidates with bounded LSH-style comparisons."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from typing import Any, Callable

from .image_inspection import hamming_distance


def duplicate_reports(
    images: list[dict[str, Any]],
    *,
    near_threshold: int = 6,
    progress: Callable[[int, int, int], None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Find exact groups and pHash candidates without all-pairs image comparisons.

    The 64-bit hash is partitioned into eight bytes. Any pair within six bits
    differs in at most six partitions, so at least two partitions match and
    the pair is considered by the bucketed candidate search.
    """
    photographs = sorted(
        (
            image
            for image in images
            if image.get("readable")
            and image.get("sha256")
            and image.get("perceptual_hash")
            and image.get("image_type") != "mask"
        ),
        key=lambda image: (
            str(image["dataset_id"]).casefold(),
            str(image["relative_source_path"]).casefold(),
        ),
    )
    exact_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for image in photographs:
        exact_groups[str(image["sha256"])].append(image)

    exact_rows: list[dict[str, Any]] = []
    exact_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for sha256, group in sorted(exact_groups.items()):
        if len(group) < 2:
            continue
        for left, right in combinations(group, 2):
            exact_pairs.append((left, right))
            exact_rows.append(_pair_row(left, right, "sha256", None, sha256))

    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    near_rows: list[dict[str, Any]] = []
    near_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    hash_values = [int(str(image["perceptual_hash"]), 16) for image in photographs]
    for index, current in enumerate(photographs):
        value = hash_values[index]
        candidates: set[int] = set()
        for band in range(8):
            candidates.update(buckets[(band, (value >> (band * 8)) & 0xFF)])
        for candidate_index in sorted(candidates):
            earlier = photographs[candidate_index]
            if current["sha256"] == earlier["sha256"]:
                continue
            distance = (value ^ hash_values[candidate_index]).bit_count()
            if distance <= near_threshold:
                near_pairs.append((earlier, current))
                near_rows.append(
                    _pair_row(
                        earlier,
                        current,
                        "dct64_phash",
                        distance,
                        None,
                    )
                )
        for band in range(8):
            buckets[(band, (value >> (band * 8)) & 0xFF)].append(index)
        if progress is not None and (
            index + 1 == len(photographs)
            or (index + 1) % max(1, len(photographs) // 20) == 0
        ):
            progress(index + 1, len(photographs), len(near_rows))

    leakage_rows: list[dict[str, Any]] = []
    for left, right in [*exact_pairs, *near_pairs]:
        if (
            left["dataset_id"] == right["dataset_id"]
            and left.get("split")
            and right.get("split")
            and left["split"] != right["split"]
        ):
            sha256 = left["sha256"] if left["sha256"] == right["sha256"] else None
            distance = (
                None
                if sha256
                else hamming_distance(
                    str(left["perceptual_hash"]),
                    str(right["perceptual_hash"]),
                )
            )
            leakage_rows.append(
                _pair_row(
                    left,
                    right,
                    "sha256" if sha256 else "dct64_phash",
                    distance,
                    sha256,
                )
            )

    alias_evidence = defaultdict(set)
    for left, right in exact_pairs:
        left_key, right_key = left.get("source_photo_key"), right.get("source_photo_key")
        if (
            left["dataset_id"] == right["dataset_id"]
            and left_key and right_key and left_key != right_key
            and left_key.split("__", 1)[-1] == right_key.split("__", 1)[-1]
            and (left["tile_x"], left["tile_y"]) == (right["tile_x"], right["tile_y"])
        ):
            alias_evidence[left["dataset_id"], *sorted((left_key, right_key))].add(
                (left["tile_x"], left["tile_y"])
            )
    aliases = {}
    verified_aliases = []
    for (dataset, left_key, right_key), origins in sorted(alias_evidence.items()):
        if len(origins) >= 2:
            aliases[dataset, right_key] = left_key
            verified_aliases.append({
                "dataset_id": dataset, "source_photo_keys": [left_key, right_key],
                "matching_exact_crop_origins": len(origins),
            })
    tiles = defaultdict(list)
    literal_splits = defaultdict(set)
    for image in photographs:
        if image.get("source_photo_key") and image.get("split"):
            dataset, key = image["dataset_id"], image["source_photo_key"]
            literal_splits[dataset, key].add(image["split"])
            while (dataset, key) in aliases:
                key = aliases[dataset, key]
            tiles[dataset, key].append(image)
    tile_leakage = []
    tile_geometry = Counter()
    for group in tiles.values():
        for left, right in combinations(group, 2):
            overlap_x = min(left["tile_x"] + left["width"], right["tile_x"] + right["width"]) - max(left["tile_x"], right["tile_x"])
            overlap_y = min(left["tile_y"] + left["height"], right["tile_y"] + right["height"]) - max(left["tile_y"], right["tile_y"])
            if left["sha256"] == right["sha256"]:
                method = "sha256"
            elif (left["tile_x"], left["tile_y"]) == (right["tile_x"], right["tile_y"]):
                method = "same_source_crop_origin"
            elif overlap_x > 0 and overlap_y > 0:
                method = "overlapping_source_tiles"
            elif min(overlap_x, overlap_y) == 0 and max(overlap_x, overlap_y) > 0:
                method = "edge_adjacent_source_tiles"
            else:
                method = "disjoint_source_tiles"
            tile_geometry[method] += 1
            if left["split"] == right["split"]:
                continue
            tile_leakage.append(_pair_row(
                left, right, method, None,
                left["sha256"] if method == "sha256" else None,
            ))
    existing_pairs = {(row["dataset_a"], row["source_path_a"], row["source_path_b"])
                      for row in tile_leakage}
    leakage_rows = [
        row for row in leakage_rows
        if (row["dataset_a"], row["source_path_a"], row["source_path_b"]) not in existing_pairs
    ] + tile_leakage

    etid_pair = lambda pair: {pair[0]["dataset_id"], pair[1]["dataset_id"]} == {
        "etid_v1",
        "etid_v2",
    }
    etid_exact = [pair for pair in exact_pairs if etid_pair(pair)]
    etid_near = [pair for pair in near_pairs if etid_pair(pair)]
    summary = {
        "readable_photographs_hashed": len(photographs),
        "exact_duplicate_pairs": len(exact_rows),
        "exact_duplicate_groups": sum(len(group) > 1 for group in exact_groups.values()),
        "near_duplicate_candidate_pairs": len(near_rows),
        "near_threshold_bits": near_threshold,
        "existing_split_leakage_pairs": len(leakage_rows),
        "split_leakage_by_evidence": dict(Counter(row["method"] for row in leakage_rows)),
        "source_photo_keys": len(tiles),
        "literal_source_photo_keys": len(literal_splits),
        "literal_source_photo_keys_crossing_splits": sum(len(splits) > 1 for splits in literal_splits.values()),
        "verified_source_photo_aliases": verified_aliases,
        "source_tile_pair_geometry": dict(tile_geometry),
        "source_photo_keys_crossing_splits": sum(
            len({image["split"] for image in group}) > 1 for group in tiles.values()
        ),
        "tile_images_with_source_key": sum(map(len, tiles.values())),
        "cross_dataset_exact_pairs": _cross_dataset_counts(exact_rows),
        "cross_dataset_near_candidate_pairs": _cross_dataset_counts(near_rows),
        "within_dataset_exact_pairs": dict(Counter(row["dataset_a"] for row in exact_rows if row["dataset_a"] == row["dataset_b"])),
        "within_dataset_near_candidate_pairs": dict(Counter(row["dataset_a"] for row in near_rows if row["dataset_a"] == row["dataset_b"])),
        "etid_v1_v2_exact_pairs": len(etid_exact),
        "etid_v1_v2_near_candidate_pairs": len(etid_near),
        "algorithm": "SHA-256 plus 64-bit DCT perceptual hash, eight 8-bit candidate buckets",
        "near_candidates_are_confirmed_duplicates": False,
    }
    return exact_rows, near_rows, leakage_rows, summary


def _cross_dataset_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(
        f'{row["dataset_a"]} / {row["dataset_b"]}'
        for row in rows if row["dataset_a"] != row["dataset_b"]
    ))


def _pair_row(
    left: dict[str, Any],
    right: dict[str, Any],
    method: str,
    distance: int | None,
    sha256: str | None,
) -> dict[str, Any]:
    datasets = {str(left["dataset_id"]), str(right["dataset_id"])}
    if datasets == {"etid_v1", "etid_v2"}:
        relation = "etid_v1_vs_etid_v2"
    elif len(datasets) == 1:
        relation = "within_dataset"
    else:
        relation = "cross_dataset"
    return {
        "dataset_a": left["dataset_id"],
        "source_path_a": left["relative_source_path"],
        "split_a": left.get("split"),
        "dataset_b": right["dataset_id"],
        "source_path_b": right["relative_source_path"],
        "split_b": right.get("split"),
        "method": method,
        "hamming_distance": distance,
        "sha256": sha256,
        "relation": relation,
        "confirmed_duplicate": method == "sha256",
    }
