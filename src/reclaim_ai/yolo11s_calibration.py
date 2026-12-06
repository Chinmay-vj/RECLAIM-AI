"""Development-set threshold calibration using fixed validation detections."""

from collections import Counter
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .detection_data import read_json
from .training import _atomic_json
from .yolo11s_evaluation import iou_matrix, match, table

GRID = np.arange(5, 91) / 100
BASELINE = 20
SEED = 451
GROUP_FIELDS = ("group_id", "source_group_id", "physical_board_group_id", "exact_group_id", "image_sha256")
BOOTSTRAPS = 2000


def joined_groups(rows):
    """Use connected components so a photo, board or frozen group never crosses subsets."""
    parent = list(range(len(rows)))
    owners = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, row in enumerate(rows):
        for field in GROUP_FIELDS:
            if value := row.get(field):
                tag = field, value
                old = owners.setdefault(tag, i)
                left, right = sorted((find(old), find(i)))
                parent[right] = left
    return np.array([find(i) for i in range(len(rows))])


def partition(groups, support, seed=SEED):
    unique, inverse = np.unique(groups, return_inverse=True)
    group_counts = np.bincount(inverse)
    group_support = np.zeros((len(unique), support.shape[1]), dtype=np.int64)
    np.add.at(group_support, inverse, support)
    totals = group_support.sum(axis=0)
    rng = np.random.default_rng(seed)
    n_cal = round(.60 * len(unique))
    if not 1 <= n_cal < len(unique):
        raise ValueError("Need at least two validation groups")
    best = None
    for _ in range(4096):
        candidate = rng.permutation(len(unique))[:n_cal]
        counts = group_support[candidate].sum(axis=0)
        missing = np.count_nonzero((counts == 0) | (counts == totals))
        tile_gap = abs(group_counts[candidate].sum() / len(groups) - .60)
        class_gap = np.mean(np.abs(counts / np.maximum(totals, 1) - .60))
        loss = (missing, 2 * tile_gap + class_gap)
        if best is None or loss < best[0]:
            best = loss, candidate
    mask = np.isin(inverse, best[1])
    return mask


def threshold_counts(classes, scores, count):
    # Each prediction contributes to all thresholds at or below its score.
    bins = np.searchsorted(GRID, scores, side="right") - 1
    keep = bins >= 0
    histogram = np.bincount(classes[keep] * len(GRID) + bins[keep], minlength=count * len(GRID))
    return np.cumsum(histogram.reshape(count, -1)[:, ::-1], axis=1)[:, ::-1].T


def build_cubes(records, classes):
    n, t, c = len(records), len(GRID), len(classes)
    actual = np.zeros((n, c), dtype=np.int32)
    predicted = np.zeros((n, t, c), dtype=np.int32)
    aligned = np.zeros_like(predicted)
    small_aligned = np.zeros_like(predicted)
    small_support = np.zeros_like(actual)
    footprints = []
    start = perf_counter()
    for i, row in enumerate(records):
        target = np.asarray(row["target_classes"], dtype=int)
        gt = np.asarray(row["target_boxes"], dtype=float).reshape(-1, 4)
        scores = np.asarray(row["scores"])
        keep = scores >= GRID[0]
        predicted_cls = np.asarray(row["pred_classes"], dtype=int)[keep]
        pd = np.asarray(row["pred_boxes"], dtype=float).reshape(-1, 4)[keep]
        scores = scores[keep]
        if (not np.isfinite(gt).all() or not np.isfinite(pd).all() or not np.isfinite(scores).all()
                or (target < 0).any() or (target >= c).any() or (predicted_cls < 0).any() or (predicted_cls >= c).any()):
            raise ValueError("Invalid cached detections or annotations")
        dims = np.maximum(0, gt[:, 2:] - gt[:, :2])
        small = dims.prod(axis=1) < 32**2
        footprints.append(dims / max(row["shape"]))
        actual[i] = np.bincount(target, minlength=c)
        small_support[i] = np.bincount(target[small], minlength=c)
        predicted[i] = threshold_counts(predicted_cls, scores, c)
        overlap = iou_matrix(gt, pd)
        pair = match(np.where(target[:, None] == predicted_cls[None, :], overlap, -1), scores)
        g, p = pair.T
        aligned[i] = threshold_counts(target[g], scores[p], c)
        small_aligned[i] = threshold_counts(target[g][small[g]], scores[p][small[g]], c)
        if (i + 1) % 100 == 0 or i + 1 == n:
            elapsed = perf_counter() - start
            print(f"Matched {i+1}/{n} validation tiles once | ETA {elapsed*(n-i-1)/(i+1):.1f}s", flush=True)
    return actual, predicted, aligned, small_support, small_aligned, np.concatenate(footprints)


def summaries(actual, predicted, aligned, small_support, small_aligned):
    # Axis 1 is the operating point. Labels are shared across all operating points.
    totals = actual.sum()
    predicted_total = predicted.sum(axis=(0, 2))
    tp = aligned.sum(axis=(0, 2))
    delta = predicted - actual[:, None, :]
    tile_delta = delta.sum(axis=2, dtype=np.int64)
    precision = np.divide(tp, predicted_total, out=np.zeros(len(tp)), where=predicted_total > 0)
    return {
        "precision": precision, "recall": tp / totals, "f1": 2 * tp / (totals + predicted_total),
        "true_positives": tp, "false_positives": predicted_total - tp, "false_negatives": totals - tp,
        "predicted_count": predicted_total, "annotated_count": np.full(len(tp), totals),
        "counting_mae": np.abs(tile_delta).mean(axis=0),
        "counting_rmse": np.sqrt(np.square(tile_delta).mean(axis=0)),
        "mean_signed_error": tile_delta.mean(axis=0), "absolute_aggregate_bias": np.abs(tile_delta.sum(axis=0)),
        "class_sensitive_mae": np.abs(delta).sum(axis=2).mean(axis=0),
        "small_object_recall": small_aligned.sum(axis=(0, 2)) / small_support.sum(),
        "class_mae": np.abs(delta).mean(axis=0),
    }


def choose(sweep):
    recall_min = .90 * sweep["recall"][BASELINE]
    base_mae = max(float(sweep["counting_mae"][BASELINE]), 1e-9)
    bias = np.abs(sweep["mean_signed_error"]) / base_mae
    loss = np.maximum(0, 1 - sweep["recall"] / sweep["recall"][BASELINE])
    score = .60 * sweep["counting_mae"] / base_mae + .25 * bias + .15 * loss
    eligible = np.where(sweep["recall"] >= recall_min, score, np.inf)
    return {"baseline": BASELINE, "max_f1": int(np.argmax(sweep["f1"])),
            "min_count_mae": int(np.argmin(sweep["counting_mae"])),
            "balanced": int(np.argmin(eligible))}, float(recall_min)


def choose_classes(actual, predicted, aligned, groups, target_index):
    choices, coverage = [], []
    for c in range(actual.shape[1]):
        support = int(actual[:, c].sum())
        positive = actual[:, c] > 0
        positive_groups = len(np.unique(groups[positive]))
        adequate = support >= 100 and positive_groups >= 10
        base = target_index
        if adequate:
            mae = np.abs(predicted[:, :, c] - actual[:, None, c]).mean(axis=0)
            recall = aligned[:, :, c].sum(axis=0) / support
            distance = np.abs(GRID - GRID[base])
            penalty = .15 * max(float(mae[base]), .05) * distance / .10
            score = np.where((distance <= .15001) & (recall >= .90 * recall[base]), mae + penalty, np.inf)
            base = int(np.argmin(score))
        choices.append(base)
        coverage.append({"calibration_boxes": support, "calibration_positive_groups": positive_groups,
                         "eligible": adequate, "fallback": not adequate})
    return np.asarray(choices), coverage


def apply_thresholds(cube, choices):
    return cube[:, np.asarray(choices), np.arange(cube.shape[-1])]


def contribution(actual, predicted, aligned, small_support, small_aligned):
    delta = predicted - actual
    total = delta.sum(axis=1)
    return np.column_stack((np.ones(len(actual)), actual.sum(1), predicted.sum(1), aligned.sum(1),
                            np.abs(total), total.astype(float)**2, total, np.abs(delta).sum(1),
                            small_support.sum(1), small_aligned.sum(1)))


def score_contributions(c):
    n, actual, predicted, tp, abs_error, squares, signed, class_abs, small, small_tp = c.T
    return {"precision": tp / np.maximum(predicted, 1), "recall": tp / np.maximum(actual, 1),
            "f1": 2 * tp / np.maximum(actual + predicted, 1), "false_positives": predicted - tp,
            "false_negatives": actual - tp, "predicted_count": predicted, "annotated_count": actual,
            "counting_mae": abs_error / n, "counting_rmse": np.sqrt(squares / n),
            "mean_signed_error": signed / n, "absolute_aggregate_bias": np.abs(signed),
            "class_sensitive_mae": class_abs / n, "small_object_recall": small_tp / np.maximum(small, 1)}


def bootstrap(contributions, groups, seed=SEED):
    unique, inverse = np.unique(groups, return_inverse=True)
    if len(unique) < 2:
        raise ValueError("Too few assessment clusters for bootstrap")
    rng = np.random.default_rng(seed + 1)
    weights = rng.multinomial(len(unique), np.ones(len(unique)) / len(unique), size=BOOTSTRAPS)
    outputs = {}
    for label, rows in contributions.items():
        aggregate = np.zeros((len(unique), rows.shape[1]))
        np.add.at(aggregate, inverse, rows)
        outputs[label] = score_contributions(weights @ aggregate)
    return outputs


def intervals(samples):
    return {key: np.percentile(vector, [2.5, 97.5]).tolist() for key, vector in samples.items()}


def resolution_report(records, footprints, output):
    shapes = Counter(tuple(row["shape"]) for row in records)
    summary = {"tiles": len(records), "native_dimensions": [
                   {"height": h, "width": w, "tiles": count} for (h, w), count in shapes.most_common()],
               "native_1024_square_tiles": shapes[(1024, 1024)],
               "box_pixels": {}, "method": "Aspect-preserving max-side scaling before letterbox; analytic pixel estimates."}
    for size in (640, 960):
        boxes = footprints * size
        shortest = boxes.min(axis=1)
        summary["box_pixels"][str(size)] = {
            "short_side_p10_p50_p90": np.percentile(shortest, [10, 50, 90]).tolist(),
            "median_width": float(np.median(boxes[:, 0])), "median_height": float(np.median(boxes[:, 1])),
            "percent_short_side_lt_4px": float((shortest < 4).mean() * 100),
            "percent_short_side_lt_8px": float((shortest < 8).mean() * 100),
            "percent_short_side_lt_16px": float((shortest < 16).mean() * 100),
        }
    recommendation = read_json(output.parent / "phase_4_3/recommended_configuration.json")["by_resolution"]["960"]
    summary["phase_4_3_synthetic_benchmark"] = recommendation
    return summary


def plot_sweep(folder, sweep, choices, class_rows):
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})

    def save(fig, name):
        for ext in ("png", "pdf", "svg"):
            fig.savefig(folder / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(10, 9), sharex=True)
    panels = (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
              ("counting_mae", "Counting MAE per tile"), ("counting_rmse", "Counting RMSE per tile"),
              ("mean_signed_error", "Counting bias per tile"))
    colors = ("#555555", "#009E73", "#D55E00", "#76559B")
    for ax, (key, ylabel) in zip(axes.flat, panels):
        ax.plot(GRID, sweep[key], color="#0072B2")
        for (label, index), color in zip(choices.items(), colors):
            ax.axvline(GRID[index], color=color, ls="--", alpha=.8, label=label.replace("_", " "))
        if key == "mean_signed_error":
            ax.axhline(0, color="0.7", linewidth=.8)
        if key in {"precision", "recall", "f1"}:
            ax.set_ylim(0, 1)
        ax.set(ylabel=ylabel)
        ax.grid(alpha=.15)
    for ax in axes[-1]:
        ax.set_xlabel("Confidence threshold")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Calibration subset · fixed IoU 0.50")
    fig.tight_layout()
    save(fig, "confidence_sweep")

    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(class_rows))
    for offset, (label, key, color) in enumerate((
            ("Baseline 0.25", "baseline_assessment_mae", "#888888"),
            ("Balanced global", "balanced_assessment_mae", "#0072B2"),
            ("Class-specific trial", "classwise_assessment_mae", "#D55E00"))):
        ax.barh(y + (offset - 1) * .25, [row[key] for row in class_rows], height=.23,
                label=label, color=color)
    ax.set(yticks=y, yticklabels=[row["class_name"] for row in class_rows],
           xlabel="Assessment counting MAE per tile")
    ax.invert_yaxis()
    ax.legend()
    save(fig, "class_counting_mae")


def calibrate(output, classes, val, cache_root, data, capture, start):
    names = [classes[i] for i in range(len(classes))]
    row_by_path = {str((cache_root / row["cached_image"]).resolve()): row for row in val}
    records = sorted(data["records"], key=lambda row: row_by_path[row["image"]]["sample_id"])
    if len(records) != len(row_by_path) or {r["image"] for r in records} != set(row_by_path):
        raise ValueError("Calibration predictions differ from the frozen validation inventory")
    rows = [row_by_path[record["image"]] for record in records]
    groups = joined_groups(rows)
    actual, predicted, aligned, small, small_aligned, footprints = build_cubes(records, names)
    if actual.sum() != 17445:
        raise ValueError("Unexpected frozen validation annotation count")
    cal = partition(groups, actual)
    assessment = ~cal
    split = {"seed": SEED, "method": "4096 seeded candidate assignments of approximately 60% of groups. "
                                   "Minimize missing classes then tile and class-count imbalance using labels only.",
             "group_fields": list(GROUP_FIELDS), "snapshot": "phase_2_6_v1_661e85b011",
             "validation_manifest_sha256": data["fingerprint"]["validation_manifest_sha256"]}
    for name, mask in (("calibration", cal), ("assessment", assessment)):
        split[name] = {"tiles": int(mask.sum()), "groups": len(np.unique(groups[mask])),
                       "boxes_by_class": dict(zip(names, actual[mask].sum(axis=0).tolist())),
                       "positive_groups_by_class": {label: len(np.unique(groups[mask & (actual[:, i] > 0)]))
                                                    for i, label in enumerate(names)},
                       "samples": [{"sample_id": rows[i]["sample_id"], "cluster": rows[groups[i]]["sample_id"]}
                                   for i in np.flatnonzero(mask)]}
    _atomic_json(output / "calibration_split.json", split)
    print(f"Selecting thresholds only on {cal.sum()} calibration tiles; locking before scoring {assessment.sum()} tiles",
          flush=True)
    sweep = summaries(actual[cal], predicted[cal], aligned[cal], small[cal], small_aligned[cal])
    choices, recall_floor = choose(sweep)
    class_choice, coverage = choose_classes(actual[cal], predicted[cal], aligned[cal], groups[cal], choices["balanced"])
    sweep_rows = []
    for i, threshold in enumerate(GRID):
        sweep_rows.append({"subset": "calibration", "threshold": threshold,
                           **{key: value[i].item() for key, value in sweep.items() if key != "class_mae"},
                           **{f"mae_{label}": mae for label, mae in zip(names, sweep["class_mae"][i])}})
    table(output / "threshold_sweep.csv", sweep_rows)
    locks = {label: np.full(len(names), index, dtype=int) for label, index in choices.items()}
    locks["classwise_trial"] = class_choice
    contributions = {}
    class_errors = {}
    for label, indices in locks.items():
        yhat, tp, small_tp = [apply_thresholds(cube[assessment], indices)
                              for cube in (predicted, aligned, small_aligned)]
        contributions[label] = contribution(actual[assessment], yhat, tp, small[assessment], small_tp)
        class_errors[label] = np.abs(yhat - actual[assessment]).mean(axis=0)
    samples = bootstrap(contributions, groups[assessment])
    baseline_samples = samples["baseline"]
    summary = {}
    comparison = {}
    for label, per_tile in contributions.items():
        row = {key: float(value[0]) for key, value in score_contributions(per_tile.sum(0)[None]).items()}
        summary[label] = {"threshold": float(GRID[choices[label]]) if label in choices else None,
                          "metrics": row, "group_bootstrap_ci95": intervals(samples[label])}
        if label != "baseline":
            comparison[label] = {
                "delta_vs_baseline": {key: row[key] - summary["baseline"]["metrics"][key] for key in row},
                "paired_group_bootstrap_delta_ci95": intervals({
                    key: vector - baseline_samples[key] for key, vector in samples[label].items()}),
            }
    delta_global = comparison["balanced"]
    global_retained = (delta_global["paired_group_bootstrap_delta_ci95"]["counting_mae"][1] < 0
                       and summary["balanced"]["metrics"]["recall"] >= .90 * summary["baseline"]["metrics"]["recall"])
    class_delta = intervals({key: samples["classwise_trial"][key] - samples["balanced"][key]
                             for key in samples["balanced"]})
    class_retained = (global_retained and class_delta["class_sensitive_mae"][1] < 0
                      and summary["classwise_trial"]["metrics"]["counting_mae"] <= summary["balanced"]["metrics"]["counting_mae"]
                      and summary["classwise_trial"]["metrics"]["recall"] >= .90 * summary["balanced"]["metrics"]["recall"])
    class_rows = [{"class_name": name, **coverage[i], "assessment_boxes": int(actual[assessment, i].sum()),
                   "global_threshold": float(GRID[choices["balanced"]]),
                   "trial_threshold": float(GRID[class_choice[i]]),
                   **{f"{label}_assessment_mae": float(values[i]) for label, values in class_errors.items()}}
                  for i, name in enumerate(names)]
    for row in class_rows:
        row["classwise_assessment_mae"] = row["classwise_trial_assessment_mae"]
    table(output / "classwise_thresholds.csv", class_rows)
    selected = {
        "calibration_selection": {label: float(GRID[index]) for label, index in choices.items()},
        "balanced_rule": "Minimize .60*MAE/base MAE + .25*absolute mean bias/base MAE + .15*relative recall loss, "
                         "subject to at least 90% of 0.25 calibration recall. Ties favor lower threshold.",
        "calibration_recall_floor": recall_floor,
        "classwise_rule": "At least 100 boxes in 10 positive calibration clusters. Search within ±0.15 of balanced, "
                          "retain ≥90% of class recall, and penalize each 0.10 departure by 15% of baseline class MAE.",
        "classwise_trial": dict(zip(names, GRID[class_choice].tolist())),
        "adoption_rule": "Balanced replaces baseline only if its paired upper MAE delta is below zero and "
                         "assessment recall retains ≥90% of baseline. Per-class additionally needs upper "
                         "class-sensitive MAE delta below zero vs balanced, no higher overall MAE and ≥90% baseline recall.",
        "recommended_global_threshold": float(GRID[choices["balanced"] if global_retained else BASELINE]),
        "recommended_class_thresholds": dict(zip(names, GRID[class_choice].tolist())) if class_retained else None,
        "classwise_paired_ci95_vs_balanced": class_delta,
        "prediction_capture": capture, "prediction_provenance": data["fingerprint"],
    }
    _atomic_json(output / "selected_thresholds.json", selected)
    _atomic_json(output / "assessment_metrics.json", {
        "operating_points": summary, "tiles": int(assessment.sum()), "groups": len(np.unique(groups[assessment])),
        "bootstrap_resamples": BOOTSTRAPS, "checkpoint_selection_reused_validation": True,
        "ap_separate_full_validation_native": data["native"], "inference_wall_seconds": data["pass_elapsed_seconds"]})
    comparison["classwise_vs_balanced_ci95"] = class_delta
    _atomic_json(output / "baseline_comparison.json", comparison)
    resolution = resolution_report(records, footprints, output)
    _atomic_json(output / "resolution_analysis.json", resolution)
    print("Writing calibration curves, paired uncertainty and resolution analysis", flush=True)
    plot_sweep(output / "figures", sweep, choices, class_rows)
    write_report(output, split, summary, comparison, selected, resolution, perf_counter() - start)


def write_report(output, split, summary, comparison, selected, resolution, elapsed):
    a, b = split["calibration"], split["assessment"]
    def assessment_row(label, row):
        m = row["metrics"]
        threshold = f"{row['threshold']:.2f}" if row["threshold"] is not None else "per class"
        return (f"| {label} | {threshold} | {m['precision']:.2%} | {m['recall']:.2%} | {m['f1']:.2%} | "
                f"{m['false_positives']:,.0f} | {m['false_negatives']:,.0f} | {m['predicted_count']:,.0f} | "
                f"{m['counting_mae']:.3f} | {m['counting_rmse']:.3f} | {m['mean_signed_error']:+.3f} | "
                f"{m['small_object_recall']:.2%} |")
    lines = "\n".join(assessment_row(label, row) for label, row in summary.items())
    rare = sorted(a["boxes_by_class"], key=lambda label: a["boxes_by_class"][label]+b["boxes_by_class"][label])[:4]
    rare_lines = "\n".join(
        f"| {label} | {a['boxes_by_class'][label]} | {a['positive_groups_by_class'][label]} | "
        f"{b['boxes_by_class'][label]} | {b['positive_groups_by_class'][label]} |" for label in rare)
    delta = comparison["balanced"]["paired_group_bootstrap_delta_ci95"]
    box640, box960 = (resolution["box_pixels"][str(size)] for size in (640, 960))
    cap = selected["prediction_capture"]
    benchmark = resolution["phase_4_3_synthetic_benchmark"]
    if selected["recommended_class_thresholds"] is None:
        retention = "Retain the global threshold. The class-specific trial did not meet the predefined adoption rule."
    else:
        retention = "Retain the class-specific thresholds listed in the selected-threshold receipt."
    report = f"""# Phase 4.5.1 — YOLO11s confidence calibration

**Recommended global threshold for internal development: {selected['recommended_global_threshold']:.2f}.**
{retention}

## Data and locked selection

Calibration used **{a['tiles']} tiles in {a['groups']} groups**. Assessment used **{b['tiles']} tiles
in {b['groups']} groups**. The seeded assignment kept connected source-photograph, known physical-board,
frozen group and image identities together. The parent validation split was previously used to select the
checkpoint. These are grouped **development estimates**. The independent test split was excluded.

| Rare class | Calibration boxes | Calibration positive groups | Assessment boxes | Assessment positive groups |
|---|---:|---:|---:|---:|
{rare_lines}

Phase 4.5 hit its cap on {cap['baseline_tiles_capped_within_sweep']} tiles at the sweep floor.
One expanded GPU validation pass reused the best checkpoint, confidence floor 0.001 and NMS IoU 0.70.
Effective max detections was {cap['effective_max_det']}, with at most {cap['maximum_cached_detections']}
observed across the cached score range. Every tile that reached the cap had a retained
score below 0.05, so the cap does not truncate the sweep. The largest number retained at 0.05 was
{cap['maximum_predictions_within_sweep']}. All threshold metrics use the saved predictions and fixed IoU 0.50. The 0.25 comparison below uses
the same expanded cache and assessment tiles as all other thresholds. Native AP is stored separately.

{selected['balanced_rule']}

{selected['classwise_rule']}

## Locked assessment results

| Candidate | Threshold | Precision | Recall | F1 | FP | FN | Predicted | Count MAE | Count RMSE | Signed bias | Small recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{lines}

Paired 95% percentile intervals from {BOOTSTRAPS:,} whole-group bootstrap resamples, balanced minus 0.25:

- Counting MAE difference {delta['counting_mae'][0]:+.3f} to {delta['counting_mae'][1]:+.3f} components per tile
- Counting RMSE difference {delta['counting_rmse'][0]:+.3f} to {delta['counting_rmse'][1]:+.3f}
- False-positive count difference {delta['false_positives'][0]:+,.0f} to {delta['false_positives'][1]:+,.0f}
- Recall difference {delta['recall'][0]:+.2%} to {delta['recall'][1]:+.2%}

Intervals describe uncertainty conditional on the locked threshold and observed validation groups.
Ambiguous or incomplete annotations, overlapping tiles, small rare-class group counts and unresolved
physical-board independence limit interpretation. Counts are per tile. The analysis does not establish
physical-board counting accuracy or material quantities.

## 960 px decision

The cache includes {resolution['native_1024_square_tiles']} native 1024×1024 tiles out of {resolution['tiles']}.
Aspect-preserving resizing from 640 to 960 increases each linear box dimension by 1.5×.
Median shortest box side rises from **{box640['short_side_p10_p50_p90'][1]:.1f} to
{box960['short_side_p10_p50_p90'][1]:.1f} pixels**. The share with a shortest side below 8 pixels drops
from **{box640['percent_short_side_lt_8px']:.1f}% to {box960['percent_short_side_lt_8px']:.1f}%**.
This supports a controlled 960 px comparison for small objects. Accuracy improvement requires measurement.
Reuse the confirmed Phase 4.3 candidate of **960 px, batch 8, two workers, CUDA AMP**, with
{benchmark['train_images_per_second']:.1f} synthetic training images/s and
{benchmark['conservative_gpu_headroom_fraction']:.1%} conservative headroom.
No model was trained and no benchmark was repeated.

The research-use restriction remains internal and noncommercial. Individual image and annotation rights
remain unverified, and publication and redistribution require separate review.

[Calibration split](calibration_split.json) · [Sweep](threshold_sweep.csv) ·
[Class thresholds](classwise_thresholds.csv) · [Locked selections](selected_thresholds.json) ·
[Assessment metrics](assessment_metrics.json) · [Paired comparisons](baseline_comparison.json) ·
[Resolution analysis](resolution_analysis.json) · [Figures](figures/)

Cached calibration and reporting took {elapsed:.1f} seconds.
"""
    (output / "report.md").write_text(report, encoding="utf-8")
