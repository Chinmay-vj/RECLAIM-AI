"""Offline YOLO11s validation analysis. All metrics reuse the saved predictions."""

import csv
from itertools import product
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from .detection_data import read_json
from .training import _atomic_json

CONFIDENCE = .25
IOU = .50


def iou_matrix(left, right):
    overlap = np.maximum(0, np.minimum(left[:, None, 2:], right[None, :, 2:])
                         - np.maximum(left[:, None, :2], right[None, :, :2])).prod(axis=2)
    union = ((left[:, 2:] - left[:, :2]).prod(axis=1)[:, None]
             + (right[:, 2:] - right[:, :2]).prod(axis=1)[None, :] - overlap)
    return np.divide(overlap, union, out=np.zeros(overlap.shape, dtype=float), where=union > 0)


def match(overlap, scores=None):
    """Assign IoU-qualified pairs once. Visit predictions by score for detection errors."""
    claimed_target, claimed_prediction, matches = set(), set(), []
    if scores is None:
        target_ids, prediction_ids = np.where(overlap >= IOU)
        order = np.argsort(-overlap[target_ids, prediction_ids], kind="stable")
        candidates = zip(target_ids[order], prediction_ids[order])
    else:
        candidates = ((t, p) for p in np.argsort(-scores, kind="stable")
                      for t in np.argsort(-overlap[:, p], kind="stable") if overlap[t, p] >= IOU)
    for target, prediction in candidates:
        if target not in claimed_target and prediction not in claimed_prediction:
            claimed_target.add(target)
            claimed_prediction.add(prediction)
            matches.append((target, prediction))
    return np.asarray(matches, dtype=int).reshape(-1, 2)


def count_metrics(target, predicted):
    delta = predicted - target
    return {"mae": float(np.abs(delta).mean()), "rmse": float(np.sqrt(np.square(delta).mean())),
            "mean_signed_error": float(delta.mean()), "under_count_rate": float((delta < 0).mean()),
            "over_count_rate": float((delta > 0).mean()), "exact_count_rate": float((delta == 0).mean()),
            "annotation_count": int(target.sum()), "prediction_count": int(predicted.sum()),
            "absolute_error_sum": int(np.abs(delta).sum())}


def evaluate_records(records, count, *, confidence=CONFIDENCE):
    shape = (len(records), count)
    true_counts = np.zeros(shape, dtype=int)
    pred_counts = np.zeros_like(true_counts)
    confusion = np.zeros((count + 1, count + 1), dtype=int)
    tp = np.zeros(count, dtype=int)
    size_support = np.zeros((3, count), dtype=int)
    size_hits = np.zeros_like(size_support)
    examples = []
    for i, row in enumerate(records):
        target = np.asarray(row["target_classes"], dtype=int)
        scores = np.asarray(row["scores"])
        keep = scores >= confidence
        predicted = np.asarray(row["pred_classes"], dtype=int)[keep]
        gt = np.asarray(row["target_boxes"], dtype=float).reshape(-1, 4)
        pd = np.asarray(row["pred_boxes"], dtype=float).reshape(-1, 4)[keep]
        if (not np.isfinite(gt).all() or not np.isfinite(pd).all() or not np.isfinite(scores).all()
                or (target < 0).any() or (target >= count).any()
                or (predicted < 0).any() or (predicted >= count).any()):
            raise ValueError("Invalid saved detection record")
        true_counts[i] = np.bincount(target, minlength=count)
        pred_counts[i] = np.bincount(predicted, minlength=count)
        area = np.maximum(0, gt[:, 2:] - gt[:, :2]).prod(axis=1)
        sizes = np.searchsorted([32**2, 96**2], area, side="right")
        np.add.at(size_support, (sizes, target), 1)
        overlap = iou_matrix(gt, pd)
        compatible = np.where(target[:, None] == predicted[None, :], overlap, -1)
        matched = match(compatible, scores[keep])
        t, p = matched.T
        np.add.at(tp, target[t], 1)
        np.add.at(size_hits, (sizes[t], target[t]), 1)
        geometric = match(overlap)
        tg, pg = geometric.T
        np.add.at(confusion, (target[tg], predicted[pg]), 1)
        missed_geometry = np.setdiff1d(np.arange(len(gt)), tg)
        extra_geometry = np.setdiff1d(np.arange(len(pd)), pg)
        np.add.at(confusion, (target[missed_geometry], count), 1)
        np.add.at(confusion, (count, predicted[extra_geometry]), 1)
        missed = np.setdiff1d(np.arange(len(gt)), t)
        false = np.setdiff1d(np.arange(len(pd)), p)
        duplicate = false[np.any(compatible[t][:, false] >= IOU, axis=0)]
        examples.append({"row": i, "missed": missed.tolist(), "false": false.tolist(),
                         "duplicate": duplicate.tolist(),
                         "wrong_class_pairs": [[int(a), int(b)] for a, b in geometric if target[a] != predicted[b]]})
    return true_counts, pred_counts, tp, confusion, size_support, size_hits, examples


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def training_history(run, checkpoint_receipt):
    with (run / "results.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = [{key.strip(): float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    if not rows or [int(row["epoch"]) for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Incomplete training history")
    key = "metrics/mAP50-95(B)"
    best = max(rows, key=lambda row: (row[key], row["epoch"]))
    if not np.isclose(best[key], checkpoint_receipt["best_value"], rtol=0, atol=1e-6):
        raise ValueError("Best checkpoint receipt differs from the validation history")
    return rows, best


def plot_results(folder, history, best, names, confusion, true_counts, pred_counts, size_rows, class_rows,
                 *, confidence=CONFIDENCE, split="Validation", pr_curves=None):
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})

    def save(figure, name):
        for ext in ("png", "pdf", "svg"):
            figure.savefig(folder / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(figure)

    if history:
        epochs = [row["epoch"] for row in history]
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharex=True)
        for ax, key, label in zip(axes, ("box", "cls", "dfl"), ("Box", "Classification", "Distribution focal")):
            for subset, color in (("train", "#0072B2"), ("val", "#D55E00")):
                ax.plot(epochs, [row[f"{subset}/{key}_loss"] for row in history], color=color, label=subset)
            ax.axvline(best["epoch"], color="0.4", ls="--")
            ax.set(xlabel="Epoch", ylabel=f"{label} loss")
            ax.legend()
        save(fig, "loss_curves")
        fig, ax = plt.subplots(figsize=(7, 4))
        for key, label in (("precision", "Precision"), ("recall", "Recall"), ("mAP50", "mAP50"), ("mAP50-95", "mAP50–95")):
            ax.plot(epochs, [row[f"metrics/{key}(B)"] for row in history], label=label)
        ax.axvline(best["epoch"], color="0.4", ls="--", label=f"Best epoch {int(best['epoch'])}")
        ax.set(xlabel="Epoch", ylabel="Validation metric", ylim=(0, 1))
        ax.legend(ncol=2)
        save(fig, "validation_curves")
    for normalized in (False, True):
        fig, ax = plt.subplots(figsize=(11, 9))
        values = confusion
        if normalized:
            sums = confusion.sum(axis=1, keepdims=True)
            values = np.divide(confusion, sums, out=np.zeros(confusion.shape), where=sums > 0)
        image = ax.imshow(values, cmap="Blues", vmin=0, vmax=1 if normalized else None)
        labels = [*names, "Background"]
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), yticklabels=labels,
               xlabel="Predicted class", ylabel="Annotated class")
        ax.set_xticklabels(labels, rotation=50, ha="right")
        for (r, c), value in np.ndenumerate(values):
            if value:
                ax.text(c, r, f"{value:.1%}" if normalized else f"{value:,}", ha="center", va="center",
                        fontsize=7, color="white" if image.norm(value) > .55 else "#162834")
        fig.colorbar(image, ax=ax)
        save(fig, "confusion_normalized" if normalized else "confusion_counts")
    fig, ax = plt.subplots(figsize=(7, 4))
    x, y = true_counts.sum(axis=1), pred_counts.sum(axis=1)
    extent = max(x.max(), y.max())
    ax.scatter(x, y, alpha=.45, s=15, color="#0072B2")
    ax.plot([0, extent], [0, extent], color="0.4", ls="--")
    ax.set(xlabel="Annotated components per tile", ylabel="Predicted components per tile",
           xlim=(0, extent * 1.04), ylim=(0, extent * 1.04))
    save(fig, "count_agreement")
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar([r["size"] for r in size_rows], [r["recall"] or 0 for r in size_rows], color="#0072B2")
    ax.bar_label(bars, labels=[f"n={r['support']:,}" for r in size_rows])
    ax.set(ylim=(0, 1), ylabel=f"Recall at confidence {confidence:.2f} and IoU {IOU:.2f}",
           xlabel="Native image box area group")
    save(fig, "recall_by_size")
    fig, ax = plt.subplots(figsize=(8, 5))
    order = sorted(class_rows, key=lambda row: row["ap50_95"])
    ax.barh([row["class_name"] for row in order], [row["ap50_95"] for row in order], color="#0072B2")
    if pr_curves is not None:
        y = np.arange(len(order))
        ax.clear()
        ax.barh(y - .18, [row["ap50"] for row in order], height=.35, label="AP50")
        ax.barh(y + .18, [row["ap50_95"] for row in order], height=.35, label="AP50–95")
        ax.set_yticks(y, labels=[row["class_name"] for row in order])
        ax.legend()
    ax.set(xlim=(0, 1), xlabel=f"{split} average precision by class")
    save(fig, "classwise_ap")
    if pr_curves is not None:
        fig, ax = plt.subplots(figsize=(8, 5))
        for row, precision in zip(class_rows, pr_curves["precision"], strict=True):
            ax.plot(pr_curves["recall_grid"], precision, label=row["class_name"])
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall", ylabel="Precision at IoU 0.50")
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
        save(fig, "precision_recall")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(y_counts := pred_counts.sum(1) - true_counts.sum(1), bins=45, color="#0072B2")
        ax.axvline(y_counts.mean(), color="#D55E00", ls="--", label="Mean error")
        ax.set(xlabel="Predicted minus annotated count per tile", ylabel="Tiles")
        ax.legend()
        save(fig, "counting_error_distribution")
        fig, ax = plt.subplots(figsize=(8, 5))
        order = sorted(class_rows, key=lambda row: row["counting_mae"])
        ax.barh([row["class_name"] for row in order], [row["counting_mae"] for row in order], color="#0072B2")
        ax.set(xlabel="Count MAE per tile")
        save(fig, "classwise_counting_mae")


def render_examples(folder, records, errors, names, ids, *, confidence=CONFIDENCE):
    folder.mkdir(exist_ok=True)
    used = set()
    index = []
    for label, function in (("undercount", lambda e: len(e["missed"]) - len(e["false"])),
                            ("false_positives", lambda e: len(e["false"])),
                            ("class_confusions", lambda e: len(e["wrong_class_pairs"])),
                            ("duplicates", lambda e: len(e["duplicate"]))):
        candidates = sorted(errors, key=function, reverse=True)
        for item in [e for e in candidates if e["row"] not in used and function(e) > 0][:2]:
            row = records[item["row"]]
            sample_id = ids[row["image"]]
            used.add(item["row"])
            with Image.open(row["image"]) as source:
                image = source.convert("RGB")
            draw = ImageDraw.Draw(image)
            def draw_box(box, caption, color):
                draw.rectangle(box, outline=color, width=3)
                if caption:
                    position = (min(box[0], max(0, image.width - draw.textlength(caption) - 4)), max(0, box[1] - 14))
                    draw.rectangle(draw.textbbox(position, caption), fill="#17212b")
                    draw.text(position, caption, fill=color)
            if label == "class_confusions":
                kept = np.flatnonzero(np.asarray(row["scores"]) >= confidence)
                for target, prediction in item["wrong_class_pairs"][:18]:
                    draw_box(row["target_boxes"][target], "", "#FFDD54")
                    p = kept[prediction]
                    actual, predicted = names[row["target_classes"][target]], names[row["pred_classes"][p]]
                    draw_box(row["pred_boxes"][p], f"{actual} > {predicted}", "#FF5678")
            else:
                kept = np.flatnonzero(np.asarray(row["scores"]) >= confidence)
                for t in item["missed"][:22]:
                    draw_box(row["target_boxes"][t], names[row["target_classes"][t]], "#FFDD54")
                for p in kept[item["duplicate"] if label == "duplicates" else item["false"]][:22]:
                    draw_box(row["pred_boxes"][p], f"{names[row['pred_classes'][p]]} {row['scores'][p]:.2f}", "#FF5678")
            name = f"{label}_{len(index)+1:02}.png"
            image.save(folder / name)
            index.append({"file": name, "category": label, "sample_id": sample_id, **item})
    return index


def analyze_run(run, output, classes, data, staged_val, checkpoint_receipt, checkpoint_bytes, start):
    print("Calculating class, size, localization and counting errors from saved detections", flush=True)
    names = [classes[i] for i in range(len(classes))]
    history, best = training_history(run, checkpoint_receipt)
    records = data["records"]
    tc, pc, tp, confusion, supports, hits, errors = evaluate_records(records, len(names))
    if len(records) != 496 or int(tc.sum()) != 17445:
        raise ValueError(f"Frozen validation totals differ: {len(records)} images, {tc.sum()} boxes")
    if not (np.array_equal(confusion.sum(axis=1)[:-1], tc.sum(axis=0))
            and np.array_equal(confusion.sum(axis=0)[:-1], pc.sum(axis=0))):
        raise ValueError("Confusion matrix does not reconcile with predicted and annotated totals")
    baseline = read_json(output.parent / "phase_4_1/detection_authorization.json")
    train_counts = baseline["identity"]["splits"]["train"]["boxes_by_class_id"]
    class_rows = []
    for c, name in enumerate(names):
        measured = data["native_classes"].get(str(c), data["native_classes"].get(c))
        totals = int(tc[:, c].sum()), int(pc[:, c].sum()), int(tp[c])
        target, predicted, matched = totals
        class_rows.append({"class_id": c, "class_name": name, "train_boxes": int(train_counts[str(c)]),
                           "val_boxes": target, **measured,
                           "fixed_threshold_precision": matched / predicted if predicted else 0,
                           "fixed_threshold_recall": matched / target, "true_positive": matched,
                           "false_positive": predicted - matched, "missed": target - matched})
    counts = [{"class_name": name, **count_metrics(tc[:, c], pc[:, c])} for c, name in enumerate(names)]
    overall = count_metrics(tc.sum(axis=1), pc.sum(axis=1))
    overall.update(class_sensitive_absolute_error_sum=int(np.abs(pc - tc).sum()),
                   class_sensitive_mae_per_tile=float(np.abs(pc - tc).sum(axis=1).mean()))
    counts.append({"class_name": "All components per tile",
                   **{k: v for k, v in overall.items() if not k.startswith("class_sensitive")}})
    table(output / "classwise_metrics.csv", class_rows)
    table(output / "counting_metrics.csv", counts)
    table(output / "confusion_matrix.csv", [
        {"annotated": name, **{label: int(value) for label, value in zip([*names, "Background"], values)}}
        for name, values in zip([*names, "Background"], confusion)])
    sizes = ["Small (<32² px)", "Medium (32²–<96² px)", "Large (≥96² px)"]
    size_rows = [{"size": label, "support": int(support.sum()), "matched": int(hit.sum()),
                  "recall": float(hit.sum() / support.sum()) if support.sum() else None,
                  "per_class": {names[c]: {"support": int(support[c]), "matched": int(hit[c]),
                                            "recall": float(hit[c] / support[c]) if support[c] else None}
                                for c in range(len(names))}}
                 for label, support, hit in zip(sizes, supports, hits)]
    pairs = sorted(({"annotated": names[a], "predicted": names[b], "count": int(confusion[a, b])}
                    for a, b in product(range(len(names)), repeat=2) if a != b and confusion[a, b]),
                   key=lambda r: -r["count"])
    print("Exporting research figures and internal prediction overlays", flush=True)
    plot_results(output / "figures", history, best, names, confusion, tc, pc, size_rows, class_rows)
    cache_root = Path(records[0]["image"]).parent.parent.parent.resolve()
    ids = {str((cache_root / row["cached_image"]).resolve()): row["sample_id"] for row in staged_val}
    examples = render_examples(output / "prediction_examples", records, errors, names, ids)
    summary = {"training_epochs": len(history), "best_epoch": int(best["epoch"]), "best_training_row": best,
               "first_training_row": history[0], "last_training_row": history[-1],
               "validation_images": len(records), "validation_boxes": int(tc.sum()),
               "native_validation": data["native"], "prediction_provenance": data["fingerprint"],
               "effective_max_det": max(300, int(tc.sum(axis=1).max())),
               "fixed_operating_point": {"confidence": CONFIDENCE, "match_iou": IOU},
               "latency_ms_per_image": data["speed_ms_per_image"], "inference_pass_seconds": data["pass_elapsed_seconds"],
               "model": {"checkpoint_bytes": checkpoint_bytes, "parameters_unfused": 9432823,
                         "parameters_fused": 9417831, "gflops_fused_at_640": 21.4},
               "overall_counting": overall, "operating_point_true_positive": int(tp.sum()),
               "operating_point_false_positive": int(pc.sum() - tp.sum()),
               "operating_point_missed": int(tc.sum() - tp.sum()), "elapsed_seconds": perf_counter() - start}
    _atomic_json(output / "evaluation_metrics.json", summary)
    _atomic_json(output / "error_analysis.json", {
        "method": "Class-aware error counts use confidence-ordered one-to-one matching at IoU 0.50. "
                  "The confusion matrix uses geometry-first greedy matching at IoU 0.50 irrespective of class.",
        "most_common_confusions": pairs, "object_size": size_rows, "examples": examples,
        "confusion_matrix_true_rows": confusion.tolist(), "confusion_labels": [*names, "Background"],
        "relative_ap_support_correlation_spearman": support_correlation(class_rows),
        "counts_by_class": class_rows})
    write_reports(output, summary, class_rows, size_rows, pairs, examples)


def support_correlation(class_rows):
    from scipy.stats import spearmanr
    return float(spearmanr([r["train_boxes"] for r in class_rows], [r["ap50_95"] for r in class_rows]).statistic)


def write_reports(output, result, classes, sizes, pairs, examples):
    native, overall = result["native_validation"], result["overall_counting"]
    first, best, last = (result[key] for key in ("first_training_row", "best_training_row", "last_training_row"))
    ap = "metrics/mAP50-95(B)"
    sorted_classes = sorted(classes, key=lambda row: row["ap50_95"])
    highest_fp = sorted(classes, key=lambda row: -row["false_positive"])[:3]
    highest_misses = sorted(classes, key=lambda row: -row["missed"])[:3]
    pair_text = "\n".join(f"- {row['annotated']} predicted as {row['predicted']} in {row['count']} spatial matches"
                          for row in pairs[:6])
    size_text = "\n".join(f"| {row['size']} | {row['support']:,} | {row['matched']:,} | {row['recall']:.2%} |"
                          for row in sizes if row["support"])
    loss_text = "\n".join(
        f"| {split} {name} | {first[f'{split}/{name}_loss']:.4f} | "
        f"{best[f'{split}/{name}_loss']:.4f} | {last[f'{split}/{name}_loss']:.4f} |"
        for split, name in product(("train", "val"), ("box", "cls", "dfl")))
    speed = result["latency_ms_per_image"]
    train_ratio = max(r["train_boxes"] for r in classes) / min(r["train_boxes"] for r in classes)
    correlation = support_correlation(classes)
    report = f"""# Phase 4.5 — YOLO11s baseline evaluation

## Training and validation

Training completed {result['training_epochs']} epochs. The native validation mAP50–95 selection
identified **epoch {result['best_epoch']}** at **{best[ap]:.3%}**. The first and last epochs recorded
{first[ap]:.3%} and {last[ap]:.3%}. The small peak-to-final decline suggests a late plateau or modest
degradation. Training losses improved substantially. Validation classification and localization
losses remained higher, which warrants follow-up on generalization and label quality. The losses
and metrics alone cannot isolate overfitting, underfitting, or annotation effects, and native training
augmentation and validation preprocessing differ.

| Loss | First | Selected | Last |
|---|---:|---:|---:|
{loss_text}

On a single standalone CUDA FP16 validation pass, the selected checkpoint gave **{native['metrics/precision(B)']:.3%}
precision**, **{native['metrics/recall(B)']:.3%} recall**, **{native['metrics/mAP50(B)']:.3%} mAP50**,
and **{native[ap]:.3%} mAP50–95** on {result['validation_images']} tiles and
{result['validation_boxes']:,} annotations. Ultralytics precision and recall use its metric operating
point. Standalone validation and training-time validation can differ slightly. The independent test split
was excluded.

## Error analysis

At confidence ≥0.25, IoU ≥0.50 and one-to-one class-aware matching, there were
**{result['operating_point_true_positive']:,} matched detections**,
**{result['operating_point_false_positive']:,} false positives**, and
**{result['operating_point_missed']:,} missed annotations**. Unmatched predictions include wrong-class
predictions, duplicates, localization below IoU 0.50 and background detections.
Most false positives by class were {', '.join(f"{r['class_name']} ({r['false_positive']:,})" for r in highest_fp)}.
Most misses were {', '.join(f"{r['class_name']} ({r['missed']:,})" for r in highest_misses)}.

The confusion matrix uses independent geometry-first matching, which separates wrong-class
spatial matches from unmatched boxes. True classes are rows and predicted classes are columns.
The most frequent off-diagonal results were:

{pair_text}

The internal overlays include small rectangular surface-mount packages on densely populated boards.
In the reviewed confusion tile, some matching boxes enclose similar dark or light rectangular
packages with different resistor, capacitor and diode labels. The overlays cannot
determine whether ambiguous packaging, localization error, an incomplete label, or taxonomy
ambiguity caused an error. Yellow marks annotations and pink marks predictions. Overlays cap the
number of drawn boxes for readability. Example selection favors high-error tiles.

| Object area on native tile | Ground-truth boxes | Class-correct matches | Recall |
|---|---:|---:|---:|
{size_text}

Training support spans a {train_ratio:.1f}× range across classes. The descriptive Spearman correlation
between training box support and validation AP50–95 is {correlation:+.2f} across 13 classes.
Class support is only one factor. The highest AP class was {sorted_classes[-1]['class_name']}
({sorted_classes[-1]['ap50_95']:.2%}, {sorted_classes[-1]['val_boxes']} validation boxes), and the lowest
was {sorted_classes[0]['class_name']} ({sorted_classes[0]['ap50_95']:.2%}, {sorted_classes[0]['val_boxes']} boxes).
Small validation supports make class rankings sensitive to a few tiles.

## Component counting

At confidence ≥0.25, the detector predicted **{overall['prediction_count']:,}** components against
**{overall['annotation_count']:,}** annotations across all validation tiles.

| Metric | Value per tile unless noted |
|---|---:|
| MAE | {overall['mae']:.3f} |
| RMSE | {overall['rmse']:.3f} |
| Mean signed error, predicted minus annotated | {overall['mean_signed_error']:+.3f} |
| Under-count / over-count / exact | {overall['under_count_rate']:.2%} / {overall['over_count_rate']:.2%} / {overall['exact_count_rate']:.2%} |
| Sum of absolute total-count errors | {overall['absolute_error_sum']:,} |
| Class-sensitive MAE summed across classes | {overall['class_sensitive_mae_per_tile']:.3f} |

Class-wise errors use all 496 tiles, including tiles where a class is absent. Count errors may cancel
across classes in the total count. These are **tile-level** counts. Overlapping tiles can repeat physical
components. Board-level counts require overlap reconciliation and independent validation. Component
counts alone cannot establish material mass or composition.

## Runtime and artifacts

The same validation pass supplied the per-image GPU pipeline timings. Host loader, setup and metrics
aggregation are outside the three reported stages. No separate benchmark was run.

| Stage | Milliseconds per image |
|---|---:|
| Preprocess | {speed['preprocess']:.3f} |
| Inference | {speed['inference']:.3f} |
| Postprocess | {speed['postprocess']:.3f} |

The checkpoint is {result['model']['checkpoint_bytes']:,} bytes. The fused 640 px detector reports
{result['model']['parameters_fused']:,} parameters and {result['model']['gflops_fused_at_640']:.1f} GFLOPs.
The NMS confidence floor was 0.001, NMS IoU was 0.70, and Ultralytics raised max detections per tile to
{result['effective_max_det']} for the observed label density. The fixed 0.25 operating point was used for
errors and counting without optimizing it on this validation set.

[Evaluation metrics](evaluation_metrics.json) · [Class-wise metrics](classwise_metrics.csv) ·
[Counting metrics](counting_metrics.csv) · [Confusion matrix](confusion_matrix.csv) ·
[Error analysis](error_analysis.json) · [Figures](figures/) · [Internal examples](prediction_examples/) ·
[Ranked improvements](improvement_recommendations.md)

The evaluation uses the approved internal, noncommercial academic scope. Individual image and
annotation rights remain **UNVERIFIED**. Images, prediction examples and model artifacts are retained
locally under the existing restrictions. External validation and publication clearance are separate.
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    improvements = f"""# Ranked YOLO11s improvement candidates

The baseline supports the observations below. Benefit rankings are hypotheses, and 960/1280 accuracy,
new augmentations and new thresholds remain unmeasured.

| Rank | Candidate | Baseline evidence and proposed validation | Expected benefit | Compute cost |
|---|---|---|---|---|
| 1 | Define a count-specific confidence operating point | Baseline signed bias is {overall['mean_signed_error']:+.2f} components per tile at 0.25. Sweep cached predictions for exploratory precision and count trade-offs. Select on a separate calibration subset or nested board-level folds and lock thresholds before independent evaluation. | High for counting, with a precision trade-off | Low |
| 2 | Review annotation quality and ambiguity | Examine the most frequent wrong-class spatial matches and missed detections in the internal overlays. Audit a targeted, stratified sample for wrong labels, omitted tiny parts, and overlapping marks. Define adjudication rules before changing labels. | Potentially high | Low GPU cost, moderate reviewer time |
| 3 | Compare 960 and 1280 px with the 640 baseline | Size-stratified recall shows where detection drops. Compare a locked checkpoint and split at higher resolution, then assess any training changes separately. Higher resolution can preserve more component pixels, but it also changes context and total cost. | Potentially high for tiny parts | High. Phase 4.3 synthetic rates were about 165, 74 and 40 train images/s at 640, 960 and 1280. |
| 4 | Improve small-object coverage | Examine object footprint after preprocessing, then compare overlap-aware tiling or small-object sampling. Deduplicate across adjacent tiles before board-level counting. Evaluate accuracy and recall by size at fixed compute. | Moderate to high | Moderate to high |
| 5 | Mitigate class imbalance | Class frequencies differ substantially, while AP and support are not interchangeable. Test board-aware balanced sampling or targeted augmentation with per-class reporting and confidence intervals for rare classes. | Moderate and class-dependent | Moderate |

Keep checkpoint selection, confidence selection and independent test evaluation separate. Maintain
frozen board assignments. Avoid treating synthetic compute measurements as detection-quality evidence.
"""
    (output / "improvement_recommendations.md").write_text(improvements, encoding="utf-8")
