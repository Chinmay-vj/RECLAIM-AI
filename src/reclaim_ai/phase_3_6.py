"""Metrics, figures, and reporting for the Phase 3.6 classification evaluation."""

import csv
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import log_softmax
import sklearn
from sklearn.metrics import (auc, average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_recall_fscore_support, roc_curve)

from .training import _atomic_json


def analyze(labels, logits, names):
    ids = np.arange(len(names))
    log_probabilities = log_softmax(logits.astype(np.float64), axis=1)
    probabilities = np.exp(log_probabilities)
    predicted = logits.argmax(axis=1)
    confidence = probabilities[np.arange(len(labels)), predicted]
    correct = predicted == labels
    matrix = confusion_matrix(labels, predicted, labels=ids)
    if matrix.sum() != len(labels) or (matrix.sum(axis=1) == 0).any():
        raise ValueError("Confusion matrix must account for every test image and canonical class")
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=ids, zero_division=0)
    values = np.column_stack((precision, recall, f1))
    keys = ("precision", "recall", "f1")
    rows = [dict(zip(keys, map(float, scores)), label=name, support=int(count))
            for name, scores, count in zip(names, values, support)]
    test = {"samples": len(labels), "correct": int(correct.sum()), "accuracy": float(correct.mean()),
            "balanced_accuracy": float(recall.mean())}
    for average, scores in (("macro", values.mean(axis=0)),
                            ("weighted", np.average(values, axis=0, weights=support))):
        test.update({f"{average}_{key}": float(score) for key, score in zip(keys, scores)})
    edges = np.linspace(0, 1, 16)
    bin_ids = np.searchsorted(edges[1:-1], confidence, side="right")
    counts = np.bincount(bin_ids, minlength=15)
    bin_confidence = np.bincount(bin_ids, weights=confidence, minlength=15)
    bin_correct = np.bincount(bin_ids, weights=correct, minlength=15)
    calibration = {
        "bins": [{"lower": float(edges[i]), "upper": float(edges[i + 1]), "count": int(n),
                  "mean_confidence": float(bin_confidence[i] / n) if n else None,
                  "accuracy": float(bin_correct[i] / n) if n else None}
                 for i, n in enumerate(counts)],
        "ece": float(np.abs(bin_confidence - bin_correct).sum() / len(labels)),
        "multiclass_brier": float(np.mean(np.sum((probabilities - (labels[:, None] == ids))**2, axis=1))),
        "nll": float(-log_probabilities[np.arange(len(labels)), labels].mean()),
        "temperature_scaling": False,
        "method": "Top-label ECE with 15 equal-width bins. Brier sums squared errors across classes per image.",
    }
    errors = sorted(
        ({"actual": names[i], "predicted": names[j], "count": int(matrix[i, j])}
         for i, j in zip(*np.where(matrix > 0)) if i != j),
        key=lambda item: -item["count"],
    )

    def examples(indices):
        return [{"test_manifest_row_zero_based": int(i), "actual": names[labels[i]],
                 "predicted": names[predicted[i]], "confidence": float(confidence[i]),
                 "correct": bool(correct[i])} for i in indices[:8]]

    order = np.argsort(confidence, kind="stable")
    error = {
        "incorrect": int((~correct).sum()), "confusions": errors, "weakest_by_f1": min(rows, key=lambda r: r["f1"]),
        "highest_confidence_errors": examples(order[::-1][~correct[order[::-1]]]),
        "lowest_confidence_examples": examples(order),
        "confusion_representatives": [
            examples(np.flatnonzero((labels == names.index(pair["actual"])) &
                                    (predicted == names.index(pair["predicted"]))))[0]
            for pair in errors[:5]],
        "selection": "Ranked examples are descriptive. No confidence cutoff or operating threshold was selected.",
    }
    return dict(test=test, rows=rows, matrix=matrix, calibration=calibration, error=error,
                labels=labels, probabilities=probabilities, confidence=confidence, correct=correct)


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def figures(folder, history, summary, analysis, progress):
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    names = summary["run_config"]["class_names"]
    readable = [name.replace("_", " ").capitalize() for name in names]
    color = ["#0072B2", "#D55E00", "#009E73", "#8C5498"]
    exported = []

    def save(fig, name):
        progress(f"Exporting figure {name}")
        try:
            for ext in ("png", "pdf", "svg"):
                path = folder / f"{name}.{ext}"
                fig.savefig(path, dpi=300, bbox_inches="tight")
                exported.append(f"figures/{path.name}")
        finally:
            plt.close(fig)

    epochs = [row["epoch"] for row in history]
    best = summary["checkpoints"]["best"]["epoch"]
    production = summary["run_config"]["settings"]["production"]
    initial_lr = [production["backbone_learning_rate"], production["classifier_learning_rate"]]
    rates = np.array([initial_lr] + [row["learning_rates_next_epoch"] for row in history[:-1]])
    accuracy = [("Validation", [row["validation"]["accuracy"] for row in history])]
    if all(row.get("training_accuracy") is not None for row in history):
        accuracy.insert(0, ("Training", [row["training_accuracy"] for row in history]))
    for name, ylabel, series in (
        ("loss", "Cross-entropy", [("Training (weighted)", [r["training_loss"] for r in history]),
                                   ("Validation (unweighted)", [r["validation"]["loss"] for r in history])]),
        ("accuracy", "Accuracy", accuracy),
        ("validation_macro_f1", "Validation macro-F1", [("Validation", [r["validation"]["macro_f1"] for r in history])]),
        ("learning_rate", "Learning rate", [("Backbone", rates[:, 0]), ("Classifier", rates[:, 1])]),
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, (label, values) in enumerate(series):
            ax.plot(epochs, values, color=color[i], label=label)
        ax.axvline(best, color="0.4", ls="--", lw=1, label=f"Selected epoch {best}")
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.set_ylim(bottom=0 if name in {"loss", "learning_rate"} else None,
                    top=1 if name in {"accuracy", "validation_macro_f1"} else None)
        ax.legend()
        ax.grid(alpha=.2)
        save(fig, name)

    matrix = analysis["matrix"]
    for normalized in (False, True):
        data = matrix / matrix.sum(axis=1, keepdims=True) if normalized else matrix
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        im = ax.imshow(data, cmap="Blues", vmin=0, vmax=1 if normalized else None)
        ax.set(xticks=range(len(names)), yticks=range(len(names)), yticklabels=readable,
               xlabel="Predicted class", ylabel="True class")
        ax.set_xticklabels(readable, rotation=30, ha="right")
        for (i, j), value in np.ndenumerate(data):
            ax.text(j, i, f"{value:.1%}" if normalized else str(value), ha="center", va="center",
                    color="white" if im.norm(value) > .55 else "#122332")
        fig.colorbar(im, ax=ax, label="Fraction of true class" if normalized else "Images")
        save(fig, "confusion_normalized" if normalized else "confusion_absolute")

    for name, xlabel, series in (
        ("per_class_metrics", "Test score", [(key.capitalize(), [r[key] for r in analysis["rows"]])
                                             for key in ("precision", "recall", "f1")]),
        ("class_distribution", "Images", [(split.capitalize(), list(summary["class_counts"][split].values()))
                                          for split in ("train", "val", "test")]),
    ):
        fig, ax = plt.subplots(figsize=(8, 4))
        positions = np.arange(len(names))
        for i, (label, values) in enumerate(series):
            bars = ax.barh(positions + (i - 1) * .24, values, .23, label=label, color=color[i])
            if name == "per_class_metrics":
                ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
        ax.set(yticks=positions, yticklabels=readable, xlabel=xlabel)
        ax.invert_yaxis()
        if name == "per_class_metrics":
            ax.set_xlim(0, 1.10)
            ax.set_xticks(np.linspace(0, 1, 6))
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3)
        save(fig, name)

    discrimination = {}
    for kind in ("roc", "precision_recall"):
        fig, ax = plt.subplots(figsize=(8, 5))
        for i, name in enumerate(names):
            targets = analysis["labels"] == i
            scores = analysis["probabilities"][:, i]
            if kind == "roc":
                x, y, _ = roc_curve(targets, scores)
                score = auc(x, y)
                label = "AUC"
            else:
                y, x, _ = precision_recall_curve(targets, scores)
                score = average_precision_score(targets, scores)
                label = "AP"
            discrimination.setdefault(name, {})[label] = float(score)
            ax.plot(x, y, color=color[i], label=f"{readable[i]} ({label} {score:.4f})")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "--", color="0.55")
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate" if kind == "roc" else "Recall",
               ylabel="True positive rate" if kind == "roc" else "Precision")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=.2)
        save(fig, kind)

    fig, ax = plt.subplots(figsize=(6, 5))
    occupied = [row for row in analysis["calibration"]["bins"] if row["count"]]
    ax.plot([0, 1], [0, 1], "--", color="0.55")
    ax.scatter([r["mean_confidence"] for r in occupied], [r["accuracy"] for r in occupied],
               s=[25 + 100 * r["count"] / len(analysis["labels"]) for r in occupied], color=color[0])
    ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="Mean confidence (marker area grows with bin count)",
           ylabel="Observed accuracy")
    ax.grid(alpha=.2)
    save(fig, "reliability")

    fig, ax = plt.subplots(figsize=(7, 4))
    for correct, label, c in ((True, "Correct", color[0]), (False, "Incorrect", color[1])):
        ax.hist(analysis["confidence"][analysis["correct"] == correct], bins=np.linspace(0, 1, 16),
                label=label, histtype="step", linewidth=2, color=c, log=True)
    ax.set(xlim=(0, 1), xlabel="Top-class probability", ylabel="Test images (log scale)")
    ax.legend()
    save(fig, "confidence_distribution")
    return exported, discrimination


def deliver(folder, history, summary, analysis, timings, progress, start):
    paths, discrimination = figures(folder / "figures", history, summary, analysis, progress)
    progress("Writing and validating report, tables, and machine-readable results")
    names = summary["run_config"]["class_names"]
    rows = analysis["rows"]
    test = summary["test"]
    calibration = analysis["calibration"]
    errors = analysis["error"]
    best = summary["checkpoints"]["best"]
    best_row = history[best["epoch"] - 1]
    last_row = history[-1]
    errors["loss_comparison"] = {
        name: {"weighted_train": row["training_loss"], "unweighted_val": row["validation"]["loss"],
               "validation_macro_f1": row["validation"]["macro_f1"]}
        for name, row in (("first", history[0]), ("selected", best_row), ("last", last_row))
    }
    header = ("label", "precision", "recall", "f1", "support")
    values = [[row[key] for key in header] for row in rows]
    write_csv(folder / "per_class_metrics.csv", header, values)
    aggregate_rows = [[average, *(test[f"{average}_{key}"] for key in header[1:-1]), test["samples"]]
                      for average in ("macro", "weighted")]
    write_csv(folder / "classification_report.csv", header, values + aggregate_rows)
    write_csv(folder / "confusion_matrix.csv", ("true_class", *names), zip(names, *analysis["matrix"].T))
    summary["software"].update(matplotlib=matplotlib.__version__, sklearn=sklearn.__version__)
    summary.update(discrimination=discrimination, figure_files=paths, phase_status="complete")
    for filename, payload in (("inference_benchmark", timings), ("calibration_metrics", calibration),
                              ("error_analysis", errors)):
        _atomic_json(folder / f"{filename}.json", payload)

    table = "\n".join(f"| {r['label']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['support']} |"
                      for r in rows)
    confusions = "\n".join(f"- {p['actual']} → {p['predicted']}, {p['count']} images"
                           for p in errors["confusions"][:5])
    decisions = ("The project freeze records ETID V2 publication as conditional and redistribution as blocked. "
                 "Cite Sayed et al. and DOI 10.17632/bndsgcspbx.2. Preserve applicable upstream contributor credits, "
                 "licenses and notices. The release lists upstream sources, but retained images lack complete "
                 "per-image upstream attribution. Failure examples are reported as internal manifest row references.")
    figure_links = "\n".join(f"- [{path.rsplit('/', 1)[-1]}]({path.replace('.png', '.pdf')})"
                             for path in paths if path.endswith(".png"))
    summary["elapsed_seconds"] = perf_counter() - start
    _atomic_json(folder / "evaluation_summary.json", summary)
    report = f"""# Phase 3.6 EfficientNet-B0 evaluation

Training completed **{summary['epoch_count']} epochs**. Early stopping was {'triggered' if summary['early_stopping'] else 'not triggered'}.
Epoch **{best['epoch']}** was selected by validation macro-F1 ({best['metric_value']:.6f}).
Selected validation accuracy was {summary['best_validation']['accuracy']:.4%}.
Training accuracy was {'unrecorded' if summary['training_accuracy'] is None else format(summary['training_accuracy'], '.4%')}.

## Test performance

Accuracy was **{test['accuracy']:.4%}** ({test['correct']:,}/{test['samples']:,}).
Balanced accuracy was {test['balanced_accuracy']:.4%}. Unweighted cross-entropy was {test['loss']:.6f}.

| Class or average | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
{table}
| Macro | {test['macro_precision']:.4f} | {test['macro_recall']:.4f} | {test['macro_f1']:.4f} | {test['samples']} |
| Weighted | {test['weighted_precision']:.4f} | {test['weighted_recall']:.4f} | {test['weighted_f1']:.4f} | {test['samples']} |

## Error analysis

The {errors['incorrect']} errors were concentrated in the following leading directions.

{confusions}

The lowest class F1 was {errors['weakest_by_f1']['f1']:.4f} for {errors['weakest_by_f1']['label']}.
Test class sizes ranged from {min(r['support'] for r in rows)} to {max(r['support'] for r in rows)}.
Weighted F1 exceeded macro F1 by {test['weighted_f1'] - test['macro_f1']:+.4f}, quantifying the effect of support
weighting on the aggregate. The class table and row-normalized matrix show where recall varies.
These observational results cannot isolate a causal effect of class imbalance.

Validation macro-F1 rose from {history[0]['validation']['macro_f1']:.4f} in the first epoch to
{best['metric_value']:.4f} at selection, then ended at {last_row['validation']['macro_f1']:.4f}.
Weighted training loss fell from {best_row['training_loss']:.5f} at selection to {last_row['training_loss']:.5f}
at the last epoch. Unweighted validation loss moved from {best_row['validation']['loss']:.5f} to
{last_row['validation']['loss']:.5f}. The late divergence and lower final validation F1 suggest a modest
late-epoch degradation after the selected peak. Different loss weights limit direct loss-gap interpretation,
and training accuracy was unrecorded. The high held-out validation scores provide little evidence of strong
underfitting within this snapshot.

[Error records](error_analysis.json) include the most confident errors, least confident predictions and a
manifest row reference for each leading confusion direction. Confidence rank is descriptive.

## Calibration

Uncalibrated top-label ECE was {calibration['ece']:.6f}, multiclass Brier score was
{calibration['multiclass_brier']:.6f}, and negative log-likelihood was {calibration['nll']:.6f}.
ECE uses 15 equal-width bins and weights gaps by bin count. The multiclass Brier score sums squared
probability errors over classes and averages over examples. ROC AUC and average precision are one-vs-rest,
and their full-precision values are in [the evaluation summary](evaluation_summary.json).

## Runtime

The training process took {summary['training_duration_seconds']:.2f} s including setup, validation,
checkpointing and final testing. The mean recorded training portion per epoch took
{summary['mean_training_epoch_seconds']:.2f} s. End-to-end time divided by epochs was
{summary['wall_seconds_per_epoch_equivalent']:.2f} s. Training throughput was
{summary['training_images_per_second']:.2f} images/s, peak allocated GPU memory was
{summary['training_peak_allocated_mib']:.2f} MiB and AMP skipped {summary['amp_overflow_skips']} updates.

The {timings['gpu']} benchmark used {timings['samples']} seeded, class-balanced validation images,
batch size one, and {timings['warmup_forwards']} warm-up forwards.

| Stage | Mean (ms) | Median (ms) | P95 (ms) |
|---|---:|---:|---:|
| GPU forward | {timings['gpu_forward']['mean_ms']:.3f} | {timings['gpu_forward']['median_ms']:.3f} | {timings['gpu_forward']['p95_ms']:.3f} |
| CPU preprocessing | {timings['cpu_preprocessing']['mean_ms']:.3f} | {timings['cpu_preprocessing']['median_ms']:.3f} | {timings['cpu_preprocessing']['p95_ms']:.3f} |

Forward throughput was {timings['forward_images_per_second']:.2f} images/s, peak allocated CUDA memory
was {timings['peak_gpu_allocated_mib']:.2f} MiB, and peak reserved memory was
{timings['peak_gpu_reserved_mib']:.2f} MiB. The model has {timings['parameters']:,} parameters.
The checkpoint including training state occupies {timings['checkpoint_bytes']:,} bytes.
{timings['method']}

## Provenance and reproducibility

- Snapshot ID `{summary['snapshot_id']}` and internal freeze version `{summary['freeze_version']}`.
- Approved dataset sizes of 9,562 training, 2,087 validation and 2,087 test images.
- Ordered manifest digest `{summary['input_sha256']}`.
- Best checkpoint SHA-256 `{best['sha256']}`. Both checkpoints deserialized and loaded strictly into the four-class architecture.
- Manifest-order logits from {summary['test_prediction_source']}. Evaluation used 224 × 224 ImageNet-normalized
  images from the verified SSD cache and the recorded AMP mode. Saved aggregate test results and deltas
  are in [the evaluation summary](evaluation_summary.json).
- Run `C:/RECLAIM-AI-Workspace/.venv/Scripts/python.exe -u scripts/evaluate_efficientnet_b0.py` from the repository root.
  The entry point reuses saved logits when provenance matches. The logits are indexed by the frozen test
  manifest order. Software versions and seed are recorded in the evaluation summary.
- Evaluation execution took approximately {summary['elapsed_seconds']:.1f} s.

## Limitations and Phase 3.7 readiness

This is an internal held-out ETID V2-only evaluation. Using one release reduces source diversity relative
to a multi-release evaluation, even though ETID V2 aggregates multiple upstream sources. Independent
external validation is still needed to assess deployment generalization, source shift and reliability
outside this snapshot. The test set was held out from model selection, calibration fitting and tuning.

{decisions}

Phase 3.6 is complete. The results support proceeding to Phase 3.7 for internal work. External claims and
distribution remain subject to independent validation and documented attribution and usage rights.

## Figures

{figure_links}

PNG exports use 300 DPI. Vector copies are available as PDF and SVG.
"""
    (folder / "report.md").write_text(report, encoding="utf-8")
    if not all((folder / path).stat().st_size > 0 for path in paths):
        raise ValueError("One or more figure exports are empty")
