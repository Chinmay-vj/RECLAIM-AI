"""Matched 640/960 development assessment using Phase 4.5 and 4.5.1 procedures."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .detection_data import read_json
from .training import _atomic_json
from .yolo11s_calibration import (BASELINE, GRID, apply_thresholds, bootstrap, build_cubes, choose, choose_classes,
                                  contribution, intervals, joined_groups, plot_sweep, score_contributions, summaries)
from .yolo11s_evaluation import (count_metrics, evaluate_records, plt, render_examples, table, training_history)


SIZE_LABELS = ("small", "medium", "large")


def reuse_split(split, rows):
    ids = [row["sample_id"] for row in rows]
    saved = {}
    for name, count, group_count in (("calibration", 297, 35), ("assessment", 199, 24)):
        subset = split[name]
        if len(subset["samples"]) != count or len({r["cluster"] for r in subset["samples"]}) != group_count:
            raise ValueError("Phase 4.5.1 split counts changed")
        for member in subset["samples"]:
            if member["sample_id"] in saved:
                raise ValueError("Phase 4.5.1 split has duplicate or overlapping tiles")
            saved[member["sample_id"]] = name, member["cluster"]
    if len(set(ids)) != len(ids) or set(ids) != set(saved):
        raise ValueError("Calibration groups do not cover the current validation inventory")
    groups = joined_groups(rows)
    seen = {}
    inverse = {}
    for sample_id, group in zip(ids, groups):
        tag = saved[sample_id]
        if seen.setdefault(group, tag) != tag or inverse.setdefault(tag[1], group) != group:
            raise ValueError("Saved groups disagree with current source/board links")
    return np.asarray([saved[sample][0] == "calibration" for sample in ids]), groups


def aligned_records(base, candidate, paths):
    """Use exactly the same original-coordinate annotation geometry for both models."""
    indexed = [{r["image"]: r for r in data["records"]} for data in (base, candidate)]
    if any(set(rows) != set(paths) or len(rows) != len(data["records"])
           for rows, data in zip(indexed, (base, candidate))):
        raise ValueError("Prediction caches do not cover identical validation tiles")
    output = [[], []]
    max_difference = 0.
    for path in paths:
        a, b = (items[path] for items in indexed)
        if a["shape"] != b["shape"] or a["target_classes"] != b["target_classes"]:
            raise ValueError("Ground truth or class order differs between caches")
        delta = np.abs(np.asarray(a["target_boxes"]) - np.asarray(b["target_boxes"]))
        max_difference = max(max_difference, float(delta.max(initial=0)))
        if max_difference > 2:
            raise ValueError(f"Native coordinate recovery diverged ({max_difference:.3f} px)")
        output[0].append(a)
        output[1].append(dict(b, target_boxes=a["target_boxes"]))
    return output, max_difference


def operating_point(records, nclasses, threshold, *, include_counts=False):
    a, b, tp, matrix, size_support, size_hits, errors = evaluate_records(records, nclasses, confidence=threshold)
    counts = count_metrics(a.sum(1), b.sum(1))
    counts["absolute_aggregate_bias"] = abs(counts["prediction_count"] - counts["annotation_count"])
    counts["class_sensitive_mae"] = float(np.abs(b-a).sum(1).mean())
    t, p, g = int(tp.sum()), int(b.sum()), int(a.sum())
    counts.update(precision=t / max(1, p), recall=t / g, f1=2 * t / (p+g), false_positives=p-t,
                  false_negatives=g-t, duplicate_false_positives=sum(len(e["duplicate"]) for e in errors))
    totals = size_support.sum(1)
    sizes = {label: {"support": int(n), "hits": int(h), "recall": float(h/n) if n else None}
             for label, n, h in zip(SIZE_LABELS, totals, size_hits.sum(1))}
    counts["object_sizes"] = sizes
    counts["confusion_matrix_true_rows"] = matrix.tolist()
    per_class = [{"false_positives": int(b[:,i].sum()-tp[i]), "false_negatives": int(a[:,i].sum()-tp[i]),
                  **count_metrics(a[:,i], b[:,i])} for i in range(nclasses)]
    if include_counts:
        return counts, per_class, errors, a, b
    return counts, per_class, errors


def describe_training(run, capture, imgsz):
    epochs, best = training_history(run, read_json(run / "checkpoint_receipt.json"))
    events = [entry for line in (run / "progress.jsonl").read_text().splitlines()
              if (entry := json.loads(line))["event"] == "epoch_completed"]
    # Preserve one record per completed epoch in case a prior resume repeated a receipt.
    by_epoch = {event["epoch"]: event for event in events}
    return {
        "imgsz": imgsz, "best_epoch": int(best["epoch"]), "epochs": len(epochs),
        "best_training_validation_map50_95": best["metrics/mAP50-95(B)"],
        "training_seconds": epochs[-1]["time"], "checkpoint_bytes": (run / "weights/best.pt").stat().st_size,
        "parameters": 9432823, "fused_parameters": 9417831,
        "estimated_fused_gflops_square_input": 21.4 * (imgsz/640)**2,
        "gflops_method": "Phase 4.5 fused 640 px estimate scaled by input area; nominal square input",
        "validation_latency_ms_per_image": capture["speed_ms_per_image"],
        "validation_pass_wall_seconds": capture["pass_elapsed_seconds"],
        "training_max_epoch_end_sampled_cuda_mib": {
            key: max(event["cuda"][key] for event in by_epoch.values()) for key in ("allocated_mib", "reserved_mib")},
        "optimizer_updates_logged": (sum(event["optimizer_updates"] for event in by_epoch.values())
                                     if all("optimizer_updates" in event for event in by_epoch.values()) else None),
        "amp_overflow_skips_logged": (sum(event["amp_overflow_skips"] for event in by_epoch.values())
                                     if all("amp_overflow_skips" in event for event in by_epoch.values()) else None),
    }


def compare(output, baseline, run, base, new, classes, val, cache, original, start):
    names = [classes[i] for i in range(len(classes))]
    rows = sorted(val, key=lambda row: row["sample_id"])
    paths = [str((cache / row["cached_image"]).resolve()) for row in rows]
    records, max_difference = aligned_records(base, new, paths)
    ids = dict(zip(paths, (r["sample_id"] for r in rows)))
    split = read_json(original / "calibration_split.json")
    if split["validation_manifest_sha256"] != new["fingerprint"]["validation_manifest_sha256"]:
        raise ValueError("Saved grouping belongs to another validation manifest")
    cal, groups = reuse_split(split, rows)
    assess = ~cal
    print("Matching cached 640 and 960 px detections and reusing the exact grouped split", flush=True)
    cubes = [build_cubes(items, names)[:5] for items in records]
    if any(cube[0].sum() != 17445 for cube in cubes):
        raise ValueError("Frozen validation label count changed")
    actual, predicted, aligned, small, small_aligned = cubes[1]
    sweep = summaries(actual[cal], predicted[cal], aligned[cal], small[cal], small_aligned[cal])
    choices, recall_floor = choose(sweep)
    trial_classes, support = choose_classes(actual[cal], predicted[cal], aligned[cal], groups[cal], choices["balanced"])
    locked_640 = read_json(original / "selected_thresholds.json")["recommended_global_threshold"]
    if locked_640 != .31:
        raise ValueError("Prior baseline confidence is no longer the expected locked 0.31")
    prior_index = int(np.flatnonzero(GRID == locked_640)[0])
    locked = {"A_640_default": (0, BASELINE), "B_640_calibrated": (0, prior_index),
              "C_960_default": (1, BASELINE), "D_960_balanced": (1, choices["balanced"]),
              "E_960_at_0.31": (1, prior_index)}
    tables = [{"threshold": float(threshold),
               **{key: vectors[i].item() for key, vectors in sweep.items() if key != "class_mae"},
               **{f"mae_{label}": value for label, value in zip(names, sweep["class_mae"][i])}}
              for i, threshold in enumerate(GRID)]
    table(output / "threshold_sweep.csv", tables)
    print(f"Locked 960 px balanced threshold {GRID[choices['balanced']]:.2f} before scoring the 199 assessment tiles", flush=True)
    contributions, selected_class_errors = {}, {}
    thresholds = {}
    for label, (model, value) in {**locked, "960_classwise_trial": (1, trial_classes)}.items():
        y, p, t, s, st = cubes[model]
        idx = np.full(len(names), value) if np.isscalar(value) else value
        pred, true_pos, small_tp = [apply_thresholds(cube[assess], idx) for cube in (p,t,st)]
        contributions[label] = contribution(y[assess], pred, true_pos, s[assess], small_tp)
        selected_class_errors[label] = [count_metrics(y[assess, i], pred[:, i]) for i in range(len(names))]
        thresholds[label] = float(GRID[value]) if np.isscalar(value) else None
    bootstrap_scores = bootstrap(contributions, groups[assess])
    assessment = {label: {key: float(value[0]) for key, value in score_contributions(contrib.sum(0)[None]).items()}
                  for label, contrib in contributions.items()}

    def difference(left, right):
        return {"point": {k: assessment[left][k]-assessment[right][k] for k in assessment[left]},
                "paired_ci95": intervals({k: bootstrap_scores[left][k]-bootstrap_scores[right][k]
                                         for k in bootstrap_scores[left]})}

    deltas = {"C_minus_B_calibrated": difference("C_960_default", "B_640_calibrated"),
              "D_minus_B_calibrated": difference("D_960_balanced", "B_640_calibrated"),
              "C_minus_A_default": difference("C_960_default", "A_640_default"),
              "E_minus_B_same_0.31": difference("E_960_at_0.31", "B_640_calibrated"),
              "D_minus_C_960_calibration": difference("D_960_balanced", "C_960_default"),
              "classwise_minus_D": difference("960_classwise_trial", "D_960_balanced")}
    d, c = assessment["D_960_balanced"], assessment["C_960_default"]
    calibrated_retained = (deltas["D_minus_C_960_calibration"]["paired_ci95"]["counting_mae"][1] < 0
                           and d["recall"] >= .90*c["recall"])
    trial = assessment["960_classwise_trial"]
    class_retained = (calibrated_retained and deltas["classwise_minus_D"]["paired_ci95"]["class_sensitive_mae"][1] < 0
                      and trial["counting_mae"] <= d["counting_mae"] and trial["recall"] >= .90*d["recall"])
    suggested_label = "D_960_balanced" if calibrated_retained else "C_960_default"
    selected = {"global_thresholds": {label: float(GRID[i]) for label, i in choices.items()},
                "calibration_recall_floor": recall_floor, "matched_reference_threshold": locked_640,
                "recommended_960_global_threshold": thresholds[suggested_label], "balanced_retained": calibrated_retained,
                "classwise_trial": {label: {"threshold": float(GRID[idx]), **info}
                                    for label,idx,info in zip(names, trial_classes,support)},
                "recommended_classwise_thresholds": dict(zip(names, GRID[trial_classes].tolist())) if class_retained else None,
                "selection_rule": read_json(original / "selected_thresholds.json")["balanced_rule"],
                "development_only": True}
    _atomic_json(output / "selected_thresholds.json", selected)
    _atomic_json(output / "assessment_metrics.json", {"n_tiles": int(assess.sum()), "n_groups": len(np.unique(groups[assess])),
                 "group_bootstrap_replicates": len(bootstrap_scores["A_640_default"]["recall"]),
                 "thresholds": thresholds, "operating_points": assessment, "paired_comparisons": deltas})
    table(output / "model_comparison.csv", [{"case": label, "threshold": thresholds[label], **metrics}
                                            for label, metrics in assessment.items() if label in locked])
    table(output / "counting_comparison.csv", [{"case": label, "threshold": thresholds[label],
          **{k: metrics[k] for k in ("annotated_count","predicted_count","counting_mae","counting_rmse",
                                     "mean_signed_error","absolute_aggregate_bias","class_sensitive_mae")}}
          for label, metrics in assessment.items()])
    full = [operating_point(items, len(names), .25) for items in records]
    full_candidate = operating_point(records[1], len(names), selected["recommended_960_global_threshold"])
    class_rows = []
    for idx, name in enumerate(names):
        per = [x["native_classes"][str(idx)] for x in (base, new)]
        class_rows.append({"class_name": name, "validation_boxes": full[0][1][idx]["annotation_count"],
                           **{f"{key}_640": value for key,value in per[0].items()},
                           **{f"{key}_960": value for key,value in per[1].items()},
                           "ap50_95_delta": per[1]["ap50_95"]-per[0]["ap50_95"],
                           **{f"full_validation_{label}_{metric}": result[1][idx][metric]
                              for label, result in (("640_default", full[0]), ("960_default", full[1]),
                                                    ("960_recommended", full_candidate))
                              for metric in ("mae", "rmse", "mean_signed_error", "false_positives", "false_negatives")},
                           **{f"{label}_{metric}": entry[idx][metric]
                              for label, entry in selected_class_errors.items()
                              for metric in ("mae","rmse","mean_signed_error")}})
    table(output / "classwise_comparison.csv", class_rows)
    computation = {str(size): describe_training(folder, data, size) for size,folder,data in
                   ((640,baseline,base),(960,run,new))}
    _atomic_json(output / "computational_comparison.json", computation)
    _atomic_json(output / "evaluation_metrics.json", {"validation_tiles":len(rows), "annotation_count":17445,
                 "canonical_box_reference":"native tile coordinates from the 640 cache",
                 "maximum_reprojection_difference_pixels":max_difference, "native_AP": {"640":base["native"],"960":new["native"]},
                 "prediction_provenance":{"640":base["fingerprint"],"960":new["fingerprint"]},
                 "full_validation_at_0.25":{"640":full[0][0],"960":full[1][0]},
                 "full_validation_960_recommended":full_candidate[0]})
    error = analyze_errors(output, records, names, ids, full, full_candidate, selected, assess)
    recommend(output, assessment, deltas, class_rows, selected, computation)
    plot_comparison(output, sweep, choices, class_rows, assessment, full)
    report(output, summary=assessment, deltas=deltas, classes=class_rows, selected=selected,
           compute=computation, full=full, native=[base["native"],new["native"]], errors=error,
           elapsed=perf_counter()-start)


def analyze_errors(output, records, names, ids, full, candidate, selected, assess):
    ix = {name:i for i,name in enumerate(names)}
    pairs = [(a,b) for a,b in (
        ("Resistor","Capacitor"),("Capacitor","Resistor"),
        ("Electrolytic Capacitor","Capacitor"),("Capacitor","Electrolytic Capacitor"))]
    comparisons = {}
    for label, items, evaluation, threshold in (
            ("640_default",records[0],full[0],.25), ("960_default",records[1],full[1],.25),
            ("960_recommended",records[1],candidate,selected["recommended_960_global_threshold"])):
        metrics, _, errors = evaluation
        matrix = metrics["confusion_matrix_true_rows"]
        dense = [i for i, r in enumerate(items) if len(r["target_classes"]) >= 100]
        dense_gt = np.asarray([len(items[i]["target_classes"]) for i in dense])
        dense_pd = np.asarray([sum(score >= threshold for score in items[i]["scores"]) for i in dense])
        comparisons[label] = {
            "threshold": threshold, "confusion_pairs": [
                {"actual": a, "predicted": b, "spatial_matches": matrix[ix[a]][ix[b]]} for a,b in pairs],
            "duplicate_false_positives": metrics["duplicate_false_positives"],
            "size_recalls": metrics["object_sizes"],
            "dense_tiles_ge_100_annotations": {"tiles": len(dense), **count_metrics(dense_gt,dense_pd)},
            "examples": [],
        }
        if label != "960_default":
            folder = output / "prediction_examples" / label
            folder.parent.mkdir(exist_ok=True)
            comparisons[label]["examples"] = render_examples(folder, items, [e for e in errors if assess[e["row"]]],
                                                               names, ids, confidence=threshold)
    payload = {"comparison": comparisons, "verified_annotation_errors": [],
               "reviewed_examples": {
                   "960_recommended/class_confusions_05.png": "Small rectangular packages had spatially "
                       "aligned resistor/capacitor predictions, while several compact transistor packages "
                       "were predicted as diodes.",
                   "960_recommended/duplicates_07.png": "The overlay includes additional IC boxes and "
                       "missed annotated passives. Round can-shaped parts labeled Resistor are candidates "
                       "for label review, subject to source confirmation.",
               },
               "suspected_annotation_ambiguity": "Overlays support review of packed small passives, adjacent or "
                                                "overlapping boxes, and visually similar packages. No annotation "
                                                "was adjudicated against independent source evidence.",
               "duplicates_definition": "Unmatched same-class predictions with IoU >= 0.50 to a ground-truth "
                                        "box already matched by a higher-confidence prediction.",
               "reference": "Native tile pixels with size bins <32², 32²–<96², and ≥96². "
                            "Geometry-first confusion at IoU 0.50 and confidence-ordered class-aware FP/FN."}
    _atomic_json(output / "error_analysis.json",payload)
    return payload


def recommend(output, assessment, deltas, classes, selected, computation):
    label = "D_960_balanced" if selected["balanced_retained"] else "C_960_default"
    m640, m960 = (assessment[key] for key in ("B_640_calibrated", label))
    # Both cases are already locked. Gate a higher-cost replacement on paired count evidence.
    if label == "D_960_balanced":
        ci = deltas["D_minus_B_calibrated"]["paired_ci95"]["counting_mae"]
    else:
        ci = deltas["C_minus_B_calibrated"]["paired_ci95"]["counting_mae"]
    retain_960 = (ci[1] < 0 and m960["counting_rmse"] <= m640["counting_rmse"]
                  and m960["class_sensitive_mae"] <= m640["class_sensitive_mae"]
                  and m960["recall"] >= .90*m640["recall"])
    result = {"recommended_model": "960 px" if retain_960 else "640 px",
              "recommended_confidence": selected["recommended_960_global_threshold"] if retain_960 else .31,
              "comparison_case": label, "paired_counting_mae_delta_ci95":ci,
              "development_only": True,
              "rule": "Promote the higher-cost model only with paired MAE improvement excluding zero, "
                      "no worse RMSE or class-sensitive MAE, and at least 90% reference recall.",
              "reason": ("The 960 px model cleared the counting-first promotion criteria."
                         if retain_960 else "The 960 px model did not clear the counting-first promotion criteria; "
                         "retain the lower-cost calibrated baseline.")}
    _atomic_json(output / "model_recommendation.json",result)


def plot_comparison(output, sweep, choices, classes, assessment, full):
    from matplotlib.ticker import PercentFormatter

    folder = output / "figures"
    class_plot = [{"class_name": row["class_name"], "baseline_assessment_mae":row["C_960_default_mae"],
                   "balanced_assessment_mae":row["D_960_balanced_mae"],
                   "classwise_assessment_mae":row["960_classwise_trial_mae"]} for row in classes]
    plot_sweep(folder, sweep, choices, class_plot)

    def save(fig, key):
        for ext in ("png","pdf","svg"):
            fig.savefig(folder / f"{key}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(12,5))
    y = np.arange(len(classes))
    for offset, color, resolution in ((-.17,"#0072B2","640"),(.17,"#D55E00","960")):
        axes[0].barh(y+offset, [r[f"ap50_95_{resolution}"] for r in classes], .32, color=color, label=resolution)
    axes[0].set(yticks=y, yticklabels=[r["class_name"] for r in classes], xlabel="AP50–95")
    axes[0].xaxis.set_major_formatter(PercentFormatter(1))
    axes[0].invert_yaxis()
    axes[0].legend()
    positions=np.arange(3)
    for offset,color,label,data in ((-.17,"#0072B2","640",full[0]),(.17,"#D55E00","960",full[1])):
        axes[1].bar(positions+offset,[data[0]["object_sizes"][size]["recall"] for size in SIZE_LABELS],
                    .32,color=color,label=label)
    axes[1].set(xticks=positions,xticklabels=SIZE_LABELS,ylim=(0,1),ylabel="Recall at confidence 0.25 and IoU 0.50")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend()
    save(fig,"ap_and_size_recall")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    labels=list(assessment)[:4]
    for ax,metric,title in zip(axes,("counting_mae","counting_rmse"),("Count MAE / tile","Count RMSE / tile")):
        ax.bar(["640/.25","640/.31","960/.25","960/bal."],[assessment[k][metric] for k in labels],
               color=["#0072B2","#0072B2","#D55E00","#D55E00"])
        ax.set_ylabel(title)
    save(fig,"assessment_counting")


def report(output, *, summary, deltas, classes, selected, compute, full, native, errors, elapsed):
    result = read_json(output / "model_recommendation.json")
    label = result["comparison_case"]
    baseline = summary["B_640_calibrated"]
    candidate = summary[label]
    cp = deltas["D_minus_B_calibrated" if label=="D_960_balanced" else "C_minus_B_calibrated"]["paired_ci95"]
    threshold = selected["recommended_960_global_threshold"]
    def percent(number):
        return f"{number:.2%}"
    native_lines=[]
    for i, size in enumerate((640,960)):
        raw=native[i]
        p,r=raw["metrics/precision(B)"],raw["metrics/recall(B)"]
        native_lines.append(f"| {size} | {p:.2%} | {r:.2%} | {2*p*r/max(p+r,1e-12):.2%} | "
                            f"{raw['metrics/mAP50(B)']:.2%} | {raw['metrics/mAP50-95(B)']:.2%} |")
    cases = [
        ("A · 640 default", .25,"A_640_default"), ("B · 640 calibrated",.31,"B_640_calibrated"),
        ("C · 960 default",.25,"C_960_default"), ("D · 960 balanced",selected["global_thresholds"]["balanced"],"D_960_balanced"),
        ("E · 960 baseline threshold",.31,"E_960_at_0.31"),
    ]
    case_lines=[]
    for title,t,key in cases:
        m=summary[key]
        case_lines.append(f"| {title} | {t:.2f} | {m['precision']:.2%} | {m['recall']:.2%} | {m['f1']:.2%} | "
                          f"{m['counting_mae']:.2f} | {m['counting_rmse']:.2f} | {m['false_positives']:,.0f} | "
                          f"{m['false_negatives']:,.0f} | {m['small_object_recall']:.2%} |")
    order=sorted(classes,key=lambda row: row["ap50_95_delta"])
    def change(row):
        return f"{row['class_name']} ({row['ap50_95_delta'] * 100:+.2f} pp)"
    gains=", ".join(change(r) for r in order[-3:][::-1])
    declines=", ".join(change(r) for r in order[:3] if r["ap50_95_delta"]<0)
    cls_delta = sorted(classes,key=lambda r:r[f"{label}_mae"]-r["B_640_calibrated_mae"])
    better_counts=", ".join(f"{r['class_name']} ({r[f'{label}_mae']-r['B_640_calibrated_mae']:+.2f})" for r in cls_delta[:3])
    worse_counts=", ".join(f"{r['class_name']} ({r[f'{label}_mae']-r['B_640_calibrated_mae']:+.2f})" for r in cls_delta[-3:][::-1])
    compute_lines=[]
    for size in ("640","960"):
        c=compute[size]
        sp=c["validation_latency_ms_per_image"]
        memory=c["training_max_epoch_end_sampled_cuda_mib"]
        compute_lines.append(f"| {size} | {c['best_epoch']} / {c['epochs']} | {c['training_seconds']/60:.2f} | "
                             f"{c['checkpoint_bytes']/1e6:.2f} | {c['estimated_fused_gflops_square_input']:.1f} | "
                             f"{sp['preprocess']:.2f} / {sp['inference']:.2f} / {sp['postprocess']:.2f} | "
                             f"{memory['allocated_mib']:.0f} / {memory['reserved_mib']:.0f} |")
    e640,e960 = (errors["comparison"][name] for name in ("640_default","960_default"))
    cc=[]
    for a,b in zip(e640["confusion_pairs"],e960["confusion_pairs"]):
        cc.append(f"| {a['actual']} → {a['predicted']} | {a['spatial_matches']:,} | {b['spatial_matches']:,} |")
    confidence_class = ("Class-specific candidates did not meet the prior support and adoption criteria."
                        if selected["recommended_classwise_thresholds"] is None else
                        "Class-specific candidates met the prior adoption criteria. See the selection receipt.")
    interval_rows = "\n".join(
        f"- {title}: {cp[key][0]*scale:+.2f} to {cp[key][1]*scale:+.2f}"
        for key,title,scale in (("counting_mae","Count MAE per tile",1),("counting_rmse","Count RMSE per tile",1),
                                ("recall","Recall (percentage points)",100),("false_positives","False positives",1)))
    text=f"""# Phase 4.5.3 — YOLO11s 640 versus 960 px

**Development recommendation: {result['recommended_model']} at confidence {result['recommended_confidence']:.2f}.**
{result['reason']} The recommended global 960 px operating point is **{threshold:.2f}**.
{confidence_class}

## Full frozen validation

Both caches use 496 tiles and 17,445 annotations, FP16 CUDA, batch 16, the same validation loader
protocol, NMS IoU 0.70, score floor 0.001, and max detections 4096. The 640 predictions came from
Phase 4.5.1 and the 960 predictions from one additional pass. Cap hits were below the minimum
sweep score. Native AP and precision/recall at the Ultralytics metric operating point remain separate
from fixed-threshold detections. F1 here is the harmonic mean of the displayed native precision and recall.

| Resolution | Native precision | Native recall | Harmonic F1 | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(native_lines)}

Class-aware error matching uses confidence-first, one-to-one matching at IoU 0.50. Both models use
the same native-tile annotation coordinates for fixed operating points and size groups. At 0.25,
960 px had {full[1][0]['false_positives']:,} false positives, {full[1][0]['false_negatives']:,}
missed annotations, count MAE {full[1][0]['mae']:.2f}, RMSE {full[1][0]['rmse']:.2f}, signed bias
{full[1][0]['mean_signed_error']:+.2f} components per tile and absolute aggregate bias
{full[1][0]['absolute_aggregate_bias']:,} components. Its native-tile small/medium/large recall was
{', '.join(percent(full[1][0]['object_sizes'][k]['recall']) for k in SIZE_LABELS)}.

## Matched development assessment

The original 297-tile, 35-group calibration and 199-tile, 24-group assessment assignments were
reused exactly. The balanced rule minimized counting error and bias with a recall-retention floor,
using only the calibration group. Rows are locked comparisons. Both models used the parent
validation data for checkpoint selection. The independent test split remained unused.

| Case | Conf. | Precision | Recall | F1 | Count MAE | Count RMSE | FP | FN | Small recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(case_lines)}

At their recommended global operating points, class-sensitive counting MAE was
{baseline['class_sensitive_mae']:.2f} at 640 and {candidate['class_sensitive_mae']:.2f} at 960.
Largest class counting MAE reductions for 960, measured per tile, were {better_counts}.
Largest increases were {worse_counts}. Paired 95% intervals from 2,000 resamples of the 24
whole assessment groups, recommended 960 operating point minus 640 at 0.31:

{interval_rows}

These intervals are conditional on the observed groups, checkpoint choices and locked operating
points. Correlated PCB tiles, rare classes, uncertain physical-board independence and incomplete
or ambiguous annotations limit inference. These are tile-level counts.

## Targeted errors

| Geometry-first confusion at confidence 0.25 | 640 | 960 |
|---|---:|---:|
{chr(10).join(cc)}

Same-class duplicate false positives at 0.25 were {e640['duplicate_false_positives']:,} at 640 and
{e960['duplicate_false_positives']:,} at 960. For the {e960['dense_tiles_ge_100_annotations']['tiles']}
tiles containing at least 100 annotations, counting MAE at 0.25 was
{e640['dense_tiles_ge_100_annotations']['mae']:.2f} versus {e960['dense_tiles_ge_100_annotations']['mae']:.2f}.
The largest validation AP50–95 gains were {gains}. Declines included {declines}.
The class-wise table also records rare-class support. The reviewed confusion overlay shows
small rectangular packages with aligned resistor/capacitor detections and compact transistor
packages predicted as diodes. The duplicate overlay shows extra IC boxes and missed small parts.
Round can-shaped parts labeled Resistor warrant label review. These are suspected ambiguities.
No verified annotation errors were established in this evaluation.

## Computational cost

| Resolution | Best / completed epoch | Train min | Best MB | Approx. square-input fused GFLOPs | Pre / inference / post ms per image | Max sampled allocated / reserved MiB |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(compute_lines)}

Both models use 9,432,823 unfused parameters. FLOPs are the known 640 px fused estimate scaled by
input area. Validation stage times use the same measurement protocol and exclude image loader wait
and setup. Epoch-end VRAM values are sampled maxima, with transient allocator peaks unavailable.
The 960 run completed with early stopping. The 640 run reached its epoch limit.

Internal noncommercial academic scope applies. Individual image and annotation rights remain
unverified. Examples, weights and prediction caches remain local. No model was retrained or exported.

[Evaluation metrics](evaluation_metrics.json) · [Threshold sweep](threshold_sweep.csv) ·
[Selection](selected_thresholds.json) · [Assessment](assessment_metrics.json) ·
[Model comparison](model_comparison.csv) · [Class comparison](classwise_comparison.csv) ·
[Counting comparison](counting_comparison.csv) · [Error analysis](error_analysis.json) ·
[Computation](computational_comparison.json) · [Recommendation](model_recommendation.json) ·
[Figures](figures/) · [Internal examples](prediction_examples/)

Cached analysis and report generation took {elapsed:.1f} seconds.
"""
    (output/"report.md").write_text(text,encoding="utf-8")
