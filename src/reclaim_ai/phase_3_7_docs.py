"""Generate internal Phase 3.7 documentation from measured release metadata."""


def model_card(release, errors):
    dataset = release["dataset"]
    provenance = dataset["provenance"]
    evaluation = release["evaluation"]
    test, val, cal, bench = (evaluation[key] for key in
                             ("test", "validation", "calibration", "inference_benchmark"))
    training = release["training_configuration"]
    best = release["checkpoint"]
    losses = errors["loss_comparison"]
    names = release["taxonomy"]
    distribution = "\n".join(
        f"| {name} | " + " | ".join(str(dataset["class_counts"][split][str(i)])
                                     for split in ("train", "val", "test")) + " |"
        for i, name in names.items()
    )
    classes = "\n".join(
        f"| {row['label']} | {row['precision']:.4%} | {row['recall']:.4%} | {row['f1']:.4%} | {row['support']} |"
        for row in evaluation["per_class"]
    )
    confusions = "\n".join(
        f"- {pair['actual']} predicted as {pair['predicted']} in {pair['count']} images"
        for pair in errors["confusions"][:5]
    )
    return f"""# RECLAIM-AI EfficientNet-B0 model card

**Version** `{release['model_version']}`

EfficientNet-B0 categorizes a single RGB image into one of four canonical e-waste classes.
The model is intended for internal classification experiments and integration with human review.
The returned confidence is the top softmax probability. RGB classification cannot directly identify
materials, constituent elements, hazards, or recovery value.

## Data and training

The approved ETID V2-only dataset snapshot is `{dataset['snapshot_id']}`.
Its internal freeze version is `{dataset['freeze_version']}`.
The run started from TorchVision `{training['weights']}`, fine-tuned the backbone and four-output
classifier with AdamW, used balanced training-derived loss weights, cosine annealing and CUDA AMP.
The backbone and classifier initial learning rates were {training['backbone_learning_rate']:g} and
{training['classifier_learning_rate']:g}. Batch size was {training['batch_size']}.
Training completed {release['completed_epochs']} epochs without early stopping. Validation macro-F1
selected epoch {best['epoch']}.

| Canonical class | Train | Validation | Test |
|---|---:|---:|---:|
{distribution}

## Evaluation

The selected checkpoint achieved {val['accuracy']:.4%} validation accuracy and
{val['macro_f1']:.4%} validation macro-F1. Internal held-out test accuracy was {test['accuracy']:.4%}
({test['correct']:,}/{test['samples']:,}), balanced accuracy was {test['balanced_accuracy']:.4%},
and test cross-entropy was {test['loss']:.6f}. Test macro precision, recall and F1 were
{test['macro_precision']:.4%}, {test['macro_recall']:.4%} and {test['macro_f1']:.4%}.

| Class | Test precision | Test recall | Test F1 | Support |
|---|---:|---:|---:|---:|
{classes}

Uncalibrated top-label ECE was {cal['ece']:.6f} with 15 equal-width bins. Multiclass Brier
score was {cal['multiclass_brier']:.6f} and negative log-likelihood was {cal['nll']:.6f}.

Leading internal test-set confusions were

{confusions}

From epoch {best['epoch']} to the final epoch, validation macro-F1 fell from
{losses['selected']['validation_macro_f1']:.4%} to {losses['last']['validation_macro_f1']:.4%},
while weighted training loss fell from {losses['selected']['weighted_train']:.5f} to
{losses['last']['weighted_train']:.5f}. This suggests modest late-epoch degradation on this validation
split. Training accuracy was unrecorded. Training and validation losses used different weighting.

The Phase 3.6 RTX 3080 benchmark used batch-one CUDA AMP forwards on a small validation subset.
Mean and P95 GPU forward latency were {bench['gpu_forward']['mean_ms']:.2f} ms and
{bench['gpu_forward']['p95_ms']:.2f} ms. Forward throughput was {bench['forward_images_per_second']:.2f}
images/s. CPU preprocessing averaged {bench['cpu_preprocessing']['mean_ms']:.2f} ms.
These measurements describe the Phase 3.6 AMP benchmark. Phase 3.7 uses FP32.

See the [Phase 3.6 report](../../phase_3_6/etidv2-effb0/report.md) and its
[confusion matrix](../../phase_3_6/etidv2-effb0/figures/confusion_normalized.pdf) and
[reliability figure](../../phase_3_6/etidv2-effb0/figures/reliability.pdf).

## Reproduce inference

Checkpoint SHA-256 is `{best['sha256']}`. The metadata records runtime versions, checkpoint
provenance, normalization constants, and any verified ONNX artifact. The CLI accepts one or more paths,
decodes RGB with Pillow, directly resizes to 224 × 224 with bilinear interpolation, and applies the
recorded ImageNet channel normalization. Its timing measures the full batch model forward.

```powershell
& C:/RECLAIM-AI-Workspace/.venv/Scripts/python.exe -u scripts/predict_efficientnet_b0.py --device cpu "E:/path/to/image.jpg"
```

Use `--device cuda` for GPU PyTorch inference. A verified ONNX graph accepts already-preprocessed
FP32 NCHW inputs and returns four logits in the same canonical order. Apply softmax across the class axis
for probabilities. To reproduce the release, run `scripts/release_efficientnet_b0.py` with the approved
snapshot, retained training artifacts, Phase 3.6 outputs, and existing SSD cache.

## Scientific and usage limitations

This evaluation is internal and held out within ETID V2 only. Independent external validation is pending.
The single-release evaluation limits evidence about other capture settings, devices and waste streams.
Consumers should account for confident classification errors and assess suitability under their own
site conditions before relying on predictions in sorting or worker-facing workflows.

Cite Sayed et al. and ETID V2 DOI `{provenance['doi']}`, with applicable upstream credits and notices.
The local provenance record states that the release catalog lists upstream sources and licenses.
Per-image upstream attribution remains unresolved. The project freeze records publication as conditional
and blocks redistribution and commercial use. The checkpoint and ONNX export are for internal use.
"""


def closure(release, tests, elapsed):
    export = release["export"]
    best = release["checkpoint"]
    evaluation = release["evaluation"]
    test = evaluation["test"]
    parity_rows = ""
    if export["status"] == "verified":
        stress = export["out_of_distribution_diagnostic"]
        parity_rows = "\n".join(
            f"| {r['input']} | {r['shape']} | {r['class_agreement']} | {r['logits_max_abs']:.3g} | "
            f"{r['logits_mean_abs']:.3g} | {r['probabilities_max_abs']:.3g} | "
            f"{r['probabilities_mean_abs']:.3g} |" for r in export["cases"]
        )
        export_text = f"""The FP32 ONNX graph uses opset {export['opset']} with a dynamic batch dimension.
It occupies {export['bytes']:,} bytes at
`models/classification/etidv2-effb0/{export['file']}`.
SHA-256 is `{export['sha256']}`.
Parity was verified with ONNX Runtime CPU. PyTorch CUDA was tested separately.

| Input | Output shape | Correctly matched labels | Max logit Δ | Mean logit Δ | Max probability Δ | Mean probability Δ |
|---|---|---:|---:|---:|---:|---:|
{parity_rows}

An out-of-distribution diagnostic used independent RGB pixel noise. Maximum logit and probability
differences were {stress['logits_max_abs']:.3g} and {stress['probabilities_max_abs']:.3g}, with
{stress['class_agreement']}/{stress['shape'][0]} class IDs matching. The diagnostic
{'met' if stress['within_tolerance'] else 'exceeded'} the numerical tolerances.
"""
    else:
        export_text = f"ONNX export is blocked by the optional dependency environment. {export['reason']}"
    return f"""# Phase 3 closure

Phase 3 engineering work is complete for internal integration.

| Subphase | Outcome |
|---|---|
| 3.1 | Licensing work was deferred in Batch 1. The later ETID V2 freeze recorded training approval, conditional publication and blocked redistribution and commercial use. Per-image attribution remains unresolved. |
| 3.2–3.4 | Approved-manifest loader, cache checks, training and resume scaffolding, and synthetic RTX 3080 preflight completed. See the [Batch 1 report](../../phase_3_batch_1/report.md). |
| 3.5 | The ETID V2-only training run completed {release['completed_epochs']} epochs. Epoch {best['epoch']} was selected at {evaluation['validation']['macro_f1']:.4%} validation macro-F1. |
| 3.6 | Internal held-out evaluation completed with {test['accuracy']:.4%} test accuracy and {test['macro_f1']:.4%} macro-F1 ({test['correct']:,}/{test['samples']:,} correct). See the [evaluation report](../../phase_3_6/etidv2-effb0/report.md). |
| 3.7 | Checkpoint frozen for inference. PyTorch module and CLI tested. ONNX status is **{export['status']}**. |

Checkpoint location is `{best['path']}` and SHA-256 is `{best['sha256']}`.
The inference module is `src/reclaim_ai/efficientnet_inference.py` and the CLI is
`scripts/predict_efficientnet_b0.py`. See [model metadata](model_metadata.json) and the
[model card](model_card.md).

## Export and parity

{export_text}

## Focused tests

```text
{tests.strip()}
```

Phase 3.7 execution took {elapsed:.1f} s. Git ignore checks covered the checkpoint, ONNX graph and
potential sidecar, saved test logits, release metadata, and raw dataset paths.

## Phase 4 readiness

Ready for internal Phase 4 integration using the frozen classifier. Independent external validation,
source-specific image attribution and clearance for redistribution or commercial use remain open.
The RGB classifier predicts categories, and material composition requires independent evidence.
"""
