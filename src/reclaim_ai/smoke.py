"""Tiny generated-tensor training smoke test; no datasets or model downloads."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .config import ProjectConfig
from .devices import resolve_device
from .reproducibility import seed_everything
from .training import CheckpointManager, EpochProgress


def _write_result(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(result, file, indent=2, sort_keys=True)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise


def run_synthetic_smoke(
    config: ProjectConfig, logger: logging.Logger, device_preference: str
) -> dict[str, Any]:
    """Train a tiny network for two epochs and verify updates/checkpoint resume."""
    seed_everything(config.seed)
    device = resolve_device(device_preference)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    criterion = nn.CrossEntropyLoss()
    initial_parameters = [parameter.detach().clone() for parameter in model.parameters()]

    inputs = torch.randn(16, 4)
    labels = (inputs[:, 0] + inputs[:, 1] > 0).long()
    batch_size = 8
    total_epochs = 2
    total_batches = 2
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    manager = CheckpointManager(
        config.checkpoints_dir / "synthetic_smoke" / run_id,
        mode="min",
        run_name=f"synthetic-smoke-{run_id}",
    )
    progress = EpochProgress(
        logger,
        run_name="synthetic-smoke",
        total_epochs=total_epochs,
        total_batches=total_batches,
        device=device,
    )

    for epoch in range(1, total_epochs + 1):
        model.train()
        progress.start_epoch(epoch)
        losses: list[float] = []
        for batch_index in range(total_batches):
            start = batch_index * batch_size
            batch_inputs = inputs[start : start + batch_size].to(device)
            batch_labels = labels[start : start + batch_size].to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(batch_inputs)
            loss = criterion(predictions, batch_labels)
            loss.backward()
            optimizer.step()
            loss_value = float(loss.detach().item())
            losses.append(loss_value)
            progress.batch(batch_index + 1, {"train_loss": loss_value})

        model.eval()
        with torch.no_grad():
            validation_loss = float(
                criterion(model(inputs.to(device)), labels.to(device)).item()
            )
        metadata = manager.save(
            model,
            optimizer,
            epoch=epoch,
            metric_name="validation_loss",
            metric_value=validation_loss,
        )
        progress.end_epoch(
            validation_metrics={"validation_loss": validation_loss},
            checkpoint_metadata={
                "last": str(manager.last_metadata.path) if manager.last_metadata else "",
                "last_epoch": manager.last_metadata.epoch if manager.last_metadata else 0,
                "best": str(manager.best_metadata.path) if manager.best_metadata else "",
                "best_epoch": manager.best_metadata.epoch if manager.best_metadata else 0,
                "saved_best_this_epoch": metadata.is_best,
            },
        )

    updates_verified = any(
        not torch.equal(initial, current.detach())
        for initial, current in zip(initial_parameters, model.parameters())
    )
    if not updates_verified:
        raise RuntimeError("Synthetic training did not update any model parameters.")

    resumed_model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)).to(device)
    resumed_optimizer = torch.optim.SGD(resumed_model.parameters(), lr=0.05)
    resumed_metadata = manager.resume(
        resumed_model,
        resumed_optimizer,
        map_location=device,
        restore_random_state=False,
    )
    resume_verified = (
        resumed_metadata.epoch == total_epochs
        and all(
            torch.equal(expected, actual)
            for expected, actual in zip(model.parameters(), resumed_model.parameters())
        )
        and manager.last_metadata is not None
        and manager.best_metadata is not None
    )
    if not resume_verified:
        raise RuntimeError("Synthetic checkpoint resume verification failed.")

    result: dict[str, Any] = {
        "status": "passed",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "epochs_completed": total_epochs,
        "batches_per_epoch": total_batches,
        "batch_size": batch_size,
        "final_train_loss": losses[-1],
        "updates_verified": updates_verified,
        "resume_verified": resume_verified,
        "last_checkpoint": str(manager.last_metadata.path),
        "best_checkpoint": str(manager.best_metadata.path),
        "best_epoch": manager.best_metadata.epoch,
    }
    if device.type == "cuda":
        result["gpu_name"] = torch.cuda.get_device_name(device)
    _write_result(config.experiments_dir / "synthetic_smoke_results.json", result)
    logger.info(
        "synthetic_smoke_complete",
        extra={"event": "synthetic_smoke_complete", **result},
    )
    for handler in logger.handlers:
        handler.flush()
    return result
