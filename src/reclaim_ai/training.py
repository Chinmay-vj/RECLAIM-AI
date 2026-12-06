"""Reusable epoch progress reporting and resumable PyTorch checkpoints."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import torch
from torch import nn
from torch.optim import Optimizer

from .devices import gpu_memory
from .logging_utils import flush_logger
from .reproducibility import capture_rng_state, restore_rng_state


def _atomic_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, sort_keys=True)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise


def _atomic_torch_save(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    try:
        torch.save(payload, temporary_name)
        os.replace(temporary_name, path)
    except BaseException:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise


@dataclass(frozen=True)
class CheckpointMetadata:
    path: str
    epoch: int
    metric_name: str
    metric_value: float
    is_best: bool
    created_at_utc: str


class CheckpointManager:
    """Maintain atomic ``last`` and best-metric resumable checkpoints."""

    def __init__(
        self,
        directory: Path | str,
        *,
        mode: str = "max",
        run_name: str = "training",
    ) -> None:
        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'.")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.run_name = run_name
        self.manifest_path = self.directory / "checkpoints.json"
        self.last_metadata: CheckpointMetadata | None = None
        self.best_metadata: CheckpointMetadata | None = None
        self._load_manifest()

    def _load_manifest(self) -> None:
        if not self.manifest_path.is_file():
            return
        with self.manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        if manifest.get("mode") != self.mode:
            raise ValueError("Checkpoint manifest mode does not match requested mode.")
        self.last_metadata = (
            CheckpointMetadata(**manifest["last"]) if manifest.get("last") else None
        )
        self.best_metadata = (
            CheckpointMetadata(**manifest["best"]) if manifest.get("best") else None
        )

    def _is_better(self, value: float) -> bool:
        if self.best_metadata is None:
            return True
        if self.mode == "max":
            return value > self.best_metadata.metric_value
        return value < self.best_metadata.metric_value

    def save(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        *,
        epoch: int,
        metric_name: str,
        metric_value: float,
        scheduler: object | None = None,
        scaler: object | None = None,
    ) -> CheckpointMetadata:
        if epoch < 1:
            raise ValueError("epoch must be at least 1.")
        if not metric_name.strip() or not math.isfinite(metric_value):
            raise ValueError("metric_name must be set and metric_value must be finite.")
        if self.last_metadata and epoch <= self.last_metadata.epoch:
            raise ValueError("Checkpoint epochs must increase beyond the last saved epoch.")

        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        is_best = self._is_better(metric_value)
        metadata = CheckpointMetadata(
            path=str(self.directory / "last.pt"),
            epoch=epoch,
            metric_name=metric_name,
            metric_value=float(metric_value),
            is_best=is_best,
            created_at_utc=created_at,
        )
        payload: dict[str, object] = {
            "format_version": 1,
            "run_name": self.run_name,
            "epoch": epoch,
            "metric_name": metric_name,
            "metric_value": float(metric_value),
            "created_at_utc": created_at,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "rng_state": capture_rng_state(),
        }
        if scheduler is not None:
            if not hasattr(scheduler, "state_dict"):
                raise TypeError("scheduler must provide state_dict().")
            payload["scheduler_state_dict"] = scheduler.state_dict()
        if scaler is not None:
            payload["scaler_state_dict"] = scaler.state_dict()

        last_path = self.directory / "last.pt"
        _atomic_torch_save(last_path, payload)
        if is_best:
            best_path = self.directory / "best.pt"
            _atomic_torch_save(best_path, payload)
            self.best_metadata = CheckpointMetadata(
                path=str(best_path),
                epoch=epoch,
                metric_name=metric_name,
                metric_value=float(metric_value),
                is_best=True,
                created_at_utc=created_at,
            )
        self.last_metadata = metadata
        _atomic_json(
            self.manifest_path,
            {
                "mode": self.mode,
                "run_name": self.run_name,
                "last": asdict(self.last_metadata),
                "best": asdict(self.best_metadata) if self.best_metadata else None,
            },
        )
        return metadata

    def resume(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        *,
        checkpoint_path: Path | str | None = None,
        scheduler: object | None = None,
        scaler: object | None = None,
        map_location: torch.device | str = "cpu",
        restore_random_state: bool = True,
    ) -> CheckpointMetadata:
        if checkpoint_path is None and self.last_metadata is None:
            raise FileNotFoundError("No last checkpoint is recorded for this run.")
        selected = Path(
            checkpoint_path
            if checkpoint_path is not None
            else self.last_metadata.path
        )
        if not selected.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {selected}")
        payload = torch.load(selected, map_location=map_location, weights_only=True)
        if payload.get("format_version") != 1:
            raise ValueError("Unsupported or invalid checkpoint format.")
        model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None:
            scheduler_state = payload.get("scheduler_state_dict")
            if scheduler_state is None:
                raise ValueError("Checkpoint does not contain scheduler state.")
            scheduler.load_state_dict(scheduler_state)
        if scaler is not None:
            scaler_state = payload.get("scaler_state_dict")
            if scaler_state is None:
                raise ValueError("Checkpoint does not contain mixed precision scaler state.")
            scaler.load_state_dict(scaler_state)
        if restore_random_state:
            restore_rng_state(payload["rng_state"])
        is_best = self.best_metadata is not None and selected.resolve() == Path(
            self.best_metadata.path
        ).resolve()
        return CheckpointMetadata(
            path=str(selected),
            epoch=int(payload["epoch"]),
            metric_name=str(payload["metric_name"]),
            metric_value=float(payload["metric_value"]),
            is_best=is_best,
            created_at_utc=str(payload["created_at_utc"]),
        )


class EpochProgress:
    """Log batch and epoch progress, including elapsed time and ETA."""

    def __init__(
        self,
        logger: logging.Logger,
        *,
        run_name: str,
        total_epochs: int,
        total_batches: int,
        device: torch.device | str,
    ) -> None:
        if total_epochs < 1 or total_batches < 1:
            raise ValueError("total_epochs and total_batches must be positive.")
        self.logger = logger
        self.run_name = run_name
        self.total_epochs = total_epochs
        self.total_batches = total_batches
        self.device = torch.device(device)
        self.started_at = time.monotonic()
        self.epoch_started_at = self.started_at
        self.epoch = 0
        self._loss_sums: dict[str, float] = {}
        self._batch_count = 0

    def start_epoch(self, epoch: int) -> None:
        if not 1 <= epoch <= self.total_epochs:
            raise ValueError("epoch must be within 1..total_epochs.")
        self.epoch = epoch
        self.epoch_started_at = time.monotonic()
        self._loss_sums = {}
        self._batch_count = 0

    def _timing(self, completed_epochs: int) -> tuple[float, float | None]:
        elapsed = time.monotonic() - self.started_at
        eta = (
            elapsed / completed_epochs * (self.total_epochs - completed_epochs)
            if completed_epochs
            else None
        )
        return elapsed, eta

    def _emit(self, event: str, **fields: object) -> None:
        self.logger.info(
            event,
            extra={"event": event, "run_name": self.run_name, **fields},
        )
        flush_logger(self.logger)

    def batch(
        self,
        batch_index: int,
        losses: Mapping[str, float],
    ) -> None:
        if self.epoch < 1 or not 1 <= batch_index <= self.total_batches:
            raise ValueError("Start a valid epoch before reporting its batches.")
        normalized = {name: float(value) for name, value in losses.items()}
        if not normalized or any(not math.isfinite(value) for value in normalized.values()):
            raise ValueError("losses must contain finite numeric values.")
        for name, value in normalized.items():
            self._loss_sums[name] = self._loss_sums.get(name, 0.0) + value
        self._batch_count += 1
        elapsed, eta = self._timing(self.epoch - 1)
        self._emit(
            "batch_progress",
            current_epoch=self.epoch,
            total_epochs=self.total_epochs,
            current_batch=batch_index,
            total_batches=self.total_batches,
            losses=normalized,
            elapsed_seconds=round(elapsed, 3),
            eta_seconds=round(eta, 3) if eta is not None else None,
            gpu_memory=gpu_memory(self.device),
        )

    def end_epoch(
        self,
        *,
        validation_metrics: Mapping[str, float] | None = None,
        checkpoint_metadata: Mapping[str, object] | None = None,
    ) -> dict[str, float]:
        if self.epoch < 1 or self._batch_count != self.total_batches:
            raise ValueError("All epoch batches must be reported before end_epoch.")
        means = {
            name: value / self._batch_count for name, value in self._loss_sums.items()
        }
        metrics = {
            name: float(value) for name, value in (validation_metrics or {}).items()
        }
        if any(not math.isfinite(value) for value in metrics.values()):
            raise ValueError("validation_metrics must contain finite values.")
        elapsed, eta = self._timing(self.epoch)
        self._emit(
            "epoch_progress",
            current_epoch=self.epoch,
            total_epochs=self.total_epochs,
            losses=means,
            validation_metrics=metrics,
            elapsed_seconds=round(elapsed, 3),
            epoch_elapsed_seconds=round(time.monotonic() - self.epoch_started_at, 3),
            eta_seconds=round(eta, 3) if eta is not None else 0.0,
            gpu_memory=gpu_memory(self.device),
            checkpoints=dict(checkpoint_metadata or {}),
        )
        return means
