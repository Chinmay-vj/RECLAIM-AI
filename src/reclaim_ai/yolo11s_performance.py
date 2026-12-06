"""Instrumentation for bounded offline YOLO11s synthetic CUDA experiments."""

from contextlib import contextmanager
from hashlib import sha256
import math
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import torch

from .training import _atomic_json
from .yolo11s_training import TrainingProgress


class WindowComplete(Exception):
    """Stop a bounded benchmark after a completed batch."""


class SmokePaused(Exception):
    """Pause after a native resumable checkpoint, before optimizer stripping."""


@contextmanager
def offline_ultralytics():
    """Disable optional font fetching and reject outbound socket connections."""
    import socket
    from unittest.mock import patch
    from ultralytics.data import utils
    from ultralytics.utils import checks
    from ultralytics.utils import callbacks

    def reject(*args, **kwargs):
        raise OSError("Outbound network is disabled for Phase 4.3 synthetic runs")

    # The checked version probes AMP on a random local YAML model.
    import inspect
    source = inspect.getsource(checks.check_amp)
    if 'DetectionModel("yolo26n.yaml"' not in source or ".pt" in source:
        raise RuntimeError("Revalidate the native local-only AMP probe")
    with patch.object(socket.socket, "connect", reject), patch.object(socket.socket, "connect_ex", reject), \
            patch.object(utils, "check_font", lambda *a, **k: None), \
            patch.object(callbacks, "add_integration_callbacks", lambda *a, **k: None):
        yield


class DeviceTelemetry:
    def __init__(self):
        self.stop = Event()
        self.used = []
        self.utilization = []
        self.total = None
        self.error = None

    def __enter__(self):
        try:
            import pynvml as nvml
            nvml.nvmlInit()
            self.nvml = nvml
            self.handle = nvml.nvmlDeviceGetHandleByIndex(0)
            self.sample()
        except (ImportError, RuntimeError, OSError) as exc:
            self.error = str(exc)
        except Exception as exc:
            # NVML can be unavailable under Windows WDDM.
            self.error = str(exc)
        if self.total:
            self.thread = Thread(target=self.poll, daemon=True)
            self.thread.start()
        return self

    def sample(self):
        query = getattr(self.nvml, "nvmlDeviceGetMemoryInfo")
        memory = query(self.handle)
        self.total = memory.total
        self.used.append(memory.used)
        try:
            self.utilization.append(self.nvml.nvmlDeviceGetUtilizationRates(self.handle).gpu)
        except self.nvml.NVMLError:
            pass

    def poll(self):
        while not self.stop.wait(.15):
            try:
                self.sample()
            except self.nvml.NVMLError as exc:
                self.error = str(exc)
                return

    def __exit__(self, *exc):
        if hasattr(self, "thread"):
            self.stop.set()
            self.thread.join()
        if hasattr(self, "nvml"):
            self.nvml.nvmlShutdown()

    def metrics(self):
        peak = max(self.used, default=None)
        return {"peak_total_device_used_bytes": peak, "device_total_bytes": self.total,
                "gpu_headroom_fraction": (self.total - peak) / self.total if peak is not None else None,
                "gpu_utilization_mean_percent": sum(self.utilization) / len(self.utilization) if self.utilization else None,
                "device_samples": len(self.used), "telemetry_error": self.error}


def synchronize(trainer):
    torch.cuda.synchronize(trainer.device)


class TrainingProbe:
    """Use native callbacks and optimizer public hooks to count executed steps."""

    def __init__(self, path, *, smoke=False, pause=False, warmup=2, updates=2):
        self.path = Path(path)
        self.smoke = smoke
        self.pause = pause
        self.warmup = warmup
        self.target_updates = updates
        self.started = perf_counter()
        self.batches = self.steps = self.step_hooks = self.attempts = self.skips = 0
        self.measured_steps = self.measured_skips = self.measured_images = 0
        self.data_wait = self.preprocess = 0.0
        self.losses = []
        self.images = 0
        self.validation = []
        self.accumulations = set()
        self.finite_gradients = None
        self.gradients_checked = 0
        self.ended = None
        self.first_batch = None
        self.last_arrival = None
        self.measure_started = None
        self.paused = False

    @staticmethod
    def parameter_sample(trainer):
        selected = [p for p in trainer.model.parameters() if p.requires_grad]
        vectors = [p.detach().flatten()[:64].float().cpu() for p in (selected[0], selected[-1])]
        return torch.cat(vectors)

    @staticmethod
    def fingerprint(value):
        return sha256(value.numpy().tobytes()).hexdigest()

    def train_start(self, trainer):
        if not trainer.amp or not trainer.scaler.is_enabled():
            raise RuntimeError("Native numerical AMP check did not enable an FP16 GradScaler")
        if trainer.start_epoch == 0:
            trainer.scaler.load_state_dict(dict(trainer.scaler.state_dict(), scale=1024.0))
        self.initial_scale = float(trainer.scaler.get_scale())
        self.initial = self.parameter_sample(trainer)
        self.start_epoch = trainer.start_epoch
        self.scheduler_initial_epoch = trainer.scheduler.last_epoch
        self.scheduler_initial_lr = [group["lr"] for group in trainer.optimizer.param_groups]
        self.optimizer_state_entries_at_start = len(trainer.optimizer.state)
        self.nominal_accumulate = trainer.accumulate
        self.native_batch_size = trainer.train_loader.batch_size
        self.measure_batches = self.target_updates * self.nominal_accumulate
        torch.cuda.reset_peak_memory_stats(trainer.device)
        trainer.optimizer.register_step_pre_hook(self.pre_step)
        trainer.optimizer.register_step_post_hook(self.post_step)
        original = trainer.optimizer_step

        def observed_step():
            self.attempts += 1
            before = trainer.scaler.get_scale()
            before_hooks = self.step_hooks
            original()
            if trainer.scaler.get_scale() < before:
                # Fused AdamW may invoke step hooks even when found_inf skips its kernel update.
                self.skips += 1
                if self.current_measured():
                    self.measured_skips += 1
            elif self.step_hooks > before_hooks:
                self.steps += 1
                if self.current_measured():
                    self.measured_steps += 1
        trainer.optimizer_step = observed_step
        preprocess = trainer.preprocess_batch

        def observed_preprocess(batch):
            start = perf_counter()
            output = preprocess(batch)
            self.batch_images = int(output["img"].shape[0])
            if self.current_measured():
                self.preprocess += perf_counter() - start
            return output
        trainer.preprocess_batch = observed_preprocess
        if not self.smoke:
            print(f"Warm-up {self.warmup} batches; measure {self.measure_batches} batches "
                  f"at accumulation {self.nominal_accumulate}", flush=True)

    def current_measured(self):
        return self.measure_started is not None and self.ended is None

    def pre_step(self, optimizer, args, kwargs):
        if self.smoke:
            found_inf = getattr(optimizer, "found_inf", None)
            if found_inf is not None and bool(found_inf):
                return
            gradients = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
            norms = torch._foreach_norm(gradients)
            finite = bool(torch.stack(norms).isfinite().all())
            self.gradients_checked += 1
            self.finite_gradients = finite if self.finite_gradients is None else self.finite_gradients and finite
            if not finite:
                raise RuntimeError("Nonfinite gradients on a successful optimizer step")

    def post_step(self, optimizer, args, kwargs):
        self.step_hooks += 1

    def epoch_start(self, trainer):
        self.last_arrival = perf_counter()

    def batch_start(self, trainer):
        now = perf_counter()
        if self.first_batch is None:
            self.first_batch = now - self.started
        if self.current_measured() and self.last_arrival is not None:
            self.data_wait += now - self.last_arrival

    def batch_end(self, trainer):
        self.batches += 1
        self.images += self.batch_images
        self.accumulations.add(trainer.accumulate)
        losses = TrainingProgress.losses(trainer.loss_items)
        if not all(math.isfinite(value) for value in losses.values()):
            raise RuntimeError(f"Nonfinite training loss at batch {self.batches}")
        if self.smoke or self.current_measured():
            self.losses.append(losses)
        if not self.smoke:
            if self.batches == self.warmup:
                synchronize(trainer)
                self.measure_started = perf_counter()
                print("Warm-up complete; measuring native training batches", flush=True)
            elif self.current_measured():
                self.measured_images += self.batch_images
                measured = self.batches - self.warmup
                if measured == self.measure_batches:
                    synchronize(trainer)
                    self.ended = perf_counter()
                    peak = torch.cuda.max_memory_reserved(trainer.device) / 2**20
                    print(f"Measurement {measured}/{self.measure_batches} batches, peak reserved {peak:.0f} MiB, "
                          f"{self.measured_images / (self.ended - self.measure_started):.1f} images/s "
                          f"and {self.measured_steps} optimizer updates", flush=True)
                    raise WindowComplete
                if measured == self.measure_batches // 2:
                    peak = torch.cuda.max_memory_reserved(trainer.device) / 2**20
                    print(f"Measurement {measured}/{self.measure_batches} batches, reserved peak {peak:.0f} MiB, "
                          f"{self.measured_images / (perf_counter() - self.measure_started):.1f} images/s", flush=True)
        self.last_arrival = perf_counter()

    def validation_start(self, validator):
        self.validation_started = perf_counter()

    def validation_end(self, validator):
        duration = perf_counter() - self.validation_started
        self.validation.append({"seconds": duration, "images": len(validator.dataloader.dataset),
                                "images_per_second": len(validator.dataloader.dataset) / max(duration, 1e-6)})

    def epoch_end(self, trainer):
        if not self.smoke or not self.pause:
            return
        self.paused = True
        self.save_smoke(trainer)
        print("Paused after the first saved epoch; preserving native optimizer and scaler state", flush=True)
        raise SmokePaused

    def metrics(self, trainer):
        seconds = self.ended - self.measure_started if self.ended is not None else None
        return {"batches": self.batches, "images_seen": self.images, "native_batch": self.native_batch_size,
                "nominal_accumulation": self.nominal_accumulate, "accumulations": sorted(self.accumulations),
                "nominal_effective_batch": self.native_batch_size * self.nominal_accumulate,
                "optimizer_attempts": self.attempts, "optimizer_updates": self.steps,
                "optimizer_count_method": "post-step hook confirmed by absence of AMP scaler backoff",
                "amp_overflow_skips": self.skips, "amp_enabled": trainer.amp,
                "amp_initial_scale": self.initial_scale, "amp_final_scale": float(trainer.scaler.get_scale()),
                "measurement_optimizer_updates": self.measured_steps, "measurement_amp_overflow_skips": self.measured_skips,
                "measurement_images": self.measured_images, "measurement_seconds": seconds,
                "train_images_per_second": self.measured_images / seconds if seconds else None,
                "mean_batch_seconds": seconds / self.measure_batches if seconds else None,
                "first_batch_seconds": self.first_batch, "data_loading_seconds": self.data_wait,
                "preprocess_host_seconds": self.preprocess, "validation": self.validation,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(trainer.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(trainer.device),
                "losses": self.losses}

    def save_smoke(self, trainer):
        final = self.parameter_sample(trainer)
        model = trainer.model
        training = model.training
        model.eval()
        with torch.inference_mode():
            output = model(torch.zeros(1, 3, 128, 128, device=trainer.device))
            decoded = output[0] if isinstance(output, tuple) else output
            finite = bool(decoded.isfinite().all())
        model.train(training)
        payload = self.metrics(trainer)
        payload.update({"paused": self.paused, "start_epoch_zero_based": self.start_epoch,
                        "last_epoch_zero_based": trainer.epoch, "initial_parameter_sha256": self.fingerprint(self.initial),
                        "final_parameter_sha256": self.fingerprint(final),
                        "max_sample_parameter_change": float((final - self.initial).abs().max()),
                        "successful_step_gradient_checks": self.gradients_checked,
                        "finite_gradients_on_successful_steps": self.finite_gradients, "finite_model_output": finite,
                        "optimizer_state_entries_at_start": self.optimizer_state_entries_at_start,
                        "scheduler_initial_epoch": self.scheduler_initial_epoch,
                        "scheduler_initial_lr": self.scheduler_initial_lr,
                        "scheduler_final_epoch": trainer.scheduler.last_epoch,
                        "best": str(trainer.best), "last": str(trainer.last)})
        if not (self.steps and self.finite_gradients and finite and payload["max_sample_parameter_change"]):
            raise RuntimeError("Smoke run did not verify finite successful parameter updates")
        _atomic_json(self.path, payload)

    def attach(self, trainer):
        mapping = {"on_train_start": self.train_start, "on_train_epoch_start": self.epoch_start,
                   "on_train_batch_start": self.batch_start, "on_train_batch_end": self.batch_end,
                   "on_val_start": self.validation_start, "on_val_end": self.validation_end}
        if self.smoke:
            mapping.update(on_fit_epoch_end=self.epoch_end, on_train_end=self.save_smoke)
        for event, callback in mapping.items():
            trainer.add_callback(event, callback)
