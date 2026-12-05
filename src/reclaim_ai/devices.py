"""PyTorch device discovery and current GPU-memory reporting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class DeviceInfo:
    name: str
    device_type: str
    index: int | None
    total_memory_bytes: int | None


def resolve_device(preference: str = "auto") -> torch.device:
    """Resolve auto/cpu/cuda and fail clearly for unavailable requested CUDA."""
    normalized = preference.lower()
    if normalized == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if normalized == "cpu":
        return torch.device("cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda:0")
    raise ValueError(f"Unsupported device preference: {preference}")


def discover_devices() -> list[DeviceInfo]:
    """Return CPU and each visible CUDA device without allocating model memory."""
    devices = [DeviceInfo("CPU", "cpu", None, None)]
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                DeviceInfo(
                    properties.name,
                    "cuda",
                    index,
                    int(properties.total_memory),
                )
            )
    return devices


def gpu_memory(device: torch.device | str | None = None) -> dict[str, int] | None:
    """Report CUDA free, total, allocated, and reserved bytes; None for CPU."""
    selected = torch.device(device) if device is not None else resolve_device()
    if selected.type != "cuda" or not torch.cuda.is_available():
        return None
    index = selected.index if selected.index is not None else torch.cuda.current_device()
    with torch.cuda.device(index):
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        return {
            "free_bytes": int(free_bytes),
            "total_bytes": int(total_bytes),
            "allocated_bytes": int(torch.cuda.memory_allocated(index)),
            "reserved_bytes": int(torch.cuda.memory_reserved(index)),
        }


def device_snapshot() -> dict[str, Any]:
    """Return JSON-ready device discovery and current allocation details."""
    selected = resolve_device()
    return {
        "selected": str(selected),
        "devices": [asdict(device) for device in discover_devices()],
        "gpu_memory": gpu_memory(selected),
    }
