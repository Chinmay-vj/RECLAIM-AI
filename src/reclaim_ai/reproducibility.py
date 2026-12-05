"""Deterministic random seeding for Python, NumPy, and PyTorch."""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed supported random generators and configure deterministic backends."""
    if seed < 0:
        raise ValueError("seed must be non-negative.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic


def capture_rng_state() -> dict[str, object]:
    """Capture safe-to-serialize Python, NumPy, and PyTorch RNG state."""
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "generator": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": int(numpy_state[2]),
            "has_gaussian": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict[str, object]) -> None:
    """Restore a state produced by :func:`capture_rng_state`."""
    random.setstate(state["python"])  # type: ignore[arg-type]
    numpy_state = state["numpy"]
    if not isinstance(numpy_state, dict):
        raise ValueError("Checkpoint NumPy RNG state is invalid.")
    np.random.set_state(
        (
            str(numpy_state["generator"]),
            np.asarray(numpy_state["keys"], dtype=np.uint32),
            int(numpy_state["position"]),
            int(numpy_state["has_gaussian"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch_state = state["torch"]
    if not isinstance(torch_state, torch.Tensor):
        raise ValueError("Checkpoint PyTorch RNG state is invalid.")
    torch.set_rng_state(torch_state.cpu())
    cuda_state = state.get("cuda", [])
    if torch.cuda.is_available() and cuda_state:
        if not isinstance(cuda_state, list):
            raise ValueError("Checkpoint CUDA RNG state is invalid.")
        if len(cuda_state) != torch.cuda.device_count():
            raise ValueError("Checkpoint CUDA RNG state does not match available devices.")
        if any(not isinstance(item, torch.Tensor) for item in cuda_state):
            raise ValueError("Checkpoint CUDA RNG state contains invalid data.")
        torch.cuda.set_rng_state_all([item.cpu() for item in cuda_state])
