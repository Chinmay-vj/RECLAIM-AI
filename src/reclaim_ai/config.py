"""Typed project configuration loaded from YAML and environment variables."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG = _REPOSITORY_ROOT / "configs" / "default.yaml"


class ConfigurationError(ValueError):
    """Raised when project configuration is missing or invalid."""


@dataclass(frozen=True)
class ProjectConfig:
    project_root: Path
    workspace_root: Path | None
    logs_dir: Path
    experiments_dir: Path
    checkpoints_dir: Path
    seed: int
    device: str
    log_level: str
    log_max_bytes: int
    log_backup_count: int


def _read_yaml(path: Path) -> Mapping[str, Any]:
    try:
        import yaml
    except ModuleNotFoundError:
        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(
                f"{path} uses YAML syntax that requires PyYAML; install the "
                "declared dependency from requirements.in."
            ) from exc
    else:
        try:
            with path.open("r", encoding="utf-8") as file:
                data = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"Invalid YAML configuration in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigurationError(f"Configuration in {path} must be a mapping.")
    return data


def _path(value: object, *, name: str, root: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{name} must be a non-empty path string.")
    expanded = Path(value).expanduser()
    return (expanded if expanded.is_absolute() else root / expanded).resolve()


def _positive_int(value: object, *, name: str, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ConfigurationError(f"{name} must be an integer.")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{name} must be an integer.") from exc
    if (allow_zero and result < 0) or (not allow_zero and result <= 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ConfigurationError(f"{name} must be {qualifier}.")
    return result


def load_config(
    config_path: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
) -> ProjectConfig:
    """Load defaults and apply supported ``RECLAIM_AI_*`` environment overrides."""
    environment = os.environ if environ is None else environ
    selected_file = Path(
        config_path or environment.get("RECLAIM_AI_CONFIG", _DEFAULT_CONFIG)
    ).expanduser()
    if not selected_file.is_absolute():
        selected_file = (_REPOSITORY_ROOT / selected_file).resolve()
    if not selected_file.is_file():
        raise ConfigurationError(f"Configuration file not found: {selected_file}")

    raw = _read_yaml(selected_file)
    root_value = environment.get("RECLAIM_AI_PROJECT_ROOT", raw.get("project_root"))
    if not isinstance(root_value, str) or not root_value.strip():
        raise ConfigurationError("project_root must be a non-empty path string.")
    project_root = Path(root_value).expanduser().resolve()

    workspace_value = environment.get("RECLAIM_AI_WORKSPACE_ROOT")
    if workspace_value is None:
        workspace_value = raw.get("workspace_root")
    if workspace_value is not None and not isinstance(workspace_value, str):
        raise ConfigurationError("workspace_root must be a path string or null.")
    workspace_root = (
        None
        if workspace_value is None or not workspace_value.strip()
        else _path(workspace_value, name="workspace_root", root=project_root)
    )

    paths = raw.get("paths", {})
    logging = raw.get("logging", {})
    if not isinstance(paths, dict) or not isinstance(logging, dict):
        raise ConfigurationError("'paths' and 'logging' must be mappings.")

    def selected_path(env_key: str, key: str) -> Path:
        value = environment.get(env_key, paths.get(key))
        return _path(value, name=key, root=project_root)

    device = environment.get("RECLAIM_AI_DEVICE", raw.get("device", "auto")).lower()
    if device not in {"auto", "cpu", "cuda"}:
        raise ConfigurationError("device must be one of: auto, cpu, cuda.")
    log_level = environment.get(
        "RECLAIM_AI_LOG_LEVEL", logging.get("level", "INFO")
    ).upper()
    if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ConfigurationError(f"Unsupported log level: {log_level}")

    return ProjectConfig(
        project_root=project_root,
        workspace_root=workspace_root,
        logs_dir=selected_path("RECLAIM_AI_LOG_DIR", "logs"),
        experiments_dir=selected_path("RECLAIM_AI_EXPERIMENTS_DIR", "experiments"),
        checkpoints_dir=selected_path("RECLAIM_AI_CHECKPOINTS_DIR", "checkpoints"),
        seed=_positive_int(
            environment.get("RECLAIM_AI_SEED", raw.get("seed", 42)),
            name="seed",
            allow_zero=True,
        ),
        device=device,
        log_level=log_level,
        log_max_bytes=_positive_int(
            logging.get("max_bytes", 10_485_760), name="logging.max_bytes"
        ),
        log_backup_count=_positive_int(
            logging.get("backup_count", 5),
            name="logging.backup_count",
            allow_zero=True,
        ),
    )


def ensure_runtime_directories(config: ProjectConfig) -> None:
    """Create only the runtime output directories configured for this project."""
    for path in (config.logs_dir, config.experiments_dir, config.checkpoints_dir):
        path.mkdir(parents=True, exist_ok=True)
