# RECLAIM-AI

RECLAIM-AI is a research-oriented software foundation for studying material
recovery from electronic-waste printed circuit boards (PCBs). It is not a
validated recycling process and makes no production-performance claims.

## Research architecture (planned)

The intended research system combines:

- EfficientNet-B0 for PCB component/material classification and YOLO11s for
  object detection.
- PaddleOCR for reading component markings and datasheet identifiers.
- Hybrid retrieval-augmented generation (RAG) over curated references, with
  PostgreSQL for structured records.
- Monte Carlo uncertainty analysis and recovery-process simulation.
- Multi-objective optimization using NSGA-II and TOPSIS.
- A FastAPI backend and React user interface.

These are architectural goals, not Phase 1 model implementations or findings.
Phase 1 provides typed configuration, runtime utilities, checkpoint/progress
primitives, and a generated-data smoke test only.

## Windows setup and Phase 1 commands

The default project root is `E:\RECLAIM-AI`; the optional active/cache workspace
is `C:\RECLAIM-AI-Workspace`. The defaults live in `configs/default.yaml`.
Override paths and preferences with `RECLAIM_AI_PROJECT_ROOT`,
`RECLAIM_AI_WORKSPACE_ROOT`, `RECLAIM_AI_LOG_DIR`,
`RECLAIM_AI_EXPERIMENTS_DIR`, `RECLAIM_AI_CHECKPOINTS_DIR`,
`RECLAIM_AI_DEVICE`, `RECLAIM_AI_SEED`, and `RECLAIM_AI_LOG_LEVEL`.
Environment values take precedence over YAML settings. Copy `.env.example` to
`.env` for reference; values are not automatically loaded from that file.

The commands below use the specified Python 3.11 virtual environment and do not
install dependencies:

```powershell
Set-Location E:\RECLAIM-AI
$python = 'C:\RECLAIM-AI-Workspace\.venv\Scripts\python.exe'
& $python --version
& $python -m pip check
& $python -m unittest discover -v
& $python -m scripts.synthetic_smoke --device auto
& $python -m scripts.environment_snapshot
```

Use `--device cpu` or `--device cuda` to select the smoke-test device explicitly.
The smoke test creates only 16 synthetic feature vectors, runs two epochs with
two batches each, verifies that an optimizer update occurred, writes and reloads
resumable checkpoints, emits flushed progress logs, and saves
`experiments/synthetic_smoke_results.json`. Runtime logs are written to
`logs/reclaim_ai.log`; checkpoints are written below `models/checkpoints/`.
Generated logs, checkpoints, experiment outputs, datasets, and reports are
ignored by Git.

For general human-authored YAML syntax, install the pinned PyYAML dependency
from `requirements.in` only when authorized. The checked-in default is
JSON-compatible YAML so configuration and tests work in a minimal environment
without PyYAML. PyTorch is managed separately because the appropriate wheel
depends on the Python, CUDA, and driver combination; the verified environment
for this foundation was Python 3.11.9 with torch 2.11.0+cu128 and an RTX 3080.
No datasets, model weights, or production models are downloaded.

## Security and research limitations

This foundation does not authenticate users, authorize access, encrypt stored
data, or provide a production API. Keep credentials and private data out of
the repository; `.env` and common secret files are ignored. Model checkpoints
use PyTorch serialization and should be treated as trusted local files. The
smoke test validates execution plumbing only: its generated tensors, losses,
and metrics are not observations about real PCB materials or recycling
performance. Any future scientific result requires documented methods,
appropriate data provenance, validation, and uncertainty reporting.
