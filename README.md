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

## Phase 2.3: dataset discovery and audit

The read-only audit entry point discovers nested paths from
`configs/dataset_audit.yaml`; edit those roots or set
`RECLAIM_AI_DATASET_<DATASET_ID>` environment overrides when data is stored
elsewhere. The default worker count is two, intentionally bounded for the E:
HDD while allowing image decode and I/O to overlap. Image metadata, SHA-256,
and DCT perceptual hashes are cached in
`C:\RECLAIM-AI-Workspace\preprocessing_cache\dataset_audit\`; use
`--force-refresh` to recalculate image inspections.

```powershell
$python = 'C:\RECLAIM-AI-Workspace\.venv\Scripts\python.exe'
$env:PYTHONPATH = 'src'
& $python -u -m unittest discover -v
& $python -u -m scripts.audit_datasets --dry-run
& $python -u -m scripts.audit_datasets --dataset pcb_component_hr --workers 2
& $python -u -m scripts.audit_datasets --workers 2
# Reinspect all files instead of reusing the SSD cache:
& $python -m scripts.audit_datasets --workers 2 --force-refresh
```

Use `--dataset` more than once to select multiple datasets. The audit never
changes raw files, finalizes class mappings or train/validation splits,
converts PCB DSLR annotations, downloads data, or trains models. Perceptual
hash matches are candidates only; only SHA-256 matches are exact duplicates.
ElectroCom61 is inactive because its download contains no images or annotation
files. PCB DSLR rows are inspected without conversion. Curated source metadata
links the authors' parser and records the local rendering verification required
before conversion.

Reports are written under `datasets/metadata/` and `reports/dataset_audit/`.
Generated manifests, reports, contact sheets, archives, caches, and raw data
are ignored by Git. The hand-curated `datasets/metadata/curated_sources.yaml`
records source links, licence terms, and unresolved provenance.

## Phase 2.4 class mapping

Run the mapping against the existing Phase 2.3 reports and manifest.

```powershell
& $python -u -m scripts.map_dataset_classes
```

The taxonomy is in `configs/taxonomies.yaml`. The candidate inventory,
mapping records, material search terms, and class contact sheets are written
to `reports/phase_2_4/`. Candidate counts are before deduplication.

## Phase 2.5 dataset cleaning

Run the cleaner after the audit and class mapping are available.

```powershell
& $python -u -m scripts.clean_datasets --workers 2
```

Use `--dry-run` to reconcile inputs, `--dataset` to scope reports, or
`--force-refresh` to refresh secondary pixel evidence. The cleaner reuses
audited fingerprints and writes cleaned manifests, derived detection labels,
and review reports. Phase 2.4 classification contact sheets remain in
`reports/phase_2_4/contact_sheets/`.

## Phase 2.6 provisional splits

```powershell
& $python -u -m scripts.split_datasets --dry-run
& $python -u -m scripts.split_datasets
```

The splitter reuses the cleaned manifests and relationship evidence.
Set the seed and target ratios in `configs/dataset_splitting.yaml` or pass
`--seed` and `--ratios`. Use `--dataset` to export a subset of the global
assignment. Versioned manifests are written under `datasets/metadata/`
and reports under `reports/phase_2_6/`. Readiness remains provisional.

## Scientific discovery and open-access retrieval

From the repository root in PowerShell, use the existing Python 3.11 environment.
Install the discovery dependencies if needed and run the bounded smoke test.

```powershell
$python = 'C:\RECLAIM-AI-Workspace\.venv\Scripts\python.exe'
& $python -m pip install 'requests>=2.34.2,<3' 'urllib3>=2.8,<3' 'pypdf>=6,<7'
& $python scripts/discover_scientific_sources.py --smoke-test --resume
```

Smoke mode caps the run at three queries, five results per search provider per
query, three candidate download attempts and 30 MiB of document data. Running
the script without arguments shows help. Use `--dry-run` to preview discovery
without document downloads or inventory writes, or `--skip-download` to write
metadata inventories while skipping network document retrieval. Use `--offline`
for a cache-only run with zero network calls, including Ollama. Combine it with
`--dry-run` to preserve existing inventories. `--skip-llm` uses deterministic
queries. `--refresh-cache` refreshes metadata and queries while reusing
checksum-verified local files. `--resume` removes orphan partial downloads and
restarts incomplete transfers from byte zero.

```powershell
& $python scripts/discover_scientific_sources.py --smoke-test --offline --dry-run
& $python scripts/discover_scientific_sources.py --smoke-test --skip-download --providers openalex crossref europe_pmc
```

Set `SCIENTIFIC_CONTACT_EMAIL` in the process environment to enable Unpaywall
and identify Crossref requests. `OPENALEX_API_KEY` and
`SEMANTIC_SCHOLAR_API_KEY` are optional free-tier credentials. The script reads
process environment variables directly. The Ollama model is checked locally,
query generation falls back deterministically on failure, and the default
configuration requests immediate model unload after generation.

Configure paths, provider settings, ranking weights and budgets in
`configs/scientific_discovery.yaml` or pass `--config` for an alternate file.
The cache lives under the configured workspace's
`preprocessing_cache/scientific_discovery/`. Inventories are written under
`knowledge_base/metadata/` and validated papers under
`knowledge_base/research_papers/`. Preserve the source license and version for
each document. Numerical evidence stays pending until the source contents are
independently checked. See the [phase report](reports/phase_2_7_batch_1/report.md)
for live integration results and retrieval coverage.

## Scientific evidence extraction

The evidence CLI reads the discovery inventory and checks each listed PDF's
SHA-256 before parsing it with PyMuPDF. It sends short page excerpts to the
local Ollama model and checks the returned candidate values, units and source
anchors. Ambiguous tables, measurement bases and secondary-source claims go
to the review queue. Records that pass the automated checks still require
independent scientific review.

```powershell
$python = 'C:\RECLAIM-AI-Workspace\.venv\Scripts\python.exe'
& $python -m pip install 'PyMuPDF>=1.26,<2' 'pypdf>=6,<7'
& $python scripts/extract_scientific_evidence.py --max-pdfs 1 --max-declarations 3 --max-calls 3
& $python scripts/extract_scientific_evidence.py --max-pdfs 1 --max-calls 3 --skip-manufacturer --offline --dry-run
```

Adjust the exact Nexperia part numbers and official declaration URLs in
`configs/scientific_evidence.yaml`. The CLI caps any run at five PDFs, five
declarations and 20 chat attempts. `--skip-manufacturer` limits the run to
existing papers. `--skip-llm` permits cache reuse and local parsing.
`--offline` disables Ollama and manufacturer network requests.
`--dry-run` preserves the current inventories.

Evidence and review files live under `knowledge_base/composition_data/` and
`knowledge_base/metadata/`. The SSD workspace holds the separate evidence
SQLite cache. Manufacturer observations apply to the declared part and
material. See the [Batch 2 report](reports/phase_2_7_batch_2/report.md) for
coverage and validation results.

## Persistent scientific inventory

Build the SQLite evidence inventory and preliminary evaluation offline from
the available discovery PDFs and Batch 2 evidence. The final report identifies
the primary table recipe, available measurements and evidence that still
requires review.

```powershell
$python = 'C:\RECLAIM-AI-Workspace\.venv\Scripts\python.exe'
& $python scripts/scientific_knowledge.py build
& $python scripts/scientific_knowledge.py query --metal Cu --basis bare_substrate --status validation_passed
```

Query filters include `--component`, `--part`, `--pcb-type`, `--basis`,
`--publication` (DOI or source ID), and `--status`. To add a legally obtained
Nexperia declaration, pass the original HTML, exact part number, official
declaration URL and a description of how it was obtained.

```powershell
& $python scripts/scientific_knowledge.py import-declaration 'C:\path\to\saved-declaration.html' --part BCP56-10-Q --url 'https://www.nexperia.com/chemical-content/BCP56-10-Q.html' --provenance 'Manufacturer declaration saved with permission'
```

For bounded DOI collection, use `scripts/collect_scientific_leads.py`. An
optional `--locations configs/scientific_lead_locations.yaml` supplies documented
open-access alternatives. See the [Phase 2.7 final report](reports/phase_2_7_final/report.md)
for collection outcomes and the preliminary reference set.

## Recovery, economic and environmental evidence

Build the Phase 2.8 SQLite inventory and CSV exports from the local scientific
documents and USGS price references. The build runs offline and checks each
PDF against its recorded SHA-256. Use `--read-cache` for a read-only SSD cache
replay. The first build can populate the existing SSD evidence cache.

```powershell
$python = 'C:\RECLAIM-AI-Workspace\.venv\Scripts\python.exe'
& $python scripts/prepare_recovery_data.py build --read-cache
& $python scripts/prepare_recovery_data.py query --domain recovery --target-metal Cu --validation-status validation_passed
& $python scripts/prepare_recovery_data.py query --assumptions
```

Use `fetch-references` to download the explicitly configured USGS reports if
they are absent. Edit `configs/recovery_data.yaml` for taxonomy and optional
software-test assumptions, and `configs/recovery_observations.yaml` for
page-specific source locators. Assumptions stay in a separate SQLite table and
JSON export. The coverage matrix screens complete-route comparisons by
process stage, feedstock, scale, currency period, functional unit and system
boundary. See the [Phase 2.8 report](reports/phase_2_8/report.md) for actual
coverage and readiness.

## Final dataset integrity and training readiness

Run the Phase 2.9 verifier from the repository root. It checks the existing
split manifests, audit cache, raw and derived label consistency, leakage
relationships, scientific inventories and CUDA environment. It writes
`training_readiness.json` and `dataset_freeze.json` without running production
training or rebuilding the splits.

```powershell
$python = 'C:\RECLAIM-AI-Workspace\.venv\Scripts\python.exe'
& $python scripts/verify_training_readiness.py
```

Use `--max-image-rechecks 0` for a cache-only image check. The default allows
up to 32 individual image cache misses to be inspected. See the
[Phase 2.9 report](reports/phase_2_9/report.md) for separate model decisions,
license conditions, and the external evaluation and scientific gaps.

## EfficientNet-B0 synthetic GPU preflight

This bounded smoke test uses generated images and the SSD cache. It profiles
initialization, exercises CUDA mixed precision, and writes atomic best and
last checkpoints. A fresh run name isolates the artifacts from prior runs.

```powershell
$python = 'C:\RECLAIM-AI-Workspace\.venv\Scripts\python.exe'
$run = 'efficientnet-smoke-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $python scripts/train_efficientnet_b0.py --synthetic --device cuda --run-name $run --epochs 1
if ($LASTEXITCODE -eq 0) {
    & $python scripts/train_efficientnet_b0.py --synthetic --device cuda --run-name $run --epochs 2 --resume
}
```

The synthetic defaults live in `configs/efficientnet_b0.yaml`. Checkpoint,
metric and benchmark files are written under
`models/checkpoints/efficientnet_b0/<run-name>/`. Real cache preparation
requires matching Phase 2.9 freeze and readiness decisions of `READY` and
verified manifest checksums. The current `CONDITIONAL` decision keeps that
path closed. See the [Phase 3 Batch 1 report](reports/phase_3_batch_1/report.md)
for measured GPU results.

## EfficientNet-B0 approved real-data training

Real training remains blocked until dataset rights and provenance are resolved
and both Phase 2.9 readiness decisions are changed to `READY`. Do not edit or
bypass that gate to begin training. Once approval is recorded, prepare the
snapshot-specific SSD cache, then launch or resume the same named run:

```powershell
Set-Location 'E:\RECLAIM-AI'
$python = 'C:\RECLAIM-AI-Workspace\.venv\Scripts\python.exe'
& $python scripts/train_efficientnet_b0.py --prepare-real

$run = 'efficientnet-real-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $python scripts/train_efficientnet_b0.py --train-real --run-name $run --device cuda --epochs 50

# After interruption, use the original run name and total epoch target:
& $python scripts/train_efficientnet_b0.py --train-real --run-name $run --device cuda --epochs 50 --resume
```

The production config uses ImageNet EfficientNet-B0 weights, 224-pixel inputs,
four classes, AdamW with separate backbone/classifier learning rates, balanced
training-derived class weights, cosine annealing, validation macro F1
checkpoint selection, CUDA AMP, and early stopping after 10 stale epochs
(maximum 50 epochs). Test examples are evaluated only after training against
the selected best checkpoint. The staged RTX 3080 synthetic 224-pixel benchmark
selected batch size 64 and two workers, with approximately 869 training
images/s, 1,885 validation images/s, zero AMP skips, and 2.8 GiB allocated
(3.2 GiB reserved; 5.1 GiB device use peak). The estimate for 11,166 training
and 2,381 validation images over 50 epochs is about 17.5 minutes, including
measured per-epoch worker startup; it excludes weight-download and SSD-cache
preparation time. Full measurements are saved at
`models/checkpoints/efficientnet_b0/performance_v1/benchmark.json`.

## YOLO11s component detection

Phase 4 locks `reclaim-yolo11s-640-v1` at 640 px and confidence 0.31 for
internal noncommercial academic use. The detector supports PyTorch on CPU and
CUDA, ONNX on CPU, batch inference, annotated images and padded crops for future
OCR. See the [Phase 4 evaluation](reports/phase_4_6/report.md) and
[detector usage](models/detection/reclaim-yolo11s-640-v1/README.md).

## Security and research limitations

This foundation does not authenticate users, authorize access, encrypt stored
data, or provide a production API. Keep credentials and private data out of
the repository; `.env` and common secret files are ignored. Model checkpoints
use PyTorch serialization and should be treated as trusted local files. The
smoke test validates execution plumbing only: its generated tensors, losses,
and metrics are not observations about real PCB materials or recycling
performance. Any future scientific result requires documented methods,
appropriate data provenance, validation, and uncertainty reporting.
