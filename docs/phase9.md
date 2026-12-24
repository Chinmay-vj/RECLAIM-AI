# Phase 9 | Illustrative recovery decisions

## Installation
Run from the repository root with Python 3.11 (observed with both environments).
The .in files pin observed direct versions. They are not clean-install locks.
Use an isolated environment. In Windows PowerShell use
`python -m venv .venv` then `& ./.venv/Scripts/Activate.ps1`.
On POSIX use `python3 -m venv .venv` and `. .venv/bin/activate`.

    python -m pip install -r requirements-phase9-core.in -r requirements-phase9-numerical.in -r requirements-phase9-test.in
    python -B -u scripts/regression_phase_9_6c.py

For upstream project services also consult requirements.in. Keep requirements-rag.in
in its own environment (CUDA-specific torch pin). For figures install
`python -m pip install -r requirements-phase9-plot.in` in the numerical environment
or a second interpreter with core and numerical packages. For NVIDIA monitoring add
requirements-phase9-gpu.in (nvidia-ml-py provides pynvml, requires driver for monitoring).
For controlled vision tests install the base project dependencies, then matching torch
and torchvision wheels for Python 3.11 from an approved wheel directory, for example
`python -m pip install --no-index --find-links wheels torch==2.11.0 torchvision==0.26.0`.
Use a directory containing only the chosen CPU builds or compatible CUDA builds
(observed cu128, verify driver separately), then install
`python -m pip install -r requirements-phase9-vision.in`.
Missing modules usually indicate the wrong environment. Check with
`python -m pip show scipy pydantic pytest jsonschema` and `python -m pip check`.
CPU vision, other OSes and new installs remain unverified.

## Inputs, architecture and outputs
| Stage | Required inputs | Output and interpretation |
|---|---|---|
|9.1 and 9.2|Phase 8 handoff, authenticated evidence DB and prerequisite reports|Pydantic controls, response model, objectives and feasibility|
|9.3A/B|Frozen bounds, targets, seeds and budgets|Grid and scrambled Sobol baselines, evolutionary fronts and fixed-reference comparisons|
|9.4A/B/C|Prior fronts, assumptions and frozen sample banks|Uncertainty propagation, robust search and independent finalist checks|
|9.5|Validated eligible alternatives and preferences|TOPSIS closeness, preference sensitivity and rank reversal checks|
|9.6A/B|Matched records, receipts, comparison protocol|Statistical comparisons and validation tables. B11 calls a plotting interpreter|
|9.6C/R1|Original manifests, test logs, controlled readiness and approval evidence, backups|Consolidation and corrective provenance, proposed integration contracts|

The nine configs/phase_9_*_demo.json files describe pinned stages, not a complete
evidence bundle. Inspect configs/phase_9_1_demo.json before an authorized demonstration.

    python -B -u scripts/run_optimization_baseline.py --operating-mode REVIEW --acknowledge-illustrative --demo baseline

This example requires the private inputs. Keep seeds, evaluation budgets and
sample partitions fixed. Compare only matched targets. Do not promote diagnostics
to primary evidence or relax eligibility when no alternative survives.
Illustrative REVIEW does not establish real process performance, industrial safety,
global optimality or empirical calibration. SCIENTIFIC fails closed. Future Phase 10
consumers must validate request and response schemas, propagate scope, warnings
and provenance, and preserve abstention and error responses. No integration runs here.

## External resources
Set RECLAIM_WORKSPACE to an existing external directory and RECLAIM_EVIDENCE_DB
to the authorized database file. For example in PowerShell
`$env:RECLAIM_WORKSPACE=(Resolve-Path ../workspace).Path` and
`$env:RECLAIM_PLOT_PYTHON=(Get-Command python).Source`.
On POSIX use `export RECLAIM_WORKSPACE="$(cd ../workspace && pwd)"`
and `export RECLAIM_PLOT_PYTHON="$(command -v python)"`.
Plotting defaults to the active interpreter. Closure, consolidation, 6A/6B
finalizers and the 6B plot script accept --workspace and --plot-python overrides.
The 6A PowerShell verifier discovers its root or accepts -RepositoryRoot.
Closure inventories expect .venv, .venv-rag and for consolidation .venv-ocr
under the workspace plus checkpoint_backups and archived receipts.
Do not create empty substitutes. Resolve missing inputs through the evidence custodian.

## Regression boundaries
Use only the runner above by default. It launches an isolated pytest process.
Do not use bare pytest, old broad runners or validation.tests().
After independently authenticating the required external records in an isolated
copy, select one command per process. The flag acknowledges that prerequisite.
It does not grant approval or verify the archive.

    python -B -u scripts/regression_phase_9_6c.py gates --authenticated-inputs
    python -B -u scripts/regression_phase_9_6c.py evidence --authenticated-inputs
    python -B -u scripts/regression_phase_9_6c.py replay --authenticated-inputs

Gates selects exactly two vision nodes with the R1 overlay and explicit checkout
policy. Evidence selects comparison and genuine consolidation tests in the
numerical environment. Replay adds R1 evidence checks to the two gate tests,
requires original mixed bytes, preservation records and accessible backup paths.
Keep Ultralytics isolated from Pillow-sensitive suites. Never combine these partitions.
Both vision modes require authorized configuration and historical readiness files.
The overlay checks path, digest and signature before replacing only the two
registered fixtures. Production authorization remains in force.
The versioned scripts/phase9_identity.py pins original, LF and CRLF representations.
No fresh clone establishes byte-exact historical recovery.
Exact path rules in .gitattributes apply only to new release files.

Training requires independent authorization and a dedicated environment.
No runner mode invokes either excluded node. For identification only, the
separate training commands are python -m pytest followed by one literal node below.

    tests/test_foundation.py::SyntheticSmokeTests::test_two_epoch_training_checkpoint_resume_and_result_file
    tests/test_efficientnet_training.py::EfficientNetTrainingTests::test_real_training_pipeline_uses_frozen_settings_and_resumes_with_validation_f1

These subsets do not reproduce the full historical regression. Preserve original
sources, backups and detached hashes separately. Verify manifests before recovery,
retain failed attempts and resume only a verified prefix in the authenticated
archive. Transformed sources cannot satisfy historical closure pins. C13 generation
requires the archived runner. Never overwrite historical outputs or update pins
to accommodate this candidate.
