# Phase 8 publication portability

The Phase 8.3 candidate list is historical. All seven previously omitted files are included here. Four plot launchers and the integrated command now use the running interpreter. Three guides use the active environment. The coverage loader requires an explicit baseline. The extension and validation scripts recognize only the exact documented source and guide replacements in scripts/phase8_portable_pins.py. Historical acceptance records remain unchanged.

## Public checks

From the checkout root use an active Python environment with the project dependencies including NumPy, Pydantic v2 and pytest. For example, run these commands in PowerShell.

```powershell
python scripts/run_integrated_assessment.py --help
python -m pytest -q tests/test_phase_8_portability.py
```

The public package includes the Phase 8 schemas, demo configurations, commands and implementations. The committed estimation and simulation modules and Phase 7 demo configuration are required. Plotting needs Matplotlib and Pillow. If installed separately, set RECLAIM_PLOT_PYTHON to the interpreter file. Both environment paths accept absolute paths or paths relative to the repository root.

## Restricted execution

Public startup and synthetic arithmetic do not authenticate evidence. For scientific workflows provision the authorized original release files at their original repository-relative locations. Keep their exact bytes, including line endings. A normalized checkout alone may not match private historical pins.

* Restore the complete fingerprinted bundle listed in reports/phase_6_6/release_manifest.json, including the Phase 5.4 interfaces, frozen configurations, change log, build receipts and example packages. Supply reports/phase_6_4_1/corrected_evidence.jsonl, reports/phase_6_6/database_integrity.json and the Phase 6.5 partial example.
* Set RECLAIM_EVIDENCE_DB to the authorized original Phase 6.1 SQLite file for coverage and economic evidence reconstruction. It is opened read-only. A path alone cannot establish trust.
* Supply the Phase 7.1 examples and Phase 7.2 handoff, Phase 8.1 baseline, convergence and handoff records, Phase 8.1.1 updated handoff and Phase 8.2 assessment handoff. Historical validation and private regression tests also require their complete archived fingerprint manifests, referenced outputs and original acceptance receipts. References to local reports and plots in earlier guides describe those private runs.

Missing prerequisites stop dependent workflows. Do not create substitute records or disable checks. Pricing remains historical. Illustrative REVIEW requires acknowledgment and confers no scientific or production authorization. This correction adds no optimization or production activation.
