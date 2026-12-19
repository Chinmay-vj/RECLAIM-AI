# Integrated demonstration

See [portable prerequisites](../phase_8_3_1/portability_report.md) before using private inputs. Run PowerShell from the repository root with the project's existing Python environment. The primary command uses the active Python environment, uses seed 42 and performs one 200,000-row replay. For a quick inspection of completed work, read the saved receipt instead.

```powershell
& (Get-Command python -CommandType Application | Select-Object -First 1).Source -u scripts/run_integrated_assessment.py --demo complete --operating-mode REVIEW --acknowledge-illustrative --iterations 200000 --seed 42
```

## Inspect without resampling

```powershell
$result = Get-Content -Raw reports/phase_8_3/integrated_assessment_results.json | ConvertFrom-Json
$result.finance
$result.statistics.profit
$result.convergence
$result.objectives | Select-Object id, direction, value, point_available, optimization_eligible
```

## Deterministic and eligibility demonstrations

```powershell
$python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
$cli = 'scripts/run_integrated_assessment.py'
$review = @('--operating-mode','REVIEW','--acknowledge-illustrative')
& $python $cli --demo scientific
& $python $cli --demo conditional --operating-mode REVIEW
& $python $cli --demo benchmark --operating-mode REVIEW
& $python $cli @review --demo point
& $python $cli @review --demo historical
& $python $cli @review --demo single
& $python $cli @review --demo multi
& $python $cli @review --demo partial
& $python $cli @review --demo unknown
& $python $cli @review --demo missing-price
& $python $cli @review --demo missing-cost
& $python $cli @review --demo readiness
```

The historical demonstration computes theoretical metal value only. The partial case uses the verified 1 g capacitor scenario. Unknown recovery rates and unavailable gold remain missing. The benchmark demonstration keeps the study boundary separate. The readiness demonstration reports objective availability without running an optimizer.

For a new export, choose a fresh filename and run the following **instead of** the primary command. Joint and complete select the same model.

```powershell
& $python $cli @review --demo joint --iterations 200000 --seed 42 --output integrated-review.json --generate-plots
```

Set RECLAIM_PLOT_PYTHON only for a separate plotting interpreter. Private local evidence, validated prior receipts and historical adapters are required for these examples. A public subset of the repository alone cannot reproduce private evidence access. No online pricing or model inference is needed.
