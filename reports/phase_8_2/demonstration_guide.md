# Phase 8.2 PowerShell guide

See [portable prerequisites](../phase_8_3_1/portability_report.md) before using private inputs. Run from the repository root. All scenarios use the same offline CLI. Scientific mode blocks synthetic recovery by default. Review calculations require explicit acknowledgement because they inherit illustrative inputs.

```powershell
$python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
$cli = 'scripts/run_economic_analysis.py'
$review = @('--operating-mode','REVIEW','--acknowledge-illustrative')
& $python $cli --demo scientific
& $python $cli @review --demo historical --historical-price-set arduino-2023-EUR
& $python $cli @review --demo compare
& $python $cli @review --demo expenses
& $python $cli @review --demo profit
& $python $cli @review --demo high
& $python $cli @review --demo break-even
& $python $cli @review --demo missing
& $python $cli @review --demo partial
& $python $cli @review --demo currency
& $python $cli @review --demo duplicate
& $python $cli @review --demo zero
& $python $cli @review --demo energy
& $python $cli @review --demo carbon
& $python $cli @review --demo water
& $python $cli @review --demo waste
```

Historical returns theoretical metal value without commercial terms. Compare reports the lack of a second compatible set. Expenses and profit show the same illustrative commercial boundary. High sets processing to €60/kg. Partial omits the Ag quotation as a missing-data control. Water and waste report unavailable indicators. Currency and duplicate are expected rejection controls.

## Joint analysis

Choose one command per desired analysis. Joint includes valuation and profitability in one replay. Joint-value omits commercial terms. Use fresh output filenames and plot directories. The stored replay requires the exact 100,000-draw seed-42 configuration.

```powershell
$receipt = 'reports/phase_8_1_1/phase_8_2_updated_handoff.json'
& $python $cli @review --demo joint-value --recovery-package $receipt
& $python $cli @review --demo joint --iterations 100000 --seed 42 --recovery-package $receipt --historical-price-set arduino-2023-EUR --output economic-review.json --generate-plots
```

The second command writes economic-review.json and economic-review.figures. Set RECLAIM_PLOT_PYTHON only for a separate plotting interpreter. No provider credentials or online price inputs are needed.

## Handoff replay

A consumer can verify the saved receipt and retrieve selected eligible arrays with the same joint indices. The following command performs one full replay.

```powershell
& $python -c "import sys,pathlib; sys.path.insert(0,'scripts'); from run_economic_analysis import replay_outputs; p=pathlib.Path('reports/phase_8_2/phase_8_3_handoff.json'); a=replay_outputs(p.read_bytes(),['gross','profit'],operating_mode='REVIEW',acknowledge_illustrative=True); print({k:float(x.mean()) for k,x in a.items()})"
```

## Repeat acceptance in a fresh directory

The first command verifies historical files, reads the pinned complete corpus and performs one joint analysis. The second checks its saved hashes, renders figures and runs the combined regression. Neither should be pointed at the completed results directory.

```powershell
$run = 'reports/phase_8_2_repeat'
& $python -u scripts/validate_phase_8_2.py analyse --output $run
& $python -u scripts/validate_phase_8_2.py accept --output $run
```
