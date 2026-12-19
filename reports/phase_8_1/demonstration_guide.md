# Phase 8.1 offline demonstrations

See [portable prerequisites](../phase_8_3_1/portability_report.md) before using private inputs. Run PowerShell from the repository root. The first command uses the default scientific gate. The literature example returns a structured block because no matching evidence exists.

```powershell
$python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
$cli = 'scripts/run_material_recovery.py'
$review = @('--operating-mode','REVIEW','--acknowledge-illustrative')
& $python $cli --demo scientific
& $python $cli @review --demo single
& $python $cli @review --demo multi
& $python $cli @review --demo multi-fixed
& $python $cli @review --demo fixed
& $python $cli @review --demo efficiency
& $python $cli @review --demo joint --iterations 10000 --seed 42
& $python $cli @review --demo partial
& $python $cli @review --demo unknown
& $python $cli --operating-mode REVIEW --demo literature
& $python $cli --operating-mode REVIEW --demo grade
& $python $cli @review --demo zero
& $python $cli @review --demo complete
```

Single and multi-fixed use point inputs. Multi and fixed propagate Phase 7 draws with fixed recovery. Efficiency fixes contained masses and varies rates. Joint varies both.

## Verify stored inputs and export

Use a fresh output filename. Figures use the adjacent .figures directory. Set RECLAIM_PLOT_PYTHON only for a separate plotting interpreter.

```powershell
& $python $cli @review --demo joint --estimation-package reports/phase_7_1/examples/jung_1000g.json --simulation-package reports/phase_7_2/phase_8_handoff.json --output recovery-review.json --generate-plots
$config = Get-Content -Raw configs/phase_8_1_demo.json | ConvertFrom-Json
$config.single | ConvertTo-Json -Depth 12 | Out-File -Encoding ascii -NoClobber teaching-route.json
& $python $cli @review --demo joint --route-config teaching-route.json
```

Custom routes use one object matching process_route_schema.json. Use explicit incoming_stage_metal rates and a single linear chain starting at feed. A triangular_fraction triple always uses fractions. Omit a rate to preserve missingness. Use a numeric zero only for a deliberate zero control. The CLI binds to Jung or the partial capacitor fixture. The Python recover function accepts verified Phase 7 groups for a single compatible input group.

## Replay the handoff

The handoff contains a fingerprinted Phase 7 receipt. Recompute against trusted groups before accessing arrays. Never use marginal percentiles to recreate rows. The following command prints only converged recovered totals.

```powershell
& $python -c "import sys,pathlib; sys.path.insert(0,'scripts'); from run_material_recovery import reference; from reclaim_ai.recovery.engine import replay; a=replay(pathlib.Path('reports/phase_8_1/phase_8_2_handoff.json').read_bytes(),reference(),operating_mode='REVIEW',acknowledge_illustrative=True); print(a['tracked_recovered'].mean())"
```

For a fresh validation bundle, choose an unused output directory. This includes the combined focused regression.

```powershell
& $python -u scripts/validate_phase_8_1.py --output reports/phase_8_1_repeat
```
