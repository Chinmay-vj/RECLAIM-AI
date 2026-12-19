# Phase 7 review demonstration

Run in PowerShell from the repository root with the existing offline review release and Phase 7.1 examples. The plotting helper uses the separate installed .venv interpreter with Matplotlib and Pillow. No network service is needed.

```powershell
$py = 'C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe'
$cli = 'scripts/run_material_simulation.py'
$review = @('--operating-mode','REVIEW','--acknowledge-illustrative')
& $py $cli --demo reference --operating-mode REVIEW
& $py $cli --demo illustrative @review --iterations 10000 --seed 42 --estimation-package reports/phase_7_1/examples/jung_1000g.json
& $py $cli --demo scientific
& $py $cli --demo unknown --operating-mode REVIEW
& $py $cli --demo partial --operating-mode REVIEW
& $py $cli --demo fixed @review
& $py $cli --demo extended @review
```

Use --uncertainty-config configs/phase_7_2_demo.json for explicit assumptions. Use --materials Cu for the built-in copper subset. Supply a fresh --output file or --generate-plots directory to retain results. The validation script expects the original local before.json baseline, the Phase 7.1 examples and focused JUnit tests.xml. It refreshes generated local reports and figures.

## Joint handoff

With scripts and src on PYTHONPATH, verify the serialized package against trusted groups. JSON schema validation alone cannot authorize consumption.

```python
from pathlib import Path
from run_material_simulation import reference
from reclaim_ai.estimation.monte_carlo import replay_joint
raw = Path("reports/phase_7_2/phase_8_handoff.json").read_bytes()
rows = replay_joint(raw, reference(), operating_mode="REVIEW", acknowledge_illustrative=True)
first = {key: values[0] for key, values in rows.items()}
```

Keep identical row indices for all materials and the mass basis. Never reconstruct independent marginal draws. Replay checks the estimate, assumptions, environment, joint digest, diagnostics and review eligibility. A digest establishes consistency only. Use trusted inputs and review assumptions independently. No raw draws are retained in the reports.
