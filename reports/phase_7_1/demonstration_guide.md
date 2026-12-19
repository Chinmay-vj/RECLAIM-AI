# Phase 7.1 demonstration

Use PowerShell from E:\RECLAIM-AI with the existing .venv-rag environment and the frozen local Phase 6 artifacts. No database service, GPU or inference process is required. The commands print JSON. Add --output followed by a new file path to save a result without replacing an existing file.

```powershell
$py = 'C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe'
# Conditional 1000 g whole-PCB literature example
& $py -u scripts/run_material_estimation.py --operating-mode REVIEW --demo jung

# Default Scientific Mode, blocked
& $py -u scripts/run_material_estimation.py --demo jung

# Partial capacitor coverage with Au unavailable
& $py -u scripts/run_material_estimation.py --operating-mode REVIEW --demo partial

# Missing physical input, blocked
& $py -u scripts/run_material_estimation.py --operating-mode REVIEW --demo missing

# Explicit synthetic component example
& $py -u scripts/run_material_estimation.py --operating-mode REVIEW --demo illustrative --acknowledge-illustrative

# Unsupported connector estimate from held pin evidence
& $py -u scripts/run_material_estimation.py --operating-mode REVIEW --demo unsupported

# Existing Phase 6 package and inventory with a separate physical input
& $py -u scripts/run_material_estimation.py --operating-mode REVIEW --evidence-package reports/phase_6_5/example_packages/conditional.json --inventory reports/phase_5_4/phase_6_validation_example.json --mass 1 --mass-unit kg --mass-provenance hypothetical --mass-source 'Hypothetical 1 kg input' --basis whole_board --materials Cu Au Ag
```

Read status and scenario_type first. Check balance.incomplete_materials and the reasons for each group. A null means unknown or blocked. Display values are separate from the unrounded Decimal strings in contained_g. Source IDs, assumptions and uncertainty are nested inside the group trace. Use the [six saved examples](examples/) for comparison.

## Python API

With src on the Python path, pass a Phase 6 Package, serialized JSON or decoded inner object. Supply the original inventory whenever the package references one.

```python
from pathlib import Path
import json
from reclaim_ai.estimation import Mass, estimate, Handoff

package = Path("reports/phase_6_5/example_packages/conditional.json").read_bytes()
inv = json.loads(Path("reports/phase_5_4/phase_6_validation_example.json").read_text(encoding="utf-8-sig"))
mass = Mass(value="1000", unit="g", basis="whole_board",
            provenance="hypothetical", source="Academic demonstration")
result = estimate(package, mass, inventory=inv, materials=["Cu", "Au", "Ag"],
                  operating_mode="REVIEW")
handoff = Handoff.from_estimate(result)
```

Use estimate_groups with Group(group_id, members, package, mass, inventory), a disjointness_reference and optional sample_total. Members are tuples of unique physical IDs. A counted mass is per item and requires count_origin and count_reference. Use a named component population matching the package. Never derive the count or weight from unverified detector output. For illustrative packages supply acknowledge_illustrative=True and a mass with illustrative provenance. An optional illustrative_uncertainty note cannot authorize simulation.

## Reproduce focused checks

```powershell
& C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe -u -m pytest -q tests/test_material_estimation.py --tb=short --junitxml=reports/phase_7_1/tests.xml
& C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe -u scripts/validate_phase_7_1.py
```

The validation script regenerates only Phase 7.1 receipts. The frozen release, its offline sources and its inventory must match. If validation fails, inspect the mismatch and do not rewrite the Phase 6 manifest.
