"""Explicit, isolated Phase 9 regression subsets. No arbitrary pytest arguments."""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = ('tests/test_foundation.py::SyntheticSmokeTests::test_two_epoch_training_checkpoint_resume_and_result_file', 'tests/test_efficientnet_training.py::EfficientNetTrainingTests::test_real_training_pipeline_uses_frozen_settings_and_resumes_with_validation_f1')
COMPARISON = "tests/test_comparison96.py"
CONSOLIDATION = "tests/test_consolidation96c.py"
PORTABLE = ("tests/portable_phase9.py", COMPARISON+"::TestComparison::test_orientation",
            COMPARISON+"::TestComparison::test_supersession")
GATES = ("tests/test_yolo11s_production.py::test_pending_policy_precedes_manifest_and_weight_access",
         "tests/test_yolo11s_training.py::test_real_gate_stops_before_inventory_or_run_creation")
GROUPS = {"portable": PORTABLE, "gates": GATES,
          "evidence": (COMPARISON, CONSOLIDATION),
          "replay": ("tests/test_phase_9_6c_r1.py", *GATES)}

def selection(mode):
    nodes = GROUPS[mode]
    if not nodes or any(n.split("::")[0] in {e.split("::")[0] for e in EXCLUDED} for n in nodes):
        raise ValueError("Unsafe selection")
    return ["--deselect="+n for n in EXCLUDED] + list(nodes)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=GROUPS, default="portable", nargs="?")
    parser.add_argument("--authenticated-inputs", action="store_true")
    args = parser.parse_args()
    if args.mode != "portable" and not args.authenticated_inputs:
        parser.error("Verify external evidence before controlled execution")
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS="",
               PYTEST_PLUGINS="", PYTHONPATH=os.pathsep.join(map(str,(ROOT,ROOT/"src",ROOT/"scripts"))),
               YOLO_OFFLINE="true", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-B", "-u", "-m", "pytest", "-v", "-p", "no:cacheprovider"]
    if args.mode in ("gates", "replay"):
        cmd.extend(["-p", "scripts.overlay_phase_9_6c_r1"])
        if args.mode == "gates":
            cmd.append("--phase9-checkout")
    with tempfile.TemporaryDirectory() as folder:
        for key in ("TEMP","TMP","TMPDIR","YOLO_CONFIG_DIR","MPLCONFIGDIR","TORCH_HOME","XDG_CACHE_HOME"):
            env[key] = folder
        subprocess.run(cmd+selection(args.mode), cwd=ROOT, env=env, check=True)

if __name__ == "__main__":
    main()
