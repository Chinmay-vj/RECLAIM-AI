"""Focused checks for scoped Phase 4.4 approval and finalized production inputs."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from reclaim_ai.academic_use import APPROVAL_RECORD, academic_use_decision, require_academic_use
from reclaim_ai.config import load_config
from reclaim_ai.detection_data import load_config_file, load_inventory, read_json
from reclaim_ai import yolo11s_training as training

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def approval_fixture(tmp_path):
    scope = "internal_academic_detection"
    settings = {"snapshot_id": "frozen", "authorization_scope": scope}
    freeze = {"split_version": "frozen", "snapshot_version": "freeze1"}
    receipt = {"identity": {"split_version": "frozen", "upstream_revision": "revision1"}}
    path = tmp_path / APPROVAL_RECORD
    evidence = path.parent / "approval_evidence/decision.txt"
    evidence.parent.mkdir(parents=True)
    evidence.write_bytes(b"Test-only mock institutional decision.")
    record = {
        "schema_version": 2, "status": "APPROVED", "scope": scope, "snapshot_id": "frozen",
        "freeze_version": "freeze1", "upstream_revision": "revision1",
        "approval": {"approver_name": "Test Approver", "approver_role": "PROJECT_OWNER",
                     "institution": "Test institution", "approved_on": "2020-01-01",
                     "research_purpose": "Internal noncommercial PCB object detection",
                     "allowed_operations": ["stage", "train", "evaluate"],
                     "acknowledges_unverified_rights": True, "institutional_requirement": "NOT_REQUIRED", "institutional_approval": None, "license_review": "NO_KNOWN_PROHIBITION",
                     "evidence_path": evidence.relative_to(tmp_path).as_posix(),
                     "evidence_sha256": sha256(evidence.read_bytes()).hexdigest()},
    }
    return (lambda: academic_use_decision(tmp_path, settings, freeze, receipt)), path, record


def test_approval_accepts_project_risk_without_copyright_clearance(approval_fixture):
    evaluate, path, record = approval_fixture
    pending = evaluate()
    assert pending["status"] == "PENDING"
    with pytest.raises(PermissionError, match="PENDING"):
        require_academic_use(pending)
    path.write_text(json.dumps(record))
    approved = evaluate()
    require_academic_use(approved)
    assert approved["approval"]["approver_role"] == "PROJECT_OWNER"
    assert approved["verified_copyright_authorization"] == "UNVERIFIED"
    assert all(approved[key] == "RESTRICTED" for key in ("commercial_use", "dataset_redistribution",
                                                         "trained_weight_redistribution"))


@pytest.mark.parametrize(("key", "value"), [
    ("allowed_operations", ["stage", "train", "evaluate", "redistribute"]),
    ("acknowledges_unverified_rights", False), ("evidence_sha256", "0" * 64),
    ("evidence_path", "datasets/raw/anything.jpg"), ("approved_on", "9999-01-01"),
])
def test_invalid_approval_cannot_open_gate(approval_fixture, key, value):
    evaluate, path, record = approval_fixture
    record["approval"][key] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        evaluate()


def test_scope_and_revocation(approval_fixture):
    evaluate, path, record = approval_fixture
    wrong = dict(record, upstream_revision="other release")
    path.write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="exact frozen release"):
        evaluate()
    path.write_text(json.dumps(dict(record, status="REVOKED")))
    with pytest.raises(PermissionError, match="REVOKED"):
        require_academic_use(evaluate())


def test_pending_policy_precedes_manifest_and_weight_access(tmp_path, monkeypatch):
    project = load_config()
    config = training.load_model_config(ROOT / "configs/yolo11s.yaml")
    dataset = load_config_file(ROOT / config["dataset_config"], project)
    state = training.real_preflight(dataset, config)
    assert state["academic_use_policy"]["status"] == "PENDING"
    assert state["dataset_technical"] == state["model_technical"] == "READY"
    assert state["verified_copyright_authorization"] == "UNVERIFIED"
    assert state["production_training"] == "BLOCKED"

    from reclaim_ai import detection_data
    monkeypatch.setattr(detection_data, "source_file",
                        lambda *a, **k: pytest.fail("Touched frozen dataset files before approval"))
    with pytest.raises(PermissionError, match="PENDING"):
        load_inventory(dataset)
    monkeypatch.setattr(training, "urlopen", lambda *a, **k: pytest.fail("Downloaded before approval"))
    with pytest.raises(PermissionError, match="PENDING"):
        training.prepare_pretrained_weights(dataset, config, tmp_path / "yolo11s.pt")


def test_documented_decision_replaces_only_the_legacy_policy_gate(tmp_path):
    project = load_config()
    config = training.load_model_config(ROOT / "configs/yolo11s.yaml")
    dataset = load_config_file(ROOT / config["dataset_config"], project)
    # Copy only metadata into a disposable root. No manifests or real source files are present.
    paths = [dataset.settings[key] for key in ("freeze_receipt", "readiness_receipt", "authorization_evidence")]
    paths += ["configs/dataset_readiness_sources.yaml", "reports/phase_4_1_technical/technical_readiness.json",
              "reports/phase_4_3/technical_readiness.json", "reports/phase_4_3/recommended_configuration.json"]
    for name in paths:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    from dataclasses import replace
    fixture = replace(dataset, project_root=tmp_path)
    pending = training.real_preflight(fixture, config)
    record = {key: pending["academic_use_policy"][key] for key in ("scope", "snapshot_id", "freeze_version",
                                                                  "upstream_revision")}
    path = tmp_path / APPROVAL_RECORD
    evidence = path.parent / "approval_evidence/supervisor.txt"
    evidence.parent.mkdir(parents=True)
    evidence.write_bytes(b"Test-only fixture")
    record.update(schema_version=2, status="APPROVED",
                  approval={"approver_name": "Test Supervisor", "approver_role": "PROJECT_OWNER",
                            "institution": "Test institution", "approved_on": "2020-01-01",
                            "research_purpose": "Internal noncommercial test",
                            "allowed_operations": ["stage", "train", "evaluate"],
                            "acknowledges_unverified_rights": True, "institutional_requirement": "NOT_REQUIRED", "institutional_approval": None, "license_review": "NO_KNOWN_PROHIBITION",
                            "evidence_path": evidence.relative_to(tmp_path).as_posix(),
                            "evidence_sha256": sha256(evidence.read_bytes()).hexdigest()})
    path.write_text(json.dumps(record))
    state = training.real_preflight(fixture, config)
    training.require_real_preflight(state)
    assert state["legacy_production_gate"] == "BLOCKED"
    assert state["production_training"] == "READY"
    assert state["verified_copyright_authorization"] == "UNVERIFIED"
    different = deepcopy(config)
    different["production"]["selected"]["batch"] = 8
    with pytest.raises(PermissionError, match="technical"):
        training.require_real_preflight(training.real_preflight(fixture, different))


def test_production_options_and_pinned_weights(tmp_path, monkeypatch):
    config = training.load_model_config(ROOT / "configs/yolo11s.yaml")
    monkeypatch.setattr(training, "resolve_device", lambda mode: torch.device("cuda:0"))
    args = training.training_options(config, "production")
    assert tuple(args[k] for k in ("imgsz", "batch", "workers", "epochs", "patience", "optimizer",
                                  "lr0", "weight_decay", "cos_lr", "amp", "seed", "device", "split")
                 ) == (640, 16, 2, 100, 20, "AdamW", .001, .0005, True, True, 42, "0", "val")
    assert all(args[k] == v for k, v in config["augmentation"].items())
    with pytest.raises(ValueError, match="selected"):
        training.training_options(config, "production", batch=8)
    production = deepcopy(config["production"])
    data = b"test-only weight payload; never deserialized"
    digest = sha256(data).hexdigest()
    production["weights_source"].update(sha256=digest, bytes=len(data))
    config = dict(config, production=production)
    weights = tmp_path / "yolo11s.pt"
    dataset = SimpleNamespace(workspace=tmp_path)
    monkeypatch.setattr(training, "real_preflight", lambda *a: {
        "academic_use_policy": {"status": "APPROVED"}, "production_training": "READY"})
    urls = []

    def fake_download(url, timeout):
        urls.append(url)
        return BytesIO(data)

    monkeypatch.setattr(training, "urlopen", fake_download)
    assert training.prepare_pretrained_weights(dataset, config, weights)["sha256"] == digest
    assert weights.read_bytes() == data and urls == [
        f"https://huggingface.co/Ultralytics/YOLO11/resolve/{production['weights_source']['revision']}/yolo11s.pt"]
    assert training.prepare_pretrained_weights(dataset, config, weights)["sha256"] == digest
    assert len(urls) == 1
    with pytest.raises(ValueError, match="pinned"):
        training.pretrained_receipt(weights, "0" * 64, production)
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        training.pretrained_receipt(weights, digest, production)


@pytest.mark.parametrize(("field", "value"), [
    ("institutional_requirement", "UNKNOWN"), ("institutional_requirement", "REQUIRED"),
    ("license_review", "UNKNOWN"), ("license_review", "PROHIBITED"),
])
def test_owner_decision_retains_applicable_blockers(approval_fixture, field, value):
    evaluate, path, record = approval_fixture
    record["approval"][field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(PermissionError, match="BLOCKED"):
        require_academic_use(evaluate())


def test_owner_decision_with_required_institutional_clearance(approval_fixture):
    evaluate, path, record = approval_fixture
    evidence = path.parent / "approval_evidence/institution.txt"
    data = b"Test-only institutional clearance for the scoped release"
    evidence.write_bytes(data)
    record["approval"].update(institutional_requirement="REQUIRED", institutional_approval={
        "approver_name": "Test reviewer",
        "evidence_path": "reports/phase_4_4/approval_evidence/institution.txt",
        "evidence_sha256": sha256(data).hexdigest(),
    })
    path.write_text(json.dumps(record))
    require_academic_use(evaluate())
