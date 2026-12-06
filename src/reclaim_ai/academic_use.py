"""Check documented academic-use risk acceptance independently of copyright clearance."""

from datetime import date
import json
from pathlib import Path
import re

from .scientific_discovery.downloader import file_hash

APPROVAL_RECORD = "reports/phase_4_4/academic_use_approval.json"
APPROVAL_SCOPE = "internal_academic_detection"
OPERATIONS = {"stage", "train", "evaluate"}
WARNING = ("Individual image and annotation rights remain unverified. Project approval records internal risk acceptance only. "
           "Publication, commercial use, dataset redistribution and trained-weight redistribution require separate review.")


def verify_evidence(project_root, record):
    relative = Path(record["evidence_path"])
    allowed = project_root / "reports/phase_4_4/approval_evidence"
    evidence = (project_root / relative).resolve()
    if (relative.is_absolute() or allowed.resolve() != allowed
            or not evidence.is_relative_to(allowed) or not evidence.is_file()
            or not re.fullmatch(r"[a-f0-9]{64}", record["evidence_sha256"])
            or file_hash(evidence) != record["evidence_sha256"]):
        raise ValueError("Academic-use decision evidence is missing, out of scope, or fails SHA-256 verification")


def academic_use_decision(project_root, settings, freeze, authorization):
    project_root = project_root.resolve()
    identity = authorization["identity"]
    snapshot = settings["snapshot_id"]
    binding = {"scope": APPROVAL_SCOPE, "snapshot_id": snapshot, "freeze_version": freeze["snapshot_version"],
               "upstream_revision": identity["upstream_revision"]}
    if (settings["authorization_scope"] != APPROVAL_SCOPE
            or freeze["split_version"] != snapshot or identity["split_version"] != snapshot):
        raise ValueError("Academic-use policy and frozen detection snapshot differ")
    path = project_root / APPROVAL_RECORD
    if path.resolve() != path:
        raise ValueError("Academic-use approval record must stay in the Phase 4.4 report directory")
    record = (json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file()
              else {"schema_version": 2, "status": "PENDING", **binding, "approval": None})
    if (set(record) != {"schema_version", "status", "approval", *binding}
            or type(record["schema_version"]) is not int or record["schema_version"] != 2
            or any(record[key] != value for key, value in binding.items())):
        raise ValueError("Academic-use approval is not bound to the exact frozen release and scope")
    state = dict(binding, status=record["status"], approval=None,
                 verified_copyright_authorization="UNVERIFIED", warnings=[WARNING],
                 publication="SEPARATE_REVIEW", commercial_use="RESTRICTED",
                 dataset_redistribution="RESTRICTED", trained_weight_redistribution="RESTRICTED")
    primary = authorization.get("primary", {})
    if (primary.get("known_license_prohibition") is True
            or primary.get("authorization_status") in {"DENIED", "PROHIBITED"}):
        return dict(state, status="BLOCKED", blocker="A documented license restriction prohibits the intended use.")
    if record["status"] in {"PENDING", "DENIED", "REVOKED"}:
        if record["status"] == "PENDING" and record["approval"] is not None:
            raise ValueError("A pending academic-use record cannot contain an approval")
        return state
    approval = record["approval"]
    fields = {"approver_name", "approver_role", "institution", "approved_on", "research_purpose",
              "allowed_operations", "acknowledges_unverified_rights", "evidence_path", "evidence_sha256",
              "institutional_requirement", "institutional_approval", "license_review"}
    if record["status"] != "APPROVED" or not isinstance(approval, dict) or set(approval) != fields:
        raise ValueError("Academic-use approval requires a complete documented decision")
    if any(not isinstance(approval[key], str) or not approval[key].strip()
           for key in fields - {"allowed_operations", "acknowledges_unverified_rights", "institutional_approval"}):
        raise ValueError("Academic-use approval fields must contain actual source and scope details")
    if (approval["approver_role"] != "PROJECT_OWNER" or date.fromisoformat(approval["approved_on"]) > date.today()
            or not isinstance(approval["allowed_operations"], list)
            or sorted(approval["allowed_operations"]) != sorted(OPERATIONS)
            or approval["acknowledges_unverified_rights"] is not True):
        raise ValueError("Academic-use decision date, operations or rights acknowledgment is invalid")
    verify_evidence(project_root, approval)
    if approval["license_review"] not in {"NO_KNOWN_PROHIBITION", "PROHIBITED", "UNKNOWN"}:
        raise ValueError("Invalid intended-use license review status")
    if approval["license_review"] != "NO_KNOWN_PROHIBITION":
        return dict(state, status="BLOCKED", blocker="The intended-use license restriction review is unresolved or prohibitive.")
    requirement = approval["institutional_requirement"]
    institutional = approval["institutional_approval"]
    if requirement == "UNKNOWN" or (requirement == "REQUIRED" and institutional is None):
        return dict(state, status="BLOCKED", blocker="Establish institutional requirements and obtain any required approval.")
    if requirement == "REQUIRED":
        fields = {"approver_name", "evidence_path", "evidence_sha256"}
        if (not isinstance(institutional, dict) or set(institutional) != fields
                or any(not isinstance(institutional[key], str) or not institutional[key].strip() for key in fields)):
            raise ValueError("Required institutional approval needs a documented decision")
        verify_evidence(project_root, institutional)
    elif requirement != "NOT_REQUIRED" or institutional is not None:
        raise ValueError("Invalid institutional requirement or approval record")
    state["approval"] = approval
    return state


def require_academic_use(decision):
    if decision["status"] != "APPROVED":
        blocker = decision.get("blocker", "Record a project-owner decision and satisfy any applicable institutional requirements.")
        raise PermissionError(f"Academic-use authorization is {decision['status']}. {blocker}")
