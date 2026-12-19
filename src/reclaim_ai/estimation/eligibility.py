"""Phase 7.1 trust boundary. Only hash-pinned offline source cells are accepted."""
from decimal import Decimal, InvalidOperation, localcontext
from functools import lru_cache
from hashlib import sha256
import json
from typing import Literal

from jsonschema import Draft202012Validator
from pydantic import Field, field_validator, model_validator

from reclaim_ai.rag.common import ROOT, canonical, file_sha, key, read_json
from reclaim_ai.rag.review import Basis, Mode, Package, Strict, verify_package, COND, ILL
from reclaim_ai.rag.unit_normalization import normalize

RELEASE = "reclaim-scientific-rag-review-v1.0"
MANIFEST = ROOT/"reports/phase_6_6/release_manifest.json"
MANIFEST_SHA = "b644d95401652fdf06c779d60777ef2c110a5a946ea3981ecca74205a70ea00e"
SOURCE = ROOT/"reports/phase_6_4_1/corrected_evidence.jsonl"
SOURCE_SHA = "41e999c8cc5da217e1e50d769372f39ece226c02d252d82ef932eaf609044b89"
FIXTURE = ROOT/"reports/phase_5_4/phase_6_validation_example.json"
COMPONENT = "measured_named_component_fraction"
WHOLE = "whole_board"
UNITS = {"kg":"1000", "g":"1", "mg":".001", "µg":".000001", "μg":".000001", "ug":".000001",
         "grams":"1", "gram":"1", "kilogram":"1000", "kilograms":"1000",
         "milligram":".001","milligrams":".001","microgram":".000001","micrograms":".000001"}


def check_freeze():
    if file_sha(MANIFEST)!=MANIFEST_SHA:
        raise ValueError("Untrusted release manifest")
    manifest=read_json(MANIFEST)
    if manifest["release_id"]!=RELEASE or len(manifest["fingerprints"])!=48:
        raise ValueError("Unexpected release identity")
    changed=[f for f,h in manifest["fingerprints"].items() if not (ROOT/f).is_file() or file_sha(ROOT/f)!=h]
    if changed:
        raise ValueError("Frozen release drift: "+", ".join(changed))
    return dict(release=RELEASE, manifest_sha256=MANIFEST_SHA, matched=48, changed=changed)


@lru_cache(maxsize=1)
def _trusted():
    check_freeze()
    data=SOURCE.read_bytes()
    if sha256(data).hexdigest()!=SOURCE_SHA:
        raise ValueError("Offline source fingerprint mismatch")
    rows=[json.loads(line) for line in data.splitlines()]
    changes=read_json(SOURCE.with_name("evidence_change_log.json"))["records"]
    if len(rows)!=80 or {r["evidence_id"] for r in rows}!={c["new_id"] for c in changes}:
        raise ValueError("Invalid corrected cohort")
    return (rows, Draft202012Validator(read_json(ROOT/"reports/phase_6_5/phase_7_interface_schema.json")),
            Draft202012Validator(read_json(FIXTURE.with_name("phase_6_interface.json"))))


def _unique(items):
    d=dict(items)
    if len(items)!=len(d):
        raise ValueError("Duplicate JSON fields")
    return d


def trusted_package(value, inventory=None):
    rows,schema,inv_schema=_trusted()
    if isinstance(value,Package):
        data=value.model_dump(mode="json")
    elif isinstance(value,(bytes,str)):
        data=json.loads(value,object_pairs_hook=_unique)
    else:
        data=value
    schema.validate(data)
    if inventory is not None:
        inv_schema.validate(inventory)
    p=verify_package(canonical(data),rows,inventory)
    if key(data)!=key(p.model_dump(mode="json")):
        raise ValueError("Noncanonical or changed package")
    return p


def decimal(value):
    if isinstance(value,bool) or not isinstance(value,(int,float,str,Decimal)):
        raise ValueError("A numeric measurement is required")
    try:
        v=Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Invalid numeric input") from exc
    if not v.is_finite() or len(v.as_tuple().digits)>30 or not -30<=v.as_tuple().exponent<=30:
        raise ValueError("Nonfinite or out-of-precision measurement")
    return v


def fraction(value,unit,denominator,*,mass_basis=False):
    if not isinstance(denominator,str) or not denominator.strip() or denominator.lower() in {"unknown","unresolved"}:
        raise ValueError("Explicit denominator required")
    v=decimal(value)
    if unit in ("mass fraction","kg/kg","fraction"):
        if not 0<=v<=1:
            raise ValueError("Invalid fraction")
        return v
    with localcontext() as ctx:
        ctx.prec=160
        result,normalized,_=normalize(v,{"mass %":"mass%","ug/g":"µg/g"}.get(unit,unit),
                                      "concentration",denominator,mass_basis=mass_basis)
        if normalized!="mg/kg":
            raise ValueError("Unsupported composition")
        return Decimal(result)/Decimal(1000000)


class Mass(Strict):
    value: Decimal
    unit: str
    provenance: Literal["hypothetical","user_supplied_unverified","illustrative"]
    basis: Basis
    population: str | None = None
    source: str = Field(min_length=1,max_length=250)
    count: int | None = Field(default=None,gt=0,le=1000000000)
    count_origin: Literal["independently_verified","illustrative"] | None = None
    count_reference: str | None = None
    measurement_uncertainty: Decimal | None = None

    @field_validator("value","measurement_uncertainty",mode="before")
    @classmethod
    def numeric(cls,v):
        return decimal(v) if v is not None else None

    @model_validator(mode="after")
    def valid(self):
        if self.unit not in UNITS or self.value<=0 or not self.source.strip():
            raise ValueError("Missing mass provenance, invalid unit or nonpositive mass")
        if self.measurement_uncertainty is not None and self.measurement_uncertainty<0:
            raise ValueError("Negative measurement uncertainty")
        if self.count is not None:
            if self.basis!=COMPONENT or not self.count_origin or not (self.count_reference or "").strip():
                raise ValueError("Count requires an independent reference or explicit illustrative assumption")
            if self.count_origin=="illustrative" and self.provenance!="illustrative":
                raise ValueError("Assumed count must remain illustrative")
            if self.count_origin=="independently_verified" and self.provenance!="user_supplied_unverified":
                raise ValueError("Supply an independently justified unit mass")
        elif self.count_origin or self.count_reference:
            raise ValueError("Missing count")
        return self

    def grams(self):
        with localcontext() as ctx:
            ctx.prec=160
            return self.value*Decimal(UNITS[self.unit])*(self.count or 1)


@lru_cache(maxsize=1)
def _frozen_selection():
    approved=read_json(MANIFEST)["fingerprints"]["reports/phase_6_5/example_packages/conditional.json"]
    fixture=ROOT/"reports/phase_6_5/example_packages/conditional.json"
    if file_sha(fixture)!=approved:
        raise ValueError("Untrusted selection")
    return key(read_json(fixture))


def blockers(p,metal,mass,mode,ack):
    q=p.request
    r=next((r for r in p.evidence_records if r.material==metal),None)
    reasons=[]
    if mode!=Mode.REVIEW:
        reasons.extend(["SCIENTIFIC_RELEASE_DEFERRED","APPROVAL_AND_CORROBORATION_PENDING"])
    if q.intent=="sample":
        reasons.append("SAMPLE_APPLICABILITY_UNVERIFIED")
    if mass is None:
        reasons.append("MISSING_PHYSICAL_MASS")
    elif mass.basis!=q.measurement_basis or mass.basis not in (WHOLE,COMPONENT):
        reasons.append("INCOMPATIBLE_MASS_BASIS")
    elif mass.basis==COMPONENT and (not q.population or mass.population!=q.population):
        reasons.append("COMPONENT_POPULATION_MISMATCH")
    if mass and mass.provenance=="illustrative" and p.scenario_type!=ILL:
        reasons.append("ILLUSTRATION_REQUIRES_SEPARATE_PACKAGE")
    if p.scenario_type==ILL:
        if ack is not True:
            reasons.append("ILLUSTRATION_NOT_ACKNOWLEDGED")
        if mass and mass.provenance!="illustrative":
            reasons.append("ILLUSTRATIVE_INPUT_REQUIRED")
        if metal not in q.illustrative_fractions:
            reasons.append("NO_ASSUMED_FRACTION")
    else:
        if p.scenario_type!=COND:
            reasons.append("NO_CONDITIONAL_PERMISSION")
        if not r:
            reasons.append("NO_SOURCE_CELL")
        elif r.context_only or r.denominator!="mass_of_reported_study_fraction":
            reasons.append("RESTRICTED_DENOMINATOR_OR_REFERENCE")
        elif r.censoring or r.original_value is None:
            reasons.append(r.censoring or "UNQUANTIFIED")
        if p.alternatives and key(p.model_dump(mode="json"))!=_frozen_selection():
            reasons.append("SELECT_SINGLE_STUDY_POPULATION")
    if metal not in p.eligibility or not p.eligibility[metal].scenario_eligibility:
        reasons.append("PHASE6_INELIGIBLE")
    return reasons,r
