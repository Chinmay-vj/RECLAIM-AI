"""Read-only literature selection and versioned demonstration handoff."""
from enum import Enum
from typing import Literal
from decimal import Decimal
from math import fsum
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .common import key
from .unit_normalization import normalize
from .evidence_store import CORRECTED

POLICY = "review-6.5-v1"
CORPUS = "761f1c58c5b883b5895d195bbcbdc0d556359daba6f4a5e92c46e4b2b91aacbc"
Metal = Literal["Cu","Au","Ag"]
Basis = Literal["whole_board","bare_substrate","component_composition","measured_named_component_fraction",
                "measured_connector_pin_fraction","crushed_pcb_feedstock","separation_concentrate_grade",
                "method_reference_metallic_mixture","recovery_stage","processing_cost","unknown"]
Category = Literal["LITERATURE_REFERENCE","CONDITIONAL_LITERATURE_SCENARIO","ILLUSTRATIVE_SCENARIO","INSUFFICIENT_EVIDENCE"]
REF, COND, ILL, NONE = "LITERATURE_REFERENCE","CONDITIONAL_LITERATURE_SCENARIO","ILLUSTRATIVE_SCENARIO","INSUFFICIENT_EVIDENCE"
BLOCK = {"method_reference_metallic_mixture","separation_concentrate_grade","measured_connector_pin_fraction",
         "processing_cost","recovery_stage","unknown"}
JUNG = "10.2320/matertrans.m2017096"


class Mode(str, Enum):
    SCIENTIFIC = "SCIENTIFIC"
    REVIEW = "REVIEW"


def route(mode=Mode.SCIENTIFIC):
    return (CORRECTED,CORRECTED) if Mode(mode)==Mode.REVIEW else ("public","reclaim_scientific_evidence_v1")


def identity(mode, fingerprint, request):
    return key([Mode(mode).value,route(mode),fingerprint,POLICY,request])


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid",allow_inf_nan=False,strict=True,frozen=True)


class Request(Strict):
    materials: list[Metal] = Field(min_length=1,max_length=3)
    measurement_basis: Basis
    intent: Literal["reference","conditional","illustrative","sample"] = "reference"
    population: str | None = Field(default=None,min_length=1,max_length=120)
    doi: str | None = None
    table: str | None = None
    original_unit: Literal["%","wt%","wt.%","mass%","g/t","kg/t","ppm","mg/kg","ppm by mass","g/kg","mg/g"] | None = None
    input_mass: float | None = Field(default=None,gt=0)
    input_mass_unit: Literal["mg","g","kg"] | None = None
    mass_basis: Basis | None = None
    input_mass_origin: Literal["user_supplied_unverified","hypothetical"] | None = None
    assumptions: list[str] = Field(default_factory=list,max_length=10)
    illustrative_fractions: dict[Metal,float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid(self):
        if self.population and not self.population.strip():
            raise ValueError("Empty population")
        mass = [self.input_mass,self.input_mass_unit,self.mass_basis,self.input_mass_origin]
        if any(v is not None for v in mass) and any(v is None for v in mass):
            raise ValueError("Mass requires a unit, basis and origin")
        if len(set(self.materials))!=len(self.materials) or any(not a.strip() for a in self.assumptions):
            raise ValueError("Duplicate material or empty assumption")
        if self.intent!="illustrative" and self.illustrative_fractions:
            raise ValueError("Explicit illustrative intent required")
        if self.intent=="illustrative" and (self.doi or self.table or self.original_unit):
            raise ValueError("Illustrations cannot carry literature attribution")
        fractions = self.illustrative_fractions
        if set(fractions)-set(self.materials) or any(not 0<=v<=1 for v in fractions.values()) or fsum(fractions.values())>1:
            raise ValueError("Invalid or impossible mass fractions")
        return self


class Measurement(Strict):
    evidence_id: str
    material: Metal
    study_group_id: str
    source_doi: str
    source_locator: dict
    source_fingerprint: str
    measurement_basis: Basis
    denominator: str
    method: str | None
    original_value: str | None
    original_unit: str
    normalized_mass_fraction: float | None = Field(ge=0,le=1)
    normalized_unit: Literal["kg/kg"]="kg/kg"
    reported_symbol: str | None
    censoring: str | None
    uncertainty_value: str | None
    uncertainty_type: str | None
    uncertainty_origin: Literal["reported","unknown"]
    sample_count: int | None
    limitations: list[str]
    context_only: bool
    evidence_status: Literal["source_checked"]="source_checked"

    @model_validator(mode="after")
    def check(self):
        if self.source_doi=="10.3390/pr11071911" and not self.context_only:
            raise ValueError("Arduino reference only")
        if self.measurement_basis in ("method_reference_metallic_mixture","measured_connector_pin_fraction") and not self.context_only:
            raise ValueError("Restricted measurement")
        if self.method=="Smelting AM2" and (self.original_value!="26.124" or self.source_locator.get("parent")!="Detected content for MMS"):
            raise ValueError("Wrong MMS parent or copper value")
        if not self.source_locator or not self.source_doi or not self.study_group_id:
            raise ValueError("Incomplete citation")
        if self.uncertainty_origin!=("reported" if self.uncertainty_value is not None else "unknown"):
            raise ValueError("Invalid uncertainty origin")
        if self.original_value is None:
            if not self.censoring or self.normalized_mass_fraction is not None:
                raise ValueError("Missing measurement cannot be quantified")
        else:
            value, unit, _ = normalize(self.original_value,self.original_unit,"concentration",self.denominator,mass_basis=True)
            if unit!="mg/kg" or self.censoring or float(Decimal(value)/1000000)!=self.normalized_mass_fraction:
                raise ValueError("Inconsistent reported value and fraction")
        return self


class Eligibility(Strict):
    study_reference: bool
    scenario_eligibility: bool
    sample_estimation_eligibility: Literal[False]=False
    monte_carlo_eligibility: Literal[False]=False
    blocking_reasons: list[str]


class Package(Strict):
    schema_version: Literal["phase7-input-v1"]="phase7-input-v1"
    operating_mode: Literal["REVIEW"]="REVIEW"
    policy_version: Literal["review-6.5-v1"]=POLICY
    corpus_fingerprint: Literal["761f1c58c5b883b5895d195bbcbdc0d556359daba6f4a5e92c46e4b2b91aacbc"]=CORPUS
    request_id: str
    scenario_id: str
    scenario_type: Category
    request: Request
    inventory_reference: str | None
    inventory_fingerprint: str | None
    component_inventory: list[dict[str,str]]
    provenance: Literal["observations_only_no_mass_or_identity_verification"]="observations_only_no_mass_or_identity_verification"
    selected_study: str | None
    selection_reason: str
    alternatives: list[str]
    evidence_records: list[Measurement]
    evidence_ids: list[str]
    study_group_ids: list[str]
    eligibility: dict[Metal,Eligibility]
    coverage: Literal["complete","partial","none"]
    evidence_status: Literal["source_checked","illustrative","missing"]
    assumption_status: Literal["explicit","absent"]
    applicability_status: Literal["conditional_only","reference_only","unsupported"]
    human_review_status: Literal["pending"]="pending"
    corroboration_status: Literal["pending"]="pending"
    scientific_release_status: Literal["deferred"]="deferred"
    limitations: list[str]

    @model_validator(mode="after")
    def validate_policy(self):
        q = self.request
        records = self.evidence_records
        if self.evidence_ids!=[r.evidence_id for r in records] or self.study_group_ids!=sorted({r.study_group_id for r in records}):
            raise ValueError("Broken provenance")
        if len({r.material for r in records})!=len(records) or len({population_key(r.source_doi,r.source_locator,r.material) for r in records})>1:
            raise ValueError("Incompatible populations")
        if any(r.material not in q.materials or r.measurement_basis!=q.measurement_basis or
               (q.original_unit and r.original_unit!=q.original_unit) for r in records):
            raise ValueError("Evidence mismatch")
        if fsum(r.normalized_mass_fraction for r in records if r.normalized_mass_fraction is not None)>1:
            raise ValueError("Combined fractions exceed one")
        if (q.intent in ("illustrative","sample") and records) or (self.selected_study is not None)!=bool(records):
            raise ValueError("Unsupported attribution")
        if self.request_id!=identity(Mode.REVIEW,CORPUS,[q.model_dump(),self.inventory_fingerprint]):
            raise ValueError("Request identity mismatch")
        if self.scenario_id!=key([self.request_id,self.evidence_ids]):
            raise ValueError("Scenario identity mismatch")
        for name,value in decisions(q,records).items():
            if getattr(self,name)!=value:
                raise ValueError("Invalid eligibility or status: "+name)
        return self


def population_key(doi,loc,metal):
    return (doi,loc["page"],loc["table"],loc["column"] if loc["row"]==metal else loc["row"])


def decisions(q,records):
    by_metal = {r.material:r for r in records}
    result = {}
    for metal in q.materials:
        r = by_metal.get(metal)
        reasons = []
        if q.intent=="illustrative" and not q.illustrative_fractions:
            reasons.append("no supplied parameters")
        if q.intent=="sample":
            reasons.append("verified sample composition and applicability required")
        elif q.intent=="illustrative":
            if metal not in q.illustrative_fractions:
                reasons.append("supply explicit illustrative fraction")
        elif not r:
            reasons.append("no matching source cell for material, unit and population")
        elif r.original_value is None:
            reasons.append(r.censoring)
        if q.intent=="reference":
            reasons.append("reference only")
        if q.measurement_basis in BLOCK or (r and r.context_only):
            reasons.append("restricted analytical basis or unresolved denominator")
        if q.intent in ("conditional","illustrative"):
            if not q.assumptions:
                reasons.append("explicit hypothetical assumptions required")
            if q.input_mass is None:
                reasons.append("supply mass, origin, unit and basis for the requested fraction")
            elif q.mass_basis!=q.measurement_basis:
                reasons.append("incompatible mass basis")
            if q.measurement_basis=="measured_named_component_fraction" and not q.population:
                reasons.append("specify the component population")
        result[metal]=Eligibility(study_reference=bool(r),scenario_eligibility=not reasons,blocking_reasons=reasons)
    supported = sum(e.scenario_eligibility if q.intent!="reference" else
                    bool(by_metal.get(m) and by_metal[m].original_value is not None) for m,e in result.items())
    kind = (REF if q.intent=="reference" and records else ILL if supported and q.intent=="illustrative"
            else COND if supported else NONE)
    return dict(eligibility=result,scenario_type=kind,coverage="complete" if supported==len(result) else "partial" if supported else "none",
                evidence_status="source_checked" if records else "illustrative" if q.illustrative_fractions else "missing",
                assumption_status="explicit" if q.assumptions else "absent",
                applicability_status="reference_only" if kind==REF else "unsupported" if kind==NONE else "conditional_only")


def select(q, rows, inventory=None, *, mode=Mode.SCIENTIFIC):
    if Mode(mode)!=Mode.REVIEW:
        raise ValueError("Review scenarios require explicit REVIEW mode")
    q = Request.model_validate(q.model_dump())
    groups = {}
    if q.intent in ("reference","conditional"):
        for r in rows:
            if (r["verification_status"]!="source_checked" or r["measurement_basis"]!=q.measurement_basis
                or r["material"] not in q.materials or r["dimension"]!="concentration"
                or r["metric"] not in ("metal_content","concentrate_grade") or not r.get("doi")
                or (q.doi and q.doi.casefold()!=r["doi"].casefold())
                or (q.table and q.table!=r["source_table"]) or (q.original_unit and r["original_unit"]!=q.original_unit)):
                continue
            group = population_key(r["doi"],r["source_locator"],r["material"])
            if q.population and group[-1].casefold()!=q.population.casefold():
                continue
            groups.setdefault(group,[]).append(r)
    if q.measurement_basis=="measured_named_component_fraction" and not q.population:
        groups.clear()
    def score(group):
        cells=groups[group]
        return (-sum(r["measured_value"] is not None and not r.get("context_only_for_quantitative_inference") for r in cells),
                -sum(r["measured_value"] is not None for r in cells),group)
    ranked=sorted(groups,key=score)
    records=[]
    for r in sorted(groups[ranked[0]] if ranked else [],key=lambda x:x["material"]):
        value=r["normalized_value"]
        if value is not None and r["normalized_unit"]!="mg/kg":
            raise ValueError("Expected normalized mg/kg")
        records.append(Measurement(evidence_id=r["evidence_id"],material=r["material"],study_group_id=r["independent_study_group"],
            source_doi=r["doi"],source_locator=r["source_locator"],source_fingerprint=r["source_fingerprint"],
            measurement_basis=r["measurement_basis"],denominator=r["denominator"],method=r["measurement_method"],
            original_value=None if r["measured_value"] is None else str(r["measured_value"]),original_unit=r["original_unit"],
            normalized_mass_fraction=None if value is None else float(Decimal(str(value))/1000000),
            reported_symbol=r["original_record"].get("cell_text"),censoring=r.get("censoring"),
            uncertainty_value=None if r["uncertainty_value"] is None else str(r["uncertainty_value"]),
            uncertainty_type=r["uncertainty_type"],uncertainty_origin="reported" if r["uncertainty_value"] is not None else "unknown",
            sample_count=int(r["sample_size"]) if r.get("sample_size") is not None else None,limitations=r["applicability_constraints"],
            context_only=bool(r.get("context_only_for_quantitative_inference") or r["doi"]=="10.3390/pr11071911")))
    fingerprint=key(inventory) if inventory else None
    rid=identity(mode,CORPUS,[q.model_dump(),fingerprint])
    ids=[r.evidence_id for r in records]
    return Package(request=q,request_id=rid,scenario_id=key([rid,ids]),inventory_reference=inventory["inventory_id"] if inventory else None,
        inventory_fingerprint=fingerprint,component_inventory=[{k:item[k] for k in ("component_id","detected_component_class")}
            for item in inventory["components"]] if inventory else [],selected_study=ranked[0][0] if ranked else None,
        selection_reason="Single matching population ranked by unrestricted quantitative coverage, then numeric coverage and stable source locator. No averaging.",
        alternatives=[f"{doi} | p. {page} | {table} | {pop}" for doi,page,table,pop in ranked[1:]],evidence_records=records,evidence_ids=ids,
        study_group_ids=sorted({r.study_group_id for r in records}),
        limitations=["No individual-sample inference or double counting across packages.",
                     "No defensible distribution supplied. Monte Carlo is disabled.","Literature transfer is hypothetical."],
        **decisions(q,records))


def verify_package(raw,rows,inventory=None):
    package=Package.model_validate_json(raw)
    if package!=select(package.request,rows,inventory,mode=Mode.REVIEW):
        raise ValueError("Package differs from pinned source selection")
    return package
