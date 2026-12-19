"""Contained mass only. Disjointness is an explicit physical input, never a vision inference."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Literal
from pydantic import model_validator

from reclaim_ai.rag.common import key
from reclaim_ai.rag.review import Metal, Mode, Package, Strict, ILL
from .eligibility import Mass, WHOLE, COMPONENT, RELEASE, trusted_package, blockers, fraction, decimal

VERSION="7.1.0"
SUPPORTED=("Cu","Au","Ag")


class Uncertainty(Strict):
    material: Metal
    point_g: Decimal | None
    source_value: str | None
    source_unit: str | None
    uncertainty_type: str | None
    sample_size: int | None
    measurement_uncertainty: Decimal | None
    measurement_unit: str | None
    information: Literal["reported_only","illustrative_assumption","insufficient"]
    illustrative_note: str | None
    distribution_provenance: None = None
    correlation: None = None
    distribution_eligible: Literal[False] = False
    simulation_ready: Literal[False] = False
    missing: list[str]
    blocking_reasons: list[str]


class Contribution(Strict):
    material: Metal
    eligible: bool
    status: Literal["calculated","blocked","unavailable"]
    reasons: list[str]
    warnings: list[str]
    evidence_id: str | None
    source_doi: str | None
    source_locator: dict | None
    source_status: str | None
    original_value: str | None
    original_unit: str | None
    denominator: str | None
    normalized_fraction: Decimal | None
    formula: str | None
    substituted: str | None
    result_g: Decimal | None
    display_g: str | None
    uncertainty: Uncertainty


class GroupTrace(Strict):
    group_id: str
    members: list[str]
    package_hash: str
    inventory_hash: str | None
    inventory_reference: str | None
    observations: list[dict[str,str]]
    original_request_mass: float | None
    original_request_unit: str | None
    original_request_origin: str | None
    phase6_scenario_id: str
    scenario_type: str
    measurement_basis: str
    population: str | None
    assumptions: list[str]
    mass: Mass | None
    basis_mass_g: Decimal | None
    mass_formula: str | None
    results: list[Contribution]
    human_review_status: str
    corroboration_status: str
    scientific_release_status: str


class Balance(Strict):
    basis_mass_g: Decimal | None
    allocated_basis_g: Decimal | None
    characterized_g: Decimal | None
    uncharacterized_g: Decimal | None
    characterized_fraction: Decimal | None
    coverage: Literal["complete","partial","none"]
    eligible_materials: list[Metal]
    blocked_materials: list[Metal]
    incomplete_materials: list[Metal]


class Estimate(Strict):
    schema_version: Literal["contained-mass-v1"]="contained-mass-v1"
    estimator_version: str=VERSION
    release: str=RELEASE
    operating_mode: Mode
    scenario_id: str
    scenario_type: Literal["conditional_literature","explicit_illustration","blocked"]
    status: Literal["complete","partial","blocked"]
    materials: list[Metal]
    groups: list[GroupTrace]
    sample_total: Mass | None
    disjointness_reference: str | None
    contained_g: dict[Metal,Decimal | None]
    balance: Balance
    warnings: list[str]
    simulation_ready: Literal[False]=False
    result_fingerprint: str

    @model_validator(mode="after")
    def verify_digest(self):
        actual=key(self.model_dump(mode="json",exclude={"result_fingerprint"}))
        if self.result_fingerprint!=actual:
            raise ValueError("Calculation fingerprint mismatch")
        return self


class Handoff(Strict):
    schema_version: Literal["uncertainty-input-v1"]="uncertainty-input-v1"
    calculation_fingerprint: str
    scenario_id: str
    scenario_type: str
    operating_mode: Mode
    uncertainty_by_group: dict[str,list[Uncertainty]]
    simulation_ready: Literal[False]=False

    @classmethod
    def from_estimate(cls,result):
        result=Estimate.model_validate_json(result.model_dump_json())
        return cls(calculation_fingerprint=result.result_fingerprint,scenario_id=result.scenario_id,
                   scenario_type=result.scenario_type,operating_mode=result.operating_mode,
                   uncertainty_by_group={g.group_id:[r.uncertainty for r in g.results] for g in result.groups})


@dataclass(frozen=True)
class Group:
    group_id: str
    members: tuple[str,...]
    package: Package | bytes | str | dict
    mass: Mass | None
    inventory: dict | None=None


def display(value):
    with localcontext() as ctx:
        ctx.prec=160
        rounded=value.quantize(Decimal("0.000001"),rounding=ROUND_HALF_EVEN)
        return "<0.000001" if value>0 and not rounded else format(rounded,"f")


def check_balance(basis,values):
    if not basis.is_finite() or basis<=0 or any(not v.is_finite() or v<0 or v>basis for v in values):
        raise ValueError("Invalid individual mass or fraction")
    if sum(values,Decimal(0))>basis:
        raise ValueError("Combined mass or fraction exceeds basis")


def _contribution(metal,r,reasons,p,mass,weight,note):
    illustrative=p.scenario_type==ILL
    raw=p.request.illustrative_fractions.get(metal) if illustrative else None
    original=str(raw) if raw is not None else r.original_value if r else None
    unit="mass fraction" if raw is not None else r.original_unit if r else None
    denominator="explicit illustrative group mass" if raw is not None else r.denominator if r else None
    value=amount=None
    if not reasons:
        value=fraction(original,unit,denominator,mass_basis=True)
        if r and value!=decimal(r.normalized_mass_fraction):
            raise ValueError("Phase 6 normalization mismatch")
        amount=weight*value
    reported=r.uncertainty_value if r else None
    missing=["defensible distribution","dependence model"]
    if reported is None:
        missing.append("source uncertainty")
    if not mass or mass.measurement_uncertainty is None:
        missing.append("measurement uncertainty")
    u=Uncertainty(material=metal,point_g=amount,source_value=reported,source_unit=unit if reported is not None else None,
        uncertainty_type=r.uncertainty_type if r else None,sample_size=r.sample_count if r else None,
        measurement_uncertainty=mass.measurement_uncertainty if mass else None,measurement_unit=mass.unit if mass else None,
        information="illustrative_assumption" if note else "reported_only" if reported is not None else "insufficient",
        illustrative_note=note,missing=missing,blocking_reasons=[*reasons,"NO_VALIDATED_DISTRIBUTION","DEPENDENCE_UNKNOWN"])
    return Contribution(material=metal,eligible=not reasons,status="calculated" if not reasons else
        "unavailable" if original is None else "blocked",reasons=reasons,
        warnings=["NO_SAMPLE_VALIDATION","UNCERTAINTY_INCOMPLETE"]+ (["ILLUSTRATIVE_ONLY"] if illustrative else []),
        evidence_id=r.evidence_id if r else None,source_doi=r.source_doi if r else None,source_locator=r.source_locator if r else None,
        source_status=r.evidence_status if r else None,original_value=original,original_unit=unit,denominator=denominator,
        normalized_fraction=value,formula="contained_g = basis_g * mass_fraction" if amount is not None else None,
        substituted=f"{weight} g * {value} = {amount} g" if amount is not None else None,
        result_g=amount,display_g=display(amount) if amount is not None else None,uncertainty=u)


def estimate_groups(groups, *, operating_mode=Mode.SCIENTIFIC, materials=None, scenario_id=None,
                    acknowledge_illustrative=False, sample_total=None, disjointness_reference=None,
                    illustrative_uncertainty=None):
    mode=Mode(operating_mode)
    groups=list(groups)
    if not groups or len(groups)>10000:
        raise ValueError("Supply 1 to 10000 groups")
    if scenario_id is not None and (not isinstance(scenario_id,str) or not scenario_id.strip()):
        raise ValueError("Invalid scenario identity")
    if len(groups)>1 and not (disjointness_reference or "").strip():
        raise ValueError("Disjoint physical groups must be documented")
    ids=set()
    members=set()
    verified=[]
    for g in groups:
        if not isinstance(g,Group) or not isinstance(g.members,tuple) or not g.members:
            raise ValueError("Explicit group membership required")
        gid=g.group_id.strip().casefold()
        names={m.strip().casefold() for m in g.members}
        if not gid or gid in ids or "" in names or len(names)!=len(g.members) or members & names:
            raise ValueError("Repeated group or overlapping physical members")
        ids.add(gid)
        members.update(names)
        p=trusted_package(g.package,g.inventory)
        mass=Mass.model_validate(g.mass.model_dump()) if g.mass is not None else None
        verified.append((g,p,mass))
    if materials is None:
        materials=list(dict.fromkeys(m for _,p,_ in verified for m in p.request.materials))
    else:
        materials=list(materials)
    if not materials or len(set(materials))!=len(materials) or set(materials)-set(SUPPORTED):
        raise ValueError("Select unique supported metals")
    if len(groups)>1:
        if any(not m or m.basis!=COMPONENT or p.request.measurement_basis!=COMPONENT for _,p,m in verified):
            raise ValueError("Aggregate only disjoint, fully weighed component groups")
        if len({(p.scenario_type,p.inventory_fingerprint,m.provenance) for _,p,m in verified})!=1:
            raise ValueError("Mixed scenario contexts")
        if len({m.source.strip().casefold() for _,_,m in verified})!=len(groups):
            raise ValueError("Physical mass references must be distinct")
        if any(m.count and m.count!=len(g.members) for g,_,m in verified):
            raise ValueError("Identify each counted member in multi-group aggregation")
        populations={}
        for g,p,m in verified:
            if m.population!=p.request.population or not m.population:
                raise ValueError("Mismatched component population")
            choice=key([p.evidence_ids,p.request.illustrative_fractions,p.request.assumptions])
            if populations.setdefault(m.population.casefold(),choice)!=choice:
                raise ValueError("Alternative scenarios for one population")
    if sample_total is not None:
        sample_total=Mass.model_validate(sample_total.model_dump())
        if sample_total.basis!=WHOLE or any(m and m.basis!=COMPONENT for _,_,m in verified):
            raise ValueError("Sample ceiling requires component allocation")
    if illustrative_uncertainty is not None and (not illustrative_uncertainty.strip() or acknowledge_illustrative is not True
            or any(p.scenario_type!=ILL for _,p,_ in verified)):
        raise ValueError("Separate illustrative uncertainty requires acknowledgement")
    # All per-metal permissions are recomputed before any multiplication.
    decisions=[[blockers(p,m,mass,mode,acknowledge_illustrative) for m in materials] for _,p,mass in verified]
    with localcontext() as ctx:
        ctx.prec=160
        ctx.rounding=ROUND_HALF_EVEN
        weights=[mass.grams() if mass else None for _,_,mass in verified]
        allocated=sum(weights,Decimal(0)) if None not in weights else None
        basis=sample_total.grams() if sample_total else allocated
        if sample_total and allocated is not None and allocated>basis:
            raise ValueError("Allocated mass exceeds sample mass")
        traces=[]
        totals={m:[] for m in materials}
        for (g,p,mass),weight,checks in zip(verified,weights,decisions,strict=True):
            results=[_contribution(m,r,why,p,mass,weight,illustrative_uncertainty)
                     for m,(why,r) in zip(materials,checks,strict=True)]
            valid=[r for r in results if r.eligible]
            if valid:
                check_balance(Decimal(1),[r.normalized_fraction for r in valid])
                check_balance(weight,[r.result_g for r in valid])
            for r in valid:
                totals[r.material].append(r.result_g)
            traces.append(GroupTrace(group_id=g.group_id,members=list(g.members),package_hash=key(p.model_dump(mode="json")),
                inventory_hash=p.inventory_fingerprint,inventory_reference=p.inventory_reference,observations=p.component_inventory,
                original_request_mass=p.request.input_mass,original_request_unit=p.request.input_mass_unit,
                original_request_origin=p.request.input_mass_origin,phase6_scenario_id=p.scenario_id,scenario_type=p.scenario_type,measurement_basis=p.request.measurement_basis,
                population=p.request.population,assumptions=p.request.assumptions,mass=mass,basis_mass_g=weight,
                mass_formula=(f"{mass.count or 1} * {mass.value} {mass.unit} = {weight} g" if mass else None),
                results=results,human_review_status=p.human_review_status,corroboration_status=p.corroboration_status,
                scientific_release_status=p.scientific_release_status))
        contained={m:sum(v,Decimal(0)) if v else None for m,v in totals.items()}
        eligible=[m for m in materials if totals[m]]
        incomplete=[m for m in materials if len(totals[m])!=len(groups)]
        coverage="none" if not eligible else "partial" if incomplete else "complete"
        characterized=None
        if eligible:
            values=[v for v in contained.values() if v is not None]
            check_balance(basis,values)
            characterized=sum(values,Decimal(0))
        balance=Balance(basis_mass_g=basis,allocated_basis_g=allocated,characterized_g=characterized,
            uncharacterized_g=basis-characterized if eligible else None,characterized_fraction=characterized/basis if eligible else None,
            coverage=coverage,eligible_materials=eligible,blocked_materials=[m for m in materials if not totals[m]],incomplete_materials=incomplete)
        content=[t.model_dump(mode="json") for t in traces]
        sid=scenario_id or key([VERSION,mode.value,content,materials,sample_total.model_dump(mode="json") if sample_total else None,disjointness_reference])
        result=Estimate.model_construct(operating_mode=mode,scenario_id=sid,scenario_type="blocked" if not eligible else
            "explicit_illustration" if verified[0][1].scenario_type==ILL else "conditional_literature",
            status="blocked" if not eligible else coverage,materials=materials,groups=traces,sample_total=sample_total,
            disjointness_reference=disjointness_reference,contained_g=contained,balance=balance,
            warnings=["CONTAINED_MASS_ONLY","NOT_A_VERIFIED_SAMPLE","NO_RESIDUAL_COMPOSITION"]+
                     (["KNOWN_CONTRIBUTIONS_ONLY"] if incomplete else []),result_fingerprint="")
        payload=result.model_dump()
        payload["result_fingerprint"]=key(result.model_dump(mode="json",exclude={"result_fingerprint"}))
        return Estimate.model_validate(payload)


def estimate(package, mass=None, *, inventory=None, **options):
    """The explicit Phase 7 mass replaces the example's magnitude only for this conditional run."""
    return estimate_groups([Group("input",("input",),package,mass,inventory)],**options)
