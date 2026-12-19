"""Typed fixed-scenario requests and explicitly inactive optimization contract."""
from decimal import Decimal
from typing import Literal
from pydantic import Field, model_validator
from reclaim_ai.rag.review import Strict, Metal
from reclaim_ai.rag.common import key
from reclaim_ai.recovery.schemas import Material, Route
from reclaim_ai.estimation.deterministic import Estimate
from reclaim_ai.economics.evidence import Indicator, PRIMARY
from reclaim_ai.economics.finance import Commercial, Finance, Valuation

Category = Literal['contained','recovery','valuation','financial','benchmark','uncertainty','objectives']


class Request(Strict):
    operating_mode: Literal['SCIENTIFIC','REVIEW']='SCIENTIFIC'
    acknowledge_illustrative: bool=False
    estimation_input: Literal['jung','partial']='jung'
    physical_id: Literal['memory-board','capacitor']='memory-board'
    mass_g: int = Field(default=1000,gt=0,le=1000000)
    route: Literal['joint','multi','partial','unknown','none']='joint'
    price_set: Literal['arduino-2023-EUR','partial','none']=PRIMARY
    financial: Literal['profit','missing','none']='none'
    benchmark: Literal['mechanical-study','none']='none'
    iterations: Literal[0,200000]=0
    seed: Literal[42]=42
    requested: list[Category]=['contained','recovery','valuation','financial','benchmark','objectives']
    fractions: list[Metal]=[]
    provenance: Literal['pinned']='pinned'

    @model_validator(mode='after')
    def consistent(self):
        if not self.requested or len(set(self.requested))!=len(self.requested) or len(set(self.fractions))!=len(self.fractions):
            raise ValueError('INVALID_SCOPE')
        partial = self.estimation_input=='partial'
        if partial!=(self.physical_id=='capacitor') or partial!=(self.route=='partial') or (partial and self.mass_g!=1):
            raise ValueError('INPUT_IDENTITY_MISMATCH')
        if self.iterations and (self.mass_g!=1000 or self.route!='joint' or self.price_set!=PRIMARY
                or self.financial!='profit' or self.benchmark!='mechanical-study'
                or 'uncertainty' not in self.requested or not self.acknowledge_illustrative):
            raise ValueError('UNVERIFIED_JOINT_SCENARIO')
        return self


class Objective(Strict):
    id: str
    display_name: str
    direction: Literal['MAXIMIZE','MINIMIZE']
    definition: str
    unit: str
    functional_basis: str
    required_inputs: list[str]
    boundary: str
    scenario_ids: list[str]
    provenance: list[str]
    value: Decimal | None
    point_available: bool
    uncertainty_available: bool
    monte_carlo_eligible: bool
    convergence: str
    scientific_eligible: Literal[False]=False
    illustrative_eligible: bool
    optimization_eligible: Literal[False]=False
    blocking_reasons: list[str]


class Variable(Strict):
    name: str
    kind: Literal['continuous','integer','categorical']
    unit: str
    bounds: tuple[float,float] | None


class Assessment(Strict):
    schema_version: Literal['integrated-v1']='integrated-v1'
    engine_version: Literal['8.3.0']='8.3.0'
    assessment_id: str
    scenario_id: str
    request: Request
    classification: Literal['BLOCKED','CONDITIONAL','ILLUSTRATIVE','PARTIAL']
    scientific_approved: Literal[False]=False
    estimate: Estimate | None
    route: Route | None
    materials: dict[Metal,Material]
    tracked_totals_g: dict[str,Decimal] | None
    valuation: Valuation | None
    commercial: Commercial | None
    finance: Finance | None
    study_benchmarks: list[Indicator]
    route_impacts: None=None
    statistics: dict[str,dict]
    convergence: dict[str,str]
    sensitivity: dict[str,list]
    risk: dict | None
    replay: dict
    provenance: dict
    assumptions: list[str]
    limitations: list[str]
    blocks: list[str]
    objectives: list[Objective]

    @model_validator(mode='after')
    def check(self):
        if key(self.model_dump(mode='json',exclude={'assessment_id'}))!=self.assessment_id:
            raise ValueError('ASSESSMENT_DIGEST_MISMATCH')
        if self.scenario_id!=key(self.request.model_dump(mode='json')):
            raise ValueError('SCENARIO_ID_MISMATCH')
        if self.estimate and (self.estimate.balance.basis_mass_g!=self.request.mass_g or
                self.provenance.get('nodes',{}).get('estimate')!=self.estimate.result_fingerprint):
            raise ValueError('PHYSICAL_IDENTITY_MISMATCH')
        if self.materials and (self.request.operating_mode!='REVIEW' or not self.request.acknowledge_illustrative):
            raise ValueError('INVALID_ILLUSTRATIVE_CONTEXT')
        if self.statistics or self.replay:
            cfg = self.replay.get('configuration',{})
            if (not self.estimate or cfg.get('iterations')!=self.request.iterations or
                    cfg.get('seed')!=self.request.seed or
                    any(v.get('n')!=self.request.iterations for v in self.statistics.values()) or
                    self.replay.get('sample_identity')!=key([self.estimate.result_fingerprint,
                                                            self.replay.get('hashes'),cfg])):
                raise ValueError('SAMPLE_ID_MISMATCH')
        if len({o.id for o in self.objectives})!=len(self.objectives):
            raise ValueError('DUPLICATE_OBJECTIVE')
        if any(self.convergence.get(k)!='CONVERGED' for k in self.statistics):
            raise ValueError('WITHHELD_OUTPUT')
        return self


class Contract(Strict):
    schema_version: Literal['phase9-review-v1']='phase9-review-v1'
    assessment: Assessment
    route_id: str
    material_scope: list[Metal]
    functional_unit: str
    variables: list[Variable]=Field(default_factory=list,max_length=0)
    constraints: list[str]
    missing_objectives: list[str]
    comparability: dict
    decision_space: dict
    scientific_eligible: Literal[False]=False
    illustrative_optimization_ready: Literal[False]=False
    contract_hash: str

    @model_validator(mode='after')
    def verify(self):
        if (not self.assessment.route or not self.assessment.estimate or
                self.material_scope!=self.assessment.estimate.materials or
                self.route_id!=self.assessment.route.id or self.contract_hash!=key(
                self.model_dump(mode='json',exclude={'contract_hash'}))):
            raise ValueError('CONTRACT_MISMATCH')
        return self
