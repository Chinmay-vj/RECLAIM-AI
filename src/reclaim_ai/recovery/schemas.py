"""Linear selected streams. Losses leave the tracked route at each step."""
from decimal import Decimal
from typing import Literal, Annotated
from pydantic import Field, model_validator, field_validator
from reclaim_ai.estimation.eligibility import decimal
from reclaim_ai.estimation.monte_carlo import Output
from reclaim_ai.rag.review import Strict, Metal, Mode
from reclaim_ai.rag.common import key

Name = Annotated[str, Field(pattern=r'^[A-Za-z0-9_.-]{1,60}$')]
Product = Literal['intermediate_concentrate','extracted_fraction','refined_material',
                  'unrecovered_material','residual_material','unknown']


class Efficiency(Strict):
    value: Decimal
    unit: Literal['percent','fraction']
    provenance: Literal['synthetic']
    basis: Literal['incoming_stage_metal']
    triangular_fraction: tuple[float,float,float] | None = None

    @field_validator('value', mode='before')
    @classmethod
    def numeric(cls, v):
        return decimal(v)

    @property
    def fraction(self):
        sign,digits,exponent = self.value.as_tuple()
        return Decimal((sign,digits,exponent-(2 if self.unit=='percent' else 0)))

    @model_validator(mode='after')
    def check(self):
        if not 0 <= self.fraction <= 1:
            raise ValueError('INVALID_EFFICIENCY')
        if self.triangular_fraction:
            a,b,c = self.triangular_fraction
            if not (0 <= a <= b <= c <= 1 and a<c and decimal(b)==self.fraction):
                raise ValueError('INVALID_TRIANGLE')
        return self


class Stage(Strict):
    id: Name
    incoming: Name
    selected: Name
    product: Product
    efficiencies: dict[Metal,Efficiency]
    evidence_ids: dict[Metal,str] = {}


class Route(Strict):
    id: Name
    display_name: str = Field(min_length=1)
    version: Name
    family: Literal['MECHANICAL','HYDROMETALLURGICAL','PYROMETALLURGICAL','HYBRID','CUSTOM']
    feedstock: Literal['whole_board','measured_named_component_fraction']
    population: str | None
    materials: list[Metal] = Field(min_length=1)
    stages: list[Stage] = Field(min_length=1,max_length=12)
    boundary: str = Field(min_length=1)
    assumptions: str = Field(min_length=1)
    scientific_approved: Literal[False] = False

    @model_validator(mode='after')
    def linear(self):
        previous = 'feed'
        seen, ids = {previous}, set()
        if len(set(self.materials))!=len(self.materials):
            raise ValueError('DUPLICATE_MATERIAL')
        for s in self.stages:
            if s.id in ids or s.incoming!=previous or s.selected in seen:
                raise ValueError('INVALID_STREAM_CHAIN')
            if s.product in ('unrecovered_material','residual_material'):
                raise ValueError('LOSS_AS_SELECTED_PRODUCT')
            if (set(s.efficiencies) & set(s.evidence_ids) or
                    (set(s.efficiencies) | set(s.evidence_ids))-set(self.materials)):
                raise ValueError('AMBIGUOUS_OR_UNDECLARED_MATERIAL')
            ids.add(s.id)
            seen.add(s.selected)
            previous = s.selected
        return self


class Flow(Strict):
    stage: Name
    input_g: Decimal
    output_g: Decimal
    loss_g: Decimal
    efficiency: Decimal
    residual_g: Decimal


class Material(Strict):
    contained_g: Decimal | None
    status: Literal['BLOCKED','ILLUSTRATIVE_ONLY']
    reasons: list[str]
    flows: list[Flow] = []
    recovered_g: Decimal | None = None
    unrecovered_g: Decimal | None = None
    model_efficiency: Decimal | None = None
    empirical_efficiency: Decimal | None = None
    residual_g: Decimal | None = None


class Boundary(Strict):
    functional_unit_g: Decimal | None
    physical_basis: str
    product_type: Product
    throughput: None = None
    product_mass_g: None = None
    purity: None = None
    saleable_basis: None = None
    energy_functional_unit: None = None
    processing_cost_basis: None = None
    environmental_boundary: None = None


class Result(Strict):
    schema_version: Literal['recovery-v1']='recovery-v1'
    engine_version: Literal['8.1.0']='8.1.0'
    calculation_id: str
    scenario_id: str
    mode: Mode
    source: Output
    route: Route
    materials: dict[Metal,Material]
    scope: list[Metal]
    complete_scope: bool
    totals_g: dict[str,Decimal] | None
    boundary: Boundary
    statistics: dict[str,dict]
    convergence: dict[str,dict]
    diagnostics: dict
    joint_hash: str | None
    warnings: list[str]
    blocking_reasons: list[str]
    review_ready: bool
    scientific_approved: Literal[False]=False
    replay: Literal['reclaim_ai.recovery.engine.replay']='reclaim_ai.recovery.engine.replay'

    @model_validator(mode='after')
    def integrity(self):
        if key(self.model_dump(mode='json',exclude={'calculation_id'}))!=self.calculation_id:
            raise ValueError('RESULT_CHANGED')
        return self
