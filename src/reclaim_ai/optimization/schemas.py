"""Strict inputs and serialized review-only outputs."""
from decimal import Decimal
from typing import Literal, Annotated
from pydantic import BaseModel, ConfigDict, Field, model_validator

Target = Literal['COPPER','GOLD','SILVER','BALANCED']
Control = Annotated[float, Field(ge=0, le=1)]
Metal = Literal['Cu','Au','Ag']
Values = dict[Metal, Decimal]
Synthetic = Literal['ILLUSTRATIVE_SYNTHETIC_RESPONSE']


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True, allow_inf_nan=False)


class Decision(Strict):
    processing_intensity: Control
    target_metal_priority: Control
    reprocessing_effort: Control
    target_metal: Target
    mass_g: float = Field(ge=100, le=2000)

    @model_validator(mode='after')
    def balanced(self):
        if self.target_metal == 'BALANCED' and self.target_metal_priority != .5:
            raise ValueError('BALANCED fixes priority at 0.5')
        return self


class Coefficient(Strict):
    id: str
    value: float
    group: Literal['intensity','selectivity','residual','cost','burden']
    role: str
    rationale: str
    units: Literal['dimensionless']
    classification: Synthetic
    calibration: Literal['uncalibrated']
    range: list[float] = Field(min_length=2,max_length=2)

    @model_validator(mode='after')
    def bounds(self):
        if not 0 < self.range[0] <= self.value <= self.range[1]:
            raise ValueError('Coefficient outside approved range')
        return self


class Registry(Strict):
    version: Literal['9.1.0']
    coefficients: dict[str,Coefficient]


class State(Strict):
    decision: Decision
    primary: Values
    recovery: Values
    contained_g: Values
    additional_g: Values
    recovered_g: Values
    unrecovered_g: Values
    total_recovered_g: Decimal
    total_unrecovered_g: Decimal
    uncharacterized_g: Decimal
    costs_eur: dict[str, Decimal]
    gross_eur: Decimal
    payable_eur: Decimal
    expenditure_eur: Decimal
    profit_eur: Decimal
    margin_percent: Decimal | None
    resource_index: Decimal


class Change(Strict):
    absolute: Decimal | None
    relative_percent: Decimal | None
    percentage_points: Decimal | None


class Comparison(Strict):
    version: Literal['barmo-review-9.1']
    classification: Synthetic
    scientific_eligible: Literal[False]
    physical_valid: Literal[True]
    mathematical_valid: Literal[True]
    reference: State
    candidate: State
    changes: dict[str,Change]
    assumptions: dict[str,Decimal]
    provenance: dict[str,str]
