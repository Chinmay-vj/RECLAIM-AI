"""Versioned deterministic problem definitions. All calculations require a Problem."""
from typing import Literal
from types import MappingProxyType
import numpy as np
from pydantic import Field, model_validator
from .schemas import Strict, Target
from .baseline import require, TARGETS

VERSION = 'barmo-review-9.2'
CLASS = 'ILLUSTRATIVE_SYNTHETIC_RESPONSE'
PROFIT, SELECTED, BALANCE, BURDEN = ('operating_profit','selected_metal_recovery',
                                    'balanced_recovery','resource_burden')
MODES = MappingProxyType(dict(MAX_PROFIT=(PROFIT,),RESOURCE_EFFICIENT_PROFIT=(PROFIT,BURDEN),
    TARGET_METAL_RECOVERY=(SELECTED,),BALANCED_RECOVERY=(BALANCE,),CUSTOM=()))
ACTIVE = (PROFIT,SELECTED,BALANCE,BURDEN)
TARGET_OPTIONS = ('BALANCED',*TARGETS)
Mode = Literal['MAX_PROFIT','RESOURCE_EFFICIENT_PROFIT','TARGET_METAL_RECOVERY','BALANCED_RECOVERY','CUSTOM']


class Objective(Strict):
    id: str
    display: str
    definition: str
    unit: str
    direction: Literal['MIN','MAX']
    targets: tuple[str,...]
    modes: tuple[str,...]
    inputs: tuple[str,...]
    dependencies: tuple[str,...]
    evidence: str
    normalization: str
    bounds: tuple[float,float] | None
    scientific: Literal[False] = False
    review: bool
    active: bool
    reason: str | None


class Limit(Strict):
    id: str
    threshold: float = Field(ge=-1e100,le=1e100)


class Spec(Strict):
    version: Literal['barmo-review-9.2'] = VERSION
    mode: Mode
    target: Target = 'BALANCED'
    mass_g: float = Field(default=1000,ge=100,le=2000)
    objectives: tuple[Literal['operating_profit','selected_metal_recovery','balanced_recovery','resource_burden'],...] | None = None
    limits: tuple[Limit,...] = ()

    @property
    def names(self):
        return MODES[self.mode] if self.objectives is None else self.objectives

    @model_validator(mode='after')
    def coherent(self):
        names = self.names
        require(names and len(set(names))==len(names),'Require distinct supported objectives')
        default = MODES[self.mode]
        if self.mode in ('MAX_PROFIT','RESOURCE_EFFICIENT_PROFIT'):
            require(names==default,'Use CUSTOM for other combinations')
        elif self.mode!='CUSTOM':
            require(names[0]==default[0] and set(names[1:])<={PROFIT,BURDEN},'Invalid co-objectives')
        require(self.mode!='BALANCED_RECOVERY' or self.target=='BALANCED','Balanced controls required')
        ids = [x.id for x in self.limits]
        require(len(set(ids))==len(ids),'Duplicate constraint')
        if self.target=='BALANCED':
            require(SELECTED not in names and 'min_selected_recovery' not in ids,
                    'Specify a metal for selected recovery')
        return self


def _registry(bounds):
    rows = {}
    def add(key,formula,unit,inputs,direction='MAX',reason=None):
        active = reason is None
        modes = tuple(m for m,ids in MODES.items() if key in ids or m=='CUSTOM' or
                      (m in ('TARGET_METAL_RECOVERY','BALANCED_RECOVERY') and key in (PROFIT,BURDEN)))
        rows[key] = Objective(id=key,display=key.replace('_',' ').title(),definition=formula,
            unit=unit,direction=direction,targets=tuple(TARGETS) if 'selected' in key else TARGET_OPTIONS,
            modes=modes if active else (),inputs=inputs,dependencies=inputs,
            evidence=CLASS if active else 'UNAVAILABLE',normalization='fixed affine' if active else 'disabled',
            bounds=bounds.get(key),review=active,active=active,reason=reason)
    add(PROFIT,'payable minus expenditure','EUR',('payable_eur','expenditure_eur'))
    add(SELECTED,'recovery of process target','fraction',('target','recovery'))
    add(BALANCE,'cube root of product','fraction',('Cu','Au','Ag'))
    add(BURDEN,'Phase 9.1 exposure index','index',('resource_index',),'MIN')
    for name,unit,direction in [('expected_operating_profit','EUR','MAX'),('lower_tail_operating_profit','EUR','MAX'),
            ('downside_risk','unspecified','MIN'),('probability_negative_profit','probability','MIN'),
            ('expected_selected_metal_recovery','fraction','MAX'),('recovery_reliability','probability','MAX'),
            ('expected_resource_burden','index','MIN')]:
        add(name,name.replace('_',' '),unit,('candidate distribution',),direction,'No candidate-specific distribution')
    for metric in ('energy','carbon','water','waste'):
        add('route_'+metric,'Route-specific '+metric,'unestablished',('inventory',),'MIN','No applicable route inventory')
    return MappingProxyType(rows)


def _means(eta):
    if eta.ndim!=2 or eta.shape[1]!=3 or not np.isfinite(eta).all() or np.any((eta<0)|(eta>1)):
        raise ValueError('Invalid recovery triplet')
    ordered = np.sort(eta,axis=1)
    low = ordered[:,0]
    gm = np.zeros(len(low))
    positive = low>0
    gm[positive] = np.exp(np.log(ordered[positive]).mean(axis=1))
    equal = low==ordered[:,2]
    gm[equal] = low[equal]
    return gm,ordered.mean(axis=1),low


def _normalize(values,low,high,maximize):
    require(np.isfinite([low,high]).all() and high>=low and np.isfinite(values).all(),'Invalid bounds or values')
    if high==low:
        require(np.all(values==low),'Value violates constant bound')
        return np.zeros_like(values,dtype=float)
    return ((high-values) if maximize else (values-low))/(high-low)
