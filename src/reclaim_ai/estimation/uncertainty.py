"""Explicit conditional models only. Source observations never imply distributions."""
from typing import Literal
from decimal import Decimal
from math import isfinite
from pydantic import Field, model_validator
import numpy as np
from scipy.stats import truncnorm
from scipy.special import ndtr

from reclaim_ai.rag.review import Strict, Metal
from .eligibility import UNITS, fraction


class Variable(Strict):
    id: str = Field(pattern=r"^[a-zA-Z0-9_.-]{1,80}$")
    group: str = Field(min_length=1)
    material: Metal | None = None
    quantity: Literal["mass","fraction","count","shared_scale"]
    unit: str
    point: float
    lower: float
    upper: float
    distribution: Literal["fixed","uniform","triangular","truncated_normal","beta","empirical"]
    parameters: dict[str,float] = Field(default_factory=dict)
    observations: list[float] | None = Field(default=None,max_length=10000)
    joint: str | None = Field(default=None,pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    provenance: str = Field(min_length=1,max_length=240)
    interpretation: Literal["conditional_constant","hypothetical_variability","illustrative_observations","shared_calibration"]
    assumption: Literal["illustrative"]
    scientific_eligible: Literal[False] = False
    source_reference: str | None = None
    sample_size: int | None = Field(default=None,gt=0)
    warning: Literal["SYNTHETIC_NOT_SOURCE_UNCERTAINTY"]="SYNTHETIC_NOT_SOURCE_UNCERTAINTY"

    def factor(self):
        if self.quantity=="mass":
            if self.unit not in UNITS:
                raise ValueError("Unsupported physical unit")
            return Decimal(UNITS[self.unit])
        if self.quantity=="fraction":
            if self.unit in ("ppm","%"):
                raise ValueError("Specify mass basis explicitly")
            return fraction(1,self.unit,"explicit mass basis")
        if self.unit!=("count" if self.quantity=="count" else "ratio"):
            raise ValueError("Invalid count or scale unit")
        return Decimal(1)

    @property
    def normalized_unit(self):
        return {"mass":"g","fraction":"kg/kg","shared_scale":"ratio","count":"count"}[self.quantity]

    def bounds(self):
        return tuple(Decimal(str(x))*self.factor() for x in (self.lower,self.point,self.upper))

    @model_validator(mode="after")
    def validate_model(self):
        lo,pt,hi=self.bounds()
        d,p=self.distribution,self.parameters
        if not self.provenance.strip() or (self.quantity=="fraction")!=(self.material is not None):
            raise ValueError("Identify mass group and material correctly")
        if not lo<=pt<=hi or (lo<0 or hi>1 if self.quantity=="fraction" else lo<=0):
            raise ValueError("Nonphysical point or support")
        if hi>Decimal("1e60") or (lo and lo<Decimal("1e-60")):
            raise ValueError("Unsafe numerical scale")
        if (d=="fixed")!=(lo==hi):
            raise ValueError("Only explicit fixed inputs permit equal bounds")
        required={"triangular":{"mode"},"beta":{"alpha","beta"},"truncated_normal":{"location","sd"}}
        if set(p)!=required.get(d,set()):
            raise ValueError("Missing or extraneous distribution parameters")
        if d=="triangular" and not self.lower<=p["mode"]<=self.upper:
            raise ValueError("Mode outside support")
        if d=="beta" and not all(1e-6<=x<=1e8 for x in p.values()):
            raise ValueError("Invalid or numerically unsafe beta shape")
        if d=="truncated_normal":
            if p["sd"]<=0:
                raise ValueError("Positive scale required")
            a,b=[(x-p["location"])/p["sd"] for x in (self.lower,self.upper)]
            if not isfinite(a+b) or ndtr(b)-ndtr(a)<1e-12:
                raise ValueError("Unstable truncation normalization")
        if d=="empirical":
            if not self.observations or min(self.observations)!=self.lower or max(self.observations)!=self.upper:
                raise ValueError("Supply observations and their actual bounds")
            if self.sample_size!=len(self.observations):
                raise ValueError("Empirical sample count mismatch")
        elif self.observations is not None or self.joint is not None:
            raise ValueError("Only aligned empirical rows may share a resampling stream")
        if self.quantity=="count" and (d not in ("fixed","empirical") or hi>1e9 or
                any(not x.is_integer() for x in [self.point,*(self.observations or [])])):
            raise ValueError("Count requires integer fixed or empirical values")
        if (self.quantity=="shared_scale")!=(self.group=="*") or (self.quantity=="shared_scale" and pt!=1):
            raise ValueError("Shared mass scale requires group * and reference 1")
        expected=("conditional_constant" if d=="fixed" else "illustrative_observations" if d=="empirical"
                  else "shared_calibration" if self.quantity=="shared_scale" else "hypothetical_variability")
        if self.interpretation!=expected:
            raise ValueError("Incompatible parameter interpretation")
        return self

    def draw(self,rng,n,indices=None):
        a,b,p=self.lower,self.upper,self.parameters
        if self.distribution=="fixed":
            x=np.full(n,a,dtype=np.float64)
        elif self.distribution=="uniform":
            x=rng.uniform(a,b,n)
        elif self.distribution=="triangular":
            x=rng.triangular(a,p["mode"],b,n)
        elif self.distribution=="truncated_normal":
            mu,sd=p["location"],p["sd"]
            x=truncnorm.rvs((a-mu)/sd,(b-mu)/sd,loc=mu,scale=sd,size=n,random_state=rng)
        elif self.distribution=="beta":
            x=a+(b-a)*rng.beta(p["alpha"],p["beta"],n)
        else:
            if indices is None:
                indices=rng.integers(len(self.observations),size=n)
            x=np.asarray(self.observations)[indices]
        if not np.isfinite(x).all() or np.any((x<a)|(x>b)):
            raise ValueError("Draw outside declared support")
        return x*float(self.factor())


class Model(Strict):
    label: Literal["ILLUSTRATIVE_ONLY"]
    dependency: Literal["conditional_independence","aligned_empirical_blocks"]
    justification: str = Field(min_length=5,max_length=500)
    variables: list[Variable] = Field(min_length=1,max_length=64)

    @model_validator(mode="after")
    def compatible(self):
        vs=self.variables
        if len({v.id for v in vs})!=len(vs) or len({(v.group,v.quantity,v.material) for v in vs})!=len(vs):
            raise ValueError("Duplicate IDs or variable targets")
        blocks={v.joint for v in vs if v.joint}
        if bool(blocks)!=(self.dependency=="aligned_empirical_blocks") or not self.justification.strip():
            raise ValueError("Explicit dependency policy required")
        for block in blocks:
            sizes=[len(v.observations) for v in vs if v.joint==block]
            if len(sizes)<2 or len(set(sizes))!=1:
                raise ValueError("Pair empirical observations by row")
        return self


class Settings(Strict):
    iterations: int = Field(default=10000,ge=2,le=500000)
    seed: int = Field(default=42,ge=0,lt=2**63)
    chunk: int = Field(default=16384,ge=1,le=65536)
    mean_relative: float = Field(default=.002,gt=0,le=.1)
    sd_relative: float = Field(default=.03,gt=0,le=.2)
    tail_relative: float = Field(default=.005,gt=0,le=.1)
    min_samples: int = Field(default=5000,ge=1000)
    bit_generator: Literal["PCG64"]="PCG64"
    dtype: Literal["float64"]="float64"
    quantile_method: Literal["linear"]="linear"
