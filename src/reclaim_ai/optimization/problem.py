"""Fixed-context review evaluation. No search, ranking, penalties or preference weights."""
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
from types import MappingProxyType
import json
import numpy as np
from .baseline import ROOT, METALS, TARGETS, authorize, require
from .response_model import Model, Decision, decision, columns
from .objectives import (Spec, CLASS, TARGET_OPTIONS, PROFIT, BURDEN, BALANCE, SELECTED,
                         _means, _normalize, _registry)
from .constraints import _rules, _residuals, _diagnose, TOL

MANIFEST = ROOT/'reports/phase_9_1/artifact_fingerprints.json'
PIN = '2aac676a1a79290b59818f47ffcaf634185becc9ff6df462a1bad561d2c96476'


def verify_checkpoint():
    raw = MANIFEST.read_bytes()
    require(sha256(raw).hexdigest()==PIN,'Phase 9.1 manifest drift')
    pins = json.loads(raw)
    for name,digest in pins.items():
        require(sha256((ROOT/name).read_bytes()).hexdigest()==digest,'Phase 9.1 drift '+name)
    return len(pins)


class PhysicalError(ValueError):
    pass


class Context:
    __slots__ = ('_model',)

    def __init__(self,operating_mode='SCIENTIFIC',acknowledge_illustrative=False):
        try:
            authorize(operating_mode,acknowledge_illustrative)
        except ValueError as e:
            raise PermissionError(str(e)) from e
        verify_checkpoint()
        object.__setattr__(self,'_model',Model(operating_mode,acknowledge_illustrative))

    def __setattr__(self,name,value):
        raise AttributeError('Read-only context')

    def problem(self,spec):
        return Problem(self,spec)


@dataclass(frozen=True)
class Batch:
    X: np.ndarray
    original: np.ndarray
    F: np.ndarray
    normalized: np.ndarray
    G: np.ndarray
    CV: np.ndarray
    feasible: np.ndarray
    problem_id: str


def _matrix(rows,width):
    if not isinstance(rows,np.ndarray):
        raw = np.asarray(rows,dtype=object)
        require(all(type(v) in (int,float) or isinstance(v,(np.integer,np.floating)) for v in raw.flat),
                'Real numbers required, no booleans')
    a = np.asarray(rows)
    require(a.ndim==2 and a.shape[1]==width and a.dtype.kind in 'iuf','Invalid candidate matrix')
    require(np.isfinite(a).all() and ((a>=0)&(a<=1)).all(),'Decision bounds')
    return np.array(a,dtype=float,copy=True)


class Problem:
    def __setattr__(self,name,value):
        if getattr(self,'_sealed',False):
            raise AttributeError('Fixed evaluation problem')
        object.__setattr__(self,name,value)

    def __init__(self,context,spec):
        require(type(context) is Context and type(spec) is Spec,'Expected authenticated context and Spec')
        self.spec = spec = Spec.model_validate(spec.model_dump())
        self._model = context._model
        self.target = TARGETS.get(spec.target)
        self.axes = ('processing_intensity',)+(('target_metal_priority',) if self.target else ())+('reprocessing_effort',)
        self.names = spec.names
        self.id = sha256((PIN+spec.model_dump_json()).encode()).hexdigest()
        self._ref = self._model.reference(spec.mass_g,spec.target)
        self.center = tuple(getattr(self._ref.decision,k) for k in self.axes)
        self._mass = tuple(float(self._ref.contained_g[m]) for m in METALS)
        self._prices = tuple(float(self._model.source.valuation.materials[m].quote.per_kg) for m in METALS)
        self._pay = tuple(float(self._model.source.commercial.payable[m]) for m in METALS)
        self._k = MappingProxyType({n:float(v) for n,v in self._model._k.items()})
        k = self._k
        processing = float(self._ref.costs_eur['processing'])
        expense = float(self._ref.expenditure_eur)
        minimum = expense-processing*k['cost_i']*.25
        maximum = expense+processing*(.75*k['cost_i']+.25*k['cost_p']+k['cost_r'])
        payable = float(np.sum(np.array(self._mass)*self._prices*self._pay)/1000)
        bounds = {PROFIT:(-maximum,payable-minimum),SELECTED:(0.,1.),BALANCE:(0.,1.),
                  BURDEN:(100*(1-.5*k['burden_i']),100*(1+.5*k['burden_i']+.5*k['burden_p']+k['burden_r']))}
        start = perf_counter()
        self.registry = _registry(bounds)
        self.objective_seconds = perf_counter()-start
        self._sign = tuple(-1 if self.registry[n].direction=='MAX' else 1 for n in self.names)
        base = self._metrics(np.array([self.center]),np.array([columns(self._ref)]))
        self.baseline = MappingProxyType({n:float(v[0]) for n,v in base.items()})
        # Componentwise upper envelope, without claiming simultaneous attainability.
        eta = np.array([float(self._ref.recovery[m]) for m in METALS])
        limits = {item.id:item.threshold for item in spec.limits}
        def cap(name,default):
            return min(default,limits.get(name,default)+TOL)
        intensity = cap('max_processing_intensity',1.)
        priority = cap('max_specialization',.5)
        effort = cap('max_reprocessing_effort',1.)
        z = (intensity-.5)*k['strength']+priority*k['tilt']*np.array([
            (1 if m==self.target else k['coupling']) if self.target else 0 for m in METALS])
        q = eta/(eta+(1-eta)*np.exp(-z))
        top = 1-(1-q)*np.exp(-k['rate']*effort)
        ceiling = float(np.sum(top*np.array(self._mass)*self._prices*self._pay)/1000)
        maxima = dict(zip(METALS,top.tolist())) | {BALANCE:float(_means(top[None,:])[0][0]),
                  'tracked':float(top@self._mass),'min_cost':minimum,'payable':ceiling}
        start = perf_counter()
        self.rules,self.proofs = _rules(spec,self.baseline,bounds,maxima)
        self.active = tuple(r for r in self.rules if r.active)
        require(all(v>=0 for v in self._ref.costs_eur.values()) and minimum>=expense-processing,
                'Negative cost component possible')
        self.constraint_seconds = perf_counter()-start
        self._sealed = True

    def metadata(self):
        return dict(spec=self.spec.model_dump(mode='json'),problem_id=self.id,checkpoint=PIN,
            axes=self.axes,bounds=[[0,1]]*len(self.axes),center=self.center,
            allowed_process_targets=('BALANCED',) if self.spec.mode=='BALANCED_RECOVERY' else
                tuple(TARGETS) if SELECTED in self.names or any(r.metric==SELECTED for r in self.active) else TARGET_OPTIONS,
            selected_metal=self.target,objectives=[self.registry[n].model_dump() for n in self.names],
            constraints=[r.model_dump() for r in self.active],proofs=self.proofs,
            classification=CLASS,scientific_eligible=False,assumptions=list(self._k),
            provenance=dict(self._model._origin),authorized=True)

    def recovery_means(self,values):
        return tuple(float(x[0]) for x in _means(_matrix([values],3)))

    def _metrics(self,x,a):
        if a.shape!=(len(x),14) or not np.isfinite(a).all():
            raise ArithmeticError('Invalid mathematical output')
        eta,y,u = a[:,:3],a[:,3:6],a[:,6:9]
        gross,pay,cost,profit,burden = a[:,9:].T
        i,r = x[:,0],x[:,-1]
        t = x[:,1]-.5 if self.target else np.zeros(len(x))
        mass = np.asarray(self._mass)
        k = self._k
        base = np.array([float(self._ref.recovery[m]) for m in METALS])
        signs = np.array([1 if m==self.target else -k['coupling'] for m in METALS])
        z = k['strength']*(i[:,None]-.5)+k['tilt']*signs*t[:,None]
        primary = base/(base+(1-base)*np.exp(-z))
        residual = (1-primary)*mass*np.exp(-k['rate']*r[:,None])
        expected_cost = float(self._ref.expenditure_eur)+float(self._ref.costs_eur['processing'])*(
            k['cost_i']*(i*i-.25)+k['cost_p']*t*t+k['cost_r']*r*r)
        expected_b = 100*(1+k['burden_i']*(i-.5)+k['burden_p']*abs(t)+k['burden_r']*r)
        def same(a,b):
            return np.all(abs(a-b)<=TOL)
        if not (((a[:,:9]>=0).all() and (eta<=1).all() and (y<=mass).all()) and
                same(y+u,mass) and same(eta*mass,y) and same(u,residual) and
                same((y+u).sum(axis=1)+float(self._ref.uncharacterized_g),self.spec.mass_g) and
                (cost>=0).all() and (burden>=0).all() and same(cost,expected_cost) and same(burden,expected_b)):
            raise PhysicalError('Invalid inventory, residual, charge or burden')
        value = y*self._prices/1000
        if not (same(gross,value.sum(axis=1)) and same(pay,(value*self._pay).sum(axis=1))
                and same(pay-cost,profit) and (pay>0).all()):
            raise ArithmeticError('Historical financial identity failed')
        gm,mean,worst = _means(eta)
        kg = self.spec.mass_g/1000
        ref = float(self._ref.profit_eur)
        metrics = dict(zip(METALS,eta.T)) | {PROFIT:profit,BALANCE:gm,BURDEN:burden}
        metrics.update(arithmetic=mean,minimum=worst,profit_per_kg=profit/kg,expenditure=cost,
            expenditure_per_kg=cost/kg,gross=gross,payable=pay,margin_percent=100*profit/pay,
            profit_gain=profit-ref,burden_reduction=100-burden,tracked=y.sum(axis=1),loss=u.sum(axis=1),
            intensity=i,specialization=abs(t),effort=r)
        if ref>1e-12:
            metrics['profit_gain_percent'] = 100*(profit-ref)/ref
        if self.target:
            metrics[SELECTED] = metrics[self.target]
        return metrics

    def _scores(self,metrics):
        values = np.column_stack([metrics[n] for n in self.names])
        normal = np.column_stack([_normalize(metrics[n],*self.registry[n].bounds,s==-1)
                                  for n,s in zip(self.names,self._sign)])
        return values,values*self._sign,normal

    def evaluate_batch(self,rows,chunk=4096):
        require(type(chunk) is int and chunk>0,'Positive chunk size required')
        x = _matrix(rows,len(self.axes))
        n = len(x)
        values,f,norm = [np.empty((n,len(self.names))) for _ in range(3)]
        g,cv = np.empty((n,len(self.active))),np.empty(n)
        for start in range(0,n,chunk):
            sl = slice(start,start+chunk)
            block = x[sl]
            decisions = [self._decision(row) for row in block]
            metrics = self._metrics(block,self._model.numeric(decisions))
            values[sl],f[sl],norm[sl] = self._scores(metrics)
            g[sl],cv[sl] = _residuals(metrics,self.active,len(block))
        return Batch(x,values,f,norm,g,cv,cv==0,self.id)

    def _decision(self,row):
        return decision(row[0],row[1] if self.target else .5,row[-1],self.spec.target,self.spec.mass_g)

    def evaluate_candidate(self,row):
        if isinstance(row,Decision):
            row = Decision.model_validate(row.model_dump())
            require(row.mass_g==self.spec.mass_g and row.target_metal==self.spec.target,'Incompatible boundary')
            row = [getattr(row,k) for k in self.axes]
        x = _matrix([row],len(self.axes))
        comparison = self._model.evaluate(self._decision(x[0]))
        metrics = self._metrics(x,np.array([columns(comparison.candidate)]))
        raw,f,norm = self._scores(metrics)
        actual = {n:float(v[0]) for n,v in metrics.items()}
        def diagnose(data):
            g,cv = _residuals(data,self.active,1)
            return _diagnose(data,g[0],cv[0],self.active)
        warnings = list(self.proofs)
        if self.target and x[0,1]==.5:
            warnings.append('Neutral priority duplicates physical outcomes across target labels')
        return dict(metadata=self.metadata(),metrics=actual,original=raw[0].tolist(),F=f[0].tolist(),
            normalized=norm[0].tolist(),feasibility=diagnose(actual),reference_feasibility=diagnose(self.baseline),
            changes={n:v-self.baseline[n] for n,v in actual.items()},warnings=warnings,
            comparison=comparison.model_dump(mode='json'))

    def reference(self):
        return self.evaluate_candidate(self.center)

    def assess_sample(self,rows):
        batch = self.evaluate_batch(rows)
        status = ('PROVEN_INFEASIBLE' if self.proofs else 'KNOWN_FEASIBLE' if batch.feasible.any()
                  else 'NO_FEASIBLE_IN_SAMPLE')
        return dict(status=status,proofs=self.proofs,count=len(batch.X),feasible=int(batch.feasible.sum()),
                    violations={r.id:int((batch.G[:,j]>r.tolerance).sum()) for j,r in enumerate(self.active)})
