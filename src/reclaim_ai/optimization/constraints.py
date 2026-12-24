"""Signed residuals and common-unit equivalence groups for optional review limits."""
from typing import Literal
import numpy as np
from .schemas import Strict
from .baseline import require, TARGETS
from .objectives import PROFIT, BURDEN, SELECTED, BALANCE

TOL = 1e-10


class Rule(Strict):
    id: str
    category: Literal['economic','resource','recovery']
    metric: str
    unit: str
    direction: Literal['upper','lower']
    threshold: float | None
    tolerance: float
    scale: float
    group: str
    definition: str
    active: bool


def _rules(spec,base,bounds,maxima):
    limits = {x.id:x.threshold for x in spec.limits}
    registry,proofs = {},[]
    kg = spec.mass_g/1000
    profit = base[PROFIT]
    budget = base['expenditure']
    selected = TARGETS.get(spec.target)
    def add(key,metric,unit,scale,group=None,possible=None,domain=None):
        threshold = limits.get(key)
        upper = key.startswith('max_')
        tolerance = TOL
        if threshold is not None:
            if domain is not None:
                require(domain[0]<=threshold<=domain[1],'Invalid units or threshold for '+key)
            if possible is not None and (possible-threshold if upper else threshold-possible)>tolerance:
                proofs.append(f'{key} outside analytical bound {possible:.12g} {unit}')
        registry[key] = Rule(id=key,category=category,metric=metric,unit=unit,
            direction='upper' if upper else 'lower',threshold=threshold,tolerance=tolerance,
            scale=scale,group=group or metric,active=threshold is not None,
            definition=metric+(' <= limit' if upper else ' >= limit'))
    category = 'economic'
    upper = min(bounds[PROFIT][1],maxima['payable']-maxima['min_cost'])
    add('max_expenditure_eur','expenditure','EUR',budget,possible=maxima['min_cost'])
    add('max_expenditure_per_kg','expenditure_per_kg','EUR/kg',budget/kg,'expenditure',maxima['min_cost']/kg)
    add('min_profit_eur',PROFIT,'EUR',budget,possible=upper)
    add('min_profit_per_kg','profit_per_kg','EUR/kg',budget/kg,PROFIT,upper/kg)
    add('min_margin_percent','margin_percent','%',100,possible=100)
    add('min_payable_eur','payable','EUR',budget,possible=maxima['payable'])
    add('min_profit_gain_eur','profit_gain','EUR',budget,PROFIT,upper-profit)
    require(profit>1e-12 or 'min_profit_gain_percent' not in limits,'Undefined profit percentage')
    add('min_profit_gain_percent','profit_gain_percent','%',100*budget/profit if profit>1e-12 else 100,
        PROFIT,100*(upper-profit)/profit if profit>1e-12 else None)
    category = 'resource'
    add('max_resource_burden',BURDEN,'index',100,possible=bounds[BURDEN][0])
    add('min_burden_reduction','burden_reduction','index points',100,BURDEN,base[BURDEN]-bounds[BURDEN][0])
    add('max_processing_intensity','intensity','fraction',1,domain=(0,1))
    add('max_reprocessing_effort','effort','fraction',1,domain=(0,1))
    add('max_specialization','specialization','absolute displacement',.5,domain=(0,.5))
    category = 'recovery'
    for m in ('Cu','Au','Ag'):
        add('min_'+m.lower()+'_recovery',m,'fraction',1,possible=maxima[m],domain=(0,1))
    add('min_balanced_recovery',BALANCE,'fraction',1,possible=maxima[BALANCE],domain=(0,1))
    add('min_selected_recovery',SELECTED,'fraction',1,selected,maxima.get(selected),domain=(0,1))
    tracked = base['tracked']+base['loss']
    add('min_tracked_g','tracked','g',tracked,possible=maxima['tracked'])
    add('max_loss_g','loss','g',tracked,'tracked',tracked-maxima['tracked'])
    require(not limits.keys()-registry.keys(),'Unsupported constraints '+str(sorted(limits.keys()-registry.keys())))
    return tuple(registry.values()),tuple(proofs)


def _residuals(metrics,rules,n):
    g = np.empty((n,len(rules)))
    by_group = {}
    for j,rule in enumerate(rules):
        x = metrics[rule.metric]
        g[:,j] = x-rule.threshold if rule.direction=='upper' else rule.threshold-x
        v = np.maximum(g[:,j]-rule.tolerance,0)/rule.scale
        by_group[rule.group] = np.maximum(by_group.get(rule.group,0),v)
    return g,sum(by_group.values(),np.zeros(n))


def _diagnose(metrics,g,cv,rules):
    detail = {}
    flags = dict(economic=True,resource=True,recovery=True)
    failures = []
    for rule,residual in zip(rules,g):
        adjusted = max(0.,float(residual)-rule.tolerance)
        ok = adjusted==0
        flags[rule.category] &= ok
        message = f'{rule.definition} ({rule.threshold:g} {rule.unit})'
        if not ok:
            failures.append(rule.id+' failed '+message)
        detail[rule.id] = dict(actual=metrics[rule.metric],threshold=rule.threshold,unit=rule.unit,
            signed=float(residual),raw=max(0.,float(residual)),adjusted=adjusted,
            normalized=adjusted/rule.scale,feasible=ok,explanation=('Satisfied ' if ok else 'Violated ')+message)
    return dict(authorized=True,physical_valid=True,**flags,feasible=not failures,active=len(rules),
                violated=len(failures),failures=failures,aggregate=float(cv),constraints=detail)
