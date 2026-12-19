"""Paired financial and conditional mechanical benchmark propagation."""
from time import perf_counter
import numpy as np
from scipy.stats import beta
from reclaim_ai.estimation.diagnostics import summarize, convergence, sensitivity
from reclaim_ai.recovery.coverage import require
from .evidence import METALS, prices
from .finance import REQUIRED

SIZES = (10000,25000,50000,100000)


def risk(profit):
    n = len(profit)
    require(n>0 and np.isfinite(profit).all(),'INVALID_PROFIT')
    negative = profit<0
    count = int(negative.sum())
    # One-sided exact binomial bounds, conditional on IID simulated inputs.
    bounds = {}
    for label,k in [('negative',count),('positive',int((profit>0).sum())),('nonnegative',n-count)]:
        lower = float(beta.ppf(.05,k,n-k+1)) if k else 0.
        upper = float(beta.ppf(.95,k+1,n-k)) if k<n else 1.
        bounds[label] = dict(probability=k/n,lower95=lower,upper95=upper,
                             precise=max(k/n-lower,upper-k/n)<=.002)
    return dict(n=n,negative_count=count,probabilities=bounds,
                expected_loss=float(np.maximum(-profit,0).mean()),
                conditional_mean_loss=float(-profit[negative].mean()) if count else None,
                warning='Finite hypothetical draws only. Zero observations cannot exclude a loss.')


def compute(inputs,recovered,commercial,indicators,times):
    start = perf_counter()
    mass = inputs['mass']/1000
    require(mass.ndim==1 and np.isfinite(mass).all() and (mass>0).all(),'INVALID_FEED')
    require(set(recovered)==set(METALS) and all(x.shape==mass.shape and np.isfinite(x).all()
            and (x>=0).all() for x in recovered.values()) and (sum(recovered.values())<=mass*1000).all(),
            'MISALIGNED_OR_NONPHYSICAL')
    rates = prices()
    values = {m+'_value':recovered[m]/1000*float(rates[m].per_kg) for m in METALS}
    values['gross'] = sum(values.values())
    if commercial is not None:
        require(commercial.saleable and set(commercial.payable)==set(METALS) and
                {e.category for e in commercial.costs}==REQUIRED and
                all(e.unit=='per_kg_PCB' and e.status!='unknown' for e in commercial.costs),
                'UNSUPPORTED_COMMERCIAL_INPUT')
        values['revenue'] = sum(values[m+'_value']*float(commercial.payable[m]) for m in METALS)
        values['cost'] = mass*sum(float(e.amount) for e in commercial.costs if e.amount is not None)
        values['profit'] = values['revenue']-values['cost']
        values['break_even_expenditure'] = values['revenue']
        if (values['revenue']>0).all():
            values['margin_percent'] = 100*values['profit']/values['revenue']
    times['economic_propagation'] = perf_counter()-start
    start = perf_counter()
    env = {}
    for i in indicators:
        if i.benchmark_eligible:
            require(i.basis=='processed PCB' and i.boundary=='study mechanical separation process',
                    'WRONG_STUDY_BOUNDARY')
            env[i.metric] = mass*float(i.value_per_kg)
    times['environmental_propagation'] = perf_counter()-start
    require(all(np.isfinite(x).all() for x in [*values.values(),*env.values()]),'NONFINITE_OUTPUT')
    return values,env


def validate_moments(inputs,recovered,values,env,indicators):
    matrix = np.stack([recovered[m] for m in METALS])
    p = np.array([float(prices()[m].per_kg)/1000 for m in METALS])
    cov = np.cov(matrix,ddof=1)
    checks = {}

    def verify(name,x,u,v):
        observed = [float(x.mean()),float(x.var(ddof=1))]
        np.testing.assert_allclose(observed,[u,v],rtol=1e-11,atol=1e-18)
        checks[name] = dict(expected_mean=float(u),expected_variance=float(v),
                            observed_mean=observed[0],observed_variance=observed[1],passed=True)

    for m,row,price in zip(METALS,matrix,p):
        verify(m+'_value',values[m+'_value'],price*row.mean(),price**2*row.var(ddof=1))
    verify('gross',values['gross'],p@matrix.mean(axis=1),p@cov@p)
    checks['mass_covariance_g2'] = cov.tolist()
    if 'profit' in values:
        y,z = values['revenue'],values['cost']
        yz = float(np.cov(y,z,ddof=1)[0,1])
        verify('profit',values['profit'],y.mean()-z.mean(),y.var(ddof=1)+z.var(ddof=1)-2*yz)
        checks['revenue_cost_covariance'] = yz
    mass = inputs['mass']/1000
    for i in indicators:
        if i.metric in env:
            f = float(i.value_per_kg)
            verify(i.metric,env[i.metric],mass.mean()*f,mass.var(ddof=1)*f*f)
    return checks


def diagnose(x,cfg):
    # If zero is in the support, use the 95th absolute percentile as a fixed scale.
    scale = float(np.quantile(abs(x),.95)) if x.min()<=0<=x.max() or abs(x.mean())<.01*x.std() else None
    history = convergence(x,cfg)
    points = history['checkpoints']
    if scale:
        for p in points:
            for k in ('mean','low','high'):
                delta = p['changes'][k]['absolute']
                if k!='mean' and p['order_statistic_95'][k] is None:
                    p['checks'][k] = False
                    continue
                width = (1.96*p['mean_mcse'] if k=='mean' else
                         max(abs(z-p['values'][k]) for z in p['order_statistic_95'][k]))
                tol = cfg.mean_relative if k=='mean' else cfg.tail_relative
                p['checks'][k] = bool(delta is not None and max(delta,width)<=tol*scale)
    nested = {}
    for j,p in enumerate(points):
        if p['n'] in SIZES:
            pair = points[j-1:j+1]
            nested[p['n']] = {k:all(row['checks'][k] for row in pair) for k in p['checks']}
    status = history['status']
    if scale and len(x)>=cfg.min_samples and len(x) in nested:
        status = 'CONVERGED' if all(nested[len(x)].values()) else 'NOT_CONVERGED'
    return dict(status=status,scale=scale,criteria_by_size=nested,
                checkpoints=[p for p in points if p['n']>=5000])


def diagnostics(inputs,recovered,values,env,indicators,cfg,times):
    start = perf_counter()
    units = {i.metric:i.unit for i in indicators}
    data = values | env
    stats = {k:summarize(x,units.get(k,'%' if k=='margin_percent' else 'EUR')) for k,x in data.items()}
    risk_history = {n:risk(values['profit'][:n]) for n in SIZES if n<=cfg.iterations} if 'profit' in values else {}
    times['statistics'] = perf_counter()-start
    start = perf_counter()
    decisions = {k:diagnose(x,cfg) for k,x in data.items()}
    if risk_history:
        last = list(risk_history.values())[-2:]
        passed = len(last)==2 and all(z['precise'] for r in last for z in r['probabilities'].values())
        decisions['probabilities'] = dict(status='CONVERGED' if passed else 'NOT_CONVERGED',
                                           absolute_precision=.002,history=risk_history)
    times['convergence'] = perf_counter()-start
    start = perf_counter()
    ranks = {k:sensitivity(inputs,data[k]) for k in ['gross','revenue','profit',*env] if k in data}
    times['sensitivity'] = perf_counter()-start
    return stats,decisions,ranks,risk_history
