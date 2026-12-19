"""Numerical precision diagnostics for IID joint draws."""
import numpy as np
from scipy.stats import rankdata, binom

PROBS=(.025,.05,.25,.5,.75,.95,.975)
NAMES=('p2.5','p5','p25','p50','p75','p95','p97.5')


def constant(x):
    return bool(np.ptp(x)<=32*np.finfo(float).eps*np.max(np.abs(x)))


def summarize(x,unit='g'):
    n=len(x)
    fixed=constant(x)
    mean=float(x[0] if fixed else x.mean())
    variance=0. if fixed else float(x.var(ddof=1))
    sd=variance**.5
    p=dict(zip(NAMES,np.quantile(x,PROBS,method='linear').tolist(),strict=True))
    return dict(n=n,unit=unit,mean=mean,median=p['p50'],minimum=float(x.min()),maximum=float(x.max()),
        sample_variance=variance,sd=sd,cv=sd/mean if mean else None,cv_reason=None if mean else 'ZERO_MEAN',
        percentiles=p,iqr=p['p75']-p['p25'],central90=[p['p5'],p['p95']],central95=[p['p2.5'],p['p97.5']],
        mean_mcse=sd/n**.5,interval_type='HYPOTHETICAL_MODEL_PERCENTILES')


def sensitivity(inputs,y):
    result=[]
    yr=None if constant(y) else rankdata(y,method='average')
    for name,x in inputs.items():
        reason='CONSTANT_OUTPUT' if yr is None else 'CONSTANT_INPUT' if constant(x) else None
        rho=None if reason else float(np.corrcoef(rankdata(x,method='average'),yr)[0,1])
        result.append(dict(input=name,n=len(y),rho=rho,absolute=abs(rho) if rho is not None else None,
                           reason=reason,rank=None))
    result.sort(key=lambda d:-(d['absolute'] if d['absolute'] is not None else -1))
    for i,r in enumerate(result):
        if r['rho'] is not None:
            r['rank']=i+1 if not i or r['absolute']!=result[i-1]['absolute'] else result[i-1]['rank']
    return result


def tail_band(x,p):
    # If B counts values below the population quantile, use [X_(l), X_(u+1)].
    l,u=binom.ppf([.025,.975],len(x),p).astype(int)
    if l<1 or u>=len(x):
        return None
    z=np.partition(x,[l-1,u])
    return [float(z[l-1]),float(z[u])]


def convergence(x,cfg):
    n=len(x)
    if constant(x):
        return dict(status='NOT_APPLICABLE',reason='CONSTANT_REALIZATIONS',checkpoints=[])
    checkpoints=[]
    for k in sorted({j for j in (100,500,1000,2500,5000,10000,25000,50000,100000,250000,n) if j<=n}):
        prefix=x[:k]
        lo,med,hi=np.quantile(prefix,[.025,.5,.975],method='linear')
        values=dict(mean=float(prefix.mean()),sd=float(prefix.std(ddof=1)),low=float(lo),median=float(med),high=float(hi))
        bands={a:tail_band(prefix,p) for a,p in [('low',.025),('high',.975)]}
        mcse=values['sd']/k**.5
        prev=checkpoints[-1]['values'] if checkpoints else None
        changes={}
        for field,v in values.items():
            delta=abs(v-prev[field]) if prev else None
            changes[field]=dict(absolute=delta,relative=delta/abs(v) if prev and v else None)
        def stable(field,tol):
            return changes[field]['relative'] is not None and changes[field]['relative']<=tol
        checks=dict(mean=stable('mean',cfg.mean_relative) and 1.96*mcse<=cfg.mean_relative*abs(values['mean']),
                    sd=stable('sd',cfg.sd_relative))
        for side,band in bands.items():
            checks[side]=bool(band and stable(side,cfg.tail_relative) and
                              max(abs(v-values[side]) for v in band)<=cfg.tail_relative*abs(values[side]))
        checkpoints.append(dict(n=k,values=values,mean_mcse=mcse,order_statistic_95=bands,changes=changes,checks=checks))
    sufficient=n>=cfg.min_samples and len(checkpoints)>=3
    passed={f:all(c['checks'][f] for c in checkpoints[-2:]) for f in ('mean','sd','low','high')}
    return dict(status='INSUFFICIENT_SAMPLES' if not sufficient else 'CONVERGED' if all(passed.values())
                else 'NOT_CONVERGED',criteria=passed,checkpoints=checkpoints)
