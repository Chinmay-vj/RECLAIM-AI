"""Shared scenario inputs, bounded numerical blocks and exact summary statistics."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter as clock
import numpy as np
import psutil
from scipy.stats import beta
from reclaim_ai.estimation.monte_carlo import stream
from ..constraints import _residuals
from ..objectives import PROFIT, BURDEN, BALANCE, SELECTED
from .registry import Candidate, METALS, COLUMNS, guard, require, profiles, fingerprint

TOL = 1e-10


def memory():
    info = psutil.Process().memory_info()
    return dict(rss=info.rss/2**20,peak=getattr(info,'peak_wset',info.rss)/2**20)


def estimated_mib(c,s,n,metrics=60):
    return (160*c*min(n,s)+c*n*metrics+30*n)*8/2**20


@dataclass(frozen=True,init=False,eq=False)
class Bank:
    def __init__(self,review,n,seed,mass=1000,disabled=False,role='demo',_saved=None):
        guard(review)
        require(type(n) is int and 2<=n<=500000 and type(seed) is int and 0<=seed<2**63
                and mass in (100,500,1000,2000) and type(disabled) is bool,'Invalid scenario request')
        require(role in ('smoke','historical','panel','sensitivity','profile','diagnostic','demo','fixed'),
                'Unknown stream role')
        cfg = review.config
        if role in cfg['streams']:
            require((n,seed,mass,disabled)==(cfg['draws'][role],cfg['streams'][role],1000,False),'Stream contamination')
        require(role in cfg['streams'] or seed not in cfg['streams'].values() or disabled,
                'Reserved seed, use the named bank')
        start = clock()
        route = review.p._model.source.route
        if _saved is None:
            draws = []
            for name,(a,b,c) in review.dist.items():
                path = ('variable/'+name if not name.endswith('_efficiency') else
                        f'recovery/{route.id}/{route.stages[0].id}/{name[:2]}')
                draws.append(np.full(n,b) if disabled else stream(seed,path).triangular(a,b,c,n))
            if mass!=1000:
                draws[0] *= mass/1000
            raw = np.column_stack(draws)
        else:
            raw = _saved
        generated = clock()-start
        require(raw.shape==(n,7) and raw.dtype==np.float64,'Scenario schema')
        for j,(lo,mid,hi) in enumerate(review.dist.values()):
            scale = mass/1000 if j==0 else 1.
            x = raw[:,j]
            require(((x>=lo*scale)&(x<=hi*scale)).all() and (not disabled or (x==mid*scale).all()),
                    'Unsupported input '+COLUMNS[j])
        require((raw[:,1:4].sum(1)<=1).all(),'Tracked fractions exceed unity')
        raw = np.frombuffer(raw.tobytes(),dtype='<f8').reshape(n,7)
        available = raw[:,0,None]*raw[:,1:4]
        other = raw[:,0]-available.sum(1)
        require((other>=0).all(),'Invalid uncharacterized mass')
        base = (available*raw[:,4:]/1000*review.p._prices*review.p._pay).sum(1)-raw[:,0]/1000*sum(review.costs.values())
        meta = dict(n=n,seed=seed,mass=mass,disabled=disabled,role=role,protocol=cfg['protocol'],
            generator='PCG64',columns=list(COLUMNS),dtype='float64',distribution=fingerprint(dict(review.dist)),
            content=sha256(raw.tobytes()).hexdigest(),source=review.source)
        meta['id'] = fingerprint(meta)
        for a in (available,other,base):
            a.flags.writeable = False
        for name,value in dict(raw=raw,available=available,other=other,base=base,review=review,
                meta=meta,n=n,generated=generated,preprocessed=clock()-start-generated).items():
            object.__setattr__(self,name,value)


def _primary(b,z):
    return np.where(z==0,b,b/(b+(1-b)*np.exp(-z)))


def _blend(r,w):
    require(np.isfinite(w) and 0<=w<=1,'Invalid linear weight')
    return w*r+(1-w)*r*r


def _ratio(a,b):
    return np.divide(a,b,out=np.zeros_like(a),where=b>1e-12)


def _block(review,bank,cs,sl,k,w,times):
    start = clock()
    i,t,r = np.array([c.controls for c in cs],float).T[:,:,None]
    t = t-.5
    mass = bank.raw[sl,0]
    kg = mass/1000
    b = bank.raw[sl,4:]
    available = bank.available[sl]
    signs = np.array([[1 if m==c.problem.target else -k['coupling'] for m in METALS] for c in cs])
    z = k['strength']*(i-.5)+k['tilt']*signs*t
    q = _primary(b,z[:,None,:])
    fraction = -np.expm1(-k['rate']*r[:,:,None])
    eta = q+(1-q)*fraction
    times['recovery'] += clock()-start
    start = clock()
    primary = available*q
    residual = available-primary
    secondary = residual*fraction
    recovered = primary+secondary
    loss = residual-secondary
    tracked = recovered.sum(2)
    remaining = loss.sum(2)
    feed_err = tracked+remaining+bank.other[sl]-mass
    metal_err = recovered+loss-available
    invalid = ((eta<0)|(eta>1)|(secondary<0)|(primary<0)|(secondary>residual)|
               (loss<0)|(abs(metal_err)>TOL)|~np.isfinite(eta)).any(2) | (abs(feed_err)>TOL)
    if invalid.any():
        j,s = np.argwhere(invalid)[0]
        raise ArithmeticError(f'Physical failure {cs[j].label} {bank.meta["id"]} row {sl.start+s}')
    times['accounting'] += clock()-start
    start = clock()
    value = recovered/1000*review.p._prices
    gross = value.sum(2)
    pay = (value*review.p._pay).sum(2)
    processing = review.costs['processing']*(1+k['cost_i']*(i*i-.25)+k['cost_p']*t*t+k['cost_r']*_blend(r,w))
    unit = sum(review.costs.values())-review.costs['processing']+processing
    cost = unit*kg
    profit = pay-cost
    gain = profit-bank.base[sl]
    burden = 100*(1+k['burden_i']*(i-.5)+k['burden_p']*abs(t)+k['burden_r']*r)
    require(np.isfinite(profit).all() and (cost>=0).all() and (pay>=0).all(),'Invalid economics')
    out = dict(gross=gross,payable=pay,expenditure=cost,operating_profit=profit,profit_gain=gain,
        profit_per_kg=profit/kg,expenditure_per_kg=cost/kg,gross_per_kg=gross/kg,payable_per_kg=pay/kg,
        arithmetic=eta.mean(2),minimum=eta.min(2),tracked=tracked,loss=remaining,balanced_recovery=np.cbrt(eta.prod(2)),feed_error=feed_err,
        metal_error=abs(metal_err).max(2),metal_relative=(abs(metal_err)/available).max(2),
        gross_error=gross-(recovered*np.asarray(review.p._prices)).sum(2)/1000,
        payable_error=pay-gross*review.p._pay[0],profit_error=profit+cost-pay,
        margin_percent=_ratio(100*profit,pay),profit_gain_percent=_ratio(100*gain,bank.base[sl]),
        margin_defined=pay>1e-12,gain_defined=np.broadcast_to(bank.base[sl]>1e-12,profit.shape),
        physical_valid=~invalid)
    for key,x in dict(resource_burden=burden,burden_reduction=100-burden,intensity=i,
            specialization=abs(t),effort=r,feed=mass,uncharacterized=bank.other[sl],
            available=available.sum(1)).items():
        out[key] = np.broadcast_to(x,profit.shape)
    for j,m in enumerate(METALS):
        out[m] = eta[:,:,j]
        for name,x in [('primary',primary),('secondary',secondary),('recovered',recovered),('unrecovered',loss)]:
            out[m+'_'+name] = x[:,:,j]
        out[m+'_available'] = np.broadcast_to(available[:,j],profit.shape)
    for name,amount in review.costs.items():
        out['cost_'+name] = np.broadcast_to((processing if name=='processing' else amount)*kg,profit.shape)
    times['economics'] += clock()-start
    return out


def _constraints(c,d):
    n = len(d[PROFIT])
    if c.problem.target:
        d[SELECTED] = d[c.problem.target]
    rules = c.problem.active
    for r in rules:
        if r.metric in ('margin_percent','profit_gain_percent'):
            require(d['margin_defined' if r.metric=='margin_percent' else 'gain_defined'].all(),'Undefined constraint')
    g,cv = _residuals(d,rules,n)
    for j,r in enumerate(rules):
        d['G_'+r.id] = g[:,j]
        d['pass_'+r.id] = g[:,j]<=r.tolerance
    d.update(CV=cv,feasible=cv==0)
    return d


def batches(review,bank,candidates,count=None,cb=8,sb=1024,profile='nominal',weight=0.,times=None,progress=False):
    guard(review)
    require(type(bank) is Bank and bank.review is review and fingerprint({k:v for k,v in bank.meta.items()
            if k!='id'})==bank.meta['id'],'Foreign or altered bank')
    n = bank.n if count is None else count
    require(type(n) is int and 2<=n<=bank.n and type(cb) is int and type(sb) is int and min(cb,sb)>0
            and candidates and len({c.label for c in candidates})==len(candidates),'Invalid batch')
    require(all(type(c) is Candidate and c.problem._model is review.p._model and
                c.problem.spec.mass_g==bank.meta['mass'] for c in candidates),'Incompatible context or mass')
    options = profiles(review)
    require(profile in options,'Unsupported sensitivity')
    times = defaultdict(float) if times is None else times
    cfg = review.config
    width = min(cb,len(candidates))
    metrics = 65+2*max(len(c.problem.active) for c in candidates)
    while width>1 and estimated_mib(width,sb,n,metrics)>cfg['memory_MiB']:
        width //= 2
    require(estimated_mib(width,sb,n,metrics)<=cfg['memory_MiB'],'Reduce scenario chunk')
    started = clock()
    for j in range(0,len(candidates),width):
        cs = candidates[j:j+width]
        stored = {}
        for offset in range(0,n,sb):
            sl = slice(offset,min(n,offset+sb))
            block = _block(review,bank,cs,sl,options[profile],weight,times)
            if not stored:
                stored = {k:np.empty((len(cs),n),v.dtype) for k,v in block.items()}
            for k,v in block.items():
                stored[k][:,sl] = v
            if progress and (offset==0 or sl.stop==n or offset//sb%32==0):
                done = j*n+len(cs)*sl.stop
                elapsed = clock()-started
                print(profile,'lambda',weight,cs[0].label,'batch through',j+len(cs),'/',len(candidates),
                      'draws',sl.stop,'/',n,'evaluations',done,'failures 0',round(done/elapsed),'/s',
                      'RSS MiB',round(memory()['rss'],1),'s',round(elapsed,3),'ETA',
                      round(elapsed*(len(candidates)*n-done)/done,2),flush=True)
        for index,c in enumerate(cs):
            start = clock()
            row = _constraints(c,{k:v[index] for k,v in stored.items()})
            times['constraints'] += clock()-start
            yield c,row


def stats(x):
    x = np.asarray(x)
    require(x.ndim==1 and len(x)>1 and np.isfinite(x).all(),'Invalid statistics')
    n = len(x)
    fixed = x.min()==x.max()
    mean = float(x[0] if fixed else x.mean())
    var = 0. if fixed else float(x.var(ddof=1))
    se = (var/n)**.5
    q = [2.5,5,10,25,50,75,90,95,97.5]
    quantiles = dict(zip(['p'+str(v) for v in q],np.percentile(x,q,method='linear').tolist()))
    return dict(n=n,mean=mean,median=quantiles['p50'],sd=var**.5,variance=var,min=float(x.min()),
        max=float(x.max()),mcse=se,mean_normal95=[mean-1.96*se,mean+1.96*se],**quantiles)


def frequency(mask):
    n = len(mask)
    k = int(mask.sum())
    return dict(count=k,n=n,frequency=k/n,upper95=float(beta.ppf(.95,k+1,n-k)) if k<n else 1.,
                lower95=float(beta.ppf(.05,k,n-k+1)) if k else 0.)


def summary(d):
    metrics = {k:stats(v) for k,v in d.items() if v.dtype.kind!='b' and
        (k!='margin_percent' or d['margin_defined'].all()) and
        (k!='profit_gain_percent' or d['gain_defined'].all())}
    events = {k:frequency(v) for k,v in d.items() if v.dtype.kind=='b'}
    events.update(negative=frequency(d[PROFIT]<0),outperform=frequency(d['profit_gain']>0))
    ratio = metrics[PROFIT]['mean']/(metrics['feed']['mean']/1000)
    return dict(metrics=metrics,events=events,ratio_of_means=ratio,
                normalization_gap=metrics['profit_per_kg']['mean']-ratio)

