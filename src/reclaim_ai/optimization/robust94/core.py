"""Common-bank summaries, exact tails and reliability screens."""
import json
import math
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np
from scipy.special import betaincinv
from ..uncertainty94.registry import ROOT, OUT as OLD, Candidate, TARGETS, digest, require, fingerprint, guard
from ..uncertainty94.simulation import batches, Bank, memory
from ..search93.pareto import front, hypervolume

OUT = ROOT/'reports/phase_9_4b'
PIN = 'db38852913492f88219274d0552dcd51afce8320a6ef4a930689fa114e53647b'
CFG = ROOT/'configs/phase_9_4b_demo.json'
AXES = dict(R1=['profit'],R2=['profit'],R3=['tail'],R4=['profit','tail'],
            R5=['profit','burden'],R6=['profit','balanced','burden'],
            R7=['profit','tail','burden'],R8=['profit','Au','burden'],R9=['tail','Au','burden'])
LEVELS = (.9,.95,.99)


def prior():
    require(digest(OLD/'artifact_fingerprints.json')==PIN,'Prior manifest changed')
    for path,h in load(OLD/'artifact_fingerprints.json').items():
        require(digest(ROOT/path)==h,'Prior drift '+path)


def load(path):
    return json.loads(path.read_bytes())


def default(x):
    if isinstance(x,np.ndarray):
        return x.tolist()
    if isinstance(x,np.generic):
        return x.item()
    raise TypeError(type(x))


def save(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,default=default,allow_nan=False,ensure_ascii=False),encoding='utf8')
    tmp.replace(path)


def checkpoint(path,key,state=None):
    if state is None:
        obj = load(path)
        require(obj['key']==key and obj['hash']==fingerprint([key,obj['state']]),'Checkpoint mismatch '+str(path))
        return obj['state']
    state = json.loads(json.dumps(state,default=default,allow_nan=False))
    save(path,dict(key=key,state=state,hash=fingerprint([key,state])))


def cvar(values,alpha=.05,reference=False):
    x = np.asarray(values,float)
    require(x.ndim==1 and len(x)>0 and np.isfinite(x).all() and 0<alpha<=1,'Invalid tail')
    mass = alpha*len(x)
    if mass<=1:
        return float(min(x) if reference else x.min())
    if reference:
        return math.fsum(v*min(1,max(0,mass-i)) for i,v in enumerate(sorted(x)))/mass
    k = int(mass)
    if k==len(x):
        return float(x.mean())
    y = np.partition(x,k)
    return float((y[:k].sum()+(mass-k)*y[k])/mass)


@lru_cache(maxsize=50000)
def interval(k,n):
    require(0<=k<=n and n>0,'Invalid count')
    return (float(betaincinv(k,n-k+1,.05)) if k else 0.,
            float(betaincinv(k+1,n-k,.95)) if k<n else 1.)


def event(mask,v):
    n,k = len(mask),int(mask.sum())
    lo,hi = interval(k,n)
    return dict(success=k,failure=n-k,p=k/n,q=(n-k)/n,lo=lo,hi=hi,violation_upper=1-lo,
                mean=float(v.mean()),maximum=float(v.max()),conditional=float(v.sum()/(n-k)) if k<n else 0.)


def chance(d,rules):
    joint = np.ones(len(d['CV']),bool)
    m = {}
    for rule in rules:
        x = d['G_'+rule.id]
        require(np.isfinite(x).all(),'Invalid residual')
        ok = x<=rule.tolerance
        require(np.array_equal(ok,d['pass_'+rule.id]),'Mask mismatch')
        joint &= ok
        m[rule.id] = event(ok,np.maximum(x-rule.tolerance,0))
    require(np.array_equal(joint,d['feasible']),'Joint mismatch')
    return dict(marginal=m,vacuous=not rules,**event(joint,d['CV']))


def pid(target,x):
    return sha256(target.encode()+np.asarray(x,dtype='<f8').tobytes()).hexdigest()


def candidate(r,t,x):
    return Candidate(pid(t,x),r.groups[t]['E10' if t=='GOLD' else 'E1'],tuple(x),'physical')


def summarize(c,d,detail=False):
    p = d['operating_profit']
    require(d['physical_valid'].all() and np.isfinite(p).all() and np.ptp(d['resource_burden'])==0,'Invalid row')
    tail = cvar(p)
    result = dict(profit=p.mean(),tail=tail,burden=d['resource_burden'][0],balanced=d['balanced_recovery'].mean(),
                  **{k:d[k].mean() for k in ['Cu','Au','Ag','tracked','expenditure','profit_per_kg']},
                  chance=chance(d,c.problem.active),negative=(p<0).mean(),sd=p.std(ddof=1),gap=p.mean()-tail,
                  ratio=p.mean()*1000/d['feed'].mean())
    if detail:
        from ..uncertainty94.simulation import summary
        result.update(summary=summary(d),tail01=cvar(p,.01),tail10=cvar(p,.10),
                      percentiles=dict(zip('1 2.5 5 10 90 95 97.5 99'.split(),np.percentile(p,[1,2.5,5,10,90,95,97.5,99]))),
                      win=(d['profit_gain']>0).mean(),gain=d['profit_gain'].mean(),
                      gain_se=d['profit_gain'].std(ddof=1)/np.sqrt(len(p)))
    return result


def evaluate(r,b,cs,n,detail=False,profile='nominal',weight=0.,cb=8):
    guard(r)
    for c,d in batches(r,b,cs,n,cb,2048,profile,weight):
        yield c,summarize(c,d,detail),d


def fitness(rows,e,level=.95,method='lo'):
    f = np.array([[s[k] if k=='burden' else -s[k] for k in AXES[e]] for s in rows],float).reshape(-1,len(AXES[e]))
    cv = np.zeros(len(rows))
    if e=='R2':
        cv = np.maximum(floats(rows,'burden')-100-1e-10,0)/100
    if e in ('R8','R9'):
        require(all(not s['chance']['vacuous'] for s in rows),'E10 required')
        # Lexicographic ranks for shortfall then normalized mean excess.
        keys = [(level-s['chance'][method],s['chance']['mean']) for s in rows]
        ranks = {v:i+1 for i,v in enumerate(sorted(set(keys))) if v[0]>0}
        cv = np.array([ranks.get(v,0) for v in keys],float)
    return f,cv


def floats(rows,k):
    return np.array([x[k] for x in rows])


def efficient(f,cv):
    ids = np.flatnonzero(cv==0)
    return ids[front(f[ids])]

