"""Float64 TOPSIS, independent scalar calculation and data weights."""
import math
from functools import lru_cache
import numpy as np
from ..baseline import require

SIGN = (1,1,-1,1)
TOL = 1e-12


def weights(raw,n):
    a = np.asarray(raw,dtype=float)
    require(a.shape==(n,) and np.isfinite(a).all() and a.min()>=0 and a.max()>0,'Invalid weights')
    a = a/a.max()
    return a/a.sum()


def varying(x):
    scale = np.max(np.abs(x),axis=0)
    y = x/np.where(scale>0,scale,1.)
    return np.ptp(y,axis=0)>1e-14


def normalize(x,directions,kind='vector',reference=None):
    x = np.asarray(x,float)
    d = np.asarray(directions)
    require(x.ndim==2 and x.shape[1]==len(d) and np.isfinite(x).all() and
            np.isin(d,[-1,1]).all() and kind in ('vector','minmax','reference'),'Matrix or method')
    active = varying(x)
    scale = np.max(np.abs(x),axis=0)
    y = x/np.where(scale>0,scale,1.)
    if kind=='vector':
        z = y/np.where(active,np.linalg.norm(y,axis=0),1.)
        direction = d
    else:
        if kind=='reference':
            require(reference is not None,'Missing reference')
            ref = np.asarray(reference,float)
            require(ref.ndim==2 and ref.shape[1]==len(d) and np.isfinite(ref).all(),'Invalid reference')
            lo,hi = ref.min(0),ref.max(0)
            require(np.all(varying(ref)|~active),'Missing reference spread')
            y = x
        else:
            lo,hi = y.min(0),y.max(0)
        z = np.where(d>0,y-lo,hi-y)/np.where(active,hi-lo,1.)
        direction = np.ones(len(d))
    z[:,~active] = 0
    return z,direction,active


@lru_cache(maxsize=512)
def prepared(rows,directions,kind,ref):
    z,d,mask = normalize(rows,directions,kind,ref)
    high = np.where(d>0,z.max(0),z.min(0))
    low = np.where(d>0,z.min(0),z.max(0))
    for v in (z,mask,high,low):
        v.setflags(write=False)
    return z,mask,high,low


def prep(x,d=SIGN,kind='vector',ref=None):
    return prepared(tuple(map(tuple,x)),tuple(d),kind,tuple(map(tuple,ref)) if ref is not None else None)


def data_weights(x,d,method):
    x = np.asarray(x,float)
    require(method in ('entropy','critic'),'Unknown estimator')
    if len(x)<2:
        return dict(weights=None,reason='At least two alternatives required')
    z,_,mask = normalize(x,d,'minmax')
    y = z[:,mask]
    result = dict(oriented=z,active=np.flatnonzero(mask),weights=None)
    if not mask.any():
        return result | dict(reason='No spread')
    if method=='entropy':
        p = y/y.sum(0)
        entropy = -(p*np.log(p,where=p>0,out=np.zeros_like(p))).sum(0)/np.log(len(z))
        info = np.maximum(0.,1-entropy)
        result.update(probabilities=p,entropy=entropy)
    else:
        if y.shape[1]<2:
            return result | dict(reason='CRITIC requires two varying criteria')
        sd = y.std(0,ddof=1)
        corr = np.corrcoef(y,rowvar=False)
        if not np.isfinite(corr).all():
            return result | dict(reason='Undefined correlation')
        info = sd*np.maximum(0.,1-corr).sum(1)
        result.update(sd=sd,correlation=corr)
    result['information'] = info
    if info.sum()<=1e-14:
        return result | dict(reason='Zero information')
    w = np.zeros(len(mask))
    w[mask] = info/info.sum()
    return result | dict(weights=w)


def hybrid(pref,data,alpha):
    require(np.isfinite(alpha) and 0<=alpha<=1,'Invalid alpha')
    return alpha*weights(pref,len(pref))+(1-alpha)*weights(data,len(pref))


def groups(scores,ids):
    order = sorted(range(len(ids)),key=lambda i:(-scores[i],ids[i]))
    result = []
    for j,i in enumerate(order):
        if not j or scores[order[j-1]]-scores[i]>TOL:
            result.append(dict(rank=j+1,ids=[]))
        result[-1]['ids'].append(ids[i])
    for g in result:
        g['ids'].sort()
    return result


def solve(x,ids,raw,d=SIGN,kind='vector',ref=None):
    empty = dict(ids=list(ids),groups=[],preferred=[],scores=None)
    if len(set(ids))!=len(ids) or len(x)!=len(ids):
        return empty | dict(status='INSUFFICIENT_EVIDENCE',reason='Duplicate IDs or shape mismatch')
    if not len(ids):
        return empty | dict(status='NO_ELIGIBLE_ALTERNATIVE')
    try:
        w = weights(raw,len(d))
    except (TypeError,ValueError,OverflowError):
        return empty | dict(status='INVALID_PREFERENCE_CONFIGURATION')
    try:
        x = np.asarray(x,float)
        z,mask,hi,lo = prep(x,d,kind,ref)
    except (ValueError,TypeError,OverflowError):
        return empty | dict(status='INSUFFICIENT_EVIDENCE')
    if len(ids)==1:
        return empty | dict(status='SINGLE_ELIGIBLE_ALTERNATIVE',preferred=list(ids))
    use = mask & (w>0)
    out = empty | dict(original=x,normalized=z,active=np.flatnonzero(use),constant=np.flatnonzero(~mask),
                       zero_weight=np.flatnonzero(w==0),raw_weights=raw)
    if not use.any():
        return out | dict(status='NO_DISCRIMINATING_CRITERIA')
    w = weights(np.where(use,w,0.),len(d))
    pos,neg = (z-hi)*w,(z-lo)*w
    dp,dn = np.hypot.reduce(pos,axis=1),np.hypot.reduce(neg,axis=1)
    if np.any(dp+dn<=np.finfo(float).tiny):
        return out | dict(status='NO_DISCRIMINATING_CRITERIA')
    scores = dn/(dp+dn)
    require(np.isfinite(scores).all() and (scores>=0).all() and (scores<=1).all(),'Invalid score')
    ranks = groups(scores,ids)
    return out | dict(status='RANKED',groups=ranks,preferred=ranks[0]['ids'],scores=scores,
        weights=w,weighted=z*w,positive=hi*w,negative=lo*w,d_positive=dp,d_negative=dn,
        positive_components=pos**2,negative_components=neg**2)


def scalar(x,raw,d=SIGN,kind='vector',ref=None):
    cols = list(zip(*x))
    w = [float(v)/math.fsum(raw) for v in raw]
    rows = [[] for _ in x]
    for j,col in enumerate(cols):
        base = list(zip(*ref))[j] if kind=='reference' else col
        l,h = min(base),max(base)
        for i,v in enumerate(col):
            if max(col)==min(col):
                r = 0.
            elif kind=='vector':
                r = d[j]*v/math.hypot(*col)
            else:
                r = ((v-l) if d[j]==1 else (h-v))/(h-l)
            rows[i].append(w[j]*r)
    high,low = list(map(max,zip(*rows))),list(map(min,zip(*rows)))
    return [math.dist(v,low)/(math.dist(v,low)+math.dist(v,high)) for v in rows]


def dominance(x,d,s):
    y = np.asarray(x)*d
    dom = (y[:,None]>=y).all(2)&(y[:,None]>y).any(2)
    require(not np.any(dom & (s[:,None]+TOL<s)),'Dominance inversion')
    return int(dom.sum())

