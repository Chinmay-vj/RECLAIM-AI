"""Decimal TOPSIS on serialized inputs, separate from operational arithmetic."""
from .core import *
from decimal import localcontext
from ..decision95.interface import Request,Engine
from ..decision95.topsis import scalar
from collections import defaultdict
def decimal_file(n):return json.loads(path('5',n+'.json').read_text(encoding='utf8'),parse_float=D)
def norm(w):
    require(len(w)==4 and all(D(v).is_finite() and v>=0 for v in w) and sum(w)>0,'weights')
    return [D(v)/sum(w) for v in w]
def matrix(pop,ids,keys):return [[D(pop[i][k]) for k in keys] for i in ids]
def compute(x,raw,kind='vector',ref=None):
    require(kind in ('vector','minmax','reference') and len(x)>1,'domain')
    sign=[1,1,-1,1]
    cols=[];active=[];anchors=[]
    for j,c in enumerate(zip(*x)):
        a=[r[j] for r in ref] if kind=='reference' else c
        lo,hi=min(a),max(a)
        active.append(max(c)-min(c)>max(map(abs,c))*D('1e-14'))
        scale=sum(v*v for v in c).sqrt()
        anchors.append(scale if kind=='vector' else [lo,hi])
        if not active[-1]:col=[D(0)]*len(x)
        elif kind=='vector':col=[v/scale for v in c]
        else:col=[(v-lo if sign[j]>0 else hi-v)/(hi-lo) for v in c]
        cols.append(col)
    w=norm([D(v) if ok else D(0) for v,ok in zip(raw,active)])
    z=list(map(list,zip(*cols)))
    y=[[u*v for u,v in zip(row,w)] for row in z]
    pos=[];neg=[]
    for j,c in enumerate(zip(*y)):
        best,worst=max(c),min(c)
        if kind=='vector' and sign[j]<0:best,worst=worst,best
        pos.append(best);neg.append(worst)
    def dist(a):
        terms=[[(v-u)**2 for v,u in zip(row,a)] for row in y]
        return [sum(row).sqrt() for row in terms],terms
    p,pc=dist(pos);n,nc=dist(neg)
    return dict(original=x,normalized=z,weights=w,weighted=y,positive=pos,negative=neg,d_positive=p,d_negative=n,positive_components=pc,negative_components=nc,scores=[a/(a+b) for a,b in zip(n,p)],anchors=anchors)
def flat(x):
    if isinstance(x,(list,tuple)):
        for v in x:yield from flat(v)
    else:yield D(x)
def run():
    with localcontext() as ctx:
        ctx.prec=cfg['decimal']
        validate()
def validate():
    p=decimal_file('decision_protocol')
    pop={x['label']:x for x in p['population']}
    e=Engine('REVIEW',True)
    d=decimal_file('ranking_results')['rankings']
    nr=get('6a','near_tie_inputs')
    require(len({x['id'] for x in pop.values()})==len(pop)==19,'aliases')
    maxima=defaultdict(lambda:D(0));out=[];details={};empty=[]
    for k,v in d.items():
        stored=get('5','ranking_results')['rankings'][k]
        q=Request(**stored['evidence']['request'])
        fresh=json.loads(e.decide(q).json())
        require(fresh==stored,'typed replay '+k)
        ids=p['scopes'][q.scope]
        if not ids:
            require(not v['preferred'] and v['status']=='NO_ELIGIBLE_ALTERNATIVE','empty')
            empty.append(k);continue
        a=v['mathematics']
        require(ids==a['ids'] and nr[k]['scores']==stored['mathematics']['scores'],'mask')
        keys=p['criteria'].copy();keys[1]=q.recovery
        x=matrix(pop,ids,keys)
        ref=matrix(pop,p['scopes']['unrestricted'],keys) if q.normalization=='reference' else None
        w=a['raw_weights']
        if q.method=='preference':
            declared=v['evidence']['request']['custom'] if q.profile=='CUSTOM' else p['profiles'][q.profile]
            require(max(abs(i-j) for i,j in zip(norm(w),norm(declared)))<D('1e-14'),'preference')
        calc=compute(x,w,q.normalization,ref)
        independent=scalar([[float(y) for y in r] for r in x],list(map(float,w)),kind=q.normalization,ref=[[float(y) for y in r] for r in ref] if ref else None)
        err={}
        for name,values in calc.items():
            if name=='anchors':continue
            err[name]=max(abs(b-c) for b,c in zip(flat(values),flat(a[name]),strict=True))
            maxima[name]=max(maxima[name],err[name])
        for i,l in enumerate(ids):
            z=calc['scores'][i];h=D(a['scores'][i]);diff=abs(z-h)
            out.append(dict(case=k,label=l,scope=q.scope,method=q.method,kind=q.normalization,stored=h,decimal=z,scalar=independent[i],absolute=diff,relative=diff/abs(z) if z else None,scalar_diff=abs(float(h)-independent[i]),dp=calc['d_positive'][i],dn=calc['d_negative'][i]))
        details[k]=dict(errors=err,ids=ids,scores=calc['scores'],weights=calc['weights'],positive=calc['positive'],negative=calc['negative'])
    require(len(d)==154 and len(details)==148 and len(empty)==6,'record inventory')
    table('topsis_score_comparison',out)
    put('topsis_precision_validation.json',dict(records=len(d),ranked=len(details),empty=empty,maxima=dict(maxima),maximum_relative=max(v['relative'] or 0 for v in out),scalar_max=max(v['scalar_diff'] for v in out),digits=64,scope='JSON decimal tokens, conditional on serialized raw weighting inputs. No recovery of unavailable pre-serialization digits.',cases=details))
    print('B06',len(out),{k:float(v) for k,v in maxima.items()})
