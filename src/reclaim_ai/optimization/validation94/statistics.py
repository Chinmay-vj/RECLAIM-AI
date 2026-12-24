"""Fixed-sample inference and nested diagnostic criteria."""
from scipy.stats import norm
from scipy.special import betaincinv
from .protocol import *
from ..robust94.core import cvar

PCTS = [1,2.5,5,10,25,50,75,90,95,97.5,99]


def bounds(k,n,alpha=.05):
    require(0<=k<=n and n>0 and 0<alpha<1,'Invalid binomial')
    return [float(betaincinv(k,n-k+1,alpha)) if k else 0.,
            float(betaincinv(k+1,n-k,1-alpha)) if k<n else 1.]


def status(ci,t):
    return 'pass' if ci[0]>=t else 'shortfall' if ci[1]<t else 'ambiguous'


def probability(mask,family=1):
    n,k = len(mask),int(mask.sum())
    y = k/n
    one = bounds(k,n)
    both = bounds(k,n,.025)
    adjusted = bounds(k,n,.025/family)
    return dict(p=y,k=k,n=n,failure=1-y,upper_failure=1-one[0],se=math.sqrt(y*(1-y)/n),
                one=one,ci=both,simultaneous=adjusted,classification={str(t):dict(empirical=y>=t,
                point=status(one,t),family=status(adjusted,t)) for t in LEVELS})


def influence(x,alpha):
    q = np.quantile(x,alpha)
    return q-np.maximum(q-x,0)/alpha


def tail(x,a):
    value = cvar(x,a)
    err = abs(value-cvar(x,a,True))
    se = float(influence(x,a).std(ddof=1)/math.sqrt(len(x)))
    require(err<=1e-10,'Tail reference')
    return dict(value=value,quantile=np.quantile(x,a),gap=x.mean()-value,reference_error=err,
                mass=a*len(x),se=se,ci=[value-1.96*se,value+1.96*se])


def describe(x):
    avg = float(x[0] if np.ptp(x)==0 else x.mean())
    sd = float(x.std(ddof=1)) if np.ptp(x) else 0.
    se = sd/np.sqrt(len(x))
    return dict(mean=avg,sd=sd,variance=sd**2,min=x.min(),max=x.max(),se=se,
                ci=[avg-1.96*se,avg+1.96*se],percentiles=dict(zip(map(str,PCTS),np.percentile(x,PCTS))))


def decompose(d,p):
    rules = p['rules']
    n = len(d['operating_profit'])
    bad = np.stack([d['G_'+v['id']]>v['tolerance'] for v in rules])
    code = sum(mask.astype('uint8')<<i for i,mask in enumerate(bad))
    freq = np.bincount(code,minlength=16)
    require(freq.sum()==n and np.array_equal(code==0,d['feasible']),'Incomplete masks')
    info = {}
    for j,r in enumerate(rules):
        other = ~np.delete(bad,j,axis=0).any(0)
        require(other.sum()-freq[0]==freq[1<<j],'Exclusive mismatch')
        x = d[r['metric']]
        upper = r['direction']=='upper'
        v = np.maximum(d['G_'+r['id']]-r['tolerance'],0)
        series = [float(np.mean(other & (((x-t) if upper else (t-x))<=r['tolerance']))) for t in p['thresholds'][j]]
        require(np.all(np.diff(series)*(1 if upper else -1)>=0) and series[2]==freq[0]/n,'Threshold mismatch')
        ordered = np.sort(x[other])
        if not upper:
            ordered = ordered[::-1]
        needed = {str(t):float(ordered[math.ceil(n*t)-1]) if len(ordered)>=math.ceil(n*t) else None for t in LEVELS}
        info[r['id']] = dict(unit=r['unit'],exclusive=freq[1<<j]/n,without=other.mean(),
            marginal=bad[j].mean(),expected=v.mean(),maximum=v.max(),conditional=describe(v[v>0]) if (v>0).sum()>1
            else {'mean':float(v.max())} if v.max()>0 else None,curve=series,required_observed_cutoff=needed)
    return dict(counts=freq,probabilities=freq/n,exactly_one=(bad.sum(0)==1).mean(),
        multiple=(bad.sum(0)>1).mean(),intersections={f'{j},{i}':(bad[j]&bad[i]).mean()
        for j in range(4) for i in range(j+1,4)},rules=info)


def monitor(label,series,p):
    out = {}
    for key,(tol,width) in p['precision'].items():
        if key=='I_cost' and label!='I' or key=='joint' and not series[0]['gold']:
            continue
        prev,streak,steps = None,0,[]
        for row in series:
            m = {'profit':row['metrics']['operating_profit'],'tail':row['risk']['0.05'],
                 'joint':row.get('joint'),'I_cost':row.get('marginals',{}).get('max_expenditure_eur')}[key]
            y = m.get('mean',m.get('value',m.get('p')))
            change = None if prev is None else abs(y-prev)
            rel = change/abs(prev) if prev is not None and abs(prev)>=1e-8 else None
            if prev is not None:
                streak = streak+1 if (rel if key in ('profit','tail') and rel is not None else change)<=tol else 0
            half = (m['ci'][1]-m['ci'][0])/2
            steps.append(dict(n=row['n'],value=y,absolute=change,relative=rel,se=m['se'],half=half,streak=streak))
            prev = y
        reasons = (['fewer than two final stable transitions'] if streak<2 else [])+(['interval too wide'] if half>width else [])
        out[key] = dict(steps=steps,passed=not reasons,reasons=reasons)
    return out


def failures(result):
    return [a+'/'+m for a,v in result.items() for m,x in v.items() if not x['passed']]


def triggers(series,precision):
    return failures(precision)+[a+'/'+t+' ambiguous' for a,v in series.items()
        for t,c in v[-1].get('joint',{}).get('classification',{}).items() if c['family']=='ambiguous']


def holm(ps):
    order = np.argsort(ps)
    adjusted = np.zeros(len(ps))
    adjusted[order] = np.minimum(1,np.maximum.accumulate(np.array(ps)[order]*np.arange(len(ps),0,-1)))
    return adjusted


def paired(x,y,metric,n_tests,margin):
    a,b = (influence(x,.05),influence(y,.05)) if metric=='tail' else (x.astype(float),y.astype(float))
    left,right = (cvar(x),cvar(y)) if metric=='tail' else (float(a.mean()),float(b.mean()))
    delta = left-right
    se = float((a-b).std(ddof=1)/np.sqrt(len(x)))
    z = norm.ppf(1-.025/n_tests)
    return dict(delta=delta,relative=delta/right if right else None,se=se,ci=[delta-1.96*se,delta+1.96*se],
                simultaneous=[delta-z*se,delta+z*se],p=2*norm.sf(abs(delta)/se) if se else float(delta==0),
                row_win=(x>y).mean(),equivalent=abs(delta)+z*se<margin,margin=margin)


def independent(x,y,s1,s2):
    d = x-y
    se = math.hypot(s1,s2)
    return dict(delta=d,relative=d/y if y else None,se=se,ci=[d-1.96*se,d+1.96*se])

