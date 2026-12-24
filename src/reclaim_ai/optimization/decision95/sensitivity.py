"""Preference distributions, shared-survivor comparisons and paired row checks."""
from itertools import combinations,product
from scipy.stats import kendalltau,rankdata,spearmanr
from .interface import *
from .topsis import prep,dominance,scalar,TOL


def progress(stage,name,i,n,start,last):
    elapsed = max(clock()-start,1e-6)
    print(f'{stage}/6 {name} {i}/{n} {i/elapsed:,.0f}/s elapsed {elapsed:.2f}s ETA {elapsed*(n-i)/max(1,i):.1f}s RSS MiB {memory()} last checkpoint {last}',flush=True)


def seed(p,i):
    return np.random.default_rng(np.random.SeedSequence(p['seed'],spawn_key=(i,)))


def scores(x,w):
    z,mask,hi,lo = prep(x)
    w = np.asarray(w,float)
    require(w.ndim==2 and np.isfinite(w).all() and (w>=0).all() and (w[:,mask].sum(1)>0).all(),'Invalid batch')
    dp = np.sqrt((w*w)@((z-hi)**2).T)
    dn = np.sqrt((w*w)@((z-lo)**2).T)
    return dn/(dp+dn)


def rank_rows(s):
    order = np.argsort(-s,axis=1,kind='stable')
    sorted_scores = np.take_along_axis(s,order,axis=1)
    starts = np.column_stack([np.ones(len(s),bool),-np.diff(sorted_scores,axis=1)>TOL])
    ix = np.arange(s.shape[1])
    first = np.maximum.accumulate(starts*ix,axis=1)
    end = np.minimum.accumulate(np.where(np.column_stack([starts[:,1:],np.ones(len(s),bool)]),ix,s.shape[1])[:,::-1],axis=1)[:,::-1]
    inverse = np.argsort(order,axis=1)
    return tuple(np.take_along_axis(x,inverse,axis=1) for x in [first+1,end-first+1])


def distribution(x,ids,w,batch,name,stage):
    start = clock()
    pair = np.zeros((len(x),len(x)))
    ranks,values,win,top = [],[],[],[]
    for i in range(0,len(w),batch):
        s = scores(x,w[i:i+batch])
        r,size = rank_rows(s)
        ranks.append(r)
        values.append(s)
        win.append((r==1)/size)
        top.append(np.clip((4-r)/size,0,1))
        less = r[:,:,None]<r[:,None,:]
        pair += less.sum(0)+.5*(r[:,:,None]==r[:,None,:]).sum(0)
        if len(w)>=100000 and (i+batch)%25000<batch:
            progress(stage,name,min(i+batch,len(w)),len(w),start,'ranking stage')
    ranks,values = np.vstack(ranks),np.vstack(values)
    winner,top3 = np.vstack(win).mean(0),np.vstack(top).mean(0)
    require(abs(winner.sum()-1)<1e-10 and abs(top3.sum()-min(3,len(x)))<1e-10,'Fractional accounting')
    return dict(n=len(w),ids=ids,win=winner,top3=top3,mean=ranks.mean(0),median=np.median(ranks,0),
         low=ranks.min(0),high=ranks.max(0),rank_sd=ranks.std(0),score_quantiles=np.percentile(values,[1,5,50,95,99],axis=0),
         rank_counts=[np.bincount(col,minlength=len(ids)+1)[1:] for col in ranks.T],pairwise=pair/len(w),
         weight_mean=w.mean(0),weight_sd=w.std(0),sha256=sha256(w.tobytes()).hexdigest())


def grid(x,ids,w,j,steps):
    remain = np.array(w,float)
    remain[j] = 0
    if remain.sum()==0:
        return dict(status='INVALID_PREFERENCE_CONFIGURATION')
    t = np.linspace(0,1,steps+1)
    ws = (1-t[:,None])*remain/remain.sum()
    ws[:,j] = t
    s = scores(x,ws)
    ranks,_ = rank_rows(s)
    change = np.flatnonzero(np.any(np.diff(ranks==1,axis=0),axis=1))+1
    spans = [dict(first=t[i],last=t[end-1],group=[ids[k] for k in np.flatnonzero(ranks[i]==1)])
             for i,end in zip(np.r_[0,change],np.r_[change,len(t)])]
    return dict(ids=ids,intervals=spans,ranks=ranks,scores=s)


def compare(a,b):
    if a['status']!='RANKED' or b['status']!='RANKED':
        return dict(status='unavailable')
    common = sorted(set(a['ids'])&set(b['ids']))
    if not common:
        return dict(status='disjoint')
    def extract(z):
        ranks = {k:g['rank'] for g in z['groups'] for k in g['ids']}
        return rankdata([ranks[k] for k in common],method='average')
    x,y = extract(a),extract(b)
    def top(z):
        return {k for k,v in zip(common,z) if v<=np.sort(z)[min(2,len(z)-1)]}
    def corr(fun):
        return float(fun(x,y).statistic) if np.ptp(x)>0 and np.ptp(y)>0 else None
    return dict(common=common,tau_b=corr(kendalltau),spearman=corr(spearmanr),
        retention=bool(set(a['preferred'])&set(b['preferred'])),winner_removed=not bool(set(a['preferred'])&set(common)),
        shared_leader_retained=bool(((x==x.min())&(y==y.min())).any()),top3_overlap=len(top(x)&top(y)),
        reversals=int(np.triu(np.subtract.outer(x,x)*np.subtract.outer(y,y)<0).sum()),
        displacement=y-x,changed=int((x!=y).sum()),preferred=b['preferred'])


def correlations(rows,p):
    fields = [v['source'] for v in p['registry'].values()]
    x = np.array([[row[k] if k!='simultaneous' else row[k][0] if row[k] else None for k in fields] for row in rows],float)
    disp,pairs = {},{}
    for i,k in enumerate(fields):
        a = x[np.isfinite(x[:,i]),i]
        if len(a)<2:
            disp[k]=dict(n=len(a))
            continue
        scale = max(abs(a).max(),1e-300)
        disp[k]=dict(n=len(a),minimum=a.min(),maximum=a.max(),sd=a.std(ddof=1),normalized_sd=a.std(ddof=1)/scale,
                    unique=len(np.unique(a)),constant=np.ptp(a)<=scale*1e-14,near_constant=np.ptp(a)<=scale*1e-4)
        for j in range(i+1,len(fields)):
            data = x[:,[i,j]]
            data = data[np.isfinite(data).all(1)]
            valid = len(data)>=2 and np.all(np.ptp(data,0)>0)
            r = np.corrcoef(data.T)[0,1] if valid else None
            rho = spearmanr(*data.T).statistic if valid else None
            pairs[k+'/'+fields[j]]=dict(n=len(data),pearson=r,spearman=rho,strong=bool(valid and max(abs(r),abs(rho))>=.9))
    return dict(dispersion=disp,pairs=pairs)


def lattice(n):
    return np.array([(a,b,c,n-a-b-c) for a in range(n+1) for b in range(n+1-a)
                    for c in range(n+1-a-b)],float)/n


def weight_study(p,local):
    start = clock()
    results = {}
    scopes = {s:v for s,v in p['scopes'].items() if v}
    stage = 3 if local else 2
    for j,(profile,w) in enumerate(p['profiles'].items(),1):
        if local:
            draws = seed(p,j).dirichlet(np.array(w)*p['local_concentration'],p['local_n'])
        elif j==1:
            draws = seed(p,0).dirichlet(np.ones(4),p['global_n'])
            lat = lattice(p['lattice_denominator'])
        for scope,ids in scopes.items():
            x = matrix(p,scope)
            name = scope+'/'+profile
            if local:
                results[name] = distribution(x,ids,draws,p['batch'],name,stage)
            else:
                if j==1:
                    results[scope] = distribution(x,ids,draws,p['batch'],scope+' global',stage)
                    results[scope+'/lattice'] = distribution(x,ids,lat,p['batch'],scope+' lattice',stage)
                results[name+'/grid'] = [grid(x,ids,w,i,p['grid_steps']) for i in range(4)]
        progress(stage,profile+' all nonempty scopes',j,5,start,'global' if local else 'rankings')
    return results


def population(p):
    out = {}
    for scope,ids in p['scopes'].items():
        if not ids:
            continue
        x = matrix(p,scope)
        y = x*SIGN
        dominated = np.flatnonzero(((y[:,None]>=y).all(2)&(y[:,None]>y).any(2)).any(0))
        for label,w in p['profiles'].items():
            base = solve(x,ids,w)
            tests = {}
            for i,k in enumerate(ids):
                sub = solve(np.delete(x,i,0),ids[:i]+ids[i+1:],w)
                tests[k] = compare(base,sub)
            keep = [i for i in range(len(ids)) if i not in dominated]
            if len(keep)<len(ids):
                tests['all_dominated'] = compare(base,solve(x[keep],[ids[i] for i in keep],w))
            synthetic = (y.min(0)-.1*np.ptp(y,0))*SIGN
            tests['synthetic'] = compare(base,solve(np.vstack([x,synthetic]),ids+['synthetic_only'],w))
            out[scope+'/'+label] = dict(dominated=[ids[i] for i in dominated],tests=tests)
    return out

