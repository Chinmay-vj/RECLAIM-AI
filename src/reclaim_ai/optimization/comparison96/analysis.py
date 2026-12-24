from .core import *
from ..search93.pareto import front,hypervolume
from scipy.spatial import cKDTree
from collections import defaultdict
from itertools import product
methods=['Grid','Sobol','NSGA']
cases=['E8','E9','E10']
metrics=['hv','igd','feasible_rate','archive','unique','raw_hv']
def igd(ref,a):
    return float(cKDTree(a).query(ref)[0].mean()) if len(ref) and len(a) else None
def normalize(x,spec):
    require(x.shape[1]==len(spec),'objective dimensions')
    return np.column_stack([(x[:,i]-lo)/(hi-lo) if o['direction']=='MIN' else (hi-x[:,i])/(hi-lo)
        for i,o in enumerate(spec) for lo,hi in [o['bounds']]])
def describe(x):
    return dict(count=len(x),mean=np.mean(x),median=np.median(x),minimum=min(x),maximum=max(x),
        sd=np.std(x,ddof=1) if len(x)>1 else None,iqr=np.ptp(np.quantile(x,[.25,.75])) if len(x)>1 else None)
def relative(d,b):return d/abs(b) if b else None
def compare(a,b,k):
    d=np.subtract.outer(a,b).ravel()
    u=d*(-1 if k=='igd' else 1)
    w=int(sum(u>1e-12));l=int(sum(u< -1e-12));t=len(u)-l-w
    return dict(metric=k,left=np.mean(a),reference=np.mean(b),delta=d.mean(),magnitude=abs(d.mean()),relative=relative(d.mean(),np.mean(b)),improvement=u.mean(),median_difference=np.median(a)-np.median(b),wins=w,ties=t,losses=l,dominance=(w+t/2)/len(u),differences=d,practical='unestablished')
def groups(rows):
    g=defaultdict(list)
    for r in rows:g[r['e'],int(r['n']),r['method']].append(r)
    for (e,n,m),v in g.items():
        require(sorted(int(x['seed']) for x in v)==([0] if m=='Grid' else cfg['seeds']),'seed accounting')
        require(all(int(x['nominal'])==n*n*(1 if e=='E10' else 4) for x in v),'budget')
    require(len(g)==18,'incomplete design')
    return g
def algorithms():
    raw=data('3b','matched_budget_comparison')
    refs=data('3b','reference_front_bias_analysis')
    specs=data('3b','experiment_registry')
    inv=data('3b','artifact_fingerprints')
    extra={};rows=[];targets=[];diag={};errors=[];t=time.time()
    evo=data('3b','evolutionary_search_results')
    for e in cases:
        z={}
        for key,x in raw.items():
            n,m,s=x['n'],x['method'],x['seed']
            if x['e']!=e or m not in methods:continue
            a=x['anchored'];b=x['nominal'];f=round(x['feasible_fraction']*b)
            require(x['physical_failures']==0 and b+x['anchors']==x['actual'],'counts')
            with np.load(file('3b','fronts/'+key+'.npz')) as ar:
                z[key]=ar['normalized']
                errors.append(float(np.max(abs(z[key]-normalize(ar['original'],specs['GOLD'][e]['objectives'])))))
                errors.append(abs(hypervolume(z[key])-a['hv']))
            uf=x['unique'] if f==b else f if x['unique']==b else None
            violations=None
            if m=='NSGA':
                for target,g in specs.items():
                    if e not in g:continue
                    code=f'{e}_{n}_{s}_{target}'
                    v=evo['standard' if n==64 else 'extended'][code]
                    h=v['summary']
                    require(h['g']==h['total']==n and h['evaluations']==n*n,'generations')
                    if e=='E10':
                        p=file('3b','checkpoints/'+code+'.npz').as_posix()
                        extra[p]=check(p,inv[p])
                        with np.load(p) as ar:
                            ok=ar['feasible']
                            require(ok.sum()==f,'feasible')
                            uf=len(np.unique(ar['rows'][ok,:4],axis=0))
                            G=ar['G']
                            violations=(G>1e-10).sum(0) if np.array_equal((G<=1e-10).all(1),ok) else None
                    targets.append(dict(e=e,n=n,seed=s,target=target,method=m,generated=n*n,valid=n*n,invalid=h['physical_failures'],unique=h['unique'],feasible=f if e=='E10' else n*n,unique_feasible=uf if e=='E10' else h['unique'],external=v['external'],seconds=h['elapsed']))
            rows.append(dict(key=key,e=e,n=n,method=m,seed=s,nominal=b,per_target=n*n,attempted_with_anchors=x['actual'],anchors=x['anchors'],valid=b,invalid=0,unique=x['unique'],feasible=f,infeasible=b-f,feasible_rate=f/b,unique_feasible=uf,violations=violations,archive=a['size'],hv=a['hv'],raw_hv=x['generated']['hv'],igd=refs[key]['original'],minimum=a['minimum'],maximum=a['maximum'],seconds=x['total_seconds'],search_seconds=x['search_seconds'],per_second=x['per_second'],streams=x['streams']))
            if len(rows)%11==0:progress('A03 archives',len(rows),66,t)
        for excluded in methods:
            u=np.unique(np.vstack([a for k,a in z.items() if raw[k]['method']!=excluded]),axis=0)
            r=u[front(u)]
            diag[e+' without '+excluded]=dict(size=len(r),igd={k:igd(r,a) for k,a in z.items()})
    require(max(errors)<1e-10,'normalization/HV')
    put('archive_checks.json',dict(max_error=max(errors),extra_pinned_inputs=extra))
    put('reference_front_sensitivity.json',dict(historical=refs,leave_out=diag))
    table('target_external',targets)
    table('matched_algorithm_results',rows)
    table('feasibility_comparisons',[x for x in rows if x['e']=='E10'])
    g=groups(rows);summary=[];pairs=[]
    for (e,n,m),v in g.items():
        for k in metrics+['seconds','per_second']:
            a=[r[k] for r in v]
            summary.append(dict(e=e,n=n,method=m,metric=k,**describe(a)))
            if k in metrics:
                for ref in methods[:methods.index(m)]:
                    pairs.append(dict(e=e,n=n,method=m,against=ref,**compare(a,[r[k] for r in g[e,n,ref]],k)))
    table('algorithm_summary',summary)
    table('algorithm_pairwise_comparisons',pairs)
def budget():
    g=groups(csvrows(O/'matched_algorithm_results.csv'));out=[]
    for e,m,k in product(cases,methods,metrics):
        a,b=[[float(x[k]) for x in g[e,n,m]] for n in (128,64)]
        d=compare(a,b,k)
        inc=12288*(1 if e=='E10' else 4)
        out.append(dict(e=e,method=m,additional=inc,per_extra=d['improvement']/inc,**d))
    table('budget_sensitivity',out)
    out=[]
    for m in ['grid','sobol']:
        c=data('3a',m+'_convergence')
        for key,v in data('3a',m+'_search_results').items():
            seed=v['job'][2]
            for e,q in v['scores'].items():
                change=(c['changes'] if m=='grid' else c[str(seed)]).get(key,{}).get(e,{})
                out.append(dict(method=m,seed=seed,job=key,level=v['levels']['GOLD'],e=e,hv=q['hv'],best=q['best'],**change))
    table('convergence_analysis',out)
    put('local_reassessment.json',data('3b','convergence_reassessment'))
def execute(end):
    stage(3,algorithms,[S/'analysis.py'])
    if end>=4:stage(4,budget)
    if end>=5:
        from .policies import proceed
        proceed(end)
