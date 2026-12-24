from .core import *
import math,bisect
def volume(z):
    """Sweep last axis and integrate the remaining union by its lower envelope."""
    require(z.shape[1]==3 and np.isfinite(z).all() and np.all(z<1.1),'coordinates')
    a=[1.1];b=[1.1];total=[];prev=0
    for x,y,t in z[np.argsort(z[:,2])]:
        i=bisect.bisect_left(a,x)
        if i and b[i-1]<=y or (a[i]==x and b[i]<=y):continue
        total.append((t-prev)*math.fsum((a[k+1]-a[k])*(1.1-b[k]) for k in range(len(a)-1)))
        prev=t
        while b[i]>=y and a[i]!=1.1:
            del a[i],b[i]
        a.insert(i,x);b.insert(i,y)
    return math.fsum(total)+(1.1-prev)*math.fsum((a[k+1]-a[k])*(1.1-b[k]) for k in range(len(a)-1))
def run():
    d=get('3b','matched_budget_comparison')
    out=[];z=[];hv=[];raw=[]
    old=1.099716
    def add(p,v,scope,method,count=5):
        out.append(dict(source=p.as_posix(),sha256=sha(p),scope=scope,aggregation=method,seeds=count,targets=4,value=v,rounded=round(v,7),minus_earlier=v-old,minus_report=v-1.0999168))
    spec=get('3b','experiment_registry')['GOLD']['E9']['objectives']
    t=time.perf_counter()
    for k,x in d.items():
        if not k.startswith('E9_128_Sobol_'):continue
        p=path('3b','fronts/'+k+'.npz')
        check(p,x['sha256'])
        with np.load(p) as ar:
            a=ar['original']
            r=np.array([(hi-a[:,i])/(hi-lo) if o['direction']=='MAX' else (a[:,i]-lo)/(hi-lo) for i,o in enumerate(spec) for lo,hi in [o['bounds']]]).T
            require(np.max(abs(r-ar['normalized']))<1e-12 and x['feasible_fraction']==1,'coordinates')
        v=volume(r)
        require(abs(v-x['anchored']['hv'])<1e-10 and abs(volume(np.unique(r,axis=0))-v)<1e-10,'archive')
        z.append(r);hv.append(v);raw.append(x['generated']['hv'])
        add(p,v,k,'independent anchored target union',1)
        progress('B03 archives',len(hv),5,t)
    mean=math.fsum(hv)/5
    add(path('3b','matched_budget_comparison.json'),mean,'extended','equal seed mean')
    add(path('3b','matched_budget_comparison.json'),np.mean(raw),'diagnostic','unanchored')
    add(path('3b','artifact_fingerprints.json'),volume(np.vstack(z)),'diagnostic','all seeds pooled union')
    for p,n in [('3b','algorithm_comparison.csv'),('6a','matched_algorithm_results.csv')]:
        f=path(p,n)
        vals=[float(x['hv']) for x in csv.DictReader(f.open()) if x['e']=='E9' and x['method']=='Sobol' and x['n']=='128']
        require(len(vals)==5 and abs(np.mean(vals)-mean)<1e-10,'table')
        add(f,np.mean(vals),'extended','historical seed mean')
    for p,num in [('3b',8),('6a',7)]:
        f=path(p,'report.md')
        require(f'{mean:.{num}f}' in f.read_text(encoding='utf8'),'report')
        add(f,round(mean,num),'extended','published precision')
    table('sobol_e9_lineage',out)
    result=dict(earlier=old,reported=1.0999168,reconstructed=mean,difference=mean-old,seed_values=hv,classification='UNRESOLVED',value_verified=True,reason='No authenticated source for earlier number. Neither rounding, removing anchors, pooling all seeds nor duplicate filtering reproduces it. Phase 9.3A used separate meshes. Target-only Sobol fronts lost during global filtering. No evidence of alternate scaling or reference.',impact='Use reconstructed mean. Both numbers below Grid and NSGA-II, above standard Sobol. Earlier number understates budget gain by difference. No changes to 9.6A data, signs, figures or winner. Block unsupported earlier citation and causal explanation.')
    put('sobol_e9_reconciliation.json',result)
    put('proposed_corrections.json',dict(action='Cite pinned 9.3B reconstructed equal-seed mean in place of unverified earlier quotation. Preserve accepted files.',value=mean,applied=False))
