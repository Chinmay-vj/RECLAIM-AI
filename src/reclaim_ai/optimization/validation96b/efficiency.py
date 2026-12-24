from .core import *
from ..decision95.topsis import solve
def rate(n,s):return n/s if n is not None and s and s>0 else None
def comparable(a,b):return a==b and a=='DIRECTLY_COMPARABLE'
def bench():
    t=time.perf_counter_ns
    start=t()
    p=get('5','decision_protocol')
    mat=np.array([[x[k] for k in p['criteria']] for x in p['population']])
    ids=[x['label'] for x in p['population']]
    w=p['profiles']['BALANCED']
    result=solve(mat,ids,w)
    init=t()-start
    tests={'mask':lambda:mat[:,2]<=100,'serialize':lambda:encode(result)}
    tests.update({f'score_{s}':lambda x=mat[[ids.index(k) for k in labs]],l=labs:solve(x,l,w) for s,labs in p['scopes'].items() if labs})
    records={}
    for name,op in tests.items():
        times=[]
        for i in range(cfg['warmup']+cfg['repeat']):
            a=t()
            for _ in range(cfg['batch']):op()
            if i>=cfg['warmup']:times.append((t()-a)/cfg['batch'])
        size=len(p['scopes'][name[6:]]) if name.startswith('score_') else len(ids)
        records[name]=dict(rows=size,observations_ns=times,median_ns=np.median(times),iqr_ns=np.ptp(np.percentile(times,[25,75])),min_ns=min(times),max_ns=max(times),rows_sec=size*1e9/np.median(times))
        require(t()-start<300e9,'time cap')
    return dict(initial_load_matrix_solve_ns=init,seconds=(t()-start)/1e9,config=cfg,resolution=time.get_clock_info('perf_counter').resolution,cache='prepared matrices warm. Imports excluded.',array_bytes=mat.nbytes,workload=sha(path('5','decision_protocol.json')),measurements=records,**mem())
def run():
    b=bench()
    put('microbenchmark_results.json',b)
    m=get('3b','matched_budget_comparison')
    times=[];cost=[];bounds=[];memory=[];scale=[]
    for r in rows('combined_budget'):
        key=r['key'];x=m[key];s=x['search_seconds'];v=x['actual'];f=int(r['feasible'])
        require(abs(x['per_second']-v/s)<1e-8,'throughput')
        times.append(dict(key=key,e=x['e'],n=x['n'],method=x['method'],seed=x['seed'],search_s=s,merge_s=x['merge_seconds'],quality_s=x['quality_seconds'],total_s=x['total_seconds'],nested_s=x['timings'],generated=x['nominal'],actual=v,per_sec=rate(v,s),generated_feasible_per_search_sec=rate(f,s),seconds_per_eval=s/v,seconds_per_1000=1000*s/v))
        memory.append(dict(key=key,peak_MiB=x['peak_MiB'],scope='cumulative process high water, not per-method allocation'))
    for method in ['Grid','Sobol','NSGA']:
        for e in ('E8','E9','E10'):
            previous=None
            for n in [64,128]:
                g=[x for x in times if (x['method'],x['e'],x['n'])==(method,e,n)]
                def avg(k):return np.mean([x[k] for x in g])
                a=[x for x in get_summary() if x['method']==method and x['e']==e and int(x['n'])==n]
                d={x['metric']:float(x['mean']) for x in a}
                z=dict(e=e,method=method,n=n,attempts=g[0]['generated'],search_s=avg('search_s'),total_s=avg('total_s'),throughput=avg('per_sec'),hv=d['hv'],igd=d['igd'],archive=d['archive'],feasible_rate=d['feasible_rate'])
                if previous:
                    change={k:z[k]-previous[k] for k in ['attempts','search_s','total_s','throughput','hv','igd','archive','feasible_rate']}
                    z.update(delta=change,hv_gain_per_eval=change['hv']/change['attempts'],igd_reduction_per_eval=-change['igd']/change['attempts'],hv_gain_per_second=None)
                    scale.append(dict(method=method,e=e,observed_time_ratio=z['total_s']/previous['total_s'],attempt_ratio=4))
                previous=z
                cost.append(z)
                bounds.append(dict(method=method,e=e,n=n,targets=1 if e=='E10' else 4,seeds=len(g),input=z['attempts'],classification='PARTIALLY_COMPARABLE',hardware=None,threads=None,device='CPU numpy',environment=m[g[0]['key']]['signature']['search']['environment']['python'],batch=n if method=='NSGA' else n*n,cache='historical, no reported proposal reuse',timer='historical elapsed',included='NSGA optimizer record including checkpoint overhead plus anchors' if method=='NSGA' else 'design, evaluation and anchors',excluded='process start, imports, authentication, IGD, reporting. Merge and HV separate. No controlled speedups.'))
    a=get('4a','performance_metrics');r=get('4b','workload');c=get('4c','performance');p=get('5','performance')
    hist=[('4a sensitivity',a['sensitivity_seconds'],a['profile_evaluations'],dict(peak=a['peak_MiB'])),('4b workload',r['seconds'],r['scenarios'],r['memory']),('4c primary plus extension',c['primary']['seconds'],c['primary']['primary_rows']+c['primary']['extra_rows'],c['primary']['memory']),('4c diagnostics',c['diagnostics']['elapsed'],None,c['diagnostics']['memory']),('5 wall',p['wall'],None,p['memory']),('6a active stages',get('6a','performance')['measured_stage_seconds'],None,dict(peak=get('6a','performance')['observed_RSS_MiB']))]
    for name,s,num,mems in hist:
        bounds.append(dict(method=name,classification='DESCRIPTIVE_ONLY',input=num,seconds=s,scenario_policy_per_sec=rate(num,s),seconds_per_million=rate(1e6*s,num),included='historical aggregate for named stage, cache and overhead specific',excluded='no isolated kernel attribution'))
        memory.append(dict(key=name,peak_MiB=mems['peak'],rss_MiB=mems.get('rss'),scope='process reported, 6a sampled only'))
    extra=dict(uncertainty=a,robust=r,independent=c,topsis=p,comparative=get('6a','performance'),search=get('3b','performance_metrics'))
    put('historical_windows.json',extra)
    table('runtime_results',times)
    table('throughput_results',[{k:v for k,v in x.items() if k!='nested_s'} for x in times]+bounds[18:])
    table('memory_results',memory)
    table('runtime_comparability',bounds)
    table('quality_cost_analysis',cost)
    put('scalability_analysis.json',dict(observed=scale,decision=b['measurements'],limits='Population and generations double together. Target count, objective dimension and constraints confounded. Different scenario and preference studies do not isolate count effects. Fixed-matrix score work grows with rows times criteria per profile. No production extrapolation.',storage_bytes=a['storage'],gpu_MiB=None,python_allocations=None))
    table('computational_bottlenecks',[dict(component=k,seconds=v,evidence=src,limit='nested historical window, nonadditive',proposal=fix,benefit='potential only',risk=risk) for k,v,src,fix,risk in [
        ('NSGA serialization',extra['search']['nsga_nested']['serialization'],'3b performance','profile checkpoint I/O','resume integrity'),('robust evaluation',r['seconds'],'4b workload','reuse authenticated rows','stale inputs'),('independent profiles',c['diagnostics']['profiles'],'4c diagnostics','batch fixed matrix reductions','precision'),('paired stability',p['stages']['paired_stability'],'5 performance','cache paired summary','common row identity')]])
@lru_cache(None)
def get_summary():return list(csv.DictReader(path('6a','algorithm_summary.csv').open()))
