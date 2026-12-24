"""Pinned inputs and restartable, atomic research stages."""
import csv,io,json,hashlib,sys,subprocess,time,os,platform
from datetime import datetime,timezone
from pathlib import Path
import numpy as np, scipy,psutil
from ..baseline import authorize,require
O=Path('reports/phase_9_6a')
S=Path('src/reclaim_ai/optimization/comparison96')
C=Path('configs/phase_9_6a_demo.json')
P=O/'comparison_protocol.json'
D=O/'receipts'
def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
cfg=read(C)
def file(p,n):return Path('reports/phase_9_'+p)/n
def data(p,n):return read(file(p,n+'.json'))
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):
    require(sha(p)==h,'Mismatch '+str(p))
    return h
def encode(v):return json.dumps(v,allow_nan=False,ensure_ascii=False,default=lambda x:x.tolist())
outputs={}
def put(n,v):
    p=O/n
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_name(p.name+'.tmp')
    t.write_text(v if isinstance(v,str) else encode(v),encoding='utf8')
    t.replace(p)
    outputs[p.as_posix()]=sha(p)
def table(n,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
    w.writeheader()
    for r in rows:w.writerow({k:encode(v) if isinstance(v,(list,dict,tuple,np.ndarray)) else v for k,v in r.items()})
    put(n+'.csv',buf.getvalue())
def csvrows(p):return list(csv.DictReader(Path(p).read_text(encoding='utf-8-sig').splitlines()))
def receipt(i):return D/f'A{i:02}.json'
def progress(stage,k,n,t):
    s=time.time()-t
    print(f'{stage} {k}/{n} {100*k/n:.1f}% elapsed {s:.1f}s ETA {s*(n-k)/k if k else "unknown"}s RSS {psutil.Process().memory_info().rss//2**20} MiB',flush=True)
def valid(r,key):
    return r['status']=='complete' and r['inputs']==key and all(Path(p).is_file() and sha(p)==h for p,h in r['outputs'].items())
def stage(i,fn,extras=()):
    outputs.clear()
    key={p.as_posix():sha(p) for p in [C,Path(__file__).relative_to(Path.cwd()),Path('scripts/run_phase_9_6a.py'),*extras,*([receipt(i-1)] if i else []),*([P] if i>2 else [])]}
    name=f'A{i:02}'
    if receipt(i).exists() and valid(read(receipt(i)),key):
        print(name,'verified cache hit');return
    t=time.time()
    r=dict(stage=name,start=now(),inputs=key,status='running',protocol=sha(P) if i>2 else None,reused=False,validation=False,outputs={},failure=None)
    def record():
        r['outputs']=outputs.copy()
        put('receipts/'+name+'.json',r)
        outputs.pop(receipt(i).as_posix())
    record()
    progress(name+' fresh',0,1,t)
    try:
        fn()
        r.update(status='complete',validation=True,protocol=sha(P) if i>=2 else None)
    except Exception as e:
        r.update(status='failed',failure=str(e))
        raise
    finally:
        r.update(end=now(),seconds=time.time()-t)
        record()
    progress(name+' checkpoint',1,1,t)
def startup():
    require(subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==cfg['head'],'HEAD drift')
    put('workspace.json',dict(head=cfg['head'],python=sys.version,exe=sys.executable,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),initial='No prior scoped stages or substantive files found on resume'))
def pins():
    m=dict(cfg['pins'])
    check(file('4a','historical_dependency_audit.json'),data('4a','artifact_fingerprints')['reports/phase_9_4a/historical_dependency_audit.json'])
    a=data('4a','historical_dependency_audit')
    m.update({'3a':a['pin'],'3b':a['manifest93b']})
    for p,h in m.items():check(file(p,'artifact_fingerprints.json'),h)
    return m
def auth():
    import jsonschema
    m=pins()
    reg=[]
    needs={'3a':'grid_convergence sobol_convergence grid_search_results sobol_search_results reference_front_analysis phase_9_3b_handoff search_space_definition',
    '3b':'experiment_registry algorithm_configuration matched_budget_comparison reference_front_bias_analysis evolutionary_search_results feasibility_analysis phase_9_4_handoff convergence_reassessment',
    '4a':'historical_dependency_audit sampling_protocol phase_9_4b_handoff sensitivity_scenario_registry',
    '4b':'plan phase_9_4c_handoff finalists',
    '4c':'evidence candidate_eligibility convergence_analysis decision_evidence_schema phase_9_5_handoff readiness regression scenario_manifest joint_reliability constraint_bottlenecks paired_comparisons bootstrap_analysis sensitivity validation_protocol primary_run diagnostic_run historical_authentication'}
    t=last=time.time()
    for p,h in m.items():
        inv=data(p,'artifact_fingerprints')
        files=[file(p,n+'.json').as_posix() for n in needs.get(p,'').split()]
        if p=='5':files=list(inv)
        if p=='3b':files+=['scripts/study93b.py','src/reclaim_ai/optimization/evolution93/campaign.py']+[k for k in inv if '/fronts/E' in k and k.endswith('.npz')]
        if p=='3a':files+=['src/reclaim_ai/optimization/search93/pareto.py']
        if p=='4c':files+=[file(p,n+'.csv').as_posix() for n in ['checkpoint_metrics','constraint_failure_patterns','historical_comparison']]
        for i,k in enumerate(files):
            digest=check(k,inv[k])
            reg.append(dict(phase=p,path=k,sha256=digest,release=h,status='authenticated',correction='final pinned edition including correction.json' if p=='5' else 'no substitution',role={'3a':'native convergence','3b':'matched search','4a':'uncertainty design','4b':'selection','4c':'common scenarios','5':'decision contract'}[p],category=Path(k).suffix,eligibility='only named role, 400k and variants diagnostic',limitation='illustrative'))
            if time.time()-last>7:progress('authenticate '+p,i+1,len(files),t);last=time.time()
    check(file('5','decision_protocol.json'),cfg['decision'])
    from ..decision95.interface import Engine,Request
    engine=Engine('REVIEW',True)
    hand=data('5','phase_9_6_handoff')
    jsonschema.validate(hand,data('5','phase_9_6_interface_schema'))
    require(hand['population']==engine.p['population'] and hand['scopes']==engine.p['scopes'] and hand['protocol']==cfg['decision'],'handoff')
    for v in hand['examples']:
        got=engine.decide(Request(**v['request']))
        require(got.status==v['status'] and got.preferred==v['preferred'],'replay')
    b=data('4c','scenario_manifest')['primary']['meta']
    require((b['n'],b['seed'],b['id'])==(200000,947101,cfg['bank']),'bank')
    put('evidence_registry.json',reg)
    put('historical_integrity.json',dict(pins=m,count=len(reg),examples=len(hand['examples']),bank=b,missing=[],mismatches=[],deferred=sha(O/'deferred_historical_requirements.json')))
def freeze():
    design=[]
    for target,g in data('3b','experiment_registry').items():
        for e in ('E8','E9','E10'):
            if e not in g:continue
            x=g[e]
            require(e!='E10' or target=='GOLD','unsupported target')
            for n in [64,128]:
                design.append(dict(e=e,target=target,per_target=n*n,population_generations=n,objectives=x['objectives'],limits=x['spec']['limits'],axes=x['axes'],domain=x['bounds'],classification='MATCHED_BUDGET',scope='compatible target union per case, individual archives only where retained',seeds=cfg['seeds'],runtime='historical descriptive only'))
    table('comparison_eligibility',design)
    protocol=dict(version='retrospective-v1',classification='ILLUSTRATIVE_SYNTHETIC_RESPONSE',mode='REVIEW with explicit acknowledgement only',
    questions='matched quality|budget and convergence|feasibility|deterministic vs robust|tradeoffs|model sensitivity|confidence masks|scenario count|contributions|strength'.split('|'),
    primary='Within E and n anchored HV maximize, historical original IGD minimize. Primary 200000 paired mean profit, CVaR5 EUR/batch and GOLD joint. A baseline and historical paired contrasts.',
    secondary='Feasible/generated, extrema, unique, raw HV, empirical IGD diagnostics, recovery, burden, historical native strict changes, sensitivity and masks',
    design=design,inputs=sha(O/'evidence_registry.json'),reference='Historical fixed minimizing affine anchors and 1.1 per dimension. Euclidean nearest archive distance averaged over 9.3A original. Also refined, pooled including self and holdout where present. Leave out entire method across budgets from matched feasible anchored unions, unique objective vectors then nondominance, common remaining front per exclusion. Empty distance null.',
    statistics='Two-sided exact sign against one fixed Grid per condition under independent fair non-tie signs, H0 median deviation zero. Holm across 12 method vs Grid tests per endpoint HV or original IGD, alpha .05. Absolute tie 1e-12, all ties p=1. Shared numeric labels do not pair algorithms or sizes. Cross products descriptive only. Mean delta and relative to absolute nonzero reference, direction-aware wins plus half ties. Sample SD, linear IQR. No candidate or target replication.',
    policies='Use existing paired intervals, bootstrap and adjusted tests unchanged. No inference on prefixes, aliases or variants. Economic absolute EUR .01 per batch only for compatible paired outcomes. No other practical margin inferred. Preserve TOPSIS tie 1e-12 and .01 score window independently. E10 tolerance 1e-10. Numeric validation absolute 1e-10.',
    eligibility='Matched 3b only Grid Sobol NSGA. Grid25/26 excluded from matched inference as different designs. Native and runtime descriptive. 19 unique controls plus target on common bank only. Scope fixed before any decision. No scoring empty sets. Variants and 400k sensitivity only. Missing null, exclude unresolved and unauthenticated. No model refits or historical remediation.',
    figures='F01–05 HV IGD feasibility seed dots, budget changes and native trajectories. F06–09 primary policy tradeoffs and differences. F10–14 mask counts, failures, nested diagnostics, variants and identification. SVG and PNG.',
    acceptance='Authenticated inputs, reproducible tables, independent numerical checks, negative tests, scope reconciliation and verified release and backup. Retrospective selected evidence cannot establish causal effects, calibration or optimality.')
    if P.exists():require(read(P)==protocol,'Frozen protocol drift')
    else:put(P.name,protocol)
    outputs[P.as_posix()]=sha(P)
    put('protocol.sha256',sha(P))
def run(end):
    stage(0,startup)
    stage(1,auth,[O/'deferred_historical_requirements.json'])
    stage(2,freeze)
    check(P,(O/'protocol.sha256').read_text())
    print('Frozen',sha(P))
    if end>2:
        from .analysis import execute
        execute(end)
