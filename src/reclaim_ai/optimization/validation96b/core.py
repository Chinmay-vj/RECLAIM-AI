"""Authenticated, resumable academic validation."""
from pathlib import Path
from datetime import datetime,timezone
import csv,io,json,time,sys,os,subprocess,hashlib,platform
from decimal import Decimal as D
from functools import lru_cache
import numpy as np,scipy,psutil
from ..baseline import require,authorize
O=Path('reports/phase_9_6b')
S=Path('src/reclaim_ai/optimization/validation96b')
C=Path('configs/phase_9_6b_demo.json')
P=O/'validation_protocol.json'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
cfg=read(C)
def path(p,n):return Path('reports/phase_'+(p if '_' in p else '9_'+p))/n
@lru_cache(None)
def get(p,n):return read(path(p,n+'.json'))
def rows(n):return list(csv.DictReader((O/(n+'.csv')).read_text(encoding='utf8').splitlines()))
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):
    require(sha(p)==h,'Digest mismatch '+str(p))
    return h
def digest(b):return hashlib.sha256(b).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def encode(x):return json.dumps(x,allow_nan=False,ensure_ascii=False,default=lambda a:str(a) if isinstance(a,(D,Path)) else a.tolist())
def atomic(p,s):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(s,encoding='utf8')
    t.replace(p)
outputs={}
def put(n,v):
    p=O/n
    atomic(p,v if isinstance(v,str) else encode(v))
    outputs[p.as_posix()]=sha(p)
def table(n,r):
    r=list(r)
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(dict.fromkeys(k for x in r for k in x)),lineterminator='\n')
    w.writeheader()
    for x in r:w.writerow({k:encode(v) if isinstance(v,(list,dict,np.ndarray,tuple)) else v for k,v in x.items()})
    put(n+'.csv',buf.getvalue())
def mem():
    m=psutil.Process().memory_info()
    return dict(rss_MiB=m.rss/2**20,peak_MiB=getattr(m,'peak_wset',m.rss)/2**20)
def progress(n,k,total,t):
    dt=time.perf_counter()-t
    print(f'{n} {k}/{total} {100*k/total:.1f}% elapsed {dt:.2f}s ETA {round(dt*(total-k)/k,2) if k else "unknown"}s',mem(),flush=True)
def verify(root,m):
    require(bool(m),'empty inventory')
    for k,h in m.items():
        p=(root/k).resolve()
        require(not Path(k).is_absolute() and p.is_relative_to(root.resolve()),'unsupported path')
        check(p,h)
    return len(m)
def receipt(i):return O/f'receipts/B{i:02}.json'
def environment():return dict(python=sys.version,exe=sys.executable,numpy=np.__version__,scipy=scipy.__version__,schema=cfg['schema'])
def valid(r,key):return r['inputs']==key and r['status']=='complete' and r['validation'] is True and verify(Path.cwd(),r['outputs'])>0
def stage(i,fn,extra):
    outputs.clear()
    name=f'B{i:02}'
    paths=[C,S/'core.py',Path('scripts/run_phase_9_6b.py'),*extra]+([receipt(i-1)] if i else [])+([P] if i>2 else [])
    key=dict(files={p.as_posix():sha(p) for p in paths},environment=environment())
    p=receipt(i)
    if p.exists() and valid(read(p),key):
        print(name,'verified hit')
        return
    r=dict(stage=name,start=now(),inputs=key,protocol=sha(P) if i>2 else None,status='running',validation=False,cache='fresh',error=None,outputs=outputs)
    atomic(p,encode(r))
    t=time.perf_counter()
    progress(name+' miss',0,1,t)
    try:
        fn()
        require(bool(outputs),'no result')
        r.update(status='complete',validation=True,protocol=sha(P) if i>=2 else None)
    except Exception as e:
        r.update(status='failed',error=str(e))
        raise
    finally:
        r.update(end=now(),seconds=time.perf_counter()-t,**mem())
        atomic(p,encode(r))
    progress(name+' checkpoint',1,1,t)
def startup():
    require(subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==cfg['head'],'HEAD')
    put('workspace.json',dict(environment=environment(),head=cfg['head'],system=platform.platform(),cpu=platform.processor(),threads={k:os.getenv(k) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']},external=read(O/'startup_external.json')))
def approved(p,a,b,changes):
    return any(x['path']==p and x['before']==a and x['after']==b for x in changes)
def authenticate():
    t=time.perf_counter()
    ext=read(O/'startup_external.json')
    check(path('6a','artifact_fingerprints.json'),cfg['prior'])
    check(path('6a','comparison_protocol.json'),cfg['comparison'])
    check(path('6a','receipts/A12.json'),ext['status'])
    m=get('6a','artifact_fingerprints')
    require(verify(Path.cwd(),m)==105 and get('6a','readiness')['phase_9_6b_ready'] is True,'prior')
    rel={'6a':cfg['prior'],**get('6a','phase_9_6b_handoff')['releases']}
    for p,via in [('2','3a'),('1','2'),('8_3','1')]:
        rel[p]=get(via,'artifact_fingerprints')[path(p,'artifact_fingerprints.json').as_posix()]
    for p,h in rel.items():check(path(p,'artifact_fingerprints.json'),h)
    sup=get('8_3_1','historical_fingerprint_supersession')
    for p in ['8_1','8_2']:
        k=path(p,'artifact_fingerprints.json')
        rel[p]=check(k,sup['archives'][str(k)]['sha256'])
    reg={}
    def add(k,h,phase,role):
        actual=sha(k)
        ok=h==actual
        require(ok or approved(k,h,actual,sup['intentional']),'unapproved '+k)
        reg[k]=dict(id=k,phase=phase,expected=h,observed=actual,correction=None if ok else '8.3.1 exact mapping',status='verified',category='historical academic',use=role,limitation='scope of pinned source only',dependency=rel.get(phase,'local provenance'))
    for p,h in rel.items():add(path(p,'artifact_fingerprints.json').as_posix(),h,p,'release')
    for k,h in m.items():add(k,h,'6a','accepted comparison')
    for x in csv.DictReader(path('6a','dependency_crosswalk.csv').open()):
        if x['phase']=='Batch 1':
            require(ext['external'][x['path']]==x['sha256'],'deferred source')
            continue
        add(x['path'],x['sha256'],x['phase'],x['role'])
    for p,files in {'3a':'report.md matched_budget_comparison.json performance_metrics.json','3b':'report.md algorithm_comparison.csv performance_metrics.json','4a':'campaign_timings.json performance_metrics.json','4b':'analysis.json workload.json','4c':'performance.json','1':'baseline_reference.json phase_9_2_handoff.json','2':'phase_9_3_handoff.json','8_1':'phase_8_2_handoff.json','8_2':'phase_8_3_handoff.json','8_3':'phase_9_handoff.json phase_9_interface_schema.json phase_9_developer_contract.md'}.items():
        for n in files.split():
            k=path(p,n).as_posix()
            add(k,get(p,'artifact_fingerprints')[k],p,'interface or timing')
    for k,h in get('1','artifact_fingerprints').items():
        if k.startswith('src/reclaim_ai/optimization/') or k=='configs/phase_9_1_demo.json':add(k,h,'1','response contract')
    for p,n,via in [('8_1_1','phase_8_2_updated_handoff','8_2'),('7_1','phase_7_2_interface_schema','7_2'),('7_2','phase_8_interface_schema','7_2')]:
        k=path(p,n+'.json').as_posix()
        add(k,get(via,'baseline' if via=='8_2' else 'git_staging_manifest')[k],p,'schema or handoff')
    for k in ['configs/taxonomies.yaml','configs/component_inventory.yaml','src/reclaim_ai/component_inventory.py','src/reclaim_ai/ocr_contract.py']:
        b=subprocess.check_output(['git','show','HEAD:'+k])
        require(b.replace(b'\r\n',b'\n')==Path(k).read_bytes().replace(b'\r\n',b'\n'),'HEAD '+k)
        add(k,sha(k),'HEAD','tracked contract, line endings normalized')
    for p,n in [('7_1','phase_7_2_handoff'),('7_2','phase_8_handoff'),('8_3_1','historical_fingerprint_supersession')]:
        k=path(p,n+'.json').as_posix()
        reg[k]=dict(id=k,phase=p,expected=None,observed=sha(k),correction=None,status='local snapshot',category='contract context',use='static only',limitation='no independent direct pin',dependency='schema and downstream contract')
    import jsonschema
    from ..decision95.interface import Engine,Request
    engine=Engine('REVIEW',True)
    hand=get('5','phase_9_6_handoff')
    jsonschema.validate(hand,get('5','phase_9_6_interface_schema'))
    require(engine.p['population']==hand['population'],'identity')
    for ex in hand['examples']:
        a=engine.decide(Request(**ex['request']))
        require(a.status==ex['status'] and a.preferred==ex['preferred'],'example')
    put('evidence_registry.json',list(reg.values()))
    put('historical_integrity.json',dict(releases=rel,prior=105,external=ext,verified=sum(x['status']=='verified' for x in reg.values()),examples=len(hand['examples']),context=3))
    progress('B01 dependencies',len(reg),len(reg),t)
def freeze():
    v=dict(version='retrospective 9.6B v1',classification='ILLUSTRATIVE_SYNTHETIC_RESPONSE',restrictions='Explicit REVIEW acknowledgement only. No live services, ML, new search or physical scenarios. Historical remediation deferred.',
    questions='budget equivalence|cost|quality effort|bottlenecks|E9 discrepancy|Decimal accuracy|tie and winner stability|method sensitivity|interface consistency|traceability|abstention|handoff limitations'.split('|'),
    inputs=sha(O/'evidence_registry.json'),budget='generated attempts per target including NSGA initial population, sum active targets, separate anchors, unique, valid and campaign totals. Grid once. Equal cost requires matched boundaries.',
    sobol='Compare E9 extended anchored normalized minimization union HV against 1.1 via independent slab integration per seed, equal mean. Raw, pooled and native designs secondary. Require attributable evidence to resolve origin.',
    runtime='Historical windows descriptive unless hardware, input, cache and inclusions coincide. No cross-window speedups. Report RSS and peaks MiB separately from arrays, no GPU inference.',
    benchmark=dict(initialization=1,warmup=3,timed=15,batch=100,operations='primary matrix mask, TOPSIS vector on eligible sets, serialization',timer='perf_counter_ns',limit_seconds=300,cache='warm process, no OS flushing',summary='median IQR range'),
    precision='64-digit decimal tokens, independent normalization, effective weights, distances and scores on every ranked record. Compare stored and scalar with absolute 1e-10, relative error where defined. Pairwise inclusive absolute 1e-12, adjacent chaining and stable physical ID display, 0.01 score window. Check every pair, groups, runner, winner and display. Bound gap error by twice maximum score error. Synthetic edge and permutation fixtures only.',
    methodology='Replay all typed requests. Reuse preference campaigns and paired results. Independently check normalization, weight totals, correlations, alternative removal, subgroup and model dependence. Never compare scores across eligible sets.',
    integration='Static schema, authenticated replay, bounded executable interfaces and joined illustrative trace. I01–32. Decimal mass, price and residual recovery. Primary 200k only, 400k diagnostic. Verify masks CP and constraints tolerance 1e-10. No live or empirical claim.',
    gates='Release requires authenticated dependencies, targeted checks and verified backup. Material integrity, arithmetic, ranking or winner defects block affected claims and readiness. Document contained missing history or unsupported comparisons without imputation. Abstention, invalid, blocked, unavailable and empty distinguished.')
    if P.exists():require(read(P)==v,'amendment required')
    else:put(P.name,v)
    outputs[P.as_posix()]=sha(P)
    put('protocol.sha256',sha(P))
    print('Frozen',sha(P))
