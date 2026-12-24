from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from reclaim_ai import phase9_paths as portable
"""R1 REVIEW-only, from repository root. Immutable output chain."""
import os,sys,json,time,subprocess,hashlib,shutil,re,io,csv,collections,threading,inspect
from datetime import datetime,timezone
from pathlib import Path
root=portable.ROOT
sys.path[:0]=[str(root),str(root/'src')]
O=Path('reports/phase_9_6c_r1')
C=Path('reports/phase_9_6c')
def configure_workspace():
    global W,X,B,old
    W=portable.workspace()
    X=W/'phase_9_6c_r1'
    B=W/'checkpoint_backups'
    old=B/'phase_9_6c_20261223_093629_819226'
F=Path('scripts/close_phase_9_6c_r1.py')
L=Path('scripts/overlay_phase_9_6c_r1.py')
T=Path('tests/test_phase_9_6c_r1.py')
P=O/'correction_protocol.json'
M=O/'artifact_fingerprints.json'
targets=['tests/test_yolo11s_production.py::test_pending_policy_precedes_manifest_and_weight_access','tests/test_yolo11s_training.py::test_real_gate_stops_before_inventory_or_run_creation']
tests=[x.split('::')[0] for x in targets]
policy='reports/phase_4_4/academic_use_approval.json'
protected=[policy,'src/reclaim_ai/academic_use.py','src/reclaim_ai/detection_data.py','src/reclaim_ai/yolo11s_training.py','configs/yolo11s.yaml','reports/phase_4_4/report.md','reports/phase_4_4/preflight.json','reports/phase_4_5_2/preflight.json']
head='14abd532606e6e06a5f03e9b1d2002e688a0786a'
base='4b71e9e186ff689f9bf4b9b8c8ba3afc999a913ad0a92d3365a45c7aa727e3ce'
pins={'artifact_fingerprints.json':base,'consolidation_protocol.json':'c8e370c4f94d97b44ddf0ed6746a89226d723b8105a2be94f2038f8172f176c7','receipts/C15.json':'a4b045403c6d18d82210b975afb7ebd405820c2242204b96f551426fa09a3158','receipts/C16.json':'72e023f715074f15d3f349d62619283eeac03d96b4a1307de707ba4a0db19ab6','final_checkpoint_status.json':'6de00b3848dd8c79f534b9846ba073b30820253639ffc377a243f508b568bfb6','git_review_inventory.json':'d37e113cfc32f3f900076312ea5c91f95f6327eb12d06edcd6ced24035793831'}
def now():return datetime.now(timezone.utc).isoformat()
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def get(n):return read(O/(n+'.json'))
def prior(n):return read(C/(n+'.json'))
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def git(*a):return subprocess.check_output(['git','--no-optional-locks',*a],text=True).strip()
def need(ok,msg):
    if not ok:raise ValueError(msg)
def check(k,h):need(sha(k)==h,str(k))
def verify(m,d=root):
    need(m and len({k.lower() for k in m})==len(m),'map')
    for k,h in m.items():
        need(Path(k).as_posix()==k and ':' not in k and '..' not in Path(k).parts and not Path(k).root and (d/k).resolve().is_relative_to(d.resolve()),k)
        check(d/k,h)
def write(f,x):
    f.parent.mkdir(exist_ok=True,parents=True)
    b=x if isinstance(x,bytes) else (x if isinstance(x,str) else json.dumps(x,sort_keys=True,indent=2,allow_nan=False,default=str)).encode()
    if f.exists():need(f.read_bytes()==b,'immutable '+str(f));return
    t=f.with_suffix(f.suffix+'.tmp')
    t.write_bytes(b)
    t.rename(f)
outputs={}
def put(n,v):
    f=O/n
    write(f,v)
    outputs[f.as_posix()]=sha(f)
def tab(n,a):
    b=io.StringIO()
    w=csv.DictWriter(b,list(a[0]))
    w.writeheader();w.writerows(a)
    put(n+'.csv',b.getvalue())
def rc(i):return O/f'receipts/R{i:02}.json'
def env(d):
    e=os.environ.copy()
    e.update(PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',YOLO_OFFLINE='true',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',PYTHONPATH=os.pathsep.join(map(str,[root,root/'src',root/'scripts'])))
    for k in 'TEMP TMP MPLCONFIGDIR YOLO_CONFIG_DIR XDG_CACHE_HOME TORCH_HOME'.split():
        (d/k).mkdir(parents=True,exist_ok=True)
        e[k]=str(d/k)
    return e
def main():
    need(sys.argv[1]=='--resume' and git('rev-parse','HEAD')==head,'HEAD or invocation')
    for i in range(int(sys.argv[2])+1):
        fn=globals()[f'r{i}']
        f=rc(i)
        prev=sha(rc(i-1)) if i else base
        code=hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
        if f.exists():
            r=read(f)
            need(r['previous']==prev and r['code']==code and r['verified'] is True,'stale receipt '+str(i))
            verify(r['outputs'])
            print(f'R{i:02} verified hit')
            if i==12:seal()
            continue
        outputs.clear()
        start=now()
        t=time.monotonic()
        print(f'R{i:02} {i+1}/13',fn.__doc__,flush=True)
        fn()
        verify(outputs)
        write(f,dict(stage=f'R{i:02}',previous=prev,code=code,implementation=sha(F),start=start,end=now(),seconds=time.monotonic()-t,protocol=sha(P),verified=True,outputs=outputs))
        print('checkpoint PASS',round(time.monotonic()-t,3),'seconds',flush=True)
        if i==12:seal()
def copied(d,b,m):
    a=b['files']
    need(len(a)==b['file_count']==len(m) and m=={x['path']:x['sha256'] for x in a},'members')
    verify(m,d)
    need(sum(x['bytes'] for x in a)==b['total_bytes'] and all(x['bytes']==(d/x['path']).stat().st_size for x in a),'sizes')
def history():
    verify(pins,C)
    m=prior('artifact_fingerprints')
    verify(m)
    check(old/'backup_manifest.json','2bdd91f3bdf956b9e64bbd15f5b57240904278ce2eaddfd35792a3dcaf7d5bcf')
    check(old/'checkpoint_status.json',pins['receipts/C15.json'])
    bm=read(old/'backup_manifest.json')
    copied(old,bm,m|{(C/'artifact_fingerprints.json').as_posix():base})
    cl=prior('final_checkpoint_status')
    check(old/'detached'/ 'final_checkpoint_status.json',pins['final_checkpoint_status.json'])
    extra={x['path']:x['sha256'] for x in cl['files']}
    verify(extra);copied(old/'detached',cl,extra)
    for i in range(17):
        x=prior(f'receipts/C{i:02}')
        need(x['stage']==f'C{i:02}' and x['validation'] is True and x['status']=='complete','receipt')
        if i:check(C/f'receipts/C{i-1:02}.json',x['inputs']['previous'])
        verify(x['outputs'])
    counts={}
    for p,x in prior('historical_integrity').items():
        check(x['path'],x['sha256'])
        members=read(x['path'])
        verify(members)
        counts[p]=len(members)
    check('reports/phase_9_6a/validation/tests.txt','0e224b9f82c78e6873bdfbcd052035832cc0ec7f4eef8ff43220c7fdc038cfeb')
    need(sum(counts.values())==2005 and prior('regression_results')['unresolved']==targets and prior('readiness')['phase_9_6c_execution_complete'] is False,'base')
    return dict(entries=counts,candidate=len(m),backup=bm['file_count'],bytes=bm['total_bytes'],detached=len(extra),detached_bytes=cl['total_bytes'],pins=pins,receipts=17)
def status():
    g=prior('git_review_inventory')
    need(hashlib.sha256(git('ls-files','-s').encode()).hexdigest()==g['index'],'index')
    s=git('status','--porcelain','-uall').splitlines()
    need(set(s)==set(g['visible_status'])|{'?? '+k.as_posix() for k in (F,L,T) if k.exists()},'status')
    return s
def r0():
    """Authenticate upstream and capture original identities"""
    a=history()
    a['git']=status()
    metadata=[]
    for k in tests:
        b=Path(k).read_bytes()
        h=sha(k)
        check(k,prior('test_inventory')['modules'][k]['sha256'])
        refs={}
        for n,sub in [('phase_9_3a_end_day_20261219_233529',''),('phase_9_4a_interrupted_20261221_004453','files')]:
            f=B/n/'backup_manifest.json'
            x=next(x for x in read(f) if Path(x['File']).as_posix()==k)
            need(x['SHA256'].lower()==h,k)
            check(B/n/sub/k,h)
            refs[n]=sha(f)
        need(not git('diff','HEAD','--',k) and b.decode('utf8'),'existing change')
        metadata.append(dict(path=k,source=str(Path(k).resolve()),sha256=h,bytes=len(b),blob=git('rev-parse','HEAD:'+k),tracked=True,status='clean',encoding='UTF-8',CRLF=b.count(b'\r\n'),LF=b.count(b'\n')-b.count(b'\r\n'),protected=refs,references='9.6B module list and 9.6C regression provenance. No prior test supersession identified.'))
    a['tests']=metadata
    a['guard']={k:sha(k) for k in protected}
    check(policy,prior('regression_failures')['policy'])
    put('baseline.json',a)
    put(P.name,dict(head=head,candidate=base,mode='illustrative REVIEW acknowledged',strategy='Overlay exact two node bodies after preservation. Preserve original hashes. Reconcile distinct identities, exclude training and imported helper. Require real policy, full audit, zero failures and detached backup verification.',targets=targets,guard=a['guard']))
def r1():
    """Validate real approval, bindings and prior receipts"""
    os.environ.update(env(X/'audit'))
    from reclaim_ai.config import load_config
    from reclaim_ai.detection_data import load_config_file
    from reclaim_ai import yolo11s_training as tr
    project=load_config()
    config=tr.load_model_config(root/'configs/yolo11s.yaml')
    dataset=load_config_file(root/config['dataset_config'],project)
    state=tr.real_preflight(dataset,config)
    tr.require_real_preflight(state)
    dec=state['academic_use_policy']
    a=dec['approval']
    check(a['evidence_path'],a['evidence_sha256'])
    text=Path(a['evidence_path']).read_text(encoding='utf-8-sig').lower()
    need(all(k.lower() in text for k in [dec['snapshot_id'],dec['freeze_version'],dec['upstream_revision'],a['approved_on'],'academic','staging','train','evaluat','unverified','noncommercial','project owner']),'scope evidence')
    for k in ['4_4','4_5_2']:
        record=read(f'reports/phase_{k}/preflight.json')
        need(record['academic_use_policy']['approval']['evidence_sha256']==a['evidence_sha256'] and record['production_training']=='READY','preflight')
    need(state['verified_copyright_authorization']=='UNVERIFIED' and all(dec[k]=='RESTRICTED' for k in ['commercial_use','dataset_redistribution','trained_weight_redistribution']),'rights')
    files=[dataset.settings[k] for k in ['freeze_receipt','authorization_evidence','readiness_receipt','taxonomy']]+['configs/dataset_readiness_sources.yaml','reports/phase_4_1_technical/technical_readiness.json','reports/phase_4_3/technical_readiness.json','reports/phase_4_3/recommended_configuration.json',config['dataset_config']]
    put('approval_provenance_audit.json',dict(status=dec['status'],scope=dec['scope'],role=a['approver_role'],institutional=a['institutional_requirement'],review=a['license_review'],evidence_sha256=a['evidence_sha256'],inputs={k:sha(k) for k in files},git=git('log','-1','--format=%h %cs','--',*tests),verified_by='Project parser, exact snapshot, revision, freeze and scope, date, acknowledgement, operations, local evidence digest, written purpose and two Phase 4 preflight records. No external signer or licensing certification.',**{k:state[k] for k in ['verified_copyright_authorization','production_training','dataset_technical','model_technical','legacy_production_gate']}))
def r2():
    """Classify both stale fixtures before preservation"""
    need(get('approval_provenance_audit')['status']=='APPROVED','approval')
    put('root_cause_analysis.md',"""# R1 policy investigation

Both failures are demonstrated non-hermetic test defects (STALE_EXTERNAL_STATE_DEPENDENCY). Commit c4fa6c8 contains both tests. The Phase 4.4 preparation report describes pending authorization. The subsequent 4.4 and 4.5.2 preflights carry the documented internal decision. The local decision is outside tracked Git history, so Git alone cannot date the transition.

## Pending policy before inventory and weights

The original production test resolves the real repository via load_config. The policy reader checks the snapshot, scope, freeze and upstream revision on each call. A missing record defaults to pending. A valid scoped decision now returns approved. The former unconditional pending assertion fails before its manifest and download guards. The pending requirement remains correct. Isolate the project root and retain real parsing, including taxonomy verification before the manifest boundary.

## Gate before run creation

The training test uses the same live root. Technical readiness and scoped approval now permit the production preflight despite the legacy blocked status. run_training checks authorization before GPU preflight, options, weights, directories, inventory and trainer construction. The earlier assertion failed before reaching this ordering check. Exercise a controlled pending state and separately fail a real technical prerequisite under a test-only approved decision.

No production defect was demonstrated. The policy is file-driven, with no decision cache in the inspected path. Interpreter imports and working directory affect discovery. Isolate temporary paths and test both orders. Academic risk acceptance leaves image rights unverified and redistribution restricted. It establishes no scientific or industrial readiness.
""")
def r3():
    """Preserve both protected sources before overlay"""
    verify(get('baseline')['guard'])
    pointer=X/'preservation.json'
    if not pointer.exists():write(pointer,dict(name=datetime.now().strftime('originals_%Y%m%d_%H%M%S_%f'),created=now()))
    a=read(pointer)
    for x in get('baseline')['tests']:
        k=x['path']
        f=X/a['name']/k
        check(k,x['sha256'])
        write(f,Path(k).read_bytes())
        check(f,x['sha256'])
        x.update(backup=str(f),backup_sha256=sha(f),reread=True)
        a.setdefault('files',[]).append(x)
    a['authorization']='R1 test-only overlay. Original files and archived copies remain unchanged. No production edits.'
    put('original_test_preservation.json',a)
families=tests+['tests/test_yolo11s_performance.py','tests/test_yolo11s_resolution_experiment.py',T.as_posix()]
def r4():
    """Bind pending-policy overlay"""
    put('pending_binding.json',dict(target=targets[0],overlay=sha(L),entry='pending',gates='actual inventory and weight preparation',isolation='separate project root and synthetic revision, no real manifests'))
def r5():
    """Freeze negative and transition coverage"""
    cases=['pending','approved','missing','malformed','unknown','denied','scope','mandatory fields','identity or evidence','missing readiness','downstream prerequisite','pending ready','approved ready','repeated','order','no live approval']
    names=['pending','test_transitions','test_closed_states','test_invalid_decision','test_invalid_decision','test_closed_states','test_invalid_decision','test_invalid_decision','test_invalid_decision','test_missing_readiness','blocked','pending','test_transitions','test_transitions','reverse','isolated']
    tab('corrective_test_matrix',[dict(case=i,condition=c,entry=n,source=sha(T) if n.startswith('test') else sha(L)) for i,(c,n) in enumerate(zip(cases,names),1)])
def r6():
    """Bind training gate overlay and impact selection"""
    put('regression_selection.json',dict(modules=families+['tests/test_consolidation96c.py'],overlay=sha(L),entry='blocked',targets=targets,excluded=prior('test_inventory')['excluded_training'],overlap='tests/test_comparison96.py::tests',reason='All YOLO gate callers and direct policy modules, metadata-only tests, stubbed trainer and architecture inspection. No real training. Also rerun nine consolidation tests since their module changed during C13. Other modules have no changed code path. Separate RAG process. Explicit module selection excludes the imported helper.',inputs={k:sha(k) for k in families+[L.as_posix(),'tests/test_consolidation96c.py']}))
def worker(d,files):
    need(files in (targets[:1],targets[1:],targets[::-1],families,['tests/test_consolidation96c.py']), 'unregistered R1 partition')
    os.environ.update(PYTEST_ADDOPTS='', PYTEST_PLUGINS='', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    import pytest
    records={}
    t=time.monotonic()
    class Watch:
        def pytest_collection_finish(self,session):
            for x in session.items:
                need(x.nodeid not in records and x.nodeid!='tests/test_comparison96.py::tests','unexpected item')
                if x.nodeid in targets:need(x.obj.__module__=='scripts.overlay_phase_9_6c_r1','inactive overlay')
                records[x.nodeid]=dict(status='pending',seconds=0,entry=x.obj.__name__)
            need(records,'empty')
            print('Confirmed collection',len(records),flush=True)
        def pytest_runtest_logreport(self,report):
            r=records[report.nodeid]
            r['seconds']+=report.duration
            if report.failed or report.skipped or report.when=='call':
                r['status']='xresult' if hasattr(report,'wasxfail') else 'skip' if report.skipped else 'error' if report.failed and report.when!='call' else report.outcome
            if report.when=='teardown':
                counts=collections.Counter(x['status'] for x in records.values())
                n=len(records)-counts['pending']
                if n%10==0 or n==len(records):
                    dt=time.monotonic()-t
                    print('R07',n,'/',len(records),dict(counts),'elapsed',round(dt,2),'eta',round(dt*counts['pending']/n,1),flush=True)
    args=['-q','-s','--tb=short','-p','no:cacheprovider']
    if files!=['tests/test_consolidation96c.py']:args+=['-p','scripts.overlay_phase_9_6c_r1']
    code=pytest.main(args+files,plugins=[Watch()])
    write(d/'items.json',dict(tests=records,args=args+files,version=pytest.__version__,counts=dict(collections.Counter(x['status'] for x in records.values()))))
    sys.exit(int(code))
def r7():
    """Isolated targeted pytest with exact node reconciliation"""
    runs={}
    sel=get('regression_selection')
    verify(sel['inputs']);verify(get('baseline')['guard'])
    for name,files in [('single_pending',targets[:1]),('single_gate',targets[1:]),('reverse',targets[::-1]),('family',families),('consolidation',['tests/test_consolidation96c.py'])]:
        exe=portable.interpreter('.venv-rag' if name=='consolidation' else '.venv')
        key={k:sha(k) for k in set([k.split('::')[0] for k in files]+([] if name=='consolidation' else [L.as_posix()]))}
        d=X/'runs'/name/hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()[:16]
        if not (d/'execution.json').exists():
            d.mkdir(parents=True,exist_ok=True)
            cmd=[str(exe),'-B','-u',str(F),'worker',str(d),*files]
            start=now();t=time.monotonic()
            print('R07',name,'starting',flush=True)
            with (d/'stdout.log').open('wb') as so,(d/'stderr.log').open('wb') as se:
                proc=subprocess.Popen(cmd,stdout=so,stderr=se,env=env(d))
                while True:
                    try:code=proc.wait(8);break
                    except subprocess.TimeoutExpired:print('R07',name,round(time.monotonic()-t,1),'s', (d/'stdout.log').read_text(errors='replace')[-160:],flush=True)
            meta=dict(start=start,end=now(),seconds=time.monotonic()-t,code=code,command=cmd,inputs=key,exe=sha(exe),logs={k:sha(d/k) for k in ['stdout.log','stderr.log']})
            write(d/'execution.json',meta)
        meta=read(d/'execution.json')
        verify(meta['logs'],d);verify(meta['inputs'])
        if meta['code']:
            print((d/'stdout.log').read_text(errors='replace')[-1400:],(d/'stderr.log').read_text(errors='replace')[-600:])
            raise ValueError(name)
        a=read(d/'items.json')
        need(a['counts']=={'passed':len(a['tests'])} and a['tests'],name)
        runs[name]=meta|a
        print(name,a['counts'],round(meta['seconds'],2),'seconds PASS')
    put('targeted_regression_results.json',runs)
def r8():
    """Reconcile unique nodes, prior execution and unchanged sources"""
    oldtests=prior('regression_results')['tests']
    groups=prior('regression_environment')['partitions']
    for name,g in groups.items():
        need(Path(g['python']).is_file(),'interpreter')
        for k,h in g['inputs'].items():
            if k=='tests/test_consolidation96c.py' and name=='numerical':continue
            check(k.split('::')[0],h)
        verify(g['logs'],W/'phase_9_6c'/name)
    for k,h in read('reports/phase_9_5/regression.json')['sources'].items():check(k,h)
    for k,x in prior('test_inventory')['modules'].items():check(k,x['sha256'])
    verify(get('regression_selection')['inputs'])
    runs=get('targeted_regression_results')
    fresh=collections.defaultdict(list)
    for name,x in runs.items():
        g=groups['numerical' if name=='consolidation' else 'main']
        need(x['version']==g['pytest'] and Path(x['command'][0])==Path(g['python']) and x['code']==0,name)
        check(x['command'][0],x['exe'])
        verify(x['logs'],Path(x['command'][5]))
        for k,z in x['tests'].items():
            need(z['status']=='passed',k)
            fresh[k].append(name)
    sel=get('regression_selection')
    need(set(fresh)&set(oldtests)=={k for k in oldtests if k.split('::')[0] in sel['modules']},'affected test loss')
    need(all(k.startswith(T.as_posix()+'::') for k in set(fresh)-set(oldtests)),'new node')
    need(all(len(fresh[k])==3 and oldtests[k]['status']=='failed' for k in targets),'target')
    need(sel['overlap'] in oldtests and sel['overlap'] not in fresh and not set(sel['excluded'])&(set(oldtests)|set(fresh)),'exclusions')
    ledger={}
    for k in sorted(set(oldtests)|set(fresh)|set(sel['excluded'])):
        orig=oldtests.get(k,{})
        role='training exclusion' if k in sel['excluded'] else 'overlap' if k==sel['overlap'] else 'corrected' if k in targets else 'new' if not orig else 'rerun' if k in fresh else 'reused'
        final='excluded' if role in ['overlap','training exclusion'] else 'passed' if k in fresh else orig['status']
        ledger[k]=dict(role=role,original=orig.get('status'),original_group=orig.get('group'),runs=fresh.get(k,[]),final=final,source=sha(k.split('::')[0]))
    counts=collections.Counter(x['role'] for x in ledger.values())
    passed=sum(x['final']=='passed' for x in ledger.values())
    eligible=len(ledger)-counts['overlap']-counts['training exclusion']
    need(passed==eligible and counts['corrected']==2,'regression')
    put('regression_evidence_lineage.json',dict(original=sha(C/'regression_results.json'),fresh=sha(O/'targeted_regression_results.json'),nodes=ledger,compatibility='C13 pinned module and source hashes, preserved original execution logs, same interpreter paths and pytest versions. No production changes. All nine tests of the previously corrected consolidation module rerun. Historical environment was not a complete package lock.'))
    result=dict(roles=counts,original=len(oldtests),original_passed=sum(v['status']=='passed' for v in oldtests.values()),fresh_executions=sum(map(len,fresh.values())),fresh_distinct=len(fresh),eligible=eligible,passed=passed,failed=eligible-passed,errors=0,skipped=0,unexplained_losses=[],original_failures=targets,unresolved=[],exclusions=sel['excluded'])
    put('consolidated_regression_results.json',result)
    print(result)
def r9():
    """Repeat historical release, approval and protected-copy audit"""
    a=history()
    baseline=get('baseline')
    verify(baseline['guard']);verify(get('approval_provenance_audit')['inputs'])
    check(read(policy)['approval']['evidence_path'],get('approval_provenance_audit')['evidence_sha256'])
    s=status()
    refs=prior('historical_supersessions')
    need(len(refs)==2 and len(prior('evidence_limitations')['context'])==3,'provenance')
    for x in refs:check(x['id'],x['observed'])
    records=[]
    for x,k,entry in zip(get('original_test_preservation')['files'],targets,['pending','blocked']):
        for f in [x['path'],x['backup']]:check(f,x['sha256'])
        for n,h in x['protected'].items():
            check(B/n/'backup_manifest.json',h)
            check(B/n/('files' if 'interrupted' in n else '')/x['path'],x['sha256'])
        records.append(dict(**x,original_node=k,original_after=sha(x['path']),overlay=L.as_posix(),overlay_sha256=sha(L),entry=entry,reason='stale live pending assumption',contract='deny pending before '+('manifest and weights' if entry=='pending' else 'GPU, run creation, inventory and trainer'),fixture='temporary metadata root, real policy reader, fixture-only revision, fail-on-call spies',added_coverage=T.as_posix(),authorization='R1 protected-member overlay only',passes=get('regression_evidence_lineage')['nodes'][k]['runs'],limitation='Opt-in R1 collection only. Unmodified legacy collection still assumes pending.'))
    put('historical_test_supersession.json',records)
    put('historical_integrity.json',a|dict(guard=baseline['guard'],git=s,changes='Only R1 paths',supersessions=refs,context=prior('evidence_limitations')['context'],originals_preserved=True))
def r10():
    """Build additive REVIEW handoff and acceptance gates"""
    results=get('consolidated_regression_results')
    hand=prior('phase_10_handoff')
    need(hand['implementation_started'] is False and hand['protocol']==pins['consolidation_protocol.json'],'handoff')
    need(prior('discrepancy_register')['e9']['classification']=='UNRESOLVED' and prior('discrepancy_register')['e9']['reconstructed']==1.0999167764327757,'E9')
    mask=prior('eligibility_registry')['members']
    need(set(mask['family_0.9'])=={'B','R1','HR','P90'} and all(not v for k,v in mask.items() if k.endswith(('0.95','0.99'))),'masks')
    need(sum(x['changed']=='True' for x in csv.DictReader((C/'normalization_sensitivity.csv').open()))==25,'sensitivity')
    dependency=dict(base=base,pins=pins,history=prior('historical_integrity'),contracts={k:h for k,h in prior('artifact_fingerprints').items() if 'phase_10_' in k},research=sha(C/'phase_9_research_report.md'),rules=prior('acceptance_contract'))
    verify(dependency['contracts'])
    put('release_dependency_index.json',dependency)
    put('phase_10_handoff.json',hand|dict(corrective_protocol=sha(P),source_candidate=base,development='Conditional on detached R1 acceptance and separate implementation authorization',contract=dependency['contracts']))
    issues=prior('remaining_issues')
    issues.update(blocking=results['unresolved'],limitations_R1=['No mixed Ultralytics/Pillow process compatibility claim.','Visual and editorial review outstanding.','No empirical calibration, dataset independence, human validation or live production evidence.','Licensing and redistribution restricted.','Use explicit R1 overlay for future regression.'])
    put('remaining_issues.json',issues)
    inherited=prior('readiness')
    eligible='phase_9_6c_execution_complete phase_9_6c_requirements_satisfied phase_9_6_complete phase_9_academic_implementation_complete phase_10_development_ready required_regression_tests_passed'.split()
    need(all(inherited[k] is False for k in eligible) and inherited['historical_remediation_deferred'] is True,'flags')
    evidence=dict(corrective_test_preservation_verified=all(x['reread'] for x in get('original_test_preservation')['files']),corrective_root_causes_verified=get('approval_provenance_audit')['status']=='APPROVED',policy_fixture_isolation_verified=all(len(x['passes'])==3 for x in get('historical_test_supersession')),authorization_behavior_verified=results['roles']['corrected']==2,corrective_regression_passed=results['eligible']==results['passed'] and not results['unresolved'],regression_evidence_reconciled=not results['unexplained_losses'],historical_integrity_verified=sum(get('historical_integrity')['entries'].values())==2005,original_blocked_candidate_preserved=get('historical_integrity')['originals_preserved'])
    need(all(evidence.values()),'preconditions')
    put('readiness.json',dict(inherited=inherited,verified=evidence,conditional=eligible+['phase_9_6c_r1_execution_complete'],authority='Detached final_checkpoint_status.json readiness only after R11 and R12 verification'))
    put('correction_report.md',f"""# Phase 9.6C-R1 · REVIEW

The historical pending tests used an approved live root. The effective test implementations are pending and blocked in the opt-in overlay. All {results['fresh_executions']} invocations passed, representing {results['fresh_distinct']} distinct nodes. Reused {results['roles']['reused']} authenticated passes. Effective total {results['eligible']}. Original failures and both training exclusions remain recorded. The older candidate remains blocked independently.

Keep 1.0999167764327757 for E9. The earlier quotation remains unattributed. No universal superiority, global optimum or matched cost claim. Use 200000 primary scenarios and 400000 only for diagnostics. Family 90% retains B, R1, HR and P90. Abstain at empty 95% and 99% scopes without relaxation. Precision preserved historical winners, normalization changed 25/45. Illustrative REVIEW requires acknowledgement. Scientific mode fails closed. Historical remediation remains deferred. See remaining_issues.json.

Recovery requires the original releases, protected checkpoints and local interpreters. Verify the detached closure first. Use .venv Python -B -u scripts/close_phase_9_6c_r1.py --resume 12 to verify the existing receipt prefix. Preserve any failed attempts. Never merge acceptance into the old manifests. For a future authorized family run include -p scripts.overlay_phase_9_6c_r1 with the exact modules in regression_selection.json and isolate numerical tests separately. No implicit overlay under plain pytest.
""")
    put('final_release_index.json',dict(blocked_candidate=base,precedence=['Detached R1 acceptance and Git review','R1 regression results, handoff and test overlay','9.6C unchanged research and contracts','Historical release index'],dependencies=sha(O/'release_dependency_index.json'),correction=sha(P),effective_identity='SHA256 of sibling artifact_fingerprints.json pinned by detached closure',recovery='Incremental only. Retain original blocked checkpoint and external dependencies.'))
def copy_files(d,src,expected):
    need(set(src)==set(expected) and all('..' not in Path(k).parts and ':' not in k and not Path(k).root and Path(k).as_posix()==k for k in src),'paths')
    rows=[]
    for k,f in sorted(src.items()):
        h=expected[k]
        check(f,h)
        need((d/k).resolve().is_relative_to(d.resolve()),k)
        write(d/k,f.read_bytes())
        rows.append(dict(path=k,source=str(f),bytes=f.stat().st_size,sha256=h))
    b=dict(files=rows,total_bytes=sum(x['bytes'] for x in rows),file_count=len(rows))
    copied(d,b,expected)
    need({k.relative_to(d).as_posix() for k in d.rglob('*') if k.is_file()}==set(src),'extra')
    return b
def r11():
    """Seal incremental payload and independently verify copied members"""
    history();status()
    verify(get('baseline')['guard'])
    verify(get('regression_selection')['inputs'])
    members={k:h for i in range(11) for k,h in read(rc(i))['outputs'].items()}
    members.update({k.as_posix():sha(k) for k in [F,L,T,*[rc(i) for i in range(11)]]})
    verify(members)
    put(M.name,members)
    verify(read(M))
    pointer=X/'destination.json'
    if not pointer.exists():
        name=datetime.now().strftime('phase_9_6c_r1_%Y%m%d_%H%M%S_%f')
        need(not (B/name).exists(),'collision')
        write(pointer,dict(name=name,release=sha(M),start=now()))
    plan=read(pointer)
    need(re.fullmatch('phase_9_6c_r1_[0-9_]+',plan['name']) and plan['release']==sha(M),'plan')
    d=B/plan['name']
    d.mkdir(exist_ok=True)
    m=members|{M.as_posix():sha(M)}
    src={k:Path(k) for k in m}
    for x in get('original_test_preservation')['files']:
        k='external/originals/'+x['path']
        src[k]=Path(x['backup']);m[k]=x['sha256']
    for name,x in get('targeted_regression_results').items():
        for file,h in x['logs'].items():
            k='external/logs/'+name+'/'+file
            src[k]=Path(x['command'][5])/file;m[k]=h
    bm=copy_files(d/'payload',src,m)|dict(release=sha(M),protocol=sha(P),upstream=base,verified=True,created=plan['start'],acceptance='detached only')
    write(d/'backup_manifest.json',bm)
    copied(d/'payload',read(d/'backup_manifest.json'),m)
    cp=dict(directory=str(d),release=sha(M),release_count=len(members),protocol=sha(P),upstream=base,manifest=sha(d/'backup_manifest.json'),file_count=len(m),total_bytes=bm['total_bytes'],verified=True)
    write(d/'checkpoint_status.json',cp)
    put('backup_verification.json',cp)
    check(d/'checkpoint_status.json',sha(O/'backup_verification.json'))
    print(cp,'checkpoint',sha(d/'checkpoint_status.json'))
def r12():
    """Reconcile Git inventory without changing index or prior allowlists"""
    s=status()
    g=prior('git_review_inventory')
    rows=[dict(path=x['path'],bytes=x['bytes'],category=x['classification']) for x in g['files']]
    for k in [F,L,T,*sorted(O.rglob('*'))]:
        if not k.is_file():continue
        cat='RECOMMENDED_FOR_COMMIT' if k in [L,T] else 'REQUIRES_MANUAL_REVIEW' if k==F or k.name in ['baseline.json','historical_integrity.json'] else 'DOCUMENTATION' if k.suffix=='.md' else 'RESEARCH_REPORT' if k.suffix=='.csv' else 'LOCAL_ONLY' if k.name in ['original_test_preservation.json','targeted_regression_results.json','historical_test_supersession.json','backup_verification.json'] else 'REPRODUCIBILITY'
        rows.append(dict(path=k.as_posix(),bytes=k.stat().st_size,category=cat))
    counts=collections.Counter(x['category'] for x in rows)
    for name,cat in [('source','RECOMMENDED_FOR_COMMIT'),('documentation','DOCUMENTATION')]:
        put('proposed_'+name+'_allowlist.txt','\n'.join(sorted(x['path'] for x in rows if x['category']==cat))+'\n')
    tab('git_exclusions',[x for x in rows if x['category'] not in ['RECOMMENDED_FOR_COMMIT','DOCUMENTATION']])
    put('git_review_inventory.json',dict(visible=s,index=g['index'],head=head,branch=git('branch','--show-current'),tracking=git('rev-parse','--abbrev-ref','@{u}'),base=pins['git_review_inventory.json'],counts=counts,files=rows,originals_unmodified=tests,ignored=git('check-ignore','-v',M.as_posix())))
    put('git_release_review.md',"""# Review only

The two protected historical tests remain tracked with their original contents. The explicit R1 plugin supplies corrected bodies. Keep the previous manual review queue. Inspect local paths in the runner before considering it for source distribution. Report directories are ignored by reports/* and no ignore change or force-add is authorized. The documentation list requires a separate provenance, license and editorial review. Keep private settings, credentials, restricted records, external logs, originals and local environments outside publication. Use individual reviewed paths only under new staging authorization. Neither list restores the application. Preserve the original candidate, upstream releases and external resources. The detached review files themselves are local closure evidence.
""")
    print(counts)
def seal():
    cp=get('backup_verification')
    d=Path(cp['directory'])
    check(M,cp['release']);verify(read(M))
    check(d/'backup_manifest.json',cp['manifest'])
    check(d/'checkpoint_status.json',sha(O/'backup_verification.json'))
    bm=read(d/'backup_manifest.json')
    m={x['path']:x['sha256'] for x in bm['files']}
    copied(d/'payload',bm,m)
    for x in bm['files']:check(x['source'],x['sha256'])
    history();status();verify(get('baseline')['guard'])
    files=read(rc(12))['outputs']|{f.as_posix():sha(f) for f in [rc(11),rc(12),O/'backup_verification.json']}
    detached=copy_files(d/'detached',{k:Path(k) for k in files},files)
    v=get('readiness')
    ok=all(v['verified'].values()) and cp['verified'] is True and not get('remaining_issues')['blocking']
    need(ok,'not accepted')
    flags={k:y for k,y in v['inherited'].items() if isinstance(y,bool)}|v['verified']|dict.fromkeys(v['conditional'],ok)|dict(effective_release_integrity_verified=ok,corrective_backup_verified=ok)
    final=detached|dict(backup=cp,checkpoint=sha(d/'checkpoint_status.json'),receipt=sha(rc(12)),readiness=flags,acceptance='Academic implementation only. REVIEW acknowledgement required. Separate future authorization for development.',timing={i:read(rc(i))['seconds'] for i in range(13)})
    write(O/'final_checkpoint_status.json',final)
    write(d/'final_checkpoint_status.json',final)
    check(d/'final_checkpoint_status.json',sha(O/'final_checkpoint_status.json'))
    print('Final',sha(O/'final_checkpoint_status.json'),'receipt',sha(rc(12)),len(files),final['total_bytes'],collections.Counter(flags.values()))
if __name__=="__main__":
    portable.configure()
    configure_workspace()
    if sys.argv[1]=='worker':worker(Path(sys.argv[2]),sys.argv[3:])
    else:main()
