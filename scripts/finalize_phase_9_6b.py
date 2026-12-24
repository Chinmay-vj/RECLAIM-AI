from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from reclaim_ai import phase9_paths as portable
"""One-time B14 recovery. Run from the repository root."""
import sys
import shutil
import re
from time import perf_counter as clock
from reclaim_ai.optimization.validation96b.core import *

if __name__ == '__main__':
    portable.configure()
    authorize(sys.argv[1], sys.argv[2:3] == ['--acknowledge-illustrative'])
    root = Path.cwd()
    backups = (portable.workspace()/'checkpoint_backups')
    M = O/'artifact_fingerprints.json'
    proto = 'c2a78cabefe7d6f725fd360e9462190e6faa6e14f522410a9c2edbd30d79b8e0'
    start, t = now(), clock()
    load = lambda name: read(O/(name+'.json'))

    def pins():
        require(subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==cfg['head']=='14abd532606e6e06a5f03e9b1d2002e688a0786a','HEAD')
        check(path('5','artifact_fingerprints.json'),'deee549b61561268b8330b4c0c2a5405d4573236cafa0c5d42613f88681fb3b3')
        check(path('5','decision_protocol.json'),'68fb98293015358657c35c998e945b75e23460d72fd2ac192639099da866c132')
        check(path('6a','artifact_fingerprints.json'),cfg['prior'])
        check(path('6a','comparison_protocol.json'),cfg['comparison'])
        check(P,proto)

    def payload(folder, manifest, expected):
        entries = manifest['files']
        require(len(entries)==len(expected)==manifest['file_count'] and
                {x['path']:x['sha256'] for x in entries}==expected,'backup membership')
        verify(folder,expected)
        for x in entries:
            require((folder/x['path']).stat().st_size==x['bytes']==Path(x['path']).stat().st_size,x['path'])
        require(sum(x['bytes'] for x in entries)==manifest['total_bytes'],'bytes')

    pins()
    require(not M.exists() and not receipt(14).exists(),'existing release')
    stages = [read(receipt(i)) for i in range(14)]
    files = {}
    for i,r in enumerate(stages):
        inputs = r['inputs']['files']
        require(r['stage']==f'B{i:02}' and r['error'] is None and valid(r,r['inputs'])
                and r['inputs']['environment']==environment() and r['seconds']>=0
                and datetime.fromisoformat(r['end'])>=datetime.fromisoformat(r['start'])
                and r['protocol']==(proto if i>=2 else None),'receipt '+str(i))
        if i: check(receipt(i-1),inputs[receipt(i-1).as_posix()])
        verify(root,inputs)
        files.update(inputs)
        files.update(r['outputs'])
        files[receipt(i).as_posix()] = sha(receipt(i))
    require((O/'protocol.sha256').read_text()==proto,'freeze')
    check(O/'evidence_registry.json',read(P)['inputs'])
    for p in O.rglob('*.json'):
        encode(read(p))
    ext = load('startup_external')
    a = get('6a','receipts/A12')
    folder = Path(a['backup'])
    check(path('6a','receipts/A12.json'),ext['status'])
    check(folder/'checkpoint_status.json',ext['status'])
    check(folder/'backup_manifest.json',ext['backup'])
    prior = get('6a','artifact_fingerprints')
    require(a['release']==cfg['prior'] and a['protocol']==cfg['comparison'] and a['manifest']==ext['backup']
            and a['success'] is True and get('6a','readiness')['phase_9_6b_ready'] is True
            and verify(root,prior)==105,'A12')
    bm = read(folder/'backup_manifest.json')
    require(bm['total_bytes']==4246869 and bm['release']==cfg['prior'],'prior backup')
    payload(folder,bm,{**prior,path('6a','artifact_fingerprints.json').as_posix():cfg['prior']})
    verify(root,get('6a','phase_9_6b_handoff')['inputs'])
    verify(Path(load('deferred_historical_requirements')['source']),ext['external'])
    sup = get('8_3_1','historical_fingerprint_supersession')
    changes = []
    for x in load('evidence_registry')+load('interface_source_audit'):
        k,h,v = x['id'],x['expected'],x['observed']
        check(k,v)
        if 'approved_supersession' in x:
            require(get(x['phase'],x['dependency'])[k]==h,'interface pin')
        if h and h!=v:
            require(approved(k,h,v,sup['intentional']),k)
            changes.append(next(c for c in sup['intentional'] if c['path']==k and c['after']==v and c['before']==h))
    require(len(changes)==2,'supersessions')
    progress('Dependencies and receipts',14,14,t)
    hand = load('phase_9_6c_handoff')
    verify(O,hand['inventories'])
    require(hand['protocol']==proto and hand['prior']==cfg['prior'] and hand['started'] is False
            and len(hand['research'])==len(read(P)['questions']),'handoff')
    for x in load('research_table_inventory'): check(O/x['file'],x['sha256'])
    for x in load('figure_inventory'): verify(root,x['files'])
    v,p,q = load('validation_results'),load('topsis_precision_validation'),load('targeted_test_results')
    log = (O/'validation/tests.txt').read_text()
    covered = set()
    for name in q['coverage']:
        require(name in log,name)
        match = re.match(r'test_(\d+)(?:_(\d+))?',name)
        if match: covered.update(range(int(match[1]),int(match[2] or match[1])+1))
    require(covered==set(range(1,71)) and log.strip().endswith('OK') and
            q['passed']==q['executed']==q['collected']==v['tests']==len(q['coverage'])
            and q['errors']==q['failed']==q['skipped']==0,'tests')
    scores, ranks = rows('topsis_score_comparison'),rows('ranking_consistency')
    pair = v['pairwise']
    require(v['accuracy'] is True and v['tolerance']==1e-10 and p['digits']==64 and
            v['precision']==p['maxima'] and max(float(z) for z in v['precision'].values())<=1e-10
            and max(v['max_weight_error'],v['rank_csv_max'],float(p['scalar_max']))<=1e-10
            and max(D(x['absolute']) for x in scores)==D(v['precision']['scores'])
            and len(ranks)==p['ranked']==len(p['cases'])==p['records']-len(p['empty'])
            and sum(int(x['pairs']) for x in ranks)==pair['pairs']
            and all(x[k]=='True' for x in ranks for k in ('groups_match','near_match','display_match'))
            and all(pair[k]==0 for k in 'crossings inversions scalar_changes uncertain winners_changed group_or_display_changes'.split()),'precision')
    cases,traces = rows('integration_reference_cases'),load('decision_traceability')
    require({x['id'] for x in cases}=={f'I{i:02}' for i in range(1,34)}
            and all(x['actual']==x['expected'] and x['status'] in ('EXECUTABLE_PASS','AUTHENTICATED_REPLAY_PASS') for x in cases)
            and set(traces)=={f'I{i:02}' for i in range(8,18)},'integration')
    for k,x in traces.items():
        require((x['status']=='RANKED' and x['winner']) if int(k[1:])<16 else
                (x['status']=='NO_ELIGIBLE_ALTERNATIVE' and x['winner'] is None),k)
    fair = rows('budget_fairness')
    require(len(fair)==6 and all(x['attempts']=='EXACT_ATTEMPT_BUDGET_MATCH' and x['valid']=='EXACT_VALID_EVALUATION_MATCH'
            and x['cost']=='UNMATCHED_COMPUTATIONAL_COST' for x in fair),'budget')
    e = load('sobol_e9_reconciliation')
    require(e['value_verified'] is True and e['classification']=='UNRESOLVED' and
            abs(sum(e['seed_values'])/len(e['seed_values'])-e['reconstructed'])<1e-12,'E9')
    print(len(scores),len(ranks),len(cases),len(covered),sum(x['changed']=='True' for x in rows('normalization_sensitivity')))
    if sys.argv[3:]!=['seal']: sys.exit(0)
    require(not list(backups.glob('phase_9_6b_*')),'inspect existing checkpoint')
    require({p.as_posix() for p in O.rglob('*') if p.is_file()}==
            {k for k in files if k.startswith(O.as_posix()+'/')},'unexpected report files')
    audit_seconds = clock()-t
    note = """# Report and Phase 9.6C handoff supplement

    Preserve both exact Phase 8.3.1 substitutions from interface_source_audit.json.
    Only the following before and after pairs qualify. Keep the accepted historical
    manifests unchanged. These changes address access and portability. They supply
    no new scientific evidence. Verify the pairs again before reuse.

    """
    for c in changes:
        note += f"## {c['path']}\n\n{c['reason']}.\n\n- Historical SHA256 `{c['before']}`\n- Approved SHA256 `{c['after']}`\n\n"
    note += """Historical windows overlap and include different overheads. Hardware,
    thread, setup and memory observations are incomplete. Compare attempts within
    cells and retain descriptive timings only. Preserve the unresolved origin of
    1.099716 and use the verified E9 mean. The report, handoff and this supplement
    form one release. B14 and its verified backup are required before consumption.
    """
    put('report_and_handoff_supplement.md',note)
    put('performance.json',dict(stage_seconds={r['stage']:r['seconds'] for r in stages},
        measured_stage_seconds=sum(r['seconds'] for r in stages),
        order='startup dependencies freeze E9 budgets efficiency precision ranking robustness interfaces integration figures tests documentation'.split(),
        resources={r['stage']:{k:r[k] for k in ('rss_MiB','peak_MiB','cache')} for r in stages},
        benchmark=load('microbenchmark_results'),external_startup_seconds=ext['seconds'],
        historical_cache_hits=None,scope='Only recorded stage intervals. Historical hit count unavailable. Excludes authoring and interruption. Benchmark nested in B05.',
        recovery_verification_seconds=audit_seconds,reuse='All 14 stages. New dependency, receipt, output and consistency checks only. Successful sealing pass excludes earlier inspection and approval waits.',
        checkpoint='See B14 for separate release and backup measurements.'))
    files.update(outputs)
    files['scripts/finalize_phase_9_6b.py']=sha(__file__)
    rt=clock()
    verify(root,files)
    yes='phase_9_6b_execution_complete phase_9_6b_requirements_satisfied phase_9_6c_ready validation_protocol_frozen historical_dependencies_authenticated e9_discrepancy_investigated e9_value_verified budget_accounting_verified attempt_budget_fair computational_efficiency_analyzed runtime_comparability_assessed independent_topsis_validation_passed numerical_accuracy_verified near_tie_classification_consistent historical_ranking_consistent historical_winner_consistent decision_robustness_assessed interface_compatibility_verified mathematical_consistency_verified integration_reference_cases_passed decision_traceability_verified failure_handling_verified research_outputs_generated targeted_tests_passed release_integrity_verified historical_remediation_deferred'
    no='historical_requirements_closed new_optimization_campaign_executed new_physical_scenarios_generated new_model_training_executed scientific_validation industrial_readiness global_optimality_established live_production_integration_verified phase_9_6_complete phase_9_6c_started phase_10_started e9_discrepancy_resolved computational_cost_matched cross_method_runtime_comparable normalization_leaders_invariant'
    put('readiness.json',{**dict.fromkeys(yes.split(),True),**dict.fromkeys(no.split(),False),
        'scope':'Academic REVIEW only. Effective exclusively with independently verified B14 and backup. See report_and_handoff_supplement.md.'})
    files.update(outputs)
    atomic(M,encode(dict(sorted(files.items()))))
    release=sha(M)
    require(read(M)==files,'manifest')
    n=verify(root,read(M))
    progress('Release',n,n,rt)
    release_seconds=clock()-rt
    bt=clock()
    dest=backups/datetime.now().strftime('phase_9_6b_%Y%m%d_%H%M%S_%f')
    dest.mkdir()
    expected={**files,M.as_posix():release}
    entries=[]
    for k,h in sorted(expected.items()):
        dst=dest/k
        dst.parent.mkdir(parents=True,exist_ok=True)
        tmp=dst.with_suffix(dst.suffix+'.tmp')
        shutil.copyfile(k,tmp)
        tmp.rename(dst)
        entries.append(dict(path=k,bytes=Path(k).stat().st_size,sha256=h))
    total=sum(x['bytes'] for x in entries)
    meta=dict(source=str(root),destination=str(dest),created=now(),release=release,protocol=proto,
              files=entries,total_bytes=total,file_count=len(entries))
    vt=clock()
    payload(dest,meta,expected)
    bm=dest/'backup_manifest.json'
    meta['verification']='all payload hashes and sizes verified'
    atomic(bm,encode(meta))
    require(read(bm)==meta,'backup manifest')
    payload(dest,read(bm),expected)
    backup_verify=clock()-vt
    pins()
    verify(root,expected)
    state=dict(stage='B14',start=start,end=now(),status='complete',success=True,validation=True,
        provenance='Post-interruption recovery. B00-B13 reused with recorded hashes. No independent pre-interruption B13 receipt pin.',
        inputs={'B13':sha(receipt(13))},outputs={str(bm):sha(bm),M.as_posix():release},
        release=release,protocol=proto,manifest=sha(bm),backup=str(dest),verified=len(entries),
        total_bytes=total,release_verified=n,missing=0,modified=0,unreadable=0,invalid_paths=0,
        release_seconds=release_seconds,backup_verification_seconds=backup_verify,
        backup_and_final_checks_seconds=clock()-bt,seconds=clock()-t,**mem())
    status=dest/'checkpoint_status.json'
    atomic(status,encode(state))
    require(read(status)==state,'checkpoint')
    atomic(receipt(14),encode(state))
    print(encode(state),check(receipt(14),sha(status)))
