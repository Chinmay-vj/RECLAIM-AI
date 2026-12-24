from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from reclaim_ai import phase9_paths as portable
"""Authenticate the release, then copy only manifest members to a fresh checkpoint."""
import sys,shutil
from reclaim_ai.optimization.comparison96.validation import *
from reclaim_ai.optimization.comparison96.statistics import rows
if __name__ == '__main__':
    portable.configure()
    authorize(sys.argv[1] if len(sys.argv)>1 else '',sys.argv[2:3]==['--acknowledge-illustrative'])
    M=O/'artifact_fingerprints.json'
    A=receipt(12)
    start=time.time()
    proto=check(P,'b6e17c587b18e9f3697979b5933373cd17d43a464b035f7f741b3cd8e070c6d9')
    def audit():
        pins()
        require(subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==cfg['head'],'HEAD drift')
        r=[read(receipt(i)) for i in range(12)]
        for i,x in enumerate(r):
            require(x['status']=='complete' and x['validation'] and (i<2 or x['protocol']==proto),'receipt')
            verify_map(Path.cwd(),x['inputs'])
            verify_map(Path.cwd(),x['outputs'])
        dep=rows('dependency_crosswalk')
        for x in dep:
            if x['phase']!='Batch 1':check(x['path'],x['sha256'])
        require(len(dep)==289 and len(rows('target_diagnostics'))==90 and len(read(O/'research_table_inventory.json'))==20 and len(read(O/'figure_inventory.json'))==14 and len(rows('ablation_matrix'))==12,'research coverage')
        val=read(O/'validation_results.json')
        require(val['passed']>=32 and not val['failed'] and not val['skipped'] and max(val['maximum'].values())<=val['tolerance'],'validation')
        return r
    def inventory():
        files={C,Path('tests/test_comparison96.py'),*S.glob('*.py'),*Path('scripts').glob('*_phase_9_6a.py'),Path('scripts/verify_phase_9_6a.ps1')}
        files.update(p for p in O.rglob('*') if p.is_file() and p not in (M,A) and 'plot_cache' not in p.parts)
        require(not any(p.suffix=='.tmp' for p in files),'transient')
        return {p.as_posix():sha(p) for p in sorted(files)}
    def release():
        progress('A12 historical and stage integrity',0,1,start)
        stages=audit()
        progress('A12 historical and stage integrity',1,1,start)
        if M.exists():
            require(inventory()==read(M),'signed inventory drift')
            return
        times={x['stage']:x['seconds'] for x in stages}
        put('performance.json',dict(stage_seconds=times,stage_names='A00 initialization, A01 authentication, A02 freeze, A03 archives, A04 convergence, A05 policy, A06 sensitivity, A07 ablations, A08 statistics, A09 figures, A10 targeted tests and verification, A11 target evidence and documentation',measured_stage_seconds=sum(times.values()),start=stages[0]['start'],scope='A00 onward. Elapsed includes authoring between stages. See A12 for final authentication, backup and total. Initial interactive discovery outside stage clock.',observed_RSS_MiB=248,measurement='largest logged progress sample through A11, not OS peak',reuse='Historical finite searches, nested summaries, paired bootstrap and masks. New contrasts, diagnostics, rechecks, plots and reports.',fresh_stage_misses=12,verified_stage_hits_through_A11=45,new_scenarios=0,repeated_experiments=0))
        v=inventory()
        verify_map(Path.cwd(),v)
        yes='phase_9_6a_execution_complete phase_9_6a_requirements_satisfied phase_9_6b_ready comparison_protocol_frozen historical_dependencies_authenticated comparison_eligibility_verified algorithm_comparison_completed deterministic_robust_analysis_completed ablation_matrix_completed statistical_analysis_completed independent_numerical_validation_passed targeted_tests_passed research_outputs_generated release_integrity_verified historical_remediation_deferred'
        no='historical_requirements_closed new_optimization_campaign_executed new_physical_scenarios_generated scientific_validation industrial_readiness global_optimality_established phase_9_6_complete phase_10_started phase_9_6b_started'
        put('readiness.json',{**dict.fromkeys(yes.split(),True),**dict.fromkeys(no.split(),False),'scope':'Academic execution and reporting, conditional evidence. Require separate A12 success for checkpoint completion.'})
        put(M.name,inventory())
    def backup():
        manifest=read(M)
        verify_map(Path.cwd(),manifest)
        release_hash=sha(M)
        files={**manifest,M.as_posix():release_hash}
        root=(portable.workspace()/'checkpoint_backups')/datetime.now().strftime('phase_9_6a_%Y%m%d_%H%M%S_%f')
        require(not root.exists(),'existing checkpoint')
        bstart=time.time()
        root.mkdir()
        info=[]
        for i,(k,h) in enumerate(files.items()):
            dst=root/k
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(k,dst)
            info.append(dict(path=k,bytes=dst.stat().st_size,sha256=h))
            if (i+1)%30==0:progress('A12 copy',i+1,len(files),bstart)
        b=dict(source=str(Path.cwd()),destination=str(root),created=now(),release=release_hash,protocol=proto,files=info,total_bytes=sum(x['bytes'] for x in info),file_count=len(info),excluded='plot cache, previous releases, external archives and self-referential checkpoint metadata')
        bm=root/'backup_manifest.json'
        bm.write_text(encode(b),encoding='utf8')
        for i,x in enumerate(read(bm)['files']):
            with (root/x['path']).open('rb') as stream:
                digest=hashlib.sha256()
                for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
            require(digest.hexdigest()==x['sha256'],'backup mismatch')
            if (i+1)%30==0:progress('A12 reread',i+1,len(files),bstart)
        state=dict(stage='A12',status='complete',success=True,start=started,end=now(),protocol=proto,release=release_hash,manifest=sha(bm),backup=str(root),verified=len(files),total_bytes=b['total_bytes'],release_verified=len(manifest),missing=0,mismatches=0,unreadable=0,unsupported=0,backup_seconds=time.time()-bstart,release_seconds=read(A)['release_seconds'],total_wall_seconds=(datetime.now(timezone.utc)-datetime.fromisoformat(read(receipt(0))['start'])).total_seconds(),validation=True,reused=False,inputs={'A11':sha(receipt(11))},outputs={str(bm):sha(bm),M.as_posix():release_hash})
        status=root/'checkpoint_status.json'
        status.write_text(encode(state),encoding='utf8')
        require(read(status)==state,'status')
        put('receipts/A12.json',state)
        check(A,sha(status))
        print(encode(state),'status SHA256',sha(status))
    if sys.argv[3:]==['release']:
        require(not A.exists(),'checkpoint exists')
        started=now()
        release()
        n=verify_map(Path.cwd(),read(M))
        put('receipts/A12.json',dict(stage='A12',start=started,status='backup pending',release=sha(M),release_seconds=time.time()-start,verified=n,protocol=proto,validation=False))
        print(n,sha(M),sha('scripts/verify_phase_9_6a.ps1'))
    elif sys.argv[3:]==['backup']:
        state=read(A)
        require(state['status']=='backup pending' and state['release']==sha(M),'backup state')
        started=state['start']
        backup()
    else:raise ValueError('choose release or backup')
