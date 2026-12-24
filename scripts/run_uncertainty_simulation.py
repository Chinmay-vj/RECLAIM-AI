"""Explicit REVIEW entry point for Phase 9.4A finite validation workloads."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter as clock
import sys
import json
import subprocess
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from reclaim_ai.optimization.uncertainty94.registry import (Review, Candidate, registry, profiles, panel, ROOT,
    HIST, PRIOR, OUT, TARGETS, PIN, BACKUP, read, require, digest, fingerprint, guard, METALS)
from reclaim_ai.optimization.uncertainty94.checkpoint import Store, write
from reclaim_ai.optimization.uncertainty94.simulation import Bank, batches, summary, memory, estimated_mib
from reclaim_ai.optimization.uncertainty94.diagnostics import history,validate


def verify_backup(review,file):
    guard(review)
    require(file and digest(file)==BACKUP,'Scoped backup manifest hash')
    items = read(file)
    mapping = {Path(v['File']):v for v in items}
    require(len(mapping)==len(items)==1070 and all(set(v)=={'File','Bytes','SHA256'} and v['Bytes']>=0
            and len(v['SHA256'])==64 for v in items),'Backup manifest structure')
    checked = {}
    for name in ['artifact_fingerprints.json','readiness.json','phase_9_4_handoff.json','phase_9_4_interface_schema.json',
            'phase_9_4_developer_contract.md','uncertainty_candidate_registry.json','candidate_screening_analysis.json',
            'screening/identifiers.json','screening/challengers.npz','independent_solution_validation.json']:
        path = (PRIOR/name).relative_to(ROOT)
        v = mapping[path]
        require(v['SHA256'].lower()==digest(ROOT/path)==digest(file.parent/path) and
            (file.parent/path).stat().st_size==v['Bytes'],'Backup entry mismatch '+str(path))
        checked[name] = v['SHA256']
    git = lambda *args: subprocess.check_output(['git',*args],text=True,cwd=ROOT).strip()
    require(git('branch','--show-current')=='main' and git('rev-parse','HEAD')==
        '14abd532606e6e06a5f03e9b1d2002e688a0786a','Git drift')
    return dict(manifest=BACKUP,entries=len(items),verified_pairs=checked,scope='Scoped Phase 9 checkpoint',
        user_verified_copies=1070,head=git('rev-parse','HEAD'),branch='main')


def run_block(r,bank,cs,n,cb,sb,profile='nominal',weight=0.,plot=False,progress=False,checkpoints=()):
    times = defaultdict(float)
    result,arrays,history_by_label = {},{},{}
    start = clock()
    for c,d in batches(r,bank,cs,n,cb,sb,profile,weight,times,progress):
        t = clock()
        result[c.label] = summary(d)
        if plot:
            for k in ('operating_profit','profit_gain','tracked','feed_error','gross_error','feasible'):
                arrays[c.label+'_'+k] = d[k][:10000].copy()
        if checkpoints:
            history_by_label[c.label] = {str(i):summary({k:v[:i] for k,v in d.items()}) for i in checkpoints if i<n}
            history_by_label[c.label][str(n)] = result[c.label]
        times['statistics'] += clock()-t
    elapsed = clock()-start
    return dict(n=n,bank=bank.meta['id'],profile=profile,weight=weight,results=result,prefixes=history_by_label,
        evaluations=n*len(cs),elapsed=elapsed,per_second=n*len(cs)/elapsed,timings=dict(times),memory=memory()),arrays


def crn(r,cs):
    guard(r)
    paired,independent = [],[]
    for j in range(32):
        b = Bank(r,1024,94100+j,role='diagnostic')
        alt = Bank(r,1024,94200+j,role='diagnostic')
        a,d = [v['operating_profit'] for _,v in batches(r,b,[cs['A'],cs['D']])]
        x = next(batches(r,alt,[cs['A']]))[1]['operating_profit']
        paired.append(float((d-a).mean()))
        independent.append(float((d-x).mean()))
    return dict(repetitions=32,draws=1024,unique_draws=65536,evaluations=98304,
        paired=paired,independent=independent,paired_variance=float(np.var(paired,ddof=1)),
        independent_variance=float(np.var(independent,ddof=1)),
        ratio=float(np.var(paired,ddof=1)/np.var(independent,ddof=1))),{}


def profile_run(r,b):
    guard(r)
    with np.load(PRIOR/'screening/E9_1000.npz',allow_pickle=False) as z:
        rows = z['rows'][:128]
    cs = [Candidate(str(j),r.groups[TARGETS[int(row[0])]]['E9'],tuple(row[1:4]),'E9 screen')
          for j,row in enumerate(rows)]
    results = []
    for size,n,cb,sb in [(32,4096,1,256),(32,4096,8,1024),(32,4096,16,4096),
                         (128,10000,8,1024),(128,10000,32,4096),(128,10000,64,8192)]:
        print('Throughput trial',size,n,cb,sb,flush=True)
        t = clock()
        times = defaultdict(float)
        checksum = []
        sampled = []
        for c,d in batches(r,b,cs[:size],n,cb,sb,times=times):
            sampled.append(memory()['rss'])
            checksum.append(float(d['operating_profit'].mean()))
        elapsed = clock()-t
        if results and results[-1]['n']==n:
            require(results[-1]['checksum']==fingerprint(checksum),'Profile drift')
        results.append(dict(candidates=size,n=n,cb=cb,sb=sb,evaluations=size*n,seconds=elapsed,
            per_second=size*n/elapsed,sampled_rss=max(sampled),estimated=estimated_mib(cb,sb,n,65),
            peak=memory()['peak'],checksum=fingerprint(checksum),timings=dict(times)))
        print('Completed',results[-1],flush=True)
    return dict(trials=results,evaluations=sum(v['evaluations'] for v in results)),{}


def campaign(r,a,cs,store):
    cfg = r.config
    records = {k:c.record() for k,c in cs.items()}
    root = dict(panel=records,protocol=digest(Path(__file__)),config=cfg)
    out = store.out
    if not store.replay:
        if a.demo=='campaign':
            write(out/'backup_verification.json',verify_backup(r,a.backup_manifest))
        write(out/'historical_dependency_audit.json',r.audit)
        write(out/'uncertainty_registry.json',registry(r))
        write(out/'representative_candidate_registry.json',records)
        write(out/'sensitivity_scenario_registry.json',profiles(r))
    def bank(role):
        return store.bank('bank_'+role,cfg['draws'][role],cfg['streams'][role],role)
    def stage(name,b,compute):
        return store.stage(name,[root,b.meta],compute)
    all_runs = {}
    def block(name,b,labels,n,cb=8,sb=1024,**opts):
        result = stage(name,b,lambda:run_block(r,b,[cs[k] for k in labels],n,cb,sb,**opts))
        all_runs[name] = result['evaluations']
        return result
    if a.demo in ('smoke','campaign'):
        b = bank('smoke')
        block('smoke',b,'ABCDEGHIJKL',1000,progress=True)
        v = stage('validation',b,lambda:validate(r,b,list(cs.values())))
        print('Scalar checks',v['scalar_checks'],'max error',max(v['max_absolute'].values()),flush=True)
        if a.demo=='smoke':
            return v
    if a.demo in ('historical','campaign'):
        b = bank('historical')
        h = stage('historical',b,lambda:history(r,b,cs['A']))
        print('Exact historical summaries',h['exact_statistics'],flush=True)
        if a.demo=='historical':
            return h['prefix']['200000']
    if a.demo=='campaign':
        b = bank('panel')
        for label in 'ACDI':
            block('expanded_'+label,b,label,100000,1,4096,progress=True,plot=True,checkpoints=cfg['prefixes'])
        block('remaining',b,'BEGHJKL',10000,plot=True,progress=True)
    if a.demo in ('campaign','sensitivity','cost'):
        b = bank('sensitivity')
        scenarios = [(key,0.) for key in profiles(r) if a.demo!='cost' or key=='nominal']
        if a.demo!='sensitivity':
            scenarios += [('nominal',w) for w in cfg['weights'][1:]]
        for index,(key,w) in enumerate(scenarios):
            print('Variant',index+1,'/',len(scenarios),key,w,flush=True)
            name = 'variant_'+key.replace('.','p')+'_'+str(int(w*100))
            block(name,b,'ABCDEGIJ',4096,profile=key,weight=w)
    if a.demo in ('campaign','crn'):
        diagnostic = store.stage('crn',root,lambda:crn(r,cs))
        if a.demo=='crn':
            return diagnostic
    if a.demo in ('campaign','performance'):
        b = bank('profile')
        trials = stage('performance',b,lambda:profile_run(r,b))
        if a.demo=='performance':
            return trials
    if not store.replay:
        write(out/'campaign_timings.json',dict(store.times))
    return dict(completed_blocks=len(all_runs),block_evaluations=sum(all_runs.values()),timings=dict(store.times))


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--operating-mode',default='SCIENTIFIC')
    p.add_argument('--acknowledge-illustrative',action='store_true')
    p.add_argument('--demo',choices=['single','campaign','historical','smoke','sensitivity','cost','performance','crn','readiness'],default='single')
    p.add_argument('--candidate',default='A',choices=list('ABCDEFGHIJKL'))
    p.add_argument('--iterations',type=int,default=10000)
    p.add_argument('--seed',type=int,default=94999)
    p.add_argument('--scenario-bank',default='demo',choices=['demo','historical','panel','sensitivity','profile','smoke'])
    p.add_argument('--candidate-batch-size',type=int,default=8)
    p.add_argument('--scenario-batch-size',type=int,default=1024)
    p.add_argument('--linear-weight',type=float,default=0.)
    p.add_argument('--cost-model',choices=['quadratic','blend'],default='quadratic')
    p.add_argument('--sensitivity-profile',default='nominal')
    p.add_argument('--output-dir',type=Path,default=ROOT/'reports/phase_9_4a_demo')
    p.add_argument('--backup-manifest',type=Path)
    for name in ['resume','replay','json']:
        p.add_argument('--'+name,action='store_true')
    return p


def main(a):
    print('Authenticating REVIEW and historical releases',flush=True)
    r = Review(a.operating_mode,a.acknowledge_illustrative)
    out = a.output_dir.resolve()
    if a.demo=='readiness':
        for path,h in read(OUT/'artifact_fingerprints.json').items():
            require(digest(ROOT/path)==h,'Release drift '+path)
        return read(OUT/'readiness.json')
    require(not any(out.is_relative_to(ROOT/'reports'/k) for k in
        ('phase_9_3b','phase_9_3a','phase_9_2','phase_9_1','phase_8_3')),'Frozen output')
    store = Store(r,out,a.resume,a.replay)
    start = clock()
    cs = panel(r)
    print('Panel initialized in',clock()-start,'seconds',flush=True)
    if a.demo!='single':
        return campaign(r,a,cs,store)
    require(a.cost_model=='blend' or a.linear_weight==0,'Use blend for nonzero linear weight')
    role = a.scenario_bank
    cfg = r.config
    n = a.iterations
    if role=='demo':
        b = store.bank(f'demo_{a.seed}_{n}',n,a.seed,role)
    else:
        b = store.bank('bank_'+role,cfg['draws'][role],cfg['streams'][role],role)
    c = cs[a.candidate]
    settings = [c.record(),b.meta,n,a.candidate_batch_size,a.scenario_batch_size,a.sensitivity_profile,a.linear_weight]
    result = store.stage('single_'+fingerprint(settings)[:20],settings,lambda:run_block(r,b,[c],n,
        a.candidate_batch_size,a.scenario_batch_size,a.sensitivity_profile,a.linear_weight,progress=True))
    return dict(candidate=c.record(),scenario_bank=b.meta,classification=cfg['classification'],
                scientific_eligible=False,assumptions=dict(r.dist),simulation=result)


if __name__=='__main__':
    args = parser().parse_args()
    with redirect_stdout(sys.stderr if args.json else sys.stdout):
        result = main(args)
    print(json.dumps(result,allow_nan=False),flush=True)
