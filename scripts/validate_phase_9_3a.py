"""Validate saved search work, without repeating the optimization campaign."""
import argparse
import csv
import json
from math import gcd
from pathlib import Path
from time import perf_counter
import psutil
import numpy as np
from run_deterministic_optimization import (ROOT,OUT,PLAN,EXPERIMENTS,TARGETS,problems,
    authenticate,distinct,digest,changes,write,pack,archive,active)
from reclaim_ai.optimization.baseline import require
from reclaim_ai.optimization.search93.space import OLD,grid,sobol,anchors,keys
from reclaim_ai.optimization.search93.campaign import load,versions
from reclaim_ai.optimization.search93.engine import values,quality,improvements
from audit_phase_9_3a import certificates,audit
from regression_phase_9_3a import fingerprints


def read(name):
    return json.loads((OUT/(name+'.json')).read_bytes())


def save(name,obj):
    write(OUT/(name+'.json'),obj)


def union_counts(groups,runs):
    # Every native grid is a subset of HIGH. Scrambles exclude all grid and neutral rows.
    for d in (2,3):
        x = np.vstack([sobol(d,16,s) for s in PLAN['seeds']]+
                      [sobol(d,int(np.log2(pair[str(d)]**d)),137+i)
                       for i,pair in enumerate(PLAN['matched'])])
        require(len(np.unique(keys(x)))==len(x) and not (x==.5).any(),'Sobol overlap')
        for step in (100,31,63,7,15):
            require(not (x==np.rint(x*step)/step).all(1).any(),'Grid and scramble overlap')
    output = {}
    for e in EXPERIMENTS:
        totals = []
        for target,g in groups.items():
            if e not in g:
                continue
            p = g[e]
            d = len(p.axes)
            # Native neutral copies belong to BALANCED when compatible.
            alias = target!='BALANCED' and e in groups['BALANCED']
            b = runs['J12_0']['counts'][target]['experiments'][e]
            n = 101**d-(101**2 if alias else 0)
            ok = b['feasible']-(b['neutral_feasible'] if alias else 0)
            anchor_ok = int(p.evaluate_batch(anchors(d)).feasible.sum())
            for k in [*(f'J{i:02}_3' for i in range(3,8)),'J09_0','J11_0']:
                part = runs[k]['counts'][target]
                n += part['generated']
                ok += part['experiments'][e]['feasible']-anchor_ok
            for i,k in enumerate(('J08_0','J10_0')):
                part = runs[k]['counts'][target]
                den = PLAN['matched'][i][str(d)]-1
                overlap = gcd(100,den)+1
                # The two matched grids intersect only at corners, already in HIGH.
                common = np.unique(np.vstack([*grid(d,overlap,512),anchors(d)]),axis=0)
                n += part['valid']-len(common)
                ok += part['experiments'][e]['feasible']-int(p.evaluate_batch(common).feasible.sum())
            totals.append((n,ok))
        n,ok = map(sum,zip(*totals))
        output[e] = dict(unique=n,feasible=ok,infeasible=n-ok,fraction=ok/n)
    return output


def timings(summary):
    runs = summary['runs']
    last = {s['job'][0]+k[:3]:s for k,s in runs.items()}
    totals = {name:sum(s['total'][name] for s in last.values()) for name in next(iter(last.values()))['total']}
    require(totals['valid']==totals['evaluated']+totals['cache_hits'] and
            totals['attempted']==totals['valid']+totals['duplicate_decisions'],'Accounting mismatch')
    stages = {name:sum(b['times'][name] for s in last.values() for b in s['counts'].values())
              for name in ('numerical','filter','dedup','pareto')}
    for method in ('grid','sobol'):
        stages[method+'_generation'] = sum(b['times']['generation'] for s in last.values()
                                            if s['job'][0]==method for b in s['counts'].values())
    stages['checkpoint_serialization'] = sum(b['serialization'] for s in runs.values() for b in s['counts'].values())
    stages['pooled_merge'] = sum(b['merge_s'] for s in runs.values() for b in s['scores'].values())
    stages['quality_including_hv'] = sum(b['quality_seconds']+b['without_anchors']['quality_seconds']
                                        for s in runs.values() for b in s['scores'].values())
    return dict(actual=totals,seconds=stages,search_elapsed_s=summary['elapsed'],
        numerical_per_s=totals['evaluated']/stages['numerical'],per_s_including_overhead=totals['evaluated']/summary['elapsed'],
        search_peak_observed_bytes=max(b['peak_bytes'] for s in runs.values() for b in s['counts'].values()),
        scope='Search peak sampled at every target prefix. Elapsed includes checkpoint serialization and pooled merging through example verification.')


def compare(runs):
    def sequence(tags):
        return {k:changes(runs[h]['scores'],runs[k]['scores']) for h,k in zip(tags,tags[1:])}
    save('grid_convergence',dict(criteria=PLAN['stability'],changes=sequence(['J00_0','J01_0','J02_0','J12_0'])))
    save('sobol_convergence',{str(seed):sequence([f'J{i:02}_{j}' for j in range(4)])
                              for i,seed in enumerate(PLAN['seeds'],3)})
    pairs = []
    for i in (8,10):
        a,b = [runs[f'J{j:02}_0'] for j in (i,i+1)]
        require(all(a['counts'][t]['generated']==b['counts'][t]['generated'] and
                    a['counts'][t]['anchors']==b['counts'][t]['anchors'] for t in TARGETS),'Unmatched')
        pairs.append(dict(nominal=a['total']['generated'],grid=a,sobol=b))
    save('matched_budget_comparison',pairs)
    for method in ('grid','sobol'):
        save(method+'_search_results',{k:s for k,s in runs.items() if s['job'][0]==method and s['job'][3]!='matched'})


def analyze(backup,mode='SCIENTIFIC',ack=False):
    start = perf_counter()
    ctx,history = authenticate(mode,ack)
    print('[01/15] authenticated',history,flush=True)
    manifest = json.loads(backup.read_bytes())
    pins = manifest.pop('hashes')
    require(len(pins)==manifest['count'] and all(digest(ROOT/k)==digest(backup.parent/k)==v
            for k,v in pins.items()),'Backup mismatch')
    manifest.pop('location')
    save('backup_verification',dict(manifest,manifest_sha256=digest(backup)))
    print('[02/15] verified backup',len(pins),flush=True)
    save('historical_dependency_audit',history)
    t = perf_counter()
    groups = problems(ctx)
    init = perf_counter()-t
    summary = read('search_summary')
    runs = summary['runs']
    require(summary['archive_sha256']==digest(OUT/'search_fronts.npz'),'Archive integrity')
    require(read('regression_results')['sources']==fingerprints(),'Regression drift')
    baseline = groups['BALANCED']['E1'].reference()
    old = json.loads((OLD/'baseline_reproduction.json').read_bytes())['metrics']
    delta = {k:baseline['metrics'][k]-v for k,v in old.items()}
    require(max(map(abs,delta.values()))==0,'Reference drift')
    save('baseline_reproduction',dict(reference=baseline,differences=delta))
    print('[03/15] exact baseline replay',flush=True)
    save('search_space_definition',summary['problems'])
    save('experiment_registry',{e:{t:g[e].spec.model_dump(mode='json') for t,g in groups.items()
                                  if e in g} for e in EXPERIMENTS})
    save('search_budget_registry',dict(plan=PLAN,designs=summary['designs'],versions=versions()))
    print('[04/15] verified specification and provenance',flush=True)
    totals = union_counts(groups,runs)
    perf = timings(summary)
    save('candidate_accounting',dict(actual=perf['actual'],unique_union=totals,
        prefixes={k:dict(total=s['total'],targets=s['counts']) for k,s in runs.items()}))
    print('[05/15] verified overlap accounting',totals['E1'],flush=True)
    compare(runs)
    print('[06/15] grid and [07/15] Sobol results reconciled',flush=True)
    union = {e:[] for e in EXPERIMENTS}
    sim = []
    extra = []
    grid_history = {}
    cumulative = {}
    sensitivity = {}
    q = groups['BALANCED']['E1']
    source = versions()
    for tag,s in runs.items():
        pieces = []
        local = {e:[] for e in EXPERIMENTS}
        for target,g in groups.items():
            file = OUT/'checkpoints'/f'{tag}_{target}.json'
            spec = json.loads(file.read_bytes())['spec']
            require(spec['versions']==source and spec['problems']=={k:p.id for k,p in g.items()},'Stale job')
            b,arrays = load(file,spec)
            require(b['evaluated']==s['counts'][target]['evaluated'],'Receipt mismatch')
            pieces.append(arrays['sim'])
            for e in g:
                local[e].append(arrays[e])
        rows = distinct(np.vstack(pieces))
        sensitivity[tag] = {k:int(v.sum()) for k,v in improvements(q,rows).items()}
        last = s['job'][0]=='grid' or s['job'][3]=='matched' or tag.endswith('_3')
        if last:
            sim.append(rows)
        for e,jobs in local.items():
            p = next(g[e] for g in groups.values() if e in g)
            if last:
                union[e].extend(jobs)
            f = archive(p,distinct(np.vstack(jobs)))
            require(len(f)==s['scores'][e]['size'],'Local front mismatch')
            v = values(p,f)
            for idx in (range(len(f)) if v.shape[1]==1 else set(v.argmin(0).tolist()+v.argmax(0).tolist())):
                extra.append((e,f[idx],tag))
            if s['job'][0]=='grid' and s['job'][3]!='matched':
                cumulative[e] = archive(p,distinct(np.vstack([cumulative[e],f]))) if e in cumulative else f
                grid_history.setdefault(tag,{})[e] = quality(p,cumulative[e])
    save('deduplication_analysis',dict(per_design={k:s['total'] for k,s in runs.items()},
         union=totals,physical_key='(target unless neutral, i, t, r) exact float64 within authenticated context',
         aliases='Identical neutral responses verified to 1e-10 absolute, zero relative tolerance'))
    print('[08/15] validated feasibility and duplicate accounting',flush=True)
    fronts = dict(np.load(OUT/'search_fronts.npz',allow_pickle=False))
    (OUT/'fronts').mkdir(exist_ok=True)
    t = perf_counter()
    oracle = certificates(groups,fronts,union)
    save('pareto_validation',dict(oracle=oracle,seconds=perf_counter()-t,
        scope='Independent divide-and-conquer on the union of all terminal target archives. Small brute-force checks in regression.'))
    print('[09/15] independent pooled first fronts verified',flush=True)
    verified,records,tests = audit(groups,fronts,distinct(np.vstack(sim)),extra)
    save('independent_solution_validation',verified)
    save('numerical_precision_validation',dict(max_abs=verified['errors'],atol=1e-10,rtol=0))
    save('physical_validation',dict(full_front_rows=verified['vector_rows'],scalar_replays=verified['scalar_count'],
        invalid=0,checks=['inventory','whole feed','residual-only response','economics','limits','authorization']))
    print('[10/15] detailed audits',verified['scalar_count'],flush=True)
    save('simultaneous_improvement_analysis',dict(criteria=tests,counts=sensitivity,tolerance=1e-10))
    scores = {}
    hv_time = 0.
    for e,f in fronts.items():
        p = next(g[e] for g in groups.values() if e in g)
        scores[e] = quality(p,f)
        scores[e].update(totals[e],dominated_unique=totals[e]['feasible']-len(f),
                         target_counts={t:int((f[:,0]==i).sum()) for i,t in enumerate(TARGETS)})
        if len(p.names)>1:
            from reclaim_ai.optimization.search93.pareto import hypervolume
            v = values(p,f)
            z = p._scores({n:v[:,j] for j,n in enumerate(p.names)})[2]
            t = perf_counter()
            hv = hypervolume(z)
            hv_time += perf_counter()-t
            require(hv==scores[e]['hv'],'Hypervolume drift')
            pack(OUT/'fronts'/(e+'.npz'),dict(rows=f,original=v,F=v*p._sign,normalized=z))
    save('pareto_front_summary',scores)
    save('feasibility_analysis',{e:dict(totals[e],baseline_feasible=s['baseline_feasible'],
        dominated=s['baseline_dominated']) for e,s in scores.items()})
    save('reference_front_analysis',dict(empirical=scores,cumulative_native_grid=grid_history,
        scope='Union across all methods and budgets. No independent superiority inference.'))
    save('hypervolume_analysis',dict(reference=1.1,exact=True,pooled={e:s['hv'] for e,s in scores.items() if s['hv']},
        per_run={k:{e:b['hv'] for e,b in s['scores'].items() if b['hv']} for k,s in runs.items()}))
    save('optimization_results',dict(classification='ILLUSTRATIVE_SYNTHETIC_RESPONSE',scientific_eligible=False,
        scores=scores,examples=records,archive_sha256=summary['archive_sha256']))
    save('baseline_improvement_analysis',{e:[dict(id=v['id'],**v['change']) for v in vs] for e,vs in records.items()})
    save('objective_tradeoff_analysis',{e:[dict(id=v['id'],adverse=[k for k,x in
        dict(profit=v['change']['profit_eur'],burden_reduction=v['change']['burden_reduction_percent'],
             **v['change']['recovery_pp']).items() if x< -1e-10]) for v in vs] for e,vs in records.items()})
    with (OUT/'principal_results.csv').open('w',encoding='utf8',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['experiment','candidate','target','intensity','priority','effort','profit_EUR','cost_EUR',
                         'burden','Cu','Au','Ag','geometric','design','profit_change_EUR','burden_reduction_pct'])
        for e,items in records.items():
            for v in items:
                writer.writerow([e,v['id'],v['target'],*v['full'],*[v['metrics'][n] for n in
                    ('operating_profit','expenditure','resource_burden','Cu','Au','Ag','balanced_recovery')],
                    v['design'],v['change']['profit_eur'],v['change']['burden_reduction_percent']])
    print('[11/15] convergence and reference archives complete',flush=True)
    perf.update(backup_s=manifest['seconds'],authentication_s=history['seconds'],initialization_s=init,
        detailed_verification_s=verified['seconds'],pooled_hv_s=hv_time,validation_s=perf_counter()-start,
        validator_peak_bytes=psutil.Process().memory_info().peak_wset,
        regression_s=read('regression_results')['seconds'],replay_s=read('resume_validation')['seconds'])
    save('performance_metrics',perf)
    save('reproducibility_analysis',dict(versions=source,replay=read('resume_validation'),
        seeds=PLAN['seeds'],matching_seeds=[137,138],order='C lexicographic grid, scrambled random_base2 prefixes'))
    print('[12/15] measured stages saved',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--operating-mode',choices=['REVIEW'],required=True)
    parser.add_argument('--acknowledge-illustrative',action='store_true',required=True)
    parser.add_argument('--backup-manifest',type=Path,required=True)
    args = parser.parse_args()
    analyze(args.backup_manifest,args.operating_mode,args.acknowledge_illustrative)
