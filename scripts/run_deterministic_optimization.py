"""REVIEW-only Phase 9.3A grid, scrambled Sobol and checkpoint replay."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from run_optimization_objectives import ROOT, LIMITS
from reclaim_ai.optimization.search93.space import (authenticate,problems,TARGETS,PLAN,digest,
    EXPERIMENTS,Spec,Limit,identity,active,distinct)
from reclaim_ai.optimization.search93.campaign import (OUT,execute,pool,plans,changes,write,pack)
from reclaim_ai.optimization.search93.engine import archive, EMPTY, np
from reclaim_ai.optimization.objectives import MODES, CLASS


def run(groups,jobs,out,chunk,resume=False,replay=False,log=print):
    results = {}
    cumulative = {}
    designs = {}
    started = perf_counter()
    if not (resume or replay) and any((out/n).exists() for n in ('search_summary.json','search_fronts.npz')):
        raise ValueError('Existing search results. Choose a new destination or --resume')
    for index,job in enumerate(jobs):
        if job[-1]=='conditional':
            check = changes(results['J01_0']['scores'],results['J02_0']['scores'])
            if all(s['stable'] for s in check.values()):
                break
            log('HIGH triggered by', [k for k,s in check.items() if not s['stable']],flush=True)
        blocks = execute(groups,job,index,out,chunk,resume,replay,log)
        for tag,parts in blocks.items():
            scores,fronts = pool(groups,parts)
            for e,f in fronts.items():
                p = next(g[e] for g in groups.values() if e in g)
                cumulative[e] = archive(p,distinct(np.vstack((cumulative.get(e,EMPTY),f))))
                for t,(_,b,arrays) in parts.items():
                    if e in arrays:
                        b['experiments'][e]['front_size'] = len(arrays[e])
            counts = {t:b for t,(_,b,_) in parts.items()}
            total = {k:sum(b[k] for b in counts.values()) for k in
                ('generated','anchors','additional','attempted','valid','invalid','evaluated',
                 'cache_hits','duplicate_decisions')}
            total['physical_aliases'] = sum(b['neutral'] for t,b in counts.items() if t!='BALANCED'
                                             and 'BALANCED' in counts)
            total['unique_physical'] = total['valid']-total['physical_aliases']
            results[tag] = dict(job=job,levels={t:s['level'] for t,(s,_,_) in parts.items()},
                                counts=counts,total=total,scores=scores)
            designs[str(index)] = job
            log(tag,'complete',total['generated'],'generated',total['evaluated'],'numerical',
                'fronts',{e:len(f) for e,f in fronts.items()},flush=True)
    summaries = {}
    for e,rows in cumulative.items():
        q = next(g[e] for g in groups.values() if e in g)
        examples = []
        if len(rows):
            from reclaim_ai.optimization.search93.engine import values
            v = values(q,rows)
            indices = range(len(rows)) if v.shape[1]==1 else sorted(set(
                v.argmin(axis=0).tolist()+v.argmax(axis=0).tolist()+[len(rows)//2]))
            for j in indices:
                r = rows[j]
                p = groups[TARGETS[int(r[0])]][e]
                s = p.evaluate_candidate(active(r[None,:],p.spec.target)[0])
                if not s['feasibility']['feasible'] or not np.allclose(s['original'],v[j],rtol=0,atol=1e-10):
                    raise ValueError('Failed solution replay')
                examples.append(dict(candidate=identity(p,r),design=int(r[19]),target=p.spec.target,
                    decision=r[1:4].tolist(),metrics=s['metrics'],changes=s['changes'],
                    feasibility=s['feasibility'],validated=True))
        summaries[e] = dict(size=len(rows),examples=examples,archive='search_fronts.npz',
                            status='KNOWN_FEASIBLE' if len(rows) else results[tag]['scores'][e]['status'])
    report = dict(classification=CLASS,scientific_eligible=False,designs=designs,
                  problems={t:{e:p.metadata() for e,p in g.items()} for t,g in groups.items()},
                  baseline=next(iter(next(iter(groups.values())).values())).reference()['metrics'],
                  runs=results,solutions=summaries,elapsed=perf_counter()-started)
    if replay:
        saved = json.loads((out/'search_summary.json').read_bytes())
        if saved['solutions']!=summaries or saved['archive_sha256']!=digest(out/'search_fronts.npz'):
            raise ValueError('Saved solution mismatch')
        with np.load(out/'search_fronts.npz',allow_pickle=False) as old:
            if any(not np.array_equal(old[e],f) for e,f in cumulative.items()):
                raise ValueError('Archive mismatch')
    else:
        pack(out/'search_fronts.npz',cumulative)
        report['archive_sha256'] = digest(out/'search_fronts.npz')
        write(out/'search_summary.json',report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--operating-mode',default='SCIENTIFIC')
    parser.add_argument('--acknowledge-illustrative',action='store_true')
    parser.add_argument('--algorithm',choices=['grid','sobol','compare','campaign'],default='grid')
    parser.add_argument('--experiment',choices=[*EXPERIMENTS,'all','custom'],default='all')
    parser.add_argument('--target-metal',choices=TARGETS)
    parser.add_argument('--mode',choices=MODES)
    parser.add_argument('--objectives',nargs='+')
    parser.add_argument('--mass-g',type=float,default=1000.)
    parser.add_argument('--grid-points',type=int,default=11)
    parser.add_argument('--sobol-power',type=int,default=10)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--chunk-size',type=int,default=PLAN['chunk'])
    parser.add_argument('--output-dir',type=Path)
    for name in LIMITS:
        parser.add_argument('--'+name.replace('_','-'),type=float)
    for name in ['resume','replay','json']:
        parser.add_argument('--'+name,action='store_true')
    a = parser.parse_args()
    try:
        ctx,audit = authenticate(a.operating_mode,a.acknowledge_illustrative)
        limits = tuple(Limit(id=k,threshold=getattr(a,k)) for k in LIMITS if getattr(a,k) is not None)
        custom = None
        if a.experiment=='custom':
            custom = Spec(mode=a.mode or 'CUSTOM',target=a.target_metal or 'BALANCED',
                mass_g=a.mass_g,objectives=tuple(a.objectives) if a.objectives else None,limits=limits)
        elif a.mode or a.objectives or limits:
            parser.error('Use --experiment custom for overrides')
        groups = problems(ctx,a.mass_g,EXPERIMENTS if a.experiment=='all' else [a.experiment],a.target_metal,custom)
        if a.algorithm=='campaign':
            if a.experiment!='all' or a.target_metal or a.mass_g!=1000:
                parser.error('Campaign requires the complete 1 kg registry')
            jobs = plans()
        elif a.algorithm=='compare':
            jobs = [j for j in plans() if j[-1]=='matched']
        else:
            jobs = [(a.algorithm,[a.grid_points if a.algorithm=='grid' else a.sobol_power],
                     a.seed if a.algorithm=='sobol' else None,'native')]
        out = a.output_dir or (OUT if a.algorithm=='campaign' else OUT/'demos'/a.algorithm/a.experiment)
        def log(*args,**kw):
            print(*args,file=sys.stderr,**kw)
        log('Authenticated',audit,flush=True)
        if out.resolve()==OUT.resolve() and a.algorithm!='campaign':
            parser.error('The acceptance directory is reserved for the complete campaign')
        report = run(groups,jobs,out,a.chunk_size,a.resume,a.replay,log)
        if a.json:
            print(json.dumps(report,allow_nan=False))
        else:
            print(CLASS,'| scientific eligibility False |',a.algorithm,'| baseline',report['baseline'])
            for t,group in groups.items():
                for e,q in group.items():
                    print(e,t,q.axes,q.names,[(r.id,r.threshold) for r in q.active])
            for e,s in report['solutions'].items():
                print(e,s['status'],'first front',s['size'],'|',out/s['archive'])
                for v in s['examples'][:6]:
                    print(v['target'],v['decision'],'scalar verified',v['metrics'],'changes',v['changes'])
            print('Non-dominated within the evaluated candidate set. See result receipts for budgets and violations.')
    except (ValueError,OSError,ArithmeticError,KeyError) as exc:
        parser.error(str(exc))


if __name__=='__main__':
    main()
