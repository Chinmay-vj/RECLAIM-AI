"""Portable REVIEW entry point."""
import argparse
import sys
from pathlib import Path
from contextlib import redirect_stdout
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from reclaim_ai.optimization.evolution93.campaign import *


def parser():
    a = argparse.ArgumentParser()
    a.add_argument('--operating-mode',default='SCIENTIFIC')
    a.add_argument('--acknowledge-illustrative',action='store_true')
    a.add_argument('--algorithm',choices=['single','campaign','standard','extended','compare','refine',
                   'screen','validate','historical','benchmark','preflight'],default='single')
    a.add_argument('--experiment',default='E8')
    a.add_argument('--target-metal',choices=TARGETS)
    for key,v,kind in [('seed',42,int),('population-size',64,int),('generations',None,int),
            ('checkpoint-interval',32,int),('budget',None,int),('crossover-probability',.9,float),
            ('mutation-probability',None,float),('sbx-eta',15.,float),('mutation-eta',20.,float),
            ('output-dir',ROOT/'reports/phase_9_3b_demo',Path),('backup-manifest',None,Path)]:
        a.add_argument('--'+key,type=kind,default=v)
    for flag in ('resume','replay','json'):
        a.add_argument('--'+flag,action='store_true')
    return a


def main(a):
    print('Authenticating historical dependencies',flush=True)
    ctx,groups,info = setup(a.operating_mode,a.acknowledge_illustrative)
    out = a.output_dir.resolve()
    alg = a.algorithm
    require(a.replay or not (out/'artifact_fingerprints.json').exists(),'Sealed output')
    if alg=='single':
        n = a.population_size
        require(n>0 and (a.budget is None or a.budget>0 and a.budget%n==0 and
                a.generations in (None,a.budget//n)) and a.generations!=0,'Budget mismatch')
        return run_search(groups,out,[n],[a.experiment],[a.seed],a.target_metal,
            generations=a.budget//n if a.budget else a.generations,interval=a.checkpoint_interval,
            resume=a.resume,replay=a.replay,pc=a.crossover_probability,pm=a.mutation_probability,
            eta=a.sbx_eta,mutation_eta=a.mutation_eta)
    if alg in ('standard','extended','campaign'):
        start = clock()
        sizes = dict(standard=[64],extended=[128],campaign=[64,128])[alg]
        results = run_search(groups,out,sizes,resume=a.resume,replay=a.replay)
        counts = {e:sum(v['summary']['generated'] for k,v in results.items() if k.startswith(e+'_')) for e in CASES}
        require(counts=={e:sum(n*n for n in sizes)*5*len(select(groups,e)) for e in CASES},'Budget discrepancy')
        if not a.replay:
            write(out/(alg+'.json'),dict(counts=counts,seconds=clock()-start,runs=results))
        return dict(counts=counts,runs=len(results),seconds=clock()-start)
    require(not a.replay,'Replay is for evolutionary searches')
    if alg=='compare':
        results = compare(groups,out)
        write(out/'matched_budget_comparison.json',results)
        return len(results)
    from study93b import study
    return study(ctx,groups,info,a)


if __name__=='__main__':
    args = parser().parse_args()
    with redirect_stdout(sys.stderr if args.json else sys.stdout):
        result = main(args)
    print(json.dumps(result,allow_nan=False),flush=True)
