"""Phase 9.4B optimization only."""
import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from reclaim_ai.optimization.robust94.campaign import *
from reclaim_ai.optimization.uncertainty94.registry import Review
from reclaim_ai.optimization.uncertainty94.diagnostics import scalar


def context():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operating-mode',default='SCIENTIFIC')
    parser.add_argument('--acknowledge-illustrative',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--pilot',action='store_true')
    args = parser.parse_args()
    print('1/5 Authenticating historical chain',flush=True)
    r = Review(args.operating_mode,args.acknowledge_illustrative)
    prior()
    return args,r,Bank(r,25000,load(CFG)['optimization_seed'])


def smoke(r,b):
    cs = list(panel(r).values())
    errors = []
    for c,s,d in evaluate(r,b,cs,1000):
        for i in (0,111,999):
            ref = scalar(r,c,b.raw[i],dict(r.p._k),0)
            errors.extend(abs(float(ref[k])-float(d[k][i])) for k in ref if k in d)
        errors.append(abs(s['tail']-cvar(d['operating_profit'],reference=True)))
    require(max(errors)<1e-10,'Smoke failed')
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        def test(path,stop=None):
            return evolve('R8',7,8,4,Cache(r,b,1000),root/path,'test',stop)
        test('paused',2)
        test('paused')
        test('direct')
        require(load(root/'paused')==load(root/'direct'),'Resume mismatch')
        start = clock()
        cache = Cache(r,b,10000)
        evolve('R8',19,32,4,cache,root/'pilot','pilot')
        elapsed = clock()-start
        return dict(scalar_max=max(errors),checks=len(errors),resume_equal=True,seconds=elapsed,
                    logical=cache.logical,unique=len(cache.cache),memory=memory(),estimated=elapsed/128*44000)


def main():
    args,r,b = context()
    out = args.output.resolve()
    require(out==OUT or not out.is_relative_to(ROOT),'Isolate new work outside repository')
    require(not (out/'artifact_fingerprints.json').exists(),'Sealed')
    cfg = load(CFG)
    rows = pool(r,cfg)
    sig = signature(r,b)
    path = out/'plan.json'
    if not path.exists():
        require(not out.exists() or not any(out.iterdir()),'Nonempty output')
        print('2/5 Smoke and pilot',flush=True)
        pilot = smoke(r,b)
        jobs = [[e,seed] for e in AXES for seed in cfg['seeds'][:3 if int(e[1:])<4 or pilot['estimated']>=3600 else 5]]
        plan = dict(**cfg,signature=sig,jobs=jobs,pilot=pilot,axes=AXES,pool_digest=fingerprint(rows),
                    historical=r.audit,targets=TARGETS,R10='paired comparisons only',
                    constraints=[v.model_dump() for v in r.groups['GOLD']['E10'].active])
        save(out/'sources.json',rows)
        np.savez_compressed(out/'optimization.npz',draws=b.raw)
        save(path,plan)
        print('Frozen plan',len(jobs),'runs',len(rows),'pool',pilot,flush=True)
    else:
        require(args.resume,'Use --resume')
    plan = load(path)
    require(plan['signature']==sig and plan['pool_digest']==fingerprint(rows)==fingerprint(load(out/'sources.json')),'Plan drift')
    if not args.pilot:
        execute(r,b,out,plan,rows)


if __name__=='__main__':
    main()


