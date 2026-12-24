from freeze_phase_9_4c import *
from reclaim_ai.optimization.validation94.evaluation import *
from tempfile import TemporaryDirectory


def synthetic(path,limit):
    rng = np.random.default_rng(123)
    vals = []
    if path.exists():
        state = checkpoint(path,'synthetic')
        vals = state['values']
        rng.bit_generator.state = state['rng']
    for j in range(len(vals),limit):
        vals.append(cvar(rng.normal(size=50)))
        checkpoint(path,'synthetic',dict(values=vals,rng=rng.bit_generator.state))
    return load(path)


def main():
    start = clock()
    args = parser().parse_args()
    r = context(args)
    p = authenticate(r)
    require(not (OUT/'artifact_fingerprints.json').exists(),'Sealed')
    cs = candidates(r,p)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'resume.json'
        synthetic(path,2)
        require(synthetic(path,5)==synthetic(Path(tmp)/'direct.json',5),'Resume')
    progress(1,'Synthetic resume and initialization',1,1,start,5,'PASS')
    init = clock()-start
    b = bank(r,p)
    first = evaluate_block(r,p,cs,b)
    precision = {k:v['precision'] for k,v in first.items()}
    series = {k:v['rows'] for k,v in first.items()}
    reasons = triggers(series,precision)
    print('3/6 Expansion triggers',reasons,flush=True)
    extra = evaluate_block(r,p,cs,bank(r,p,True),True) if reasons else {}
    final = {k:v['precision'] for k,v in extra.items()} if extra else precision
    path = OUT/'primary_run.json'
    if not path.exists():
        save(path,dict(primary_failures=failures(precision),triggers=reasons,expanded=bool(extra),
            diagnostic_failures=failures(final),init=init,seconds=clock()-start-init,memory=memory(),
            synthetic_resume=True,primary_rows=b.n*len(cs),extra_rows=b.n*len(extra)))
    print('Primary validation complete',load(path),flush=True)


if __name__=='__main__':
    main()

