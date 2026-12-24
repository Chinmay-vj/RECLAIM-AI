from freeze_phase_9_4c import *
from reclaim_ai.optimization.validation94.diagnostics import *


if __name__=='__main__':
    start = clock()
    r = context(parser().parse_args())
    p = authenticate(r)
    require(not (OUT/'artifact_fingerprints.json').exists(),'Sealed')
    b = bank(r,p)
    cs = candidates(r,p)
    data = data_for(r,p,b,cs)
    progress(4,'Authenticated inputs',1,1,start)
    init = clock()-start
    boot = bootstrap(data,p,CP/'bootstrap.json')
    models = sensitivity(r,b,cs,data,p)
    save(OUT/'diagnostic_run.json',dict(init=init,elapsed=clock()-start-init,bootstrap=boot['seconds'],
             profiles=sum(v['seconds'] for v in models.values()),physical=sum(v['fresh'] for v in models.values()),
             memory=memory()))
    print('Diagnostics complete',load(OUT/'diagnostic_run.json'),flush=True)

