"""Reconstruct one evaluated reference slice and render saved campaign results."""
import argparse
import subprocess
from time import perf_counter
import numpy as np
from phase8_paths import plot_python
from run_deterministic_optimization import authenticate,problems,pack,OUT,ROOT,digest,write
from reclaim_ai.optimization.search93.space import grid,sobol,anchors
from validate_phase_9_3a import read
from reclaim_ai.optimization.constraints import _residuals


def render(ctx):
    report = read('search_summary')
    if report['archive_sha256']!=digest(OUT/'search_fronts.npz'):
        raise ValueError('Archive changed')
    p = problems(ctx)['GOLD']['E10']
    x = np.vstack(list(grid(2,51,8192)))
    full = np.insert(x,1,.5,axis=1)
    y = p._model.numeric([p._decision(r) for r in full])
    m = p._metrics(full,y)
    _,cv = _residuals(m,p.active,len(x))
    a = np.c_[x,m['Au'],m['balanced_recovery'],m['operating_profit'],m['resource_burden'],cv==0]
    pack(OUT/'plot_inputs.npz',dict(slice=a.reshape(51,51,7),anchors=anchors(2),
                                   grid=np.vstack(list(grid(2,21,512))),sobol=sobol(2,10,42)))
    t = perf_counter()
    subprocess.run([plot_python(),'-u',str(ROOT/'scripts/plot_phase_9_3a.py'),'--operating-mode','REVIEW',
                    '--acknowledge-illustrative'],check=True)
    perf = read('performance_metrics')
    perf.update(figure_generation_s=perf_counter()-t,plot_slice_replay_rows=len(x))
    write(OUT/'performance_metrics.json',perf)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--operating-mode',default='SCIENTIFIC')
    p.add_argument('--acknowledge-illustrative',action='store_true')
    a = p.parse_args()
    render(authenticate(a.operating_mode,a.acknowledge_illustrative)[0])
