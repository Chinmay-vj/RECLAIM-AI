"""One offline command for a pinned academic assessment."""
import argparse
from pathlib import Path
import subprocess
from phase8_paths import launch, plot_python
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from reclaim_ai.assessment import Request
from reclaim_ai.assessment.pipeline import _run

DEMOS = ('complete','scientific','historical','partial','single','multi','missing-cost',
         'benchmark','joint','readiness','unknown','missing-price','conditional','point')


def request(name,mode='SCIENTIFIC',ack=False,iterations=None,seed=42):
    if name not in DEMOS:
        raise ValueError('UNKNOWN_SCENARIO')
    common = dict(operating_mode='SCIENTIFIC' if name=='scientific' else mode,acknowledge_illustrative=ack,
                  seed=seed)
    overrides = {}
    if name in ('complete','joint','point','readiness'):
        overrides.update(financial='profit',benchmark='mechanical-study',fractions=['Cu','Au','Ag'])
    if name in ('complete','joint') and mode=='REVIEW' and ack:
        overrides.update(iterations=200000,requested=['contained','recovery','valuation','financial',
                                                   'benchmark','objectives','uncertainty'])
    if name=='partial':
        overrides.update(physical_id='capacitor',estimation_input='partial',route='partial',mass_g=1)
    if name in ('multi','unknown'):
        overrides.update(route=name)
    if name=='missing-price':
        overrides.update(price_set='partial')
    if name=='missing-cost':
        overrides.update(financial='missing')
    if name=='single':
        overrides.update(requested=['contained','recovery','objectives'])
    if name in ('conditional','benchmark'):
        overrides.update(route='none',benchmark='mechanical-study' if name=='benchmark' else 'none')
    if iterations is not None and iterations!=overrides.get('iterations',0):
        raise ValueError('Incompatible sample count for this demonstration')
    return Request(**common,**overrides)


def summary(a):
    print(a.request.operating_mode,a.classification,a.blocks,flush=True)
    if a.estimate:
        print('Feed (g)',a.estimate.balance.basis_mass_g,'contained (g)',a.estimate.model_dump(mode='json')['contained_g'])
    for m,v in a.materials.items():
        print(m,'selected (g)',v.recovered_g,'unrecovered (g)',v.unrecovered_g,v.reasons)
    if a.valuation:
        print('Historical 2023 EUR, theoretical total',a.valuation.total,'subtotal',a.valuation.subtotal)
    if a.finance:
        print('Illustrative costs and operating profit (EUR)',a.finance.costs,a.finance.profit)
    if a.study_benchmarks:
        print('Separate mechanical study per kg processed PCB')
        for i in a.study_benchmarks:
            print(i.metric,i.value_per_kg,i.unit)
    print('Selected route impacts unavailable. Scientific release and optimization blocked.')
    for k in ('tracked_recovered','tracked_unrecovered','gross','profit','cumulative_energy_demand','global_warming_potential'):
        if k in a.statistics:
            s = a.statistics[k]
            print(k,s['unit'],'mean',round(s['mean'],7),'central 95%',[round(x,7) for x in s['central95']])


def run(argv=None,diagnostics=None):
    start = perf_counter()
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--demo',choices=DEMOS,default='complete')
    p.add_argument('--operating-mode',choices=['SCIENTIFIC','REVIEW'],default='SCIENTIFIC')
    p.add_argument('--acknowledge-illustrative',action='store_true')
    p.add_argument('--iterations',type=int)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',type=Path)
    p.add_argument('--generate-plots',action='store_true')
    args = p.parse_args(argv)
    q = request(args.demo,args.operating_mode,args.acknowledge_illustrative,args.iterations,args.seed)
    diag = diagnostics if diagnostics is not None else {}
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    a = _run(q,diag,lambda msg:print(msg,flush=True))
    summary(a)
    if args.output:
        with args.output.open('x',encoding='utf8') as f:
            f.write(a.model_dump_json(indent=2)+'\n')
    if args.generate_plots and a.statistics:
        import tempfile
        import json
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'integrated_assessment_results.json').write_text(a.model_dump_json(),encoding='utf8')
            (path/'extended_convergence_analysis.json').write_text(json.dumps(diag['convergence']),encoding='utf8')
            render(path,(args.output or Path(args.demo)).with_suffix('.figures'))
    diag.setdefault('timings',{})['cli'] = perf_counter()-start
    return a


def render(path,folder):
    python = plot_python()
    subprocess.run([str(python),str(ROOT/'scripts/plot_phase_8_3.py'),str(path),str(folder)],check=True)


if __name__=='__main__':
    launch(run)
