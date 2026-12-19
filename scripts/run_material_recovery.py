"""Offline Phase 8.1 CLI. Output files are created exclusively."""
import argparse
import json
from pathlib import Path
import subprocess
from phase8_paths import launch, plot_python
import tempfile
import numpy as np
from run_material_simulation import ROOT, reference, demo_model, Settings
from reclaim_ai.recovery.engine import recover, Route
from reclaim_ai.recovery.eligibility import audit
from reclaim_ai.estimation.eligibility import _unique

CONFIG = ROOT/'configs/phase_8_1_demo.json'
DEMOS = ('single','multi','fixed','joint','efficiency','partial','scientific','unknown',
         'literature','zero','complete','grade','multi-fixed')


def demo(name):
    data = json.loads(CONFIG.read_bytes())['multi' if name.startswith('multi') else 'single']
    stage = data['stages'][0]
    rates = stage['efficiencies']
    if name not in ('joint','efficiency'):
        for v in rates.values():
            v.pop('triangular_fraction',None)
            if name in ('zero','complete'):
                v['value'] = 0 if name=='zero' else 100
    if name=='partial':
        data.update(feedstock='measured_named_component_fraction',population='Capacitor',materials=['Cu','Au'])
        del rates['Ag']
    if name in ('unknown','literature','grade'):
        rates.clear()
        if name!='unknown':
            candidate = next(r['evidence_id'] for r in audit()['records'] if r['category']=='E')
            stage['evidence_ids'] = {'Cu':candidate} if name=='grade' else {m:'' for m in data['materials']}
    data['id'] = name
    return Route.model_validate_json(json.dumps(data))


def execute(name, route=None, **kwargs):
    model = demo_model('fixed' if name=='efficiency' else 'illustrative') if name in (
        'joint','fixed','multi','efficiency') else None
    return recover(reference('partial' if name=='partial' else 'jung'),route or demo(name),model=model,**kwargs)


def plots(runs, directory):
    with tempfile.TemporaryDirectory() as temp:
        for name,(r,arrays,_) in runs.items():
            Path(temp,name+'.json').write_text(r.model_dump_json(),encoding='utf8')
            np.savez(Path(temp,name+'.npz'),**arrays)
        subprocess.run([plot_python(),
                        str(ROOT/'scripts/plot_phase_8_1.py'),temp,str(directory)],check=True)


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--operating-mode',choices=['REVIEW','SCIENTIFIC'],default='SCIENTIFIC')
    p.add_argument('--demo',choices=DEMOS,default='single')
    for option in ('estimation-package','simulation-package','route-config','output'):
        p.add_argument('--'+option,type=Path)
    p.add_argument('--iterations',type=int)
    p.add_argument('--seed',type=int)
    p.add_argument('--acknowledge-illustrative',action='store_true')
    p.add_argument('--generate-plots',action='store_true')
    args = p.parse_args()
    route = None
    if args.route_config:
        data = json.loads(args.route_config.read_bytes(),object_pairs_hook=_unique)
        route = Route.model_validate_json(json.dumps(data))
    settings = {k:v for k,v in vars(args).items() if k in ('iterations','seed') and v is not None}
    run = execute(args.demo,route,operating_mode=args.operating_mode,
                  acknowledge_illustrative=args.acknowledge_illustrative,
                  settings=Settings(**settings) if settings else None,
                  estimation_package=args.estimation_package.read_bytes() if args.estimation_package else None,
                  simulation_package=args.simulation_package.read_bytes() if args.simulation_package else None)
    r = run[0]
    print(args.demo,r.route.id,r.mode.value,r.warnings,r.blocking_reasons)
    for m,v in r.materials.items():
        interval = r.statistics.get(m+'_recovered',{}).get('central95')
        print(m,v.status,v.reasons,'contained/recovered/unrecovered (g)',v.contained_g,
              v.recovered_g,v.unrecovered_g,'efficiency',v.model_efficiency,
              '95% model interval (g)',interval,'residual (g)',v.residual_g)
    print('Tracked balance',r.diagnostics,'Review ready',r.review_ready)
    if args.output:
        with args.output.open('x',encoding='utf8') as f:
            f.write(r.model_dump_json(indent=2)+'\n')
    if args.generate_plots and r.scope:
        plots({args.demo:run},(args.output or Path(args.demo)).with_suffix('.figures'))


if __name__=='__main__':
    launch(main)
