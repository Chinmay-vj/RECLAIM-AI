"""Review-only contained mass simulation and deterministic fallback."""
from pathlib import Path
import argparse
import json
import subprocess
import tempfile
from time import perf_counter
import numpy as np

from run_material_estimation import ROOT, FIXTURE, read_json, demonstration, Mode
from reclaim_ai.estimation import Group, Estimate
from reclaim_ai.estimation.monte_carlo import simulate, Settings
from reclaim_ai.estimation.uncertainty import Model

CONFIG=ROOT/'configs/phase_7_2_demo.json'


def reference(name='jung'):
    inv=read_json(FIXTURE)
    package,mass=demonstration(name,inv)
    return [Group('input',('input',),package,mass,inv)]


def demo_model(kind='illustrative'):
    data=read_json(CONFIG)
    if kind=='fixed':
        for v in data['variables']:
            v.update(lower=v['point'],upper=v['point'],distribution='fixed',parameters={},
                     interpretation='conditional_constant',provenance='Explicit fixed teaching control only')
    return Model.model_validate(data)


def plots(run,directory):
    python=Path('C:/RECLAIM-AI-Workspace/.venv/Scripts/python.exe')
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp)
        (folder/'receipt.json').write_text(run.output.model_dump_json(),encoding='utf8')
        np.savez(folder/'joint.npz',**run.joint)
        subprocess.run([str(python),'-u',str(ROOT/'scripts/plot_phase_7_2.py'),str(folder),str(directory)],check=True)


def main():
    start=perf_counter()
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--operating-mode',choices=['SCIENTIFIC','REVIEW'],default='SCIENTIFIC')
    parser.add_argument('--demo',choices=['reference','illustrative','scientific','unknown','partial','fixed','extended'],default='reference')
    parser.add_argument('--estimation-package',type=Path)
    parser.add_argument('--uncertainty-config',type=Path)
    parser.add_argument('--iterations',type=int)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--materials',nargs='+',choices=['Cu','Au','Ag'])
    parser.add_argument('--acknowledge-illustrative',action='store_true')
    parser.add_argument('--generate-plots',type=Path,metavar='NEW_DIRECTORY')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.demo=='scientific' and args.operating_mode!='SCIENTIFIC':
        parser.error('Scientific control requires SCIENTIFIC')
    mode=Mode(args.operating_mode)
    n=args.iterations if args.iterations is not None else (100000 if args.demo=='extended' else 10000)
    try:
        supplied=Estimate.model_validate_json(args.estimation_package.read_bytes()) if args.estimation_package else None
        groups=reference('partial' if args.demo=='partial' else 'jung')
        if supplied:
            if len(supplied.groups)!=1:
                raise ValueError("Use Python API for multi-group source replay")
            g=supplied.groups[0]
            from run_material_estimation import EXAMPLES
            from reclaim_ai.rag.common import key
            matches=[p for p in EXAMPLES.glob('*.json') if key(read_json(p))==g.package_hash]
            if len(matches)!=1:
                raise ValueError("No unique offline source package. Use API with original groups")
            groups=[Group(g.group_id,tuple(g.members),matches[0].read_bytes(),g.mass,read_json(FIXTURE))]
        model=Model.model_validate_json(args.uncertainty_config.read_bytes()) if args.uncertainty_config else (
            demo_model(args.demo) if args.demo in ('illustrative','fixed','extended','scientific') else None)
        materials=args.materials or (supplied.materials if supplied else None)
        if args.materials and model and not args.uncertainty_config:
            model=Model.model_validate({**model.model_dump(),'variables':[v.model_dump() for v in model.variables if not v.material or v.material in materials]})
        run=simulate(groups,model,operating_mode=mode,settings=Settings(iterations=n,seed=args.seed),
                     estimation_package=supplied,materials=materials,acknowledge_illustrative=args.acknowledge_illustrative,
                     progress=lambda msg:print(msg,flush=True))
        out=run.output
        print(out.scenario_type,mode.value,'simulation eligible:',out.simulation_ready,'requested:',n,'seed:',args.seed)
        print('Contained reference (g):',{k:str(v) if v is not None else None for k,v in out.estimate.contained_g.items()})
        for k,s in out.statistics.items():
            print(f"{k} ({s['unit']}) mean {s['mean']:.8g}, median {s['median']:.8g}, SD {s['sd']:.8g}, "
                  f"95% model simulation interval {s['central95']}, {out.convergence[k]['status']}")
        print('Physical validation:',out.physical or 'No draws', 'warnings:',out.warnings,'blocks:',out.blocking_reasons)
        if args.generate_plots:
            if not out.simulation_ready or out.scenario_type!='ILLUSTRATIVE_ONLY':
                raise ValueError('No eligible simulation for plots')
            args.generate_plots.mkdir(parents=True,exist_ok=False)
            plots(run,args.generate_plots)
        if args.output:
            with args.output.open('x',encoding='utf8') as f:
                f.write(out.model_dump_json(indent=2))
        print(f'Elapsed {perf_counter()-start:.3f}s | No scientific approval',flush=True)
    except (ValueError,OSError,TypeError) as exc:
        parser.error(str(exc).splitlines()[0])


if __name__=='__main__':
    main()
