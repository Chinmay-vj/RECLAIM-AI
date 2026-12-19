"""Offline estimator CLI. No database, inference model or network access."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from jsonschema import ValidationError
from reclaim_ai.rag.common import canonical, read_json
from reclaim_ai.rag.review import Mode, Request, select
from reclaim_ai.estimation import Mass, estimate
from reclaim_ai.estimation.eligibility import COMPONENT, FIXTURE, WHOLE

EXAMPLES=ROOT/'reports/phase_6_5/example_packages'
DEMOS=('jung','missing','partial','illustrative','unsupported')


def example(name):
    return (EXAMPLES/(name+'.json')).read_bytes()


def demonstration(name,inv):
    if name=='illustrative':
        q=Request(materials=['Cu'],measurement_basis=COMPONENT,population='Synthetic component',
                  intent='illustrative',input_mass=10.0,input_mass_unit='g',mass_basis=COMPONENT,
                  input_mass_origin='hypothetical',illustrative_fractions={'Cu':0.1},
                  assumptions=['Synthetic teaching example only. Assume four items at 2.5 g each and 10 wt% Cu.'])
        return select(q,[],inv,mode=Mode.REVIEW),Mass(value='2.5',unit='g',basis=COMPONENT,population=q.population,
            provenance='illustrative',source='Explicit synthetic unit mass',count=4,count_origin='illustrative',
            count_reference='Explicit synthetic count, unrelated to detections')
    if name=='unsupported':
        return example('arduino'),Mass(value=1,unit='g',basis=COMPONENT,population='Connector',
                                        provenance='hypothetical',source='Negative control')
    if name=='partial':
        return example('partial'),Mass(value=1,unit='g',basis=COMPONENT,population='Capacitor',
                                       provenance='hypothetical',source='Hypothetical separated capacitor fraction')
    return example('conditional'),None if name=='missing' else Mass(value=1000,unit='g',basis=WHOLE,
        provenance='hypothetical',source='Explicit 1000 g academic demonstration')


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False,description=__doc__)
    parser.add_argument('--operating-mode',choices=[m.value for m in Mode],default='SCIENTIFIC')
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--demo',choices=DEMOS,nargs='?',const='jung')
    choice.add_argument('--evidence-package',type=Path)
    parser.add_argument('--inventory',type=Path)
    parser.add_argument('--mass')
    parser.add_argument('--mass-unit')
    parser.add_argument('--mass-provenance',choices=['hypothetical','illustrative','user_supplied_unverified'])
    parser.add_argument('--mass-source')
    parser.add_argument('--basis')
    parser.add_argument('--population')
    parser.add_argument('--materials',nargs='+',choices=['Cu','Au','Ag'])
    parser.add_argument('--scenario-id')
    parser.add_argument('--acknowledge-illustrative',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    try:
        inv=read_json(args.inventory) if args.inventory else read_json(FIXTURE) if args.demo else None
        mass_fields=(args.mass,args.mass_unit,args.mass_provenance,args.mass_source,args.basis,args.population)
        if args.demo:
            if any(v is not None for v in mass_fields):
                parser.error('Use --evidence-package for custom mass inputs')
            if args.demo=='illustrative' and (not args.acknowledge_illustrative or args.operating_mode!='REVIEW'):
                parser.error('Illustration requires --operating-mode REVIEW --acknowledge-illustrative')
            package,mass=demonstration(args.demo,inv)
        else:
            package=args.evidence_package.read_bytes()
            mass=None
            if any(v is not None for v in mass_fields):
                mass=Mass(value=args.mass,unit=args.mass_unit,provenance=args.mass_provenance,
                          source=args.mass_source,basis=args.basis,population=args.population)
        result=estimate(package,mass,inventory=inv,operating_mode=args.operating_mode,
            materials=args.materials,scenario_id=args.scenario_id,acknowledge_illustrative=args.acknowledge_illustrative)
        data=result.model_dump(mode='json')
        if args.output:
            with args.output.open('x',encoding='utf8') as f:
                f.write(canonical(data)+'\n')
        print(json.dumps(data,indent=2,ensure_ascii=True),flush=True)
    except (ValueError,ValidationError,OSError,TypeError) as error:
        parser.error(f'Invalid input, unavailable source or unsafe output ({type(error).__name__}). Check package, inventory, release and mass fields.')


if __name__=='__main__':
    main()
