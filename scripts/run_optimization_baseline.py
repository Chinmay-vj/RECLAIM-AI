"""BARMO 9.1 deterministic demonstration."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from reclaim_ai.optimization import Model, decision, Decision
from reclaim_ai.optimization.baseline import authorize

DEMOS = dict(baseline=decision(),minimum=decision(0),maximum=decision(1),
             copper=decision(.5,1,0,'COPPER'),gold=decision(.5,1,0,'GOLD'),
             silver=decision(.5,1,0,'SILVER'),balanced=decision(.7,.5,.2),
             zero=decision(.7),reprocess=decision(.5,.5,1),
             high=decision(1,1,1,'GOLD'),low=decision(.1,.6,.1,'COPPER'),
             boundary=decision(0,0,0,'SILVER'))


def main():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--demo',choices=[*DEMOS,'comparison'])
    p.add_argument('--operating-mode',choices=['SCIENTIFIC','REVIEW'],default='SCIENTIFIC')
    p.add_argument('--acknowledge-illustrative',action='store_true')
    p.add_argument('--json',action='store_true')
    p.add_argument('--mass-g',type=float,default=1000)
    for name in ('processing-intensity','target-metal-priority','reprocessing-effort'):
        p.add_argument('--'+name,type=float)
    p.add_argument('--target-metal',choices=['COPPER','SILVER','GOLD','BALANCED'])
    a = p.parse_args()
    try:
        authorize(a.operating_mode,a.acknowledge_illustrative)
        fields = [a.processing_intensity,a.target_metal_priority,a.reprocessing_effort,a.target_metal]
        if any(v is not None for v in fields):
            if a.demo or None in fields:
                p.error('Custom evaluation requires all three controls and target without --demo')
            rows = {'custom':decision(*fields,a.mass_g)}
        else:
            labels = DEMOS if a.demo=='comparison' else [a.demo or 'baseline']
            rows = {n:Decision.model_validate(DEMOS[n].model_dump() | {'mass_g':a.mass_g}) for n in labels}
        print('Checking historical point and private prerequisites',file=sys.stderr,flush=True)
        model = Model(a.operating_mode,a.acknowledge_illustrative)
        results = dict(zip(rows,model.batch(rows.values())))
        if a.json:
            import json
            print(json.dumps({n:v.model_dump(mode='json') for n,v in results.items()},indent=2))
        else:
            print('ILLUSTRATIVE_SYNTHETIC_RESPONSE | 2023 EUR | dimensionless burden | REVIEW only')
            for n,v in results.items():
                s = v.candidate
                print(f'{n} {s.decision.mass_g:g} g  '+ '  '.join(f'{m} {e:.3%}' for m,e in s.recovery.items())
                      +f'  cost {s.expenditure_eur:.4f}  profit {s.profit_eur:.4f}'
                      +f'  change {v.changes["profit_eur"].absolute:+.4f}  burden {s.resource_index:.2f}')
    except (ValueError,OSError) as e:
        p.error(str(e)+' See reports/phase_9_1/demonstration_guide.md')


if __name__=='__main__':
    main()
