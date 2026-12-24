"""Evaluate one academic scenario or named diagnostics without searching."""
import argparse
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from reclaim_ai.optimization.problem import Context
from reclaim_ai.optimization.objectives import Limit, Spec, MODES, TARGET_OPTIONS

MESSAGE = 'Candidate evaluation only \u2014 optimization not yet run.'
DEMOS = json.loads((ROOT/'configs/phase_9_2_demo.json').read_bytes())['demos']
LIMITS = ('max_expenditure_eur max_expenditure_per_kg min_profit_eur min_profit_per_kg '
          'min_margin_percent min_payable_eur min_profit_gain_eur min_profit_gain_percent '
          'max_resource_burden min_burden_reduction max_processing_intensity max_reprocessing_effort '
          'max_specialization min_cu_recovery min_au_recovery min_ag_recovery min_balanced_recovery '
          'min_selected_recovery min_tracked_g max_loss_g').split()


def demo(context,name,mass=1000):
    data = DEMOS[name]
    spec = Spec(mode=data['mode'],target=data['target'],mass_g=mass,
                objectives=tuple(data['objectives']) if 'objectives' in data else None,
                limits=tuple(Limit(id=k,threshold=v) for k,v in data['limits'].items()))
    return context.problem(spec).evaluate_candidate(data['x'])


def display(name,row):
    m = row['metadata']
    print(name,m['spec']['mode'],m['spec']['target'],row['comparison']['candidate']['decision'])
    print(m['classification'],'| scientific eligibility',m['scientific_eligible'])
    print('Objective | direction | value | minimization | normalized | change')
    for obj,v,f,n in zip(m['objectives'],row['original'],row['F'],row['normalized']):
        k = obj['id']
        print(k,obj['direction'],f"{v:.8g}",obj['unit'],f"{f:.8g} {n:.8g} {row['changes'][k]:+.8g}")
    print('Recoveries',*(f"{key} {row['metrics'][key]:.3%}" for key in ('Cu','Au','Ag')))
    info = row['feasibility']
    print('Feasible',info['feasible'],'| reference',row['reference_feasibility']['feasible'],
          '| active limits',info['active'],'| CV',info['aggregate'])
    for k,v in info['constraints'].items():
        print(k,v['explanation'],'actual',v['actual'],'signed residual',v['signed'])
    for w in row['warnings']:
        print('Warning',w)


def main():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False,
        epilog='Recovery and controls use fractions, specialization is |priority - 0.5|. '
               'Percent flags use percentage units. Burden and reduction use index points. '
               'Costs and profit use EUR or EUR/kg feed. Mass uses grams.')
    p.add_argument('--operating-mode',default='SCIENTIFIC',choices=['REVIEW','SCIENTIFIC'])
    p.add_argument('--acknowledge-illustrative',action='store_true')
    p.add_argument('--json',action='store_true')
    p.add_argument('--demo',choices=[*DEMOS,'comparison'])
    p.add_argument('--mode',choices=MODES)
    p.add_argument('--target-metal',choices=TARGET_OPTIONS)
    p.add_argument('--objectives',nargs='+')
    p.add_argument('--mass-g',type=float,default=1000)
    for key in ['processing_intensity','target_metal_priority','reprocessing_effort',*LIMITS]:
        p.add_argument('--'+key.replace('_','-'),type=float)
    a = p.parse_args()
    try:
        c = Context(a.operating_mode,a.acknowledge_illustrative)
        limits = tuple(Limit(id=k,threshold=getattr(a,k)) for k in LIMITS if getattr(a,k) is not None)
        x = [a.processing_intensity,a.target_metal_priority,a.reprocessing_effort]
        if a.demo:
            if limits or a.mode or a.objectives or a.target_metal or any(v is not None for v in x):
                p.error('Use --mode without --demo to customize decisions or constraints')
            rows = {n:demo(c,n,a.mass_g) for n in (DEMOS if a.demo=='comparison' else [a.demo])}
        else:
            spec = Spec(mode=a.mode or 'MAX_PROFIT',target=a.target_metal or 'BALANCED',mass_g=a.mass_g,
                        limits=limits,objectives=tuple(a.objectives) if a.objectives else None)
            if spec.target=='BALANCED' and x[1] not in (None,.5):
                p.error('BALANCED fixes priority at 0.5')
            i,t,r = [v if v is not None else ref for v,ref in zip(x,(.5,.5,0))]
            rows = {'candidate':c.problem(spec).evaluate_candidate([i,r] if spec.target=='BALANCED' else [i,t,r])}
        if a.json:
            print(json.dumps(dict(message=MESSAGE,results=rows),allow_nan=False))
        else:
            print(MESSAGE,flush=True)
            for name,row in rows.items():
                display(name,row)
    except (ValueError,ArithmeticError,OSError) as e:
        p.error(str(e)+' See reports/phase_9_2/demonstration_guide.md')


if __name__=='__main__':
    main()
