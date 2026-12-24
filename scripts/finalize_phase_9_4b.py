"""Authenticate the frozen campaign and consume the handoff without rerunning search."""
from validate_phase_9_4b import *
from reclaim_ai.optimization.robust94.release import consume, inventory, verify
import xml.etree.ElementTree as ET

MAN = OUT/'artifact_fingerprints.json'
HAND = OUT/'phase_9_4c_handoff.json'
SCHEMA = OUT/'phase_9_4c_interface_schema.json'


def get(name):
    return load(OUT/(name+'.json'))


def audit(r):
    print('2/5 Checking numerical archives and checkpoint chain',flush=True)
    plan = get('plan')
    with np.load(OUT/'optimization.npz',allow_pickle=False) as z:
        b = Bank(r,25000,plan['optimization_seed'],_saved=z['draws'])
    plan,sources,cache,runs,origins = restore(OUT,r,b)
    s,a,w,reg = map(get,['screening','analysis','workload','regression'])
    final = get('finalists')
    ids = s['retained']
    high = {}
    for i in range(0,len(ids),8):
        file = OUT/'refinement'/f'{i:04}.json'
        key = fingerprint([digest(OUT/'plan.json'),digest(ROOT/'scripts/validate_phase_9_4b.py'),ids[i:i+8],25000])
        state = checkpoint(file,key)
        require(digest(file.with_suffix('.npz'))==state['hash'],'Archive hash')
        high.update(state['high'])
        with np.load(file.with_suffix('.npz'),allow_pickle=False) as z:
            require(set(z.files)==set(state['high']),'Archive keys')
            for k in z.files:
                x = z[k]
                require(x.dtype==np.float64 and x.shape==(25000,) and np.isfinite(x).all(),'Profit vector')
                require(abs(x[:10000].mean()-cache[k]['s']['profit'])<1e-10,'Prefix')
                for alpha,m in [(.01,'tail01'),(.05,'tail'),(.1,'tail10')]:
                    require(abs(cvar(x,alpha)-high[k]['s'][m])<1e-10,'CVaR')
                require(abs(x.mean()-high[k]['s']['profit'])<1e-10,'Mean')
    print('3/5 Checking fronts and reliability bounds',flush=True)
    require(fronts(high)==a['fronts'] and fronts(cache)==s['initial'],'Front drift')
    require(set(ids)==set(high) and {k:v['roles'] for k,v in final.items()}==select(high,a['fronts'],s['anchors']),'Roles')
    for collection,n in [(cache,10000),(high,25000)]:
        for k,v in collection.items():
            c = v['s']['chance']
            require(c['vacuous']==(v['t']!='GOLD') and c['success']+c['failure']==n and
                    c['success']/n==c['p'] and interval(c['success'],n)==(c['lo'],c['hi']) and
                    all(c['p']<=m['p'] for m in c['marginal'].values()),'Probability')
    require(all(digest(ROOT/k)==v for k,v in reg['sources'].items()),'Regression source drift')
    require(all(ET.parse(p.with_suffix('.svg')).getroot().tag.endswith('svg') for p in
                (OUT/'figures').glob('*.png')) and len(list((OUT/'figures').glob('*.png')))==11,'Figures')
    tests = reg['cases']
    gates = dict(historical_integrity=plan['signature']['prior']==PIN,
        expected_objectives_verified='test_aggregation' in tests and a['residuals']['scalar']<=1e-10,
        cvar_verified=a['residuals']['tail']<=1e-10 and any(t.startswith('test_tail') for t in tests),
        chance_constraints_verified='test_joint' in tests,statistical_screening_implemented='test_bounds' in tests,
        common_scenarios_verified=b.meta==plan['signature']['bank'],candidate_provenance_verified=pool(r,plan)==sources,
        fresh_uncertainty_aware_search_executed=len(runs)==len(plan['jobs'])==39,
        robust_campaign_executed=len(cache)==w['unique'] and w['logical']==len(sources)+len(runs)*1024 and
            w['scenarios']==len(cache)*10000 and w['hits']==w['logical']-len(cache),
        pareto_construction_verified=sum(x.startswith('test_oracle') for x in tests)==2,
        deterministic_comparison_completed=len(list(csv.DictReader((OUT/'comparison.csv').open())))==len(high),
        sensitivity_assessed=len(get('sensitivity'))==13,statistical_precision_assessed=len(a['bootstrap'])>=5,
        search_stability_assessed=len(s['seeds'])==len(runs),checkpoint_resume_verified=plan['pilot']['resume_equal'] and 'test_resume' in tests,
        regression_accepted=reg['historical']==507 and reg['new']==len(tests)>0 and
            not any(reg[k] for k in ['failure','error','skipped','exit_code']),
        finalist_registry_frozen=10<=len(final)<=plan['finalist_cap'] and set(final)<=high.keys(),
        convergence_assessed=len(a['stability'])==len(high))
    require(all(gates.values()),str([k for k,v in gates.items() if not v]))
    gates.update(implementation_complete=all(gates.values()),phase_9_4c_engineering_ready=all(gates.values()),
        primary_chance_feasible=a['fronts']['R8']['eligible']>0,
        convergence_established=len(plan['prefixes'][1:])-1>=2 and not any(v['frequency']>.002 for v in a['stability'].values()))
    gates.update(dict.fromkeys(('independent_finalist_validation_complete independently_certified_reliability '
        'topsis_ranking_complete scientific_process_model_validated environmental_impact_model_validated '
        'industrial_recommendation_ready continuous_global_optimality_proven full_optimization_complete '
        'robust_optimization_and_validation_complete').split(),False))
    return gates,high,cache


def seal(r):
    require(not MAN.exists(),'Already sealed')
    gates,high,cache = audit(r)
    plan = get('plan')
    hand = dict(version='9.4B',classification=plan['classification'],prior=PIN,
        required=['REVIEW','--acknowledge-illustrative'],candidates=get('finalists'),
        registry_sha256=digest(OUT/'finalists.json'),plan_sha256=digest(OUT/'plan.json'),
        controls=['intensity','priority','effort'],domains='[0,1] float64, BALANCED priority fixed 0.5',
        axes=AXES,units=dict(profit='EUR/batch',tail='EUR/batch',burden='index',balanced='fraction',Au='fraction'),
        maximize=['profit','tail','balanced','Au'],minimize=['burden'],E10_GOLD=plan['constraints'],
        R2='burden <= 100 + 1e-10',reliability=LEVELS,screen=plan['primary_screen'],
        tail='maximize fractional empirical lower mean at 5%, report 1% and 10%',
        prohibited_bank=plan['signature']['bank'],reserved=plan['reserved'],proposed_checkpoints=[25000,50000,100000,200000],
        historical_I=dict(expenditure=.50024,joint=.43936,consecutive=1,required=2),
        assumptions=plan['profiles'],cost_weights=plan['weights'],readiness=gates,
        contract=(OUT/'phase_9_4c_developer_contract.md').read_text(encoding='utf8'))
    save(HAND,hand)
    hand = load(HAND)
    spec = {'$schema':'https://json-schema.org/draft/2020-12/schema','type':'object','required':list(hand),
            'additionalProperties':False,'properties':{k:{'const':v} for k,v in hand.items()}}
    save(SCHEMA,spec)
    print('4/5 Reconstructed',consume(r,hand,load(SCHEMA)),'finalists',flush=True)
    save(OUT/'readiness.json',gates)
    from research_phase_9_4b import report
    report(high,cache)
    save(MAN,inventory())
    print('5/5 Sealed',len(load(MAN)),digest(MAN),flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--operating-mode',default='SCIENTIFIC')
    p.add_argument('--acknowledge-illustrative',action='store_true')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--expected-sha256')
    p.add_argument('--demo',choices=['readiness','candidate','profit','cvar','chance','comparison','pareto','stability',
                                     'sensitivity','performance','finalists','resume'])
    p.add_argument('--label',default='I')
    args = p.parse_args()
    print('1/5 Historical integrity',flush=True)
    r = Review(args.operating_mode,args.acknowledge_illustrative)
    prior()
    if not (args.verify or args.demo):
        require(not args.expected_sha256,'Specify --verify')
        return seal(r)
    require(args.expected_sha256,'Independent digest required')
    verify(OUT,args.expected_sha256)
    gates,high,cache = audit(r)
    h = load(HAND)
    require(h['candidates']==get('finalists') and h['readiness']==get('readiness')==gates,'Contract drift')
    print('4/5 Consumer',consume(r,h,load(SCHEMA)),flush=True)
    if args.demo:
        a = get('analysis')
        k = next(k for k,v in h['candidates'].items() if args.label in v['roles'])
        s = high[k]['s']
        obj = dict(readiness=gates,candidate=high[k],profit=s['summary']['metrics']['operating_profit'],
            cvar={m:s[m] for m in ['tail01','tail','tail10','gap','percentiles']},chance=s['chance'],
            comparison=[x for x in csv.DictReader((OUT/'comparison.csv').open()) if x['roles']],
            pareto={e:{m:v for m,v in x.items() if m not in ('ids','ambiguous')} for e,x in a['fronts'].items()},
            stability={e:x.get('hv') for e,x in get('screening')['seeds'].items()},
            sensitivity={e:[x['profit'],x['tail']] for e,x in get('sensitivity').items()},
            performance=get('workload'),finalists=h['candidates'],resume=get('plan')['pilot'])[args.demo]
        print(json.dumps(obj,indent=2))
    print('5/5 Verified',len(load(MAN)),'files, 0 failures',digest(MAN),flush=True)


if __name__=='__main__':
    main()

