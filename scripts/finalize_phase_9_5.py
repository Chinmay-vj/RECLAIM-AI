"""Verify a pinned release or finalize the validated research artifacts once."""
from validate_phase_9_5 import *
from research_phase_9_5 import report
import xml.etree.ElementTree as ET


def handoff(p):
    ranked = read('ranking_results')['rankings']
    examples = []
    for key in ['unrestricted/BALANCED','unrestricted/critic','unrestricted/Cu','family_0.9/BALANCED','family_0.95/BALANCED']:
        z = ranked[key]
        examples.append(dict(request=z['evidence']['request'],preferred=z['preferred'],status=z['status']))
    h = dict(version='9.5',prior=PIN,protocol=digest(PROTO),classification=p['classification'],
             authorization=['REVIEW','explicit illustrative acknowledgement'],population=p['population'],
             scopes=p['scopes'],criteria=p['registry'],profiles=p['profiles'],examples=examples,
             request_fields=list(Request.__annotations__),response_fields=list(Response.__annotations__),
             statuses=['RANKED','NO_ELIGIBLE_ALTERNATIVE','SINGLE_ELIGIBLE_ALTERNATIVE',
                       'NO_DISCRIMINATING_CRITERIA','INVALID_PREFERENCE_CONFIGURATION','INSUFFICIENT_EVIDENCE'],
             contract=(OUT/'phase_9_6_developer_contract.md').read_text(encoding='utf8'),
             limitations=(OUT/'limitations.md').read_text(encoding='utf8'),ranking_sha256=digest(OUT/'ranking_results.json'))
    save(HAND,h)
    save(SCHEMA,{'$schema':'https://json-schema.org/draft/2020-12/schema','type':'object','required':list(h),
                 'additionalProperties':False,'properties':{k:{'const':v} for k,v in h.items()}})


def gates(engine):
    p = engine.p
    print('2/4 Replaying six checkpoints and reconstructing rankings',flush=True)
    tests = validate(engine)
    require(read('mathematical_validation')==tests,'Validation drift')
    data = read('ranking_results')
    r = data['rankings']
    reg = read('regression')
    require(all(digest(ROOT/k)==h for k,h in reg['sources'].items()),'Regression drift')
    print('3/4 Checking regression provenance, handoff and figures',flush=True)
    figs = list((OUT/'figures').glob('*.png'))
    require(len(figs)==14 and all(ET.parse(f.with_suffix('.svg')).getroot().tag.endswith('svg') for f in figs),'Figures')
    hist = historical('readiness.json')
    checks = dict(historical_integrity=p['prior']==PIN and hist['historical_integrity'],
        decision_evidence_verified=len(p['population'])==19 and p['prior_counts']['converged']==52,
        eligibility_filtering_verified=p['scopes']['family_0.9']==['B','R1','HR','P90'],
        conventional_topsis_verified=tests['max_error']<=p['scalar_tolerance'] and 'test_reference' in reg['cases'],
        alternative_normalization_evaluated=sum(k.endswith('_minmax') for k in r)==25,
        entropy_implementation_verified='test_entropy' in reg['cases'] and r['unrestricted/entropy']['status']=='RANKED',
        critic_implementation_verified='test_critic' in reg['cases'] and r['unrestricted/critic']['status']=='RANKED',
        preference_profiles_verified=all(r['unrestricted/'+k]['status']=='RANKED' for k in p['profiles']),
        sensitivity_completed=read('global_weights')['unrestricted']['n']==100000 and len(read('local_weights'))==25,
        rank_reversal_assessed=len(read('rank_reversal'))==25,dominance_consistency_verified=tests['dominance_pairs']>0,
        explanation_generation_verified=all(LIMIT in z['explanation'] for z in r.values()),
        empty_feasible_sets_preserved=tests['empty']==6 and all(not z['preferred'] and not z['alternatives']
            for z in r.values() if z['status']=='NO_ELIGIBLE_ALTERNATIVE'),
        regression_accepted=reg['historical']==543 and reg['new']>0 and not any(reg[k] for k in ['failure','error','skipped','exit_code']),
        decision_interface_verified=consumer(engine,load(HAND),load(SCHEMA))==5)
    require(all(checks.values()),str([k for k,v in checks.items() if not v]))
    checks.update(implementation_complete=all(checks.values()),topsis_ranking_complete=tests['reconstructed']==154,
                  phase_9_6_engineering_ready=all(checks.values()) and tests['reconstructed']==154)
    for k in ('primary_reliability_feasibility_observed','scientific_process_model_validated',
              'industrial_recommendation_ready','environmental_impact_model_validated',
              'continuous_global_optimality_proven','full_optimization_complete'):
        require(not hist[k],'Historical restrictions')
        checks[k]=hist[k]
    checks['preference_weights_empirically_calibrated']=False
    return checks


def main():
    cli = parser()
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--expected-sha256')
    a = cli.parse_args()
    start = clock()
    print('1/4 Authenticating evidence',flush=True)
    engine = Engine(a.operating_mode,a.acknowledge_illustrative)
    if a.verify:
        verify(a.expected_sha256)
    else:
        require(not MAN.exists() and not a.expected_sha256,'Sealed. Use --verify')
        handoff(engine.p)
    pins = load(PRIOR/'artifact_fingerprints.json')
    require(len(pins)==186 and all(digest(ROOT/k)==v for k,v in pins.items()),'Historical changes')
    checks = gates(engine)
    if a.verify:
        require(read('readiness')==checks,'Readiness drift')
    else:
        save(OUT/'readiness.json',checks)
        report(engine.p)
        save(MAN,inventory())
    print('4/4','Verified' if a.verify else 'Sealed',len(load(MAN)),'0 failures',digest(MAN),
          'seconds',clock()-start,memory(),flush=True)


if __name__=='__main__':
    main()

