"""Check the release and restrict downstream use to authenticated evidence."""
from .evidence import *
from ..robust94.release import verify as verify_b
import jsonschema
import xml.etree.ElementTree as ET
from scipy.stats import beta

MAN = OUT/'artifact_fingerprints.json'
HAND = OUT/'phase_9_5_handoff.json'
SCHEMA = OUT/'phase_9_5_interface_schema.json'


def inventory():
    files = [CFG,ROOT/'scripts/run_finalist_validation.py',ROOT/'tests/test_validation94.py',
             *(ROOT/'scripts').glob('*_phase_9_4c.py'),*HERE.glob('*.py')]
    files += [f for f in OUT.rglob('*') if f.is_file() and f!=MAN]
    require(not any('.tmp' in f.name for f in files),'Incomplete write')
    return {f.relative_to(ROOT).as_posix():digest(f) for f in sorted(files)}


def verify(expected):
    require(expected and digest(MAN)==expected.lower(),'External SHA256 mismatch')
    require(inventory()==load(MAN),'Inventory drift')


def consumer(r,p,h,schema):
    guard(r)
    jsonschema.validate(h,schema)
    require(h['protocol']==digest(PROTOCOL) and h['matrix']==digest(OUT/'decision_evidence_matrix.csv'),'Handoff mismatch')
    rows = get('evidence')
    require(len(rows)==len(p['ids'])==19 and h['evidence']==rows,'Matrix identity')
    with (OUT/'decision_evidence_matrix.csv').open(encoding='utf8',newline='') as f:
        records = list(csv.DictReader(f))
    require(len(records)==19,'CSV length')
    for v,rec in zip(rows,records):
        a = v['label']
        c = candidate(r,v['target'],v['controls'])
        require(c.label==p['ids'][a]==v['id'] and c.record()['id']==v['record'] and
                all(v[k]==x for k,x in p['candidates'][c.label].items()),'Reconstruction')
        require(all(rec[k]==(json.dumps(x) if isinstance(x,(dict,list)) or x is None else str(x))
                    for k,x in v.items()),'CSV drift')
        require(h['masks'][a]==v['eligibility']==eligibility(get('validation_results')[a]),'Mask drift')
    return len(records)


def check_probability(z,m):
    k,n = z['k'],z['n']
    for mode,t in [('ci',.025),('one',.05),('simultaneous',.025/m)]:
        lo,hi = z[mode]
        require(lo<=k/n<=hi and abs(hi-(beta.isf(t,k+1,n-k) if k<n else 1))<1e-10 and
                abs(lo-(beta.ppf(t,k,n-k+1) if k else 0))<1e-10,'CP reference')


def audit(r,p):
    verify_b(B,PIN_B)
    print('2/4 Checking source, scenarios and 91 numerical receipts',flush=True)
    blocks,data,models,boot = receipts(r,p)
    main = blocks['primary']
    final = get('validation_results')
    masks = get('candidate_eligibility')
    gold = sum(v['gold'] for v in final.values())
    passes = 0
    for name,results in blocks.items():
        for a,z in results.items():
            require(z['precision']==monitor(a,z['rows'],p),'Precision drift')
            require(z['id']==p['ids'][a] and max(z['errors'].values())<=p['tol'],'Physical verification')
            if name=='extension':
                require(z['rows'][:-1]==main[a]['rows'],'Prefix mismatch')
            for row in z['rows']:
                if row.get('joint'):
                    check_probability(row['joint'],gold)
                for v in row.get('marginals',{}).values():
                    check_probability(v,1)
                if row.get('negative'):
                    check_probability(row['negative'],1)
            if name!='primary':
                continue
            x = data[a]['operating_profit']
            require(z['rows'][-1]==final[a] and masks[a]==eligibility(final[a]),'Output mapping')
            require([v['n'] for v in z['rows']]==p['checkpoints'],'Missing prefix')
            for row in z['rows']:
                y = x[:row['n']]
                require(abs(y.mean()-row['metrics']['operating_profit']['mean'])<=p['tol'] and
                        all(abs(cvar(y,t)-row['risk'][str(t)]['value'])<=p['tol'] for t in p['tails']),'Summary drift')
            if final[a]['gold']:
                q = z['failure']
                require(len(q['counts'])==16 and sum(q['counts'])==p['primary'] and
                        q['counts'][0]==final[a]['joint']['k']==int(data[a]['feasible'].sum()),'Patterns')
                require(all(abs(v['without']-final[a]['joint']['p']-v['exclusive'])<=1e-12 for v in q['rules'].values()),'Omission')
            passes += 1
    require(get('sensitivity')==published_models(models) and len(boot['values'])==p['replicates'],'Diagnostics')
    reg = get('regression')
    require(all(digest(ROOT/k)==v for k,v in reg['sources'].items()),'Regression drift')
    files = list((OUT/'figures').glob('*.png'))
    require(len(files)==12 and all(ET.parse(x.with_suffix('.svg')).getroot().tag.endswith('svg') for x in files),'Figures')
    print('3/4 Checking comparisons, precision gates and handoff restrictions',flush=True)
    run = get('primary_run')
    require(digest(OUT/'superseded_receipts.json.gz')==run['superseded'],'Correction audit')
    primary = {a:z['precision'] for a,z in main.items()}
    require(run['triggers']==triggers({a:v['rows'] for a,v in main.items()},primary),'Expansion decision')
    require(all(get('convergence_analysis')[k]=={a:v['precision'] for a,v in g.items()} for k,g in blocks.items()),'Diagnostics drift')
    require(json.loads(json.dumps(compare(p,data,boot)[0],default=default))==get('paired_comparisons'),'Comparison drift')
    gates = dict(historical_integrity=p['prior']==PIN_B,frozen_finalists_authenticated=set(main)==set(p['ids']),
        independent_stream_separation_verified=p['seed']!=p['upstream']['seed'] and
            get('scenario_manifest')['primary']['meta']['content']!=p['upstream']['content'],
        independent_validation_campaign_executed=run['primary_rows']==3800000,
        all_19_finalists_evaluated=passes==19,physical_validity_verified=max(get('numerical_residuals').values())<=p['tol'],
        economic_accounting_verified=get('numerical_residuals')['profit_error']<=p['tol'],
        cvar_verified=all(len(v['risk'])==3 for v in final.values()),reliability_analysis_completed=len(get('joint_reliability'))==gold,
        constraint_decomposition_completed=len(get('constraint_bottlenecks'))==gold,
        statistical_precision_assessed=sum(map(len,primary.values()))==52,
        multiple_comparisons_assessed=sum('holm' in x for x in get('paired_comparisons').values())==6,
        sensitivity_assessed=len(models)==50 and all(len(v['rows'])==19 for v in models.values()),
        checkpoint_continuation_verified=run['synthetic_resume'] and 'test_resume_bootstrap' in reg['cases'],
        regression_accepted=reg['historical']==524 and reg['new']>0 and not any(reg[k] for k in ['exit_code','failure','error','skipped']),
        decision_evidence_matrix_verified=consumer(r,p,load(HAND),load(SCHEMA))==19)
    require(all(gates.values()),str([k for k,v in gates.items() if not v]))
    gates.update(implementation_complete=all(gates.values()),phase_9_5_engineering_ready=all(gates.values()),
        convergence_established=not failures(primary) and not run['diagnostic_failures'],
        candidate_i_validation_convergence=all(v['passed'] for v in primary['I'].values()),
        primary_reliability_feasibility_observed=any(v['empirical_0.95'] for v in masks.values()),
        confirmatory_reliability_supported_95=any(v['family_0.95'] for v in masks.values()),
        confirmatory_reliability_status='all GOLD upper bounds below 95%' if all(
            v['joint']['simultaneous'][1]<.95 for v in final.values() if v['gold']) else 'see individual intervals')
    gates.update(dict.fromkeys(('topsis_ranking_complete scientific_process_model_validated environmental_impact_model_validated '
            'industrial_recommendation_ready continuous_global_optimality_proven full_optimization_complete').split(),False))
    return gates

