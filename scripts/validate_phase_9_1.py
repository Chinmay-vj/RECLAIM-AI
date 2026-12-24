"""Bounded review diagnostics only. Run regression_phase_9_1.py before acceptance."""
import argparse
from decimal import Decimal as D
import json
from hashlib import sha256
from time import perf_counter
import subprocess
import sys
from pathlib import Path
import numpy as np
import psutil
from jsonschema import Draft202012Validator
from run_optimization_baseline import DEMOS, Model, Decision, decision
from regression_phase_9_1 import OUT, ROOT, hashes
from phase8_paths import plot_python
from phase8_portable_pins import publication_pins
from validate_phase_8_3 import integrity
from reclaim_ai.optimization.baseline import authorize, require, METALS, ARCHIVE, CONFIG
from reclaim_ai.optimization.response_model import columns, COLUMNS, Comparison, EPS

START = perf_counter()
GROUPS = ('intensity','selectivity','residual','cost','burden')
FACTORS = (.8,.9,1,1.1,1.2)


def log(step,msg):
    print(f'[{step}/9] {msg} | {perf_counter()-START:.2f}s',flush=True)


def save(name,value):
    def encode(x):
        if isinstance(x,D):
            return str(x)
        return x.model_dump(mode='json')
    (OUT/(name+'.json')).write_text(json.dumps(value,default=encode,indent=2,allow_nan=False)+'\n',
                                   encoding='utf8')


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def audit():
    manifest = ARCHIVE.parent/'artifact_fingerprints.json'
    require(sha(manifest)=='d838cf7ca77c0dbd00b90bd7226e48fef2f92e121ed49fbfee84b7de41ad6c81',
            'Phase 8.3 manifest drift')
    pins = publication_pins(json.loads(manifest.read_bytes()))
    require(all(sha(ROOT/n)==h for n,h in pins.items()),'Phase 8.3 drift')
    return integrity() | dict(phase83_matched=len(pins),phase83_manifest=sha(manifest),
                              archived_handoff=sha(ARCHIVE),supersession='phase8_portable_pins.py',
                              method='Authenticated deterministic point only, no uncertainty replay')


def diagnostics(model):
    data,checks,errors = {},{},[]
    rows = []
    for name in ('intensity','copper','gold','silver','residual'):
        xs = [decision(i=v) if name=='intensity' else decision(r=v) if name=='residual'
              else decision(p=v,target=name.upper()) for v in np.linspace(0,1,101).tolist()]
        rows.extend(xs)
        states = [a.candidate for a in model.batch(xs)]
        a = np.array([columns(s) for s in states])
        errors.append(float(abs(a-model.numeric(xs)).max()))
        diff = np.diff(a[:,:3],axis=0)
        if name in ('intensity','residual'):
            require((diff>0).all() and (np.diff(diff,axis=0)<0).all(),'Curvature')
            require((np.diff(a[:,[11,13]],axis=0)>0).all(),'Effort burden')
        else:
            j = ('copper','gold','silver').index(name)
            require((diff[:,j]>0).all() and (np.delete(diff,j,axis=1)<0).all(),'Selectivity')
        checks[name] = dict(first_increment=diff[0].tolist(),last_increment=diff[-1].tolist(),
            max_abs_step=np.max(abs(diff),axis=0).tolist(),max_second_difference=
            np.max(np.diff(diff,axis=0),axis=0).tolist(),minima=a.min(axis=0).tolist(),
            maxima=a.max(axis=0).tolist())
        data[name] = a.tolist()
    save('response_analysis',dict(columns=COLUMNS,axis='0 to 1 inclusive by .01, other controls centered',
        diagnostics=checks,values=data))
    interactions = [decision(i,p,r,target) for target in ('GOLD','SILVER','COPPER')
                    for i,p,r in [(0,0,1),(0,1,0),(1,0,0),(1,1,1),(.2,.8,.6)]]
    sample = model.batch(interactions)
    errors.append(float(abs(model.numeric(interactions)-[columns(x.candidate) for x in sample]).max()))
    # Small display mesh with no search, selection, or ranking.
    axis = np.linspace(0,1,11).tolist()
    mesh = [decision(i=i,r=r) for r in axis for i in axis]
    grid = np.array([float(x.candidate.total_recovered_g) for x in model.batch(mesh)]).reshape(11,11)
    require((np.diff(np.diff(grid,axis=0),axis=1)<0).all(),'Residual interaction')
    save('variable_interaction_analysis',dict(rows=axis,columns=axis,unit='tracked g',
        row_control='reprocessing',column_control='intensity',balanced=grid.tolist(),
        mixed_difference='negative throughout, less inventory remains at higher intensity',
        mixed_cases=[dict(input=x.candidate.decision,outputs=columns(x.candidate)) for x in sample]))
    all_values = np.vstack(list(data.values()))
    a,b,c,d = [x.candidate for x in model.batch([decision(.75),DEMOS['gold'],decision(.65),decision(r=.2)])]
    require(a.resource_index==b.resource_index and a.expenditure_eur==b.expenditure_eur
            and c.resource_index==d.resource_index and c.expenditure_eur!=d.expenditure_eur,'Proxy test')
    save('objective_dependency_analysis',dict(columns=COLUMNS,
        descriptive_pearson_505_pooled=np.corrcoef(all_values.T).tolist(),
        cost_burden_r=float(np.corrcoef(all_values[:,11],all_values[:,13])[0,1]),
        same_burden_different_cost=[columns(c),columns(d)],same_cost_and_burden=[columns(a),columns(b)],
        identities=['Payable = 0.95 gross','Profit = payable minus expenditure',
                    'Tracked residual = fixed tracked inventory minus recovered mass'],
        caution='Repeated centers and equal sweep weights. Correlation is descriptive only.'))
    save('numerical_precision_validation',dict(decimal_precision=40,balance_atol=EPS,
         float64_atol=1e-10,max_abs_error=max(errors),columns=COLUMNS,checked=520))
    return rows


def sensitivity(model):
    results = {}
    for name in ('gold','balanced','high','low','reprocess'):
        groups = {}
        for group in GROUPS:
            values = [model.evaluate(DEMOS[name],group=group,factor=f) for f in FACTORS]
            delta = [float(v.changes['profit_eur'].absolute) for v in values]
            groups[group] = dict(profit_delta_eur=delta,sign_reversal=min(delta)<0<max(delta),
                                 values=[columns(v.candidate) for v in values])
        results[name] = groups
    reversals = [name+'/'+g for name in results for g,row in results[name].items() if row['sign_reversal']]
    save('assumption_sensitivity',dict(factors=FACTORS,columns=COLUMNS,cases=results,
                                       profit_sign_reversals=reversals))
    return reversals


def performance(model,rows,init):
    timings = dict(initialization_including_load_s=init,point_loading_s=model.load_seconds,
                   size=len(rows),test_seconds=json.loads((OUT/'regression_results.json').read_bytes())['seconds'])
    for name,call in [('scalar',lambda:[model.evaluate(x) for x in rows]),
                      ('full_batch',lambda:model.batch(rows)),('numeric_batch',lambda:model.numeric(rows))]:
        start = perf_counter()
        call()
        elapsed = perf_counter()-start
        timings[name] = dict(seconds=elapsed,per_second=len(rows)/elapsed,seconds_per_row=elapsed/len(rows))
    return timings

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--operating-mode',default='SCIENTIFIC')
    parser.add_argument('--acknowledge-illustrative',action='store_true')
    args = parser.parse_args()
    authorize(**vars(args))
    OUT.mkdir(exist_ok=True,parents=True)
    log(1,'Historical dependency verification')
    history = audit()
    save('historical_dependency_audit',history)
    log(2,'Authenticated deterministic point')
    t = perf_counter()
    model = Model(**vars(args))
    init = perf_counter()-t
    a,b = model.source,model.reference()
    save('baseline_reference',dict(state=b,valuation=a.valuation,commercial=a.commercial,
                                   provenance=model.evaluate(decision()).provenance,
                                   independent_study_context=a.study_benchmarks))
    deviations = {k:abs(getattr(b,k)-v) for k,v in dict(gross_eur=a.valuation.total,
        payable_eur=a.finance.revenue,expenditure_eur=a.finance.costs,profit_eur=a.finance.profit,
        margin_percent=a.finance.margin_percent,total_recovered_g=a.tracked_totals_g['recovered_g'],
        total_unrecovered_g=a.tracked_totals_g['unrecovered_g'],resource_index=D(100)).items()}
    for m in METALS:
        for k in ('recovered_g','unrecovered_g','contained_g'):
            deviations[k+'.'+m] = abs(getattr(b,k)[m]-getattr(a.materials[m],k))
        deviations['recovery.'+m] = abs(b.recovery[m]-a.materials[m].model_efficiency)
    require(max(deviations.values())<=EPS,'Reference mismatch')
    save('baseline_reproduction',dict(absolute_deviation=deviations,maximum=max(deviations.values()),tolerance=EPS))
    log(3,'Decision and assumption registries')
    save('decision_variable_registry',dict(reference=decision(),bounds=[0,1],mass_range_g=[100,2000],
        targets=['BALANCED','COPPER','GOLD','SILVER'],balanced_priority=.5,scope='Same memory PCB composition'))
    save('decision_space_schema',Decision.model_json_schema())
    save('response_coefficient_registry',model._registry)
    save('response_model_schema',model._registry.model_json_schema())
    save('assumption_register',dict(inherited=a.assumptions,limitations=a.limitations,
        historical='2023 EUR/kg quotations',composition='Conditional population transfer',
        illustrative='Single selection plus hypothetical refined output, costs and payability',
        uncertainty='Historical synthetic distributions inactive',environment='Separate mechanical study only',
        new='ILLUSTRATIVE_SYNTHETIC_RESPONSE',coefficients=list(model._registry.coefficients)))
    log(4,'Rejections and typed comparisons')
    rejected = {}
    for label,call in [('scientific',lambda:Model()),('no_ack',lambda:Model('REVIEW')),
                       ('invalid',lambda:decision(i=2)),('balanced',lambda:decision(p=.9))]:
        try:
            call()
        except ValueError as e:
            rejected[label] = str(e)
    require(len(rejected)==4,'Guard failure')
    log(5,'Demonstrations and scaling')
    cases = dict(zip(DEMOS,model.batch(DEMOS.values())))
    save('demonstration_scenarios',dict(inputs=DEMOS,rejections=rejected))
    save('baseline_comparison',cases)
    scales = {}
    for g in (100,500,1000,2000):
        s = model.reference(g)
        require(s.resource_index==100 and s.recovery==b.recovery and all(
            abs(getattr(s,k)-getattr(b,k)*g/1000)<=EPS for k in
            ('total_recovered_g','total_unrecovered_g','uncharacterized_g','gross_eur',
             'payable_eur','expenditure_eur','profit_eur')),'Scaling drift')
        scales[g] = columns(s)
    log(6,'Five 101-point sweeps and interaction diagnostics')
    rows = diagnostics(model)
    save('physical_validation',dict(scaling=scales,columns=COLUMNS,atol=EPS,
        checks='All Decimal states checked per metal, residual-only increment, tracked and whole feed, cost and revenue identities',
        failed=0,uncharacterized_is_waste=False))
    save('mathematical_validation',dict(monotone_intensity=True,monotone_residual=True,
        decreasing_increments=True,opposing_selectivity=True,finite=True,balanced_priority_fixed=True,
        baseline_index=b.resource_index,details='response_analysis.json'))
    log(7,'125 one-group perturbations')
    reversals = sensitivity(model)
    log(8,'Verifying combined regression receipt and measuring performance')
    tests = json.loads((OUT/'regression_results.json').read_bytes())
    require(tests['hashes']==hashes() and tests['exit_code']==0 and tests['passed']==sum(tests['counts'].values())
        and min(tests['counts'].values())>0 and not any(tests[n] for n in ('error','failure','skipped')),
        'Fresh passing combined regression required')
    perf = performance(model,rows,init)
    log(9,'Figures, interface and acceptance')
    schema = Comparison.model_json_schema(mode='serialization')
    validator = Draft202012Validator(schema)
    for v in cases.values():
        validator.validate(v.model_dump(mode='json'))
    save('phase_9_2_interface_schema',schema)
    save('phase_9_2_handoff',cases['baseline'])
    subprocess.run([plot_python(),'-u',str(ROOT/'scripts/plot_phase_9_1.py'),
                    '--operating-mode','REVIEW','--acknowledge-illustrative'],check=True,cwd=ROOT)
    require(len(list((OUT/'figures').glob('*.svg')))==len(list((OUT/'figures').glob('*.png')))==10,
            'Incomplete plots')
    require(audit()==history,'Historical drift')
    mem = psutil.Process().memory_info()
    perf.update(validation_through_figures_s=perf_counter()-START,
                validator_peak_working_set_bytes=getattr(mem,'peak_wset',None))
    save('performance_metrics',perf)
    ready = dict(phase_9_1_implementation_complete=True,historical_baseline_reproduced=True,
       illustrative_response_model_ready=True,phase_9_2_engineering_ready=True,
       scientific_process_model_validated=False,environmental_impact_model_validated=False,
       industrial_recommendation_ready=False,full_optimization_complete=False)
    for n in ('report','mathematical_formulation','scientific_limitations','resource_proxy_definition',
              'demonstration_guide','phase_9_2_developer_contract'):
        require((OUT/(n+'.md')).stat().st_size>100,'Missing documentation')
    save('readiness',ready)
    files = [p for p in OUT.rglob('*') if p.is_file() and p.name!='artifact_fingerprints.json']
    files += [Path(__file__).resolve(),ROOT/'scripts/plot_phase_9_1.py',ARCHIVE,ARCHIVE.parent/'artifact_fingerprints.json']
    save('artifact_fingerprints',hashes()|{p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)})
    print('Complete |',tests['passed'],'passed | profit sign reversals',reversals,flush=True)


if __name__=='__main__':
    main()
