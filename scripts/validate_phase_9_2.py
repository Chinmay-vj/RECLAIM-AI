"""Reproducible deterministic diagnostics and acceptance checks. No candidate search."""
import argparse
import json
import sys
import subprocess
from hashlib import sha256
from time import perf_counter
import xml.etree.ElementTree as ET
import numpy as np
import psutil
from scipy.stats import rankdata
from jsonschema import Draft202012Validator
from run_optimization_objectives import ROOT, Context, DEMOS, demo, Limit, Spec, MODES, TARGET_OPTIONS
from regression_phase_9_2 import OUT, sources
from phase8_paths import plot_python
from phase8_portable_pins import publication_pins
from reclaim_ai.optimization.problem import PIN, verify_checkpoint, PhysicalError
from reclaim_ai.optimization.baseline import require
from reclaim_ai.optimization.objectives import (ACTIVE, PROFIT, BALANCE, SELECTED, BURDEN,
                                                CLASS, _normalize)
from reclaim_ai.optimization.constraints import _residuals
from reclaim_ai.optimization.handoff import handoff, Handoff
from reclaim_ai.optimization.response_model import columns

START = perf_counter()
PREV = ROOT/'reports/phase_9_1'
ARCHIVE = ROOT/'reports/phase_8_3/artifact_fingerprints.json'


def phase8():
    expected = read(PREV/'historical_dependency_audit.json')['phase83_manifest']
    require(sha256(ARCHIVE.read_bytes()).hexdigest()==expected,'Phase 8.3 manifest drift')
    pins = publication_pins(read(ARCHIVE))
    for name,digest in pins.items():
        require(sha256((ROOT/name).read_bytes()).hexdigest()==digest,'Phase 8 drift '+name)
    return pins


def log(n,text):
    print(f'[{n:02}/12] {text} | {perf_counter()-START:.2f}s',flush=True)


def save(name,data):
    (OUT/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False,
        default=lambda x:x.model_dump(mode='json'))+'\n',encoding='utf8')


def read(path):
    return json.loads(path.read_bytes())


def make(ctx,target='GOLD',mass=1000,**limits):
    return ctx.problem(Spec(mode='CUSTOM',target=target,mass_g=mass,
        objectives=tuple(n for n in ACTIVE if n!=SELECTED or target!='BALANCED'),
        limits=tuple(Limit(id=k,threshold=v) for k,v in limits.items())))


def guards(ctx,p):
    failures = {}
    actions = dict(scientific=lambda:Context(),ack=lambda:Context('REVIEW'),
        duplicate=lambda:Spec(mode='CUSTOM',objectives=(PROFIT,PROFIT)),
        environmental=lambda:Spec(mode='CUSTOM',objectives=('route_carbon',)),
        robust=lambda:Spec(mode='CUSTOM',objectives=('expected_operating_profit',)),
        invalid_recovery=lambda:make(ctx,min_cu_recovery=1.2),
        invalid_decision=lambda:p.evaluate_candidate([1.1,.5,0]),
        invalid_physical=lambda:p._metrics(np.array([p.center]),np.zeros((1,14))),
        mathematical=lambda:p._metrics(np.array([p.center]),np.full((1,14),np.inf)))
    for key,action in actions.items():
        try:
            action()
        except (ValueError,PermissionError,ArithmeticError) as e:
            failures[key] = dict(kind=type(e).__name__,reason=str(e).splitlines()[0])
        else:
            raise AssertionError(key)
    require(failures['invalid_physical']['kind']=='PhysicalError','Physical guard')
    return failures


def precision(ctx):
    errors = dict(original=0.,F=0.,normalized=0.,G=0.,CV=0.)
    partition = {k:0. for k in errors}
    scaling,neutral = {},{}
    tested = 0
    for mass in (100,500,1000,2000):
        for target in TARGET_OPTIONS:
            p = make(ctx,target,mass,max_expenditure_per_kg=25,min_profit_per_kg=23,
                     min_balanced_recovery=.85,max_resource_burden=110)
            rows = [p.center,(0,0,0),(1,1,1),(.7,.8,.2),(.25,.5,.1),(.5,1,0)]
            if not p.target:
                rows = [p.center,(0,0),(1,1),(.7,.2),(.25,.1),(.5,1)]
            a = p.evaluate_batch(rows)
            for chunk in (1,2,5):
                b = p.evaluate_batch(rows[::-1],chunk)
                for key in errors:
                    partition[key] = max(partition[key],float(abs(getattr(a,key)-getattr(b,key)[::-1]).max()))
                require(np.array_equal(a.feasible,b.feasible[::-1]),'Partition mask drift')
            for j,row in enumerate(rows):
                s = p.evaluate_candidate(row)
                info = s['feasibility']
                s['CV'] = info['aggregate']
                s['G'] = [v['signed'] for v in info['constraints'].values()]
                require(info['feasible']==a.feasible[j],'Feasibility mismatch')
                for key in errors:
                    errors[key] = max(errors[key],float(np.max(np.abs(getattr(a,key)[j]-s[key]))))
                tested += 1
            scaling[mass] = p.baseline['profit_per_kg']
            if mass==1000:
                neutral[target] = [p.baseline[n] for n in (PROFIT,BALANCE,BURDEN,'Cu','Au','Ag')]
    require(len(set(map(tuple,neutral.values())))==1,'Neutral priority')
    require(max(*errors.values(),*partition.values())<=1e-10,'Numerical drift')
    save('target_semantics_validation',dict(neutral=neutral,columns=[PROFIT,BALANCE,BURDEN,'Cu','Au','Ag'],
        diagnostic='Identical physics, retain distinct selected recovery semantics'))
    save('numerical_precision_validation',dict(rows=tested,absolute_tolerance=1e-10,scalar_batch=errors,
        reverse_and_chunks_1_2_5=partition,profit_per_kg=scaling))
    return errors


def dependency(ctx):
    keys = [PROFIT,'expenditure','gross','payable','Cu','Au','Ag',BALANCE,'tracked','loss',BURDEN]
    def corr(x):
        constant = np.ptp(x,axis=0)==0
        def matrix(y):
            with np.errstate(invalid='ignore',divide='ignore'):
                c = np.corrcoef(y.T)
            c[constant,:] = c[:,constant] = np.nan
            return [[float(v) if np.isfinite(v) else None for v in row] for row in c]
        return dict(n=len(x),constant=[k for k,c in zip(keys,constant) if c],
                    pearson=matrix(x),spearman=matrix(rankdata(x,axis=0)))
    groups,records = {},[]
    for target in TARGET_OPTIONS:
        p = make(ctx,target,max_expenditure_eur=25,min_profit_eur=23,max_resource_burden=110,
                 min_cu_recovery=.9,min_au_recovery=.85,min_ag_recovery=.8)
        group = []
        for label,i,t,r in [('ref',.5,.5,0),('low',0,.5,0),('high',1,.5,0),('repeat',.5,.5,1),
                             ('mixed',.7,.5,.2),('priority',.5,1,0),('reverse',.5,0,0),('full',1,1,1)]:
            if not p.target and t!=.5:
                continue
            s = p.evaluate_candidate([i,t,r] if p.target else [i,r])
            m = s['metrics']
            group.append([m[k] for k in keys])
            records.append(dict(label=target.title()+' '+label,x=[i,t,r],metrics=m,
                                feasibility=s['feasibility'],normalized=s['normalized']))
        groups[target] = corr(np.array(group))
    values = np.array([[s['metrics'][k] for k in keys] for s in records])
    require(np.allclose(values[:,2]*.95,values[:,3],rtol=0,atol=1e-10) and
            np.allclose(values[:,8]+values[:,9],172.129,rtol=0,atol=1e-10),'Dependency check')
    save('objective_dependency_analysis',dict(columns=keys,groups=groups,pooled=corr(values),
        duplicate_count=len(values)-len(np.unique(values,axis=0)),records=records,
        scope='Repeated physical outcomes retained. Selected-metal scores excluded from pooling.'))
    save('objective_redundancy_analysis',dict(dependent=['payable = .95 gross','tracked + loss = 172.129 g',
        'profit = payable - expenditure'],diagnostic_only=['arithmetic','minimum','tracked','loss','gross','payable'],
        budget='expenditure',prior_cost_burden_r=read(PREV/'objective_dependency_analysis.json')['cost_burden_r'],
        baseline_copper_mass_share=153.9/values[0,8],baseline_gold_value_share=.82195*58251.97/1000/values[0,2],
        conflict='Maximum intensity increases recovery and lowers profit relative to reference'))
    return records


def benchmark(p):
    def timed(call,reps=1):
        t = perf_counter()
        for _ in range(reps):
            call()
        return (perf_counter()-t)/reps
    timings = []
    template = np.array([p.center,[.7,.8,.2],[0,0,0],[1,1,1],[.25,.25,.1]])
    for n in (1,100,1000,10000,100000):
        x = np.resize(template,(n,3))
        reps = 10 if n<=100 else 1
        def previous():
            for start in range(0,n,4096):
                p._model.numeric([p._decision(r) for r in x[start:start+4096]])
        old = timed(previous,reps)
        current = timed(lambda:p.evaluate_batch(x),reps)
        timings.append(dict(n=n,kernel_with_identical_input_conversion_s=old,full_s=current,
                            phase91_per_s=n/old,phase92_per_s=n/current))
        print(f'  measured {n:,} rows in {current:.5f}s',flush=True)
    x = x[:10000]
    a = p._model.numeric([p._decision(r) for r in x])
    m = p._metrics(x,a)
    def objectives():
        raw = np.column_stack([m[n] for n in p.names])
        return raw,raw*p._sign
    def normalize():
        return np.column_stack([_normalize(m[n],*p.registry[n].bounds,s==-1)
                                for n,s in zip(p.names,p._sign)])
    decisions = [p._decision(row) for row in x]
    return dict(batches=timings,scenario='Repeated five bounded rows, no scoring for selection',
        scalar_s=timed(lambda:p.evaluate_candidate(p.center),100),
        kernel_prebuilt_10000_s=timed(lambda:p._model.numeric(decisions)),
        metrics_and_validation_10000_s=timed(lambda:p._metrics(x,a),20),
        objective_extraction_and_direction_10000_s=timed(objectives,20),
        normalization_10000_s=timed(normalize,20),
        constraints_10000_s=timed(lambda:_residuals(m,p.active,len(x)),20),
        direction_and_normalization_10000_s=timed(lambda:p._scores(m),20),
        unchunked_10000_s=timed(lambda:p.evaluate_batch(x,10000)),
        chunk_size=4096,objectives=p.names,limits=[r.id for r in p.active])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--operating-mode',default='SCIENTIFIC')
    parser.add_argument('--acknowledge-illustrative',action='store_true')
    args = parser.parse_args()
    log(1,'Historical dependency verification')
    start = perf_counter()
    ctx = Context(**vars(args))
    setup = perf_counter()-start
    pins = phase8()
    OUT.mkdir(exist_ok=True,parents=True)
    log(2,'Reference baseline replay')
    p = make(ctx,min_profit_eur=23,max_resource_burden=110,min_au_recovery=.85,max_expenditure_eur=25)
    prev = read(PREV/'phase_9_2_handoff.json')
    reference = make(ctx,'BALANCED').reference()
    require(reference['comparison']==prev,'Archived reference mismatch')
    save('baseline_reproduction',dict(metrics=reference['metrics'],exact_phase91_comparison=True,
        maximum_phase91_deviation=0,phase8_precision=read(PREV/'baseline_reproduction.json')['maximum']))
    save('assumption_register',dict(classification=CLASS,coefficients=prev['assumptions'],
        preference='equal metal geometric mean',thresholds='illustrative diagnostic settings only',
        source=prev['provenance'],uncertainty='disabled',scientific_eligible=False))
    log(3,'Objective registry')
    save('objective_registry',dict(version=p.spec.version,feed_g=1000,entries=dict(p.registry)))
    log(4,'Constraint registry')
    save('constraint_registry',dict(version=p.spec.version,example=p.rules,mandatory=[
        'authorization','fixed context and provenance','bounds, finite controls and valid target',
        'nonnegative metal inventories, fractions and charges','individual, tracked and whole-feed balances',
        'unchanged uncharacterized mass','residual-only recovery','EUR, kg and historical financial identities'],
        failure_policy='Reject invalid inputs or outputs without returning fitness. See constraint_formulation.md'))
    log(5,'Mode and target metadata')
    save('optimization_modes',dict(MODES))
    save('decision_space_metadata',{t:make(ctx,t).metadata() for t in TARGET_OPTIONS})
    save('optimization_problem_schema',Spec.model_json_schema())
    log(6,'Stable normalization and vector checks')
    precision_report = OUT/'numerical_precision_validation.json'
    errors = precision(ctx)
    check = read(precision_report)
    save('scalar_batch_equivalence',dict(rows=check['rows'],max_absolute=errors,
         tolerance=check['absolute_tolerance'],feasible_masks_equal=True))
    save('batch_partition_validation',dict(rows=check['rows'],reverse_order=True,chunks=[1,2,5],
         max_absolute=check['reverse_and_chunks_1_2_5'],feasible_masks_equal=True))
    fixture_payable = np.array([5.,10.,15.])
    v = fixture_payable-10.
    raw,directed,_ = p._scores({n:v if n==PROFIT else np.full(3,p.baseline[n]) for n in p.names})
    require(np.array_equal(raw[:,0],v) and np.array_equal(directed[:,0],-v),'Signed profit fixture')
    fixture = _normalize(v,-3.,3.,True)
    require((np.diff(fixture)<0).all() and fixture[0]>1 and fixture[-1]<0,'Ordering or clipping')
    save('normalization_validation',dict(bounds={n:p.registry[n].bounds for n in ACTIVE},
        isolated_payable_eur=fixture_payable.tolist(),isolated_cost_eur=10,
        isolated_profit_fixture=v.tolist(),isolated_bounds=[-3,3],normalized=fixture.tolist(),
        scope='Signed arithmetic fixture only. No change to authorized process economics.',batch_error=errors))
    log(7,'Named diagnostics and negative controls')
    demos = {n:demo(ctx,n) for n in DEMOS}
    rejected = guards(ctx,p)
    save('diagnostic_scenarios',dict(classification='Illustrative test limits',cases=demos,rejections=rejected))
    save('physical_validation',dict(valid=[n for n,s in demos.items() if s['feasibility']['physical_valid']],
         rejected={k:rejected[k] for k in ('invalid_decision','invalid_physical','mathematical')},
         checks='constraint_registry.json mandatory checks, before optional limits'))
    violations = {}
    for name,s in demos.items():
        info = s['feasibility']
        groups = {}
        for r in s['metadata']['constraints']:
            v = info['constraints'][r['id']]
            value = max(0,v['signed']-r['tolerance'])/r['scale']
            require(value==v['normalized'],'Violation mismatch')
            groups[r['group']] = max(groups.get(r['group'],0),value)
        require(sum(groups.values())==info['aggregate'] and info['feasible']==(info['aggregate']==0),name)
        violations[name] = dict(group_maxima=groups,CV=info['aggregate'],failures=info['failures'],
            proofs=s['metadata']['proofs'],reference_feasible=s['reference_feasibility']['feasible'])
    save('constraint_violation_analysis',violations)
    save('baseline_comparison',{n:s['changes'] for n,s in demos.items()})
    log(8,'Feasibility and objective dependencies')
    records = dependency(ctx)
    samples = {label:make(ctx,min_profit_eur=threshold).assess_sample(rows) for label,threshold,rows in
        [('proven',50,[p.center]),('limited',24,[p.center]),('known',24,[[.7,.5,.2]])]}
    require([s['status'] for s in samples.values()]==['PROVEN_INFEASIBLE','NO_FEASIBLE_IN_SAMPLE','KNOWN_FEASIBLE'],
            'Static or sampled feasibility')
    for key,limit,x in [('proven',50,p.center),('limited',24,p.center),('known',24,[.7,.5,.2])]:
        samples[key].update(target='GOLD',min_profit_eur=limit,x=x)
    save('feasibility_analysis',dict(samples=samples,diagnostic_count=len(records),
         feasible=sum(s['feasibility']['feasible'] for s in records),diagnostics='objective_dependency_analysis.json',
         examples={n:v['feasibility'] for n,v in demos.items()}))
    save('mathematical_validation',dict(means=dict(zip(('geometric','arithmetic','minimum'),
        p.recovery_means([p.baseline[m] for m in ('Cu','Au','Ag')]))),checked_mass_g=[100,500,1000,2000],
        physical='Every reported candidate checked by Phase 9.1 Decimal and independent numerical accounting',
        invalid_outputs='See rejection records in diagnostic_scenarios.json',precision=errors))
    log(9,'Bounded throughput checks')
    perf = benchmark(p)
    log(10,'Combined regression receipt verification')
    receipt = read(OUT/'regression_results.json')
    require(receipt['sources']==sources() and receipt['historical']==306 and receipt['new']>0 and
            not any(receipt[n] for n in ('failure','error','skipped','exit_code')),'Stale or failed regression')
    perf.update(context_including_integrity_s=setup,objective_registry_s=p.objective_seconds,
        constraint_registry_s=p.constraint_seconds,regression_s=receipt['seconds'])
    save('performance_metrics',perf)
    log(11,'Rendering illustrative figures')
    t = perf_counter()
    subprocess.run([plot_python(),'-u',str(ROOT/'scripts/plot_phase_9_2.py'),'--operating-mode','REVIEW',
                    '--acknowledge-illustrative'],check=True,cwd=ROOT)
    perf.update(plotting_s=perf_counter()-t)
    figs = OUT/'figures'
    require(len(list(figs.glob('*.png')))==len(list(figs.glob('*.svg')))==12,'Missing figures')
    for f in figs.glob('*.svg'):
        ET.parse(f)
    log(12,'Contract validation and final integrity')
    result = handoff(p)
    schema = Handoff.model_json_schema(mode='serialization')
    Draft202012Validator(schema).validate(result.model_dump(mode='json'))
    Draft202012Validator(read(OUT/'optimization_problem_schema.json')).validate(p.spec.model_dump(mode='json'))
    replay = Handoff.model_validate_json(result.model_dump_json())
    require(handoff(ctx.problem(replay.spec))==result,'Handoff replay mismatch')
    require(phase8()==pins,'Dependency drift')
    save('phase_9_3_interface_schema',schema)
    save('phase_9_3_handoff',result)
    save('historical_dependency_audit',dict(phase91_manifest_sha256=PIN,matched=verify_checkpoint(),
        phase83_matched=len(pins),handoff_sha256=prev['provenance']['handoff_sha256'],
        verification='Original Phase 9.1 pins before and after. Unchanged approved portable Phase 8 dependencies.',
        point=prev['provenance']['point'],historical_replay=False))
    for name in ('report','objective_definitions','constraint_formulation','normalization_definition',
                 'scientific_limitations','demonstration_guide','phase_9_3_developer_contract'):
        require((OUT/(name+'.md')).stat().st_size>100,'Missing documentation '+name)
    perf.update(validation_through_handoff_s=perf_counter()-START,
                validator_peak_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None))
    save('performance_metrics',perf)
    flags = dict.fromkeys(('phase_9_2_implementation_complete phase_9_1_integrity_preserved '
        'historical_baseline_reproduced objective_engine_ready constraint_engine_ready optimization_modes_ready '
        'normalization_ready feasibility_engine_ready vectorized_problem_interface_ready phase_9_3_engineering_ready '
        'illustrative_optimization_problem_ready').split(),True)
    flags.update(dict.fromkeys(('scientific_process_model_validated environmental_impact_model_validated '
        'industrial_recommendation_ready optimization_algorithms_executed uncertainty_aware_optimization_complete '
        'full_optimization_complete').split(),False))
    save('readiness',flags)
    files = [f for f in OUT.rglob('*') if f.is_file() and f.name!='artifact_fingerprints.json']
    files += [PREV/'artifact_fingerprints.json',ARCHIVE,ROOT/'scripts/phase8_portable_pins.py',
              ROOT/'scripts/phase8_paths.py',*ROOT.glob('scripts/*_phase_9_2.py')]
    save('artifact_fingerprints',pins|sources()|{f.relative_to(ROOT).as_posix():sha256(f.read_bytes()).hexdigest()
                                          for f in sorted(files)})
    print('Complete |',receipt['passed'],'tests | max errors',errors,flush=True)


if __name__=='__main__':
    main()
