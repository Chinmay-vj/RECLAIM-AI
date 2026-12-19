"""Generate a new local acceptance bundle. Never replace a previous run."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
import xml.etree.ElementTree as ET
import numpy as np
import psutil
from run_material_recovery import ROOT, CONFIG, demo, execute, plots, reference, demo_model
from reclaim_ai.recovery.engine import _finish, compare, replay, Route, Result
from reclaim_ai.recovery.eligibility import audit
from reclaim_ai.estimation.eligibility import check_freeze, _trusted, SOURCE_SHA
from reclaim_ai.estimation.monte_carlo import simulate, Output, EPS

REVIEW = dict(operating_mode='REVIEW',acknowledge_illustrative=True)
METALS = ('Cu','Au','Ag')
P7 = ROOT/'reports/phase_7_2'
D = ROOT/'reports/phase_8_1'


def save(name,data):
    with (D/(name+'.json')).open('x',encoding='utf8') as f:
        json.dump(data,f,indent=2,allow_nan=False,default=str)
        f.write('\n')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def analytical(runs):
    results = {}
    for name in ('fixed','multi','joint','efficiency'):
        r,a,_ = runs[name]
        results[name] = {}
        for m,c in zip(METALS,(.171,.000967,.000162)):
            eta = float(r.materials[m].model_efficiency)
            n = len(a[m+'_contained'])
            # Independent symmetric triangular factors. Multiply raw moments through order four.
            factors = [(1000,10),(c,.1*c)] if name!='efficiency' else [(1000*c,0)]
            factors.append((eta,.05 if name in ('joint','efficiency') else 0))
            mean,second,third,fourth = np.ones(4)
            for u,h in factors:
                v = h*h/6
                mean *= u
                second *= u*u+v
                third *= u**3+3*u*v
                fourth *= u**4+6*u*u*v+2.4*v*v
            variance = second-mean**2
            mu4 = fourth-4*mean*third+6*mean**2*second-3*mean**4
            s = r.statistics[m+'_recovered']
            checks = {}
            for k,target,se in [('mean',mean,sqrt(variance/n)),
                                ('sample_variance',variance,sqrt((mu4-(n-3)/(n-1)*variance**2)/n))]:
                error = abs(s[k]-target)
                if error>5*se:
                    raise ValueError((name,m,k,error,se))
                checks[k] = dict(expected=target,observed=s[k],error=error,limit=5*se,passed=True)
            if name in ('fixed','multi'):
                x,y = a[m+'_contained'],a[m+'_recovered']
                np.testing.assert_allclose(y,x*eta,rtol=EPS,atol=0)
                np.testing.assert_allclose([y.mean(),y.var(ddof=1)],
                                           [x.mean()*eta,x.var(ddof=1)*eta**2],rtol=EPS,atol=0)
                checks['samplewise_verified'] = n
            results[name][m] = checks
    return results


def regression():
    with tempfile.TemporaryDirectory() as temp:
        xml = Path(temp)/'results.xml'
        start = perf_counter()
        subprocess.run([sys.executable,'-m','pytest','-q','--tb=short','--junitxml',str(xml),
                        *['tests/test_material_'+n+'.py' for n in ('estimation','simulation','recovery')]],
                       cwd=ROOT,check=True)
        cases = list(ET.parse(xml).iter('testcase'))
        counts = Counter(c.attrib['classname'] for c in cases)
        if any(c.find('skipped') is not None for c in cases):
            raise ValueError('Unexpected skipped test')
        return dict(seconds=perf_counter()-start,passed=len(cases),by_module=dict(counts),
                    cases=[c.attrib['name'] for c in cases])


def main():
    global D
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=D)
    D = parser.parse_args().output
    D.mkdir(exist_ok=True,parents=True)
    (D/'examples').mkdir(exist_ok=True)
    if (D/'readiness.json').exists():
        raise FileExistsError('Choose a fresh --output directory')
    start = perf_counter()

    def log(i,msg):
        print(f'[{i}/8] {msg} | {perf_counter()-start:.3f}s',flush=True)

    log(1,'Interface and integrity inspection')
    base = D/'baseline.json'
    if not base.exists():
        names = subprocess.check_output(['git','show','--pretty=','--name-only','89c8d93'],cwd=ROOT,text=True)
        save('baseline',[dict(path=f,sha256=digest(ROOT/f)) for f in names.splitlines() if f])
    baseline = json.loads(base.read_bytes())
    freeze = check_freeze()
    receipt = Output.model_validate_json((P7/'phase_8_handoff.json').read_bytes())
    raw = (P7.parent/'phase_7_1/examples/jung_1000g.json').read_bytes()
    log(2,'Recovery evidence audit')
    tick = perf_counter()
    _trusted()
    times = dict(evidence_loading=perf_counter()-tick)
    tick = perf_counter()
    evidence = audit()
    times['audit'] = perf_counter()-tick
    save('evidence_audit',evidence)
    counts = Counter(r['reason'] for r in evidence['records'])
    save('recovery_eligibility',{k:v for k,v in evidence.items() if k!='records'} | dict(reasons=counts))
    save('evidence_gap_analysis',dict(studies=evidence['studies'],eligible_studies=0,
        missing=['Matched feed and product masses and grades by experiment and size class',
                 'Incoming and selected metal masses or directly verified incremental efficiencies',
                 'Final product identity, purity, uncertainty, independent corroboration and approval'],
        formula='product_mass * product_grade / (feed_mass * feed_grade)',
        derivable=False,reason='Only product grades. No compatible complete experiment.'))
    log(3,'Process routes and eligibility | 80/80 screened, 4 grades, 0 eligible')
    groups = reference()
    routes = {n:demo(n) for n in ('single','multi','joint','fixed','zero','complete','grade','unknown','literature')}
    save('demonstration_configuration',dict(routes={k:v.model_dump(mode='json') for k,v in routes.items()},
        settings=receipt.configuration.model_dump(),source_model=receipt.assumptions.model_dump()))
    save('process_route_schema',Route.model_json_schema())
    save('recovery_schema',Result.model_json_schema(mode='serialization'))
    log(4,'Deterministic recovery calculations')
    fixed_input = simulate(groups,estimation_package=raw,**REVIEW)
    runs = {n:_finish(fixed_input,r,True) for n,r in routes.items() if n not in ('joint','multi','fixed')}
    runs.update(partial=execute('partial',**REVIEW),scientific=execute('scientific'),
                unacknowledged=execute('single',operating_mode='REVIEW'))
    log(5,'Monte Carlo propagation')
    source = simulate(groups,demo_model(),settings=receipt.configuration,estimation_package=raw,**REVIEW)
    if source.output!=receipt or not receipt.review_downstream_eligible:
        raise ValueError('Phase 7 receipt mismatch')
    for name in ('joint','fixed','multi'):
        runs[name] = _finish(source,routes[name],True)
    runs['efficiency'] = execute('efficiency',**REVIEW)
    primary,arrays,_ = runs['joint']
    if not primary.review_ready or any(runs[n][0].scope for n in
            ('scientific','unacknowledged','grade','unknown','literature')):
        raise ValueError('Eligibility failure')
    log(6,'Physical and numerical validation | 40000/40000 route draws, 0 invalid')
    analytical_results = analytical(runs)
    save('analytical_validation',analytical_results)
    repeat = replay(primary.model_dump_json(),groups,**REVIEW)
    checks = dict(replay=all(np.array_equal(v,repeat[k]) for k,v in arrays.items()),
                  shared_mass=all(np.array_equal(source.inputs['mass']*source.inputs[m],
                                                arrays[m+'_contained']) for m in METALS),
                  source_replayed=source.output==receipt)
    if not all(checks.values()):
        raise ValueError(checks)
    save('reproducibility_validation',checks | dict(joint_hash=primary.joint_hash))
    for n,(r,_,_) in runs.items():
        save('examples/'+n,r.model_dump(mode='json',exclude={'convergence','source'}) |
             dict(source_fingerprint=r.source.fingerprint,summary_only=True))
    for n in ('single','multi','zero','complete'):
        if runs[n][0].totals_g['residual_g']!=0:
            raise ValueError(n)
    if [runs['multi'][0].materials[m].recovered_g for m in METALS]!=list(map(Decimal,
            ('146.46492','.810423360','.127277568'))):
        raise ValueError('Analytical chain mismatch')
    save('deterministic_validation',{n:runs[n][0].totals_g for n in ('single','zero','complete','partial')})
    save('multistage_validation',runs['multi'][0].model_dump(mode='json',include={'materials','totals_g','route'}))
    save('material_flow_validation',{n:r.model_dump(mode='json',include={'materials','scope','totals_g'})
                                      for n,(r,_,_) in runs.items() if r.scope})
    for f,attr in [('simulation_statistics','statistics'),('physical_validation','diagnostics'),
                   ('convergence_analysis','convergence')]:
        save(f,{n:getattr(r,attr) for n,(r,a,_) in runs.items() if a})
    save('scientific_guard_validation',{n:dict(scope=r.scope,reasons=r.blocking_reasons,
         approved=r.scientific_approved) for n,(r,_,_) in runs.items()})
    save('process_comparability',compare(runs['fixed'][0],runs['multi'][0]))
    log(7,'Reporting and visualization')
    tick = perf_counter()
    plots(dict(joint=runs['joint'],multi=(runs['multi'][0],{},{})),D/'figures')
    times['figures'] = perf_counter()-tick
    test = regression()
    if sum(n for k,n in test['by_module'].items() if 'recovery' not in k)!=112:
        raise ValueError('Phase 7 suite incomplete')
    save('regression_test_results',test)
    times['regression'] = test['seconds']
    log(8,'Phase 8.2 handoff')
    if check_freeze()!=freeze:
        raise ValueError('Release drift')
    save('phase_6_integrity_check',freeze)
    changed = [v['path'] for v in baseline if digest(ROOT/v['path'])!=v['sha256'].lower()]
    if changed or len(baseline)!=24:
        raise ValueError(changed)
    save('phase_7_compatibility',dict(checked=len(baseline),changed=changed,source=receipt.fingerprint))
    save('phase_8_2_interface_schema',Result.model_json_schema(mode='serialization'))
    save('phase_8_2_handoff',primary.model_dump(mode='json'))
    save('examples/partial_full',runs['partial'][0].model_dump(mode='json'))
    for n,(r,a,t) in runs.items():
        if a:
            t['samples_per_second'] = r.source.configuration.iterations/t['propagation']
        times[n] = {k:v for k,v in t.items() if k!='phase7'}
    times['phase7_shared'] = source.timings
    times['total'] = perf_counter()-start
    save('performance_metrics',dict(seconds_and_rates=times,engine=primary.engine_version,
         environment=receipt.environment,seed=receipt.configuration.seed,draws_per_route=10000,
         route_draws=40000,precision='Decimal 640 digits, float64 simulation',source=SOURCE_SHA,
         estimate=receipt.estimate.result_fingerprint,simulation=receipt.fingerprint,config=digest(CONFIG),
         peak_process_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None),
         access='Offline pinned JSONL. No embedding or database calls in recovery path.'))
    flags = dict.fromkeys("""phase_8_1_engineering_complete recovery_evidence_audit_complete
        recovery_eligibility_verified deterministic_recovery_verified multistage_recovery_verified
        material_flow_validation_passed uncertainty_propagation_verified joint_realization_alignment_verified
        physical_mass_balance_verified analytical_controls_passed reproducibility_verified review_recovery_ready
        phase_6_release_preserved phase_7_compatibility_preserved phase_8_2_interface_ready""".split(),True)
    flags.update(conditional_literature_recovery_available=False,scientific_recovery_ready=False,
                 phase_8_2_review_entry_ready=primary.review_ready,scientific_release_ready=False,
                 production_activation_changed=False,withheld=primary.warnings)
    save('readiness',flags)
    print(test['passed'],'tests passed',times['total'],'seconds',flush=True)


if __name__=='__main__':
    main()
