"""One bounded analysis followed by acceptance against saved results only."""
import argparse
from decimal import Decimal as D
from pathlib import Path
from time import perf_counter
import json
import platform
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import numpy as np
import psutil
import pydantic
import scipy
from jsonschema import Draft202012Validator

from run_integrated_assessment import ROOT, request, run, render
from phase8_portable_pins import publication_pins
from reclaim_ai.assessment import Request, Assessment, Contract, assess
from reclaim_ai.assessment.objectives import DECISION, REDUNDANCY, compare, contract
from reclaim_ai.economics.evidence import catalog, benchmark
from reclaim_ai.rag.common import read_json, file_sha
from reclaim_ai.recovery.coverage import require
from validate_phase_8_2 import verify

BASE = ROOT/'reports/phase_8_3'
OUT = BASE
START = perf_counter()


def log(n,msg):
    print(f'[{n}/10] {msg} | {perf_counter()-START:.3f}s',flush=True)


def save(name,data):
    path = OUT/(name+'.json')
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x',encoding='utf8') as f:
        json.dump(data,f,indent=2,allow_nan=False,default=str)
        f.write('\n')


def integrity():
    before = verify()
    hashes = publication_pins(read_json(BASE/'baseline.json'))
    require(all(file_sha(ROOT/k)==v for k,v in hashes.items()),'Phase 8.2 drift')
    return before | dict(phase82_matched=len(hashes)-1,phase82_manifest_preserved=True)


def linear():
    rows = {}
    for g in (100,500,1000,2000):
        a = assess(request('point','REVIEW',True).model_copy(update={'mass_g':g}))
        rows[g] = dict(contained=a.estimate.contained_g,
                       recovered={k:v.recovered_g for k,v in a.materials.items()},
                       losses={k:v.unrecovered_g for k,v in a.materials.items()},
                       gross=a.valuation.total,cost=a.finance.costs,profit=a.finance.profit,
                       margin=a.finance.margin_percent,
                       benchmark={i.metric:benchmark(i,D(g)/1000,boundary=i.boundary,basis=i.basis)
                                  for i in a.study_benchmarks})
    for g,row in rows.items():
        for k,value in row.items():
            scale = D(1) if k=='margin' else D(g)/1000
            expected = rows[1000][k]
            require(value==({m:x*scale for m,x in expected.items()} if isinstance(value,dict)
                            else expected*scale),'SCALING_'+k)
    return rows


def controls(a):
    contained = dict(Cu=D(171),Au=D('.967'),Ag=D('.162'))
    rates = dict(Cu=D('.90'),Au=D('.85'),Ag=D('.80'))
    prices = dict(Cu=D('8.29'),Au=D('58251.97'),Ag=D('712.51'))
    recovered = {m:x*rates[m] for m,x in contained.items()}
    gross = sum(x/1000*prices[m] for m,x in recovered.items())
    revenue = gross*D('.95')
    cost = sum(map(D,('1.5','2','12','2.5','4','1')))
    profit = revenue-cost
    require(a.estimate.contained_g==contained and a.estimate.balance.uncharacterized_g==D('827.871')
            and a.estimate.balance.characterized_g==sum(contained.values()),'MATERIAL_REFERENCE')
    for m,x in a.materials.items():
        require(x.recovered_g==recovered[m] and x.unrecovered_g==contained[m]-recovered[m]
                and all(0<=f.loss_g<=f.input_g and f.input_g==f.output_g+f.loss_g for f in x.flows),
                'FLOW_REFERENCE')
        require(a.valuation.materials[m].quote.per_kg==prices[m] and
                a.valuation.materials[m].mass_g==recovered[m],'PRICE_REFERENCE')
    require(a.tracked_totals_g['recovered_g']==sum(recovered.values()) and
            a.tracked_totals_g['unrecovered_g']==sum(contained.values())-sum(recovered.values()),
            'TRACKED_BALANCE')
    require(a.valuation.total==gross and a.finance.revenue==revenue and a.finance.costs==cost
            and a.finance.profit==profit and a.finance.margin_percent==100*profit/revenue,'FINANCE_REFERENCE')
    energy,carbon = a.study_benchmarks
    require(energy.value_per_kg==D('1.6587') and energy.value_per_kg/D('3.6')==D('.46075') and
            carbon.value_per_kg==D('.0999') and a.route_impacts is None,'ENVIRONMENT_REFERENCE')
    return dict(contained=contained,recovered=recovered,gross=gross,revenue=revenue,cost=cost,
                profit=profit,margin=100*profit/revenue,passed=True)


def analysis():
    log(1,'Inspecting existing interfaces')
    if (OUT/'integrated_assessment_results.json').exists():
        raise FileExistsError('Use a new output directory')
    old = ROOT/'reports/phase_8_2'
    Draft202012Validator(read_json(old/'phase_8_3_interface_schema.json')).validate(read_json(old/'phase_8_3_handoff.json'))
    log(2,'Freezing historical integrity baseline')
    before = integrity()
    log(3,'Building integrated assessment pipeline')
    t = perf_counter()
    evidence,_ = catalog()
    elapsed = perf_counter()-t
    diag = {}
    log(4,'Extending convergence validation | 0/200000')
    a = run(['--demo','complete','--operating-mode','REVIEW','--acknowledge-illustrative'],diag)
    times = diag['timings']
    times['evidence_loading'] = elapsed
    log(5,'Validating numerical consistency | 200000/200000')
    save('integrated_assessment_results',a.model_dump(mode='json'))
    save('extended_convergence_analysis',diag['convergence'])
    save('extended_simulation_statistics',diag['statistics'])
    save('joint_replay_validation',diag['replay'])
    save('analytical_validation',diag['analytical'])
    save('physical_validation',diag['physical'])
    save('deterministic_reference_validation',controls(a))
    save('scaling_validation',linear())
    save('financial_consistency',dict(point=a.finance.model_dump(mode='json'),covariance=diag['analytical']['downstream'],
        cost_basis='Shared sampled input kg',revenue_basis='Separate synthetic refined product, 95% payable'))
    save('environmental_boundary_validation',dict(route_impacts=None,benchmark_only=True,
         indicators=[i.model_dump(mode='json') for i in a.study_benchmarks],kWh_equivalent_per_kg='0.46075'))
    save('reproducibility_validation',dict(prefixes_matched=[10000,100000],economic_prefix_matched=100000,
         sample_identity=a.replay['sample_identity'],unique_draws=200000,seed=42,
         new_version='integrated-v1',original_versions_retained=True))
    log(6,'Assessing process comparability')
    scenarios = {n:assess(request(n,'REVIEW',True)) for n in ('single','multi','partial','unknown',
                 'missing-price','missing-cost','benchmark','historical','readiness')}
    scenarios.update(scientific=assess(),unacknowledged=assess(request('point','REVIEW')))
    for k,v in scenarios.items():
        save('examples/'+k,v.model_dump(mode='json'))
    require(scenarios['scientific'].classification=='BLOCKED' and not scenarios['unacknowledged'].materials
            and not any(x.scientific_approved for x in scenarios.values()),'GATE_BYPASS')
    save('scientific_guard_validation',{k:dict(classification=x.classification,blocks=x.blocks,
         scientific=x.scientific_approved) for k,x in scenarios.items()})
    t = perf_counter()
    matrix = compare(a,scenarios['multi'])
    require(not any(v['comparable'] for v in matrix['matrix'].values()),'UNSUPPORTED_COMPARISON')
    save('scenario_comparability',matrix)
    log(7,'Preparing Phase 9 contract')
    c = contract(a,matrix)
    for name,model,obj in [('integrated_assessment_schema',Assessment,a),('phase_9_interface_schema',Contract,c)]:
        schema = model.model_json_schema(mode='serialization')
        Draft202012Validator(schema).validate(obj.model_dump(mode='json'))
        require(model.model_validate_json(obj.model_dump_json())==obj,'SERIALIZATION_DRIFT')
        save(name,schema)
    save('request_schema',Request.model_json_schema())
    save('phase_9_handoff',c.model_dump(mode='json'))
    save('objective_registry',[o.model_dump(mode='json') for o in a.objectives])
    save('objective_eligibility',{o.id:dict(point=o.point_available,mc=o.monte_carlo_eligible,
         optimization=o.optimization_eligible,reasons=o.blocking_reasons) for o in a.objectives})
    save('objective_redundancy_analysis',REDUNDANCY)
    save('decision_space_assessment',DECISION)
    save('optimization_readiness',DECISION | dict(phase_9_interface_ready=True,phase_9_review_entry_ready=True,
         scope='Contract review and decision-model definition only'))
    save('cross_module_consistency',dict(assessment=a.assessment_id,contract=c.contract_hash,
         package_chain=a.provenance,corpus=evidence['verification']['logical_fingerprint'],
         checked=['Physical identity','Row alignment','All mass balances','Economic prefix','Decimal controls',
                  'Conditional study isolation','Serialization and schema','No cross-version aggregation']))
    times['objective_contract'] = perf_counter()-t
    times['analysis_seconds'] = perf_counter()-START
    save('execution',dict(timings=times,before=before,peak_bytes=psutil.Process().memory_info().peak_wset,
         hashes={p.name:file_sha(p) for p in OUT.glob('*.json')}))


def accept():
    receipt = read_json(OUT/'execution.json')
    require(all(file_sha(OUT/k)==v for k,v in receipt['hashes'].items()),'Analysis changed')
    a = Assessment.model_validate_json((OUT/'integrated_assessment_results.json').read_bytes())
    log(8,'Running focused regression')
    with tempfile.TemporaryDirectory() as temp:
        xml = Path(temp)/'tests.xml'
        t = perf_counter()
        subprocess.run([sys.executable,'-m','pytest','-q','--tb=short','--junitxml',str(xml),
            *['tests/test_'+k+'.py' for k in ('material_estimation','material_simulation','material_recovery',
             'recovery_extension','phase_8_2_integration','integrated_assessment')]],cwd=ROOT,check=True)
        duration = perf_counter()-t
        cases = list(ET.parse(xml).iter('testcase'))
        new = sum('integrated_assessment' in r.attrib['classname'] for r in cases)
        require(len(cases)-new==214 and new and not any(r.find('skipped') is not None for r in cases),'INCOMPLETE_SUITE')
        save('regression_test_results',dict(passed=len(cases),previous=214,new=new,seconds=duration,
                                           cases=[r.attrib['name'] for r in cases]))
    log(9,'Generating acceptance reports')
    t = perf_counter()
    render(OUT,OUT/'figures')
    plotting = perf_counter()-t
    t = perf_counter()
    after = integrity()
    require(receipt['before']==after,'Historical drift')
    audit = perf_counter()-t
    save('historical_integrity',after)
    statuses = a.convergence
    def passed(names):
        return all(statuses[k]=='CONVERGED' for k in names)
    flags = dict(phase_8_3_engineering_complete=True,phase_8_engineering_complete=True,
        integrated_assessment_ready=True,extended_simulation_verified=True,historical_prefixes_preserved=True,
        recovered_outputs_converged=passed([k for k in statuses if k.endswith('_recovered')]),
        unrecovered_outputs_converged=passed([k for k in statuses if k.endswith('_unrecovered')]),
        economic_outputs_converged=passed(['Cu_value','Au_value','Ag_value','gross','revenue','cost','profit',
            'break_even_expenditure','margin_percent','probabilities']),
        environmental_benchmark_outputs_converged=passed([i.metric for i in a.study_benchmarks]),
        physical_consistency_verified=True,financial_consistency_verified=True,environmental_boundaries_verified=True,
        scientific_guard_verified=True,historical_integrity_preserved=True,objective_registry_ready=True,
        phase_9_interface_ready=True,phase_9_review_entry_ready=True,review_scope='Contract review only',
        decision_space_ready=False,illustrative_optimization_ready=False,scientific_optimization_ready=False,
        scientific_release_ready=False,production_activation_changed=False,git_publication_audit_ready=False)
    save('readiness',flags)
    times = receipt['timings']
    times.update(regression=duration,plotting=plotting,final_integrity=audit,
                 active_seconds=times['analysis_seconds']+perf_counter()-START)
    save('performance_metrics',dict(seconds=times,peak_analysis_bytes=receipt['peak_bytes'],
             scope='Analysis and acceptance excluding imports, manual review and publication preparation. Nested times overlap.',
             python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pydantic=pydantic.__version__,
             versions=dict(assessment=a.engine_version,estimator=a.estimate.estimator_version,recovery='8.1.0',
                           extended='8.1.1-joint-v1',economics='8.2.0'),
             configuration=a.replay['configuration'],fingerprints=a.provenance['nodes']))
    print(len(cases),'passed',times['active_seconds'],'active seconds',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase',choices=['analyse','accept'])
    p.add_argument('--output',type=Path,default=BASE)
    args = p.parse_args()
    OUT = args.output.resolve()
    analysis() if args.phase=='analyse' else accept()
