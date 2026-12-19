"""Phase 8.2 acceptance. Analyse once, then plot and test from the saved summaries."""
from pathlib import Path
from decimal import Decimal as D
import argparse
import sys
import tempfile
import subprocess
from phase8_paths import plot_python
from phase8_portable_pins import publication_pins
import json
import xml.etree.ElementTree as ET
from time import perf_counter
import psutil
import numpy as np
from jsonschema import Draft202012Validator

from run_economic_analysis import (ROOT, PIN, Handoff, REVIEW, analyse, environmental, catalog,
                                   Indicator, Commercial, Finance, Valuation, source, METALS)
from validate_phase_8_1_1 import integrity
from reclaim_ai.rag.common import read_json, file_sha
from reclaim_ai.recovery.coverage import require
from reclaim_ai.economics.finance import CONFIG, break_even_throughput
from reclaim_ai.economics.evidence import benchmark

DEFAULT = ROOT/'reports/phase_8_2'
DOUT = DEFAULT
START = perf_counter()


def log(i,message):
    print(f'[{i}/10] {message} | {perf_counter()-START:.3f}s',flush=True)


def save(name,data):
    path = DOUT/(name+'.json')
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x',encoding='utf8') as f:
        json.dump(data,f,indent=2,allow_nan=False,default=str)
        f.write('\n')


def verify():
    baseline = publication_pins(read_json(DEFAULT/'baseline.json'))
    require(all(file_sha(ROOT/k)==v for k,v in baseline.items()),'8.1.1 historical drift')
    return integrity() | dict(phase811_matched=len(baseline),external_prices=0,model_training=False)


def analysis():
    log(1,'Interface and integrity inspection')
    before = verify()
    h = source()
    log(2,'Economic evidence verification')
    data,times = catalog()
    save('economic_evidence_audit',data['economic'])
    save('historical_price_sets',data['sets'])
    save('historical_price_eligibility',dict(matrix={k:dict(complete=v['complete'],eligible=v['eligible'],
        reasons=[] if v['eligible'] else ['SOURCE_LOCATED_ONLY','SEPARATE_COMMODITY_SOURCE'])
        for k,v in data['sets'].items()},comparison='NO_SECOND_COMPATIBLE_SET',currency_conversion=False,
        corpus=data['verification']))
    log(3,'Environmental evidence verification')
    t = perf_counter()
    rows,indicators = environmental()
    times['environmental_audit'] = perf_counter()-t
    save('environmental_evidence_audit',rows)
    save('environmental_eligibility',[i.model_dump(mode='json') for i in indicators])
    save('environmental_schema',Indicator.model_json_schema(mode='serialization'))
    save('financial_schema',{k.__name__:k.model_json_schema(mode='serialization') for k in
                             (Commercial,Valuation,Finance)})
    save('demonstration_configuration',dict(commercial=read_json(CONFIG),source=PIN,
        settings=h['configuration'],price_set='arduino-2023-EUR',high_processing='60 EUR/kg PCB',
        scope='Separate 1 kg mechanical benchmark conditional on same mass draws'))
    log(4,'Historical valuation implementation')
    hist = analyse('historical',**REVIEW)[0]
    references = {m:D(x)/1000*D(p) for m,x,p in zip(METALS,['153.9','.82195','.1296'],
                                                     ['8.29','58251.97','712.51'])}
    require(all(hist.valuation.materials[m].gross==references[m] for m in METALS)
            and hist.valuation.total==sum(references.values()),'Valuation discrepancy')
    save('historical_valuation_results',hist.valuation.model_dump(mode='json'))
    log(5,'Financial feasibility implementation')
    cases = {n:analyse(n,**REVIEW)[0] for n in ('profit','high','break-even','zero','missing',
                                              'partial','currency','duplicate','compare','water','waste')}
    cases.update(historical=hist,scientific=analyse('profit')[0],
                 unacknowledged=analyse('profit',operating_mode='REVIEW')[0])
    for name,r in cases.items():
        save('examples/'+name,r.model_dump(mode='json') if isinstance(r,Handoff) else r)
    p = cases['profit'].financial
    require(p.costs==23 and p.revenue==sum(references.values())*D('.95') and p.profit==p.revenue-23
            and p.profit>0 and cases['high'].financial.profit<0 and cases['break-even'].financial.profit==0
            and cases['zero'].financial.margin_percent is None and cases['missing'].financial.profit is None
            and cases['partial'].valuation.total is None and hist.financial.profit is None,'Control failure')
    guards = {k:v for k,v in cases.items() if isinstance(v,dict)}
    require(set(guards)=={'currency','duplicate','scientific','unacknowledged'} and
            all(v['status']=='BLOCKED' for v in guards.values()),'Guard failure')
    save('scientific_guard_validation',guards)
    save('operating_cost_validation',dict(expenses=read_json(CONFIG)['costs'],total=p.costs,
        duplicate=guards['duplicate'],currency=guards['currency'],missing=cases['missing'].financial.reasons))
    save('profitability_validation',{k:v.financial.model_dump(mode='json') for k,v in cases.items()
                                     if isinstance(v,Handoff)})
    save('break_even_validation',dict(expenditure=p.break_even_expenditure,processing=p.break_even_processing,
         throughput=None,reason='NO_PERIOD_FIXED_COST_OR_THROUGHPUT',
         control_profit=cases['break-even'].financial.profit,
         isolated_math_fixture=dict(fixed_per_month=100,revenue_per_kg=15,variable_per_kg=10,
                                   kg_per_month=break_even_throughput(D(100),D(15),D(10)))))
    log(6,'Environmental modelling')
    t = perf_counter()
    results = {i.metric:benchmark(i,1,boundary=i.boundary,basis=i.basis) for i in indicators if i.benchmark_eligible}
    eq = results['cumulative_energy_demand']/D('3.6')
    require(eq==D('.46075') and results['global_warming_potential']==D('.0999'),'Benchmark drift')
    times['benchmark_calculation'] = perf_counter()-t
    save('environmental_normalization',dict(metric_tonne_kg=1000,MJ_per_kWh='3.6',L_per_m3=1000,
        kWh_equivalent_per_kg=eq,indicators=[i.model_dump(mode='json') for i in indicators]))
    save('environmental_benchmarks',dict(per_kg_processed_PCB=results,kWh_equivalent=eq,
        route_impacts=None,reason='INCOMPATIBLE_BOUNDARIES',unavailable=['water','waste','avoided emissions']))
    log(7,'Joint stochastic propagation')
    result,extra = analyse('joint',progress=lambda message:log(7,message),**REVIEW)
    times.update(extra['times'])
    log(8,'Physical and numerical validation')
    require(result.financial==p and result.valuation==hist.valuation,'Joint point discrepancy')
    body = result.model_dump(mode='json')
    schema = Handoff.model_json_schema(mode='serialization')
    Draft202012Validator(schema).validate(body)
    require(Handoff.model_validate_json(result.model_dump_json()).model_dump(mode='json')==body,
            'Round trip failed')
    save('phase_8_3_interface_schema',schema)
    save('phase_8_3_handoff',body)
    save('analytical_validation',dict(point=references,moments=extra['analytical'],rtol=1e-11,atol=1e-18))
    save('joint_replay_verification',extra['verification'])
    save('reproducibility_validation',dict(recovery_hash_match=True,output_hash=result.replay['output_hash'],
        seed=h['configuration']['seed'],configuration=h['configuration'],round_trip=True,
        note='Single replay matched both independently archived extended SHA-256 values.'))
    save('physical_and_unit_validation',dict(replay=extra['verification'],cost_basis='same sampled PCB kg',
        revenue_check=True,margin_check=True,price_units='EUR/kg',invalid_draws=0,
        kWh_equivalent_per_kg=eq,environmental_route_match=False))
    save('economic_simulation_statistics',dict(summaries={k:v for k,v in extra['stats'].items()
         if k not in results},risk=extra['risks']))
    save('environmental_simulation_statistics',dict(scope=result.environmental_boundary,
         summaries={k:extra['stats'][k] for k in results},actual_route=None))
    save('sensitivity_analysis',dict(method='Spearman association only, fixed terms excluded',results=extra['ranks']))
    save('convergence_analysis',extra['decisions'])
    histograms = {}
    for k in ('gross','profit'):
        if k in result.statistics:
            y,x = np.histogram(extra['arrays'][k],bins=55)
            histograms[k] = [y.tolist(),x.tolist()]
    save('histograms',histograms)
    times.update(analysis_seconds=perf_counter()-START,
                 peak_analysis_working_set_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None))
    save('analysis_receipt',dict(before=before,times=times,hashes={p.name:file_sha(p) for p in DOUT.glob('*.json')}))
    print(result.convergence,flush=True)


def accept():
    session = read_json(DOUT/'analysis_receipt.json')
    require(all(file_sha(DOUT/k)==v for k,v in session['hashes'].items()),'Analysis drift')
    log(9,'Reporting and visualization')
    t = perf_counter()
    subprocess.run([plot_python(),
                    str(ROOT/'scripts/plot_phase_8_2.py'),str(DOUT),str(DOUT/'figures')],check=True)
    plotting = perf_counter()-t
    log(9,'Combined focused regression')
    with tempfile.TemporaryDirectory() as temp:
        xml = Path(temp)/'tests.xml'
        t = perf_counter()
        subprocess.run([sys.executable,'-m','pytest','-q','--tb=short','--junitxml',str(xml),
                        *['tests/test_'+k+'.py' for k in ('material_estimation','material_simulation',
                         'material_recovery','recovery_extension','phase_8_2_integration')]],cwd=ROOT,check=True)
        duration = perf_counter()-t
        cases = list(ET.parse(xml).iter('testcase'))
        new = sum('phase_8_2' in r.attrib['classname'] for r in cases)
        require(len(cases)-new==174 and new and not any(r.find('skipped') is not None for r in cases),
                'Incomplete suite')
        save('regression_test_results',dict(previous=174,new=new,passed=len(cases),seconds=duration,
             cases=[r.attrib['name'] for r in cases]))
    log(10,'Phase 8.3 handoff')
    after = verify()
    require(after==session['before'],'Integrity drift')
    save('historical_integrity',after)
    result = Handoff.model_validate_json((DOUT/'phase_8_3_handoff.json').read_bytes())
    env = {i.metric for i in result.benchmarks}
    eco_ok = all(v=='CONVERGED' for k,v in result.convergence.items() if k not in env)
    env_ok = all(result.convergence[k]=='CONVERGED' for k in env)
    save('readiness',dict(phase_8_2_engineering_complete=True,historical_pricing_verified=True,
        historical_valuation_ready=True,financial_feasibility_engine_verified=True,
        illustrative_profitability_ready='profit' in result.statistics,evidence_based_profitability_ready=False,
        environmental_inventory_verified=True,environmental_benchmarks_ready=True,
        route_specific_environmental_assessment_ready=False,economic_uncertainty_verified=True,
        environmental_uncertainty_verified=True,environmental_scope='Separate conditional benchmark only',
        joint_realization_alignment_verified=True,economic_convergence_verified=eco_ok,
        environmental_convergence_verified=env_ok,scientific_guard_verified=True,historical_results_preserved=True,
        phase_8_3_interface_ready=True,phase_8_3_review_entry_ready='gross' in result.statistics,
        scientific_economic_assessment_ready=False,scientific_environmental_assessment_ready=False,
        scientific_release_ready=False,production_activation_changed=False,outputs=result.convergence,
        upstream_withheld=result.replay['excluded']))
    times = session['times']
    times.update(plotting=plotting,regression=duration,total_active_seconds=times['analysis_seconds']+
                 perf_counter()-START,scope='Successful analysis and acceptance excluding imports and manual review')
    save('performance_metrics',times)
    print(len(cases),'passed',times['total_active_seconds'],'s',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase',choices=['analyse','accept'])
    p.add_argument('--output',type=Path,default=DEFAULT)
    DOUT = p.parse_args().output.resolve()
    analysis() if p.parse_args().phase=='analyse' else accept()
