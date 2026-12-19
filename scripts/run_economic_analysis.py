"""Phase 8.2 historical valuation and separate mechanical benchmarks, offline only."""
import argparse
from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from phase8_paths import launch, plot_python
import tempfile
from time import perf_counter
from types import SimpleNamespace
from typing import Literal

import numpy as np
from pydantic import model_validator
from extend_recovery import ROOT, Settings, reference, demo, demo_model, digest, generate, bind, simulate, propagate
from reclaim_ai.rag.common import key
from reclaim_ai.rag.review import Strict, CORPUS
from reclaim_ai.recovery.coverage import require
from reclaim_ai.recovery.schemas import Route
from reclaim_ai.economics.evidence import PRIMARY, METALS, catalog, environmental, Indicator
from reclaim_ai.economics.finance import Commercial, Valuation, Finance, valuation, financial, control
from reclaim_ai.economics.simulation import compute, validate_moments, diagnostics

SOURCE = ROOT/'reports/phase_8_1_1/phase_8_2_updated_handoff.json'
PIN = '33e2145f8c97adb755f1120be20ed03627f2177264f2954df03c076448fad18f'
DEMOS = ('historical','compare','expenses','profit','high','break-even','missing','partial','currency',
         'duplicate','zero','energy','carbon','water','waste','joint','joint-value','scientific')
REVIEW = dict(operating_mode='REVIEW',acknowledge_illustrative=True)


class Handoff(Strict):
    schema_version: Literal['economic-review-v1']='economic-review-v1'
    engine_version: Literal['8.2.0']='8.2.0'
    calculation_id: str
    operating_mode: Literal['REVIEW']='REVIEW'
    scientific_approved: Literal[False]=False
    recovery_fingerprint: Literal['33e2145f8c97adb755f1120be20ed03627f2177264f2954df03c076448fad18f']=PIN
    corpus: str = CORPUS
    scenario: str
    route: Route
    scope: list[str]
    physical_basis: dict
    provenance: dict
    valuation: Valuation
    commercial: Commercial | None
    financial: Finance
    benchmarks: list[Indicator]
    environmental_boundary: str
    missing_indicators: list[str]
    statistics: dict[str,dict]
    sensitivity: dict[str,list]
    convergence: dict[str,str]
    risk: dict | None
    replay: dict
    objectives: dict
    warnings: list[str]
    blocking_reasons: list[str]

    @model_validator(mode='after')
    def check(self):
        require(self.corpus==CORPUS and key(self.model_dump(mode='json',exclude={'calculation_id'}))==
                self.calculation_id,'CHANGED_HANDOFF')
        require(all(self.convergence[k]=='CONVERGED' for k in self.statistics),'WITHHELD_OUTPUT')
        return self


def source(path=SOURCE):
    data = Path(path).read_bytes()
    require(sha256(data).hexdigest()==PIN,'UNTRUSTED_RECOVERY_PACKAGE')
    h = json.loads(data)
    require(h['version']=='8.1.1-joint-v1' and h['illustrative_only'] and not h['scientific_approved']
            and h['route']==demo('joint').model_dump(mode='json') and
            all(h['eligible'][m+'_recovered'] for m in (*METALS,'tracked')),'UNSUPPORTED_RECOVERY')
    return h


def replay(h):
    # Keep the original generator's mass in memory. The public 8.1.1 column filter omits it.
    cfg = Settings(**h['configuration'])
    model = demo_model()
    require(model.model_dump(mode='json')==h['assumptions'],'UPSTREAM_MODEL_DRIFT')
    est = simulate(reference(),**REVIEW).output.estimate
    require(est.result_fingerprint==h['estimated_input'],'ESTIMATE_DRIFT')
    inputs,joint,physical = generate(est,bind(est,model),cfg)
    run = SimpleNamespace(output=SimpleNamespace(configuration=cfg),joint=joint)
    arrays,_,_,balance = propagate(run,demo('joint'),h['scope'],{})
    hashes = {k:digest(x,cfg.iterations) for k,x in [('contained',joint),('recovery',arrays)]}
    require(all(v==h['hashes'][k]['extended'] for k,v in hashes.items()),'JOINT_REPLAY_MISMATCH')
    recovered = {}
    for m in METALS:
        require(np.array_equal(inputs['mass']*inputs[m],joint[m]),'MASS_ALIGNMENT')
        inputs[m+'_efficiency'] = arrays[m+'_efficiency']
        recovered[m] = arrays[m+'_recovered']
        require(np.array_equal(recovered[m],joint[m]*inputs[m+'_efficiency']),'RECOVERY_ALIGNMENT')
    require(np.array_equal(sum(recovered.values()),arrays['tracked_recovered']),'TOTAL_ALIGNMENT')
    return inputs,recovered,cfg,dict(hashes=hashes,contained=physical,recovery=balance,
        shared_mass=True,released_columns=[m+'_recovered' for m in METALS],excluded=h['withheld'])


def blocked(reason,mode):
    return dict(status='BLOCKED',operating_mode=mode,scientific_approved=False,reasons=[reason])


def analyse(name='historical',*,operating_mode='SCIENTIFIC',acknowledge_illustrative=False,
            recovery_package=SOURCE,historical_price_set=PRIMARY,iterations=100000,seed=42,progress=None):
    if operating_mode!='REVIEW' or name=='scientific':
        return blocked('SCIENTIFIC_GATES_UNSATISFIED',operating_mode),{}
    if acknowledge_illustrative is not True:
        return blocked('ILLUSTRATIVE_ACKNOWLEDGEMENT_REQUIRED',operating_mode),{}
    require(name in DEMOS,'UNKNOWN_DEMO')
    h = source(recovery_package)
    if historical_price_set!=PRIMARY:
        return blocked('NO_COMPATIBLE_HISTORICAL_SET',operating_mode),{}
    if (iterations,seed)!=(100000,42):
        return blocked('PINNED_REPLAY_REQUIRES_100000_SEED_42',operating_mode),{}
    data,times = catalog()
    start = perf_counter()
    masses = {m:h['deterministic']['materials'][m]['recovered_g'] for m in METALS}
    v = valuation(masses,scope=METALS[:2] if name=='partial' else METALS)
    times['valuation'] = perf_counter()-start
    start = perf_counter()
    commercial = None
    if name in ('expenses','profit','high','break-even','missing','currency','duplicate','zero','joint'):
        try:
            commercial = control(name,v)
        except ValueError as exc:
            for reason in ('CURRENCY_OR_SCENARIO_MISMATCH','DUPLICATE_EXPENSE'):
                if reason in str(exc):
                    return blocked(reason,operating_mode),{}
            raise
    f = financial(v,commercial)
    times['financial'] = perf_counter()-start
    start = perf_counter()
    rows,indicators = environmental()
    eligible = [i for i in indicators if i.benchmark_eligible]
    times['environmental'] = perf_counter()-start
    stats,decisions,ranks,risks,arrays,checks,verification = {},{},{},{},{},{},{}
    if name in ('joint','joint-value'):
        if progress:
            progress('Replaying 0/100000 aligned rows')
        start = perf_counter()
        inputs,recovered,cfg,verification = replay(h)
        times['recovery_replay'] = perf_counter()-start
        values,env = compute(inputs,recovered,commercial,eligible,times)
        if progress:
            progress('100000/100000 rows, 0 invalid | checking moments and convergence')
        arrays = values | env
        checks = validate_moments(inputs,recovered,values,env,eligible)
        stats,decisions,ranks,risks = diagnostics(inputs,recovered,values,env,eligible,cfg,times)
        if commercial:
            np.testing.assert_allclose(values['cost'],inputs['mass']*float(f.costs)/1000,rtol=1e-14)
            np.testing.assert_allclose(values['revenue'],values['gross']*.95,rtol=1e-14)
            require((values['margin_percent']<=100).all(),'INVALID_MARGIN')
    states = {k:v0['status'] for k,v0 in decisions.items()}
    allowed = {k:x for k,x in stats.items() if states[k]=='CONVERGED'}
    unavailable = [k for k in states if states[k]!='CONVERGED']
    warnings = ['HISTORICAL_QUOTES_ONLY','ILLUSTRATIVE_RECOVERY','GROSS_IS_NOT_REVENUE',
                'BENCHMARKS_SEPARATE_FROM_ROUTE','RANK_ASSOCIATION_ONLY']
    if commercial:
        warnings.append('SYNTHETIC_REFINED_PRODUCT_AND_COSTS')
    if name=='compare':
        warnings.append('NO_SECOND_COMPATIBLE_SET')
    if name in ('water','waste'):
        warnings.append('SOURCE_LOCATED_ONLY')
    objectives = dict(recovered_material='tracked_recovered',operating_profit='profit' if 'profit' in allowed else None,
                      processing_cost='processing' if f.profit is not None else None,
                      route_energy=None,route_carbon=None)
    payload = dict(scenario=name,route=demo('joint'),scope=list(METALS),valuation=v,commercial=commercial,
        financial=f,benchmarks=eligible,environmental_boundary='Separate mechanical study per kg processed PCB',
        missing_indicators=['route_energy','route_carbon','water_consumption','water_withdrawal','waste'],
        physical_basis=h['deterministic']['boundary'],provenance=dict(estimate=h['estimated_input'],
            original_calculation=h['original_calculation'],quotes=[r for r in data['economic'] if
            r['eligible'] and r['material'] in v.materials],environment=[r for r in rows if
            r['verification_status']=='source_checked'],assumptions=h['assumptions']),
        statistics=allowed,sensitivity={k:x for k,x in ranks.items() if k in allowed},
        convergence=states,risk=risks.get(iterations) if states.get('probabilities')=='CONVERGED'
        and 'profit' in allowed else None,
        replay=dict(configuration=h['configuration'],hashes=h['hashes'],excluded=h['withheld'],
                    output_hash=digest(arrays,iterations) if arrays else None,method='run_economic_analysis.replay_outputs'),
        objectives=objectives,warnings=warnings,blocking_reasons=f.reasons+unavailable+
        (['PARTIAL_QUOTATIONS'] if v.missing else []))
    body = Handoff.model_construct(**payload).model_dump(mode='json')
    result = Handoff(**payload,calculation_id=key(body))
    return result,dict(times=times,arrays=arrays,verification=verification,analytical=checks,
                       stats=stats,decisions=decisions,ranks=ranks,risks=risks)


def replay_outputs(serialized,names,*,operating_mode='SCIENTIFIC',acknowledge_illustrative=False):
    receipt = Handoff.model_validate_json(serialized)
    result,extra = analyse(receipt.scenario,operating_mode=operating_mode,
                           acknowledge_illustrative=acknowledge_illustrative)
    names = tuple(names)
    require(isinstance(result,Handoff) and result.model_dump(mode='json')==receipt.model_dump(mode='json')
            and set(names)<=set(result.statistics),'UNTRUSTED_OR_WITHHELD_OUTPUT')
    return {k:extra['arrays'][k] for k in names}


def plot(result,extras,folder):
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp,'result.json').write_text(result.model_dump_json(),encoding='utf8')
        np.savez(Path(tmp,'arrays.npz'),**{k:extras['arrays'][k] for k in result.statistics})
        Path(tmp,'checks.json').write_text(json.dumps(extras['decisions']),encoding='utf8')
        subprocess.run([plot_python(),
                        str(ROOT/'scripts/plot_phase_8_2.py'),tmp,str(folder)],check=True)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--demo',choices=DEMOS,default='historical')
    parser.add_argument('--operating-mode',choices=['SCIENTIFIC','REVIEW'],default='SCIENTIFIC')
    parser.add_argument('--acknowledge-illustrative',action='store_true')
    parser.add_argument('--recovery-package',type=Path,default=SOURCE)
    parser.add_argument('--historical-price-set',default=PRIMARY)
    parser.add_argument('--iterations',type=int,default=100000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--generate-plots',action='store_true')
    args = vars(parser.parse_args())
    target = args.pop('output')
    charts = args.pop('generate_plots')
    name = args.pop('demo')
    result,extras = analyse(name,**args)
    if isinstance(result,Handoff):
        data = result.model_dump(mode='json')
        print('REVIEW',name,result.warnings,result.blocking_reasons)
        print('2023 EUR | Historical theoretical metal value',result.valuation.total,
              'subtotal',result.valuation.subtotal,'missing',result.valuation.missing)
        print('Revenue, costs, operating profit, margin (%)',result.financial.revenue,result.financial.costs,
              result.financial.profit,result.financial.margin_percent)
        for i in result.benchmarks:
            print('Separate study benchmark',i.metric,i.value_per_kg,i.unit,'per kg processed PCB')
        print('Unavailable',result.missing_indicators)
        for k,v in result.statistics.items():
            print(k,v['unit'],'mean',v['mean'],'95% model interval',v['central95'])
        if result.risk:
            print('Loss risk',result.risk['probabilities']['negative'])
        if charts:
            plot(result,extras,(target or Path(name)).with_suffix('.figures'))
    else:
        print(result)
        data = result
    if target:
        with target.open('x',encoding='utf8') as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write('\n')


if __name__=='__main__':
    launch(main)
