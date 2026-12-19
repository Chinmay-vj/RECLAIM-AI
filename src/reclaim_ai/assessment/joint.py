"""One aligned extension. Historical declarations are checked before releasing any row."""
from types import SimpleNamespace
from time import perf_counter
import numpy as np
from extend_recovery import (Settings, generate, bind, demo_model, propagate, digest, OUTPUTS,
                             METALS, moments, analytical, checkpoint, SIZES)
from run_economic_analysis import source, Handoff
from reclaim_ai.rag.common import ROOT, file_sha, key
from reclaim_ai.recovery.coverage import require
from reclaim_ai.economics.simulation import compute, validate_moments, diagnostics, risk

LAST = 200000
ECON = ROOT/'reports/phase_8_2/phase_8_3_handoff.json'
PIN = '6c6944ec027424f00ffe9c3c1cb72fbc0ad481ce77f015c3228559d52ab41950'


def verify_rows(inputs,joint,arrays,expected):
    for m in METALS:
        require(np.array_equal(inputs['mass']*inputs[m],joint[m]) and
                np.array_equal(joint[m]*arrays[m+'_efficiency'],arrays[m+'_recovered']),
                'SAMPLE_ALIGNMENT')
    hashes = {}
    for name,rows in [('contained',joint),('recovery',arrays)]:
        hashes[name] = {str(n):digest(rows,n) for n in (10000,100000,LAST)}
        for n,field in [('10000','prior'),('100000','extended')]:
            require(hashes[name][n]==expected[name][field],'PREFIX_MISMATCH_'+name+n)
    return hashes


def extend(result,commercial,benchmarks,diag,progress=None):
    h = source()
    require(file_sha(ECON)==PIN,'ECONOMIC_RECEIPT_CHANGED')
    old = Handoff.model_validate_json(ECON.read_bytes())
    est = result.source.estimate
    model = demo_model()
    require(est.result_fingerprint==h['estimated_input'] and result.route==old.route
            and model.model_dump(mode='json')==h['assumptions'] and old.commercial==commercial
            and old.benchmarks==benchmarks and old.replay['hashes']==h['hashes']
            and result.materials=={m:result.materials[m] for m in METALS}
            and all(result.materials[m].recovered_g==old.valuation.materials[m].mass_g for m in METALS),
            'STALE_SCENARIO')
    cfg = Settings(**(h['configuration'] | {'iterations':LAST}))
    times = diag['timings']
    start = perf_counter()
    inputs,joint,physical = generate(est,bind(est,model),cfg,progress)
    times['generation'] = perf_counter()-start
    run = SimpleNamespace(output=SimpleNamespace(configuration=cfg),joint=joint)
    rt = {}
    a,stats,hist,balance = propagate(run,result.route,result.scope,rt)
    times['recovery'] = rt
    hashes = verify_rows(inputs,joint,a,h['hashes'])
    if progress:
        progress('200000/200000 recovery rows | both nested prefixes verified | 0 invalid')
    recovered = {m:a[m+'_recovered'] for m in METALS}
    inputs.update({m+'_efficiency':a[m+'_efficiency'] for m in METALS})
    values,env = compute(inputs,recovered,commercial,benchmarks,times)
    downstream = values | env
    require(digest(downstream,100000)==old.replay['output_hash'],'ECONOMIC_PREFIX_MISMATCH')
    np.testing.assert_allclose(values['cost'],inputs['mass']*23/1000,rtol=1e-14)
    np.testing.assert_allclose(values['revenue'],values['gross']*.95,rtol=1e-14)
    np.testing.assert_allclose(sum(recovered.values()),a['tracked_recovered'],rtol=0,atol=0)
    checks = validate_moments(inputs,recovered,values,env,benchmarks)
    economic,decisions,ranks,risks = diagnostics(inputs,recovered,values,env,benchmarks,cfg,times)
    # Phase 8.2's risk helper uses a closed 100k list. Append only the authorized endpoint.
    risks[LAST] = risk(values['profit'])
    decisions['probabilities']['status'] = 'CONVERGED' if all(
        p['precise'] for n in (100000,LAST) for p in risks[n]['probabilities'].values()) else 'NOT_CONVERGED'
    for k,d in decisions.items():
        if k=='probabilities':
            continue
        pair = d['checkpoints'][-2:]
        require([p['n'] for p in pair]==[100000,LAST],'WRONG_CHECKPOINTS')
        d['criteria_by_size'][LAST] = {f:all(p['checks'][f] for p in pair) for f in pair[0]['checks']}
        require((d['status']=='CONVERGED')==all(d['criteria_by_size'][LAST].values()),'CHECKPOINT_DRIFT')
    nested = {n:{k:checkpoint(hist[k],n,cfg) for k in OUTPUTS} for n in (*SIZES,LAST)}
    require(all(nested[100000][k]['status']=='CONVERGED' if h['eligible'][k] else
                nested[100000][k]['status']=='NOT_CONVERGED' for k in OUTPUTS),'HISTORY_DRIFT')
    statuses = {k:v['status'] for k,v in (hist | decisions).items()}
    all_stats = stats | economic
    allowed = {k:v for k,v in all_stats.items() if statuses[k]=='CONVERGED'}
    receipt = dict(configuration=cfg.model_dump(),hashes=hashes,
                   historical_economic_prefix=old.replay['output_hash'],economic_hash=digest(downstream,LAST),
                   sample_identity=key([est.result_fingerprint,hashes,cfg.model_dump()]),
                   index='zero-based row in shared sequence',method='reclaim_ai.assessment.replay',
                   historical_version='8.1.1 and 8.2 at 100000 remain separate',historical_withheld=h['withheld'])
    diag.update(replay=receipt,physical=dict(input=physical,recovery=balance),
                analytical=dict(recovery=analytical(stats,moments()),downstream=checks),
                convergence=dict(recovery=nested,downstream=decisions,additional_recovery={
                    k:v for k,v in hist.items() if k not in OUTPUTS}),statistics=all_stats,
                arrays={k:x for k,x in (a | downstream).items() if k in allowed})
    return dict(statistics=allowed,convergence=statuses,replay=receipt,
                sensitivity={k:v for k,v in ranks.items() if k in allowed},
                risk=risks[LAST] if statuses['probabilities']=='CONVERGED' and 'profit' in allowed else None)
