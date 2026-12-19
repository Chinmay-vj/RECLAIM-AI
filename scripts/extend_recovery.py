"""Bounded illustrative Phase 8.1.1 replay. No database or model inference."""
from hashlib import sha256
from math import comb, sqrt
from types import SimpleNamespace
import numpy as np

from run_material_recovery import ROOT, Settings, reference, demo, demo_model
from phase8_portable_pins import publication_pins
from reclaim_ai.estimation.monte_carlo import bind, generate, simulate
from reclaim_ai.estimation.diagnostics import summarize
from reclaim_ai.rag.common import key, file_sha, read_json
from reclaim_ai.recovery.coverage import require
from reclaim_ai.recovery.engine import propagate, Result

PRIOR = ROOT/'reports/phase_8_1'
MANIFEST_HASH = 'c651eff804b769abd13368dccab6d36ae96d57b3146e34a6d47a23613f6689a2'
SIZES = (10000,25000,50000,100000)
METALS = ('Cu','Au','Ag')
OUTPUTS = tuple(m+'_'+suffix for suffix in ('recovered','unrecovered') for m in (*METALS,'tracked'))


def pinned():
    manifest = PRIOR/'artifact_fingerprints.json'
    require(file_sha(manifest)==MANIFEST_HASH,'Historical manifest changed')
    return publication_pins(read_json(manifest))


def digest(arrays,n):
    return key({k:sha256(v[:n].tobytes()).hexdigest() for k,v in arrays.items()})


def triangle(u,h):
    v = h*h/6
    return np.array([1,u,u*u+v,u**3+3*u*v,u**4+6*u*u*v+2.4*v*v],dtype=np.longdouble)


def moments():
    # Factor out the common physical mass BEFORE summing independent metal fractions.
    mass = triangle(1000,10)
    targets = {}
    for suffix in ('recovered','unrecovered'):
        total = triangle(0,0)
        for m,c,rate in zip(METALS,(.171,.000967,.000162),(.90,.85,.80)):
            p = rate if suffix=='recovered' else 1-rate
            term = triangle(c,.1*c)*triangle(p,.05)
            targets[m+'_'+suffix] = mass*term
            total = np.array([sum(comb(k,j)*total[j]*term[k-j] for j in range(k+1)) for k in range(5)])
        targets['tracked_'+suffix] = mass*total
    return targets


def analytical(stats,targets):
    checks = {}
    for name,(_,u,m2,m3,m4) in targets.items():
        v = m2-u*u
        fourth = m4-4*u*m3+6*u*u*m2-3*u**4
        n = stats[name]['n']
        checks[name] = {}
        for field,target,se in [('mean',float(u),sqrt(v/n)),
                                ('sample_variance',float(v),sqrt((fourth-(n-3)/(n-1)*v*v)/n))]:
            error = abs(stats[name][field]-target)
            checks[name][field] = dict(expected=target,observed=stats[name][field],
                absolute_error=error,relative_error=error/target,standard_error=se,
                limit=5*se,passed=error<=5*se)
            require(error<=5*se,'Analytical discrepancy '+name+' '+field)
    return checks


def checkpoint(history,n,cfg):
    points = [p for p in history['checkpoints'] if p['n']<=n]
    require(points[-1]['n']==n and n>=cfg.min_samples and len(points)>=3,'Invalid prefix')
    pair = points[-2:]
    criteria = {k:all(p['checks'][k] for p in pair) for k in pair[0]['checks']}
    details = []
    for p in pair:
        v = p['values']
        precision = 1.96*p['mean_mcse']/abs(v['mean'])
        bands = {k:max(abs(z-v[k]) for z in p['order_statistic_95'][k])/abs(v[k])
                 for k in ('low','high')}
        details.append(p | dict(mean_relative_half_width=precision,
                                tail_relative_half_width=bands,
                                mean_width_pass=precision<=cfg.mean_relative,
                                mean_change_pass=p['changes']['mean']['relative']<=cfg.mean_relative,
                                tail_width_pass={k:w<=cfg.tail_relative for k,w in bands.items()},
                                tail_change_pass={k:p['changes'][k]['relative']<=cfg.tail_relative for k in bands}))
    return dict(status='CONVERGED' if all(criteria.values()) else 'NOT_CONVERGED',
                criteria=criteria,last_two=details)


def gate(stats,decisions):
    allowed = {k:stats[k] for k in OUTPUTS if decisions[k]['status']=='CONVERGED'}
    return dict(statistics=allowed,withheld=[k for k in OUTPUTS if k not in allowed],
                eligible={k:k in allowed for k in OUTPUTS},
                single_stage_loss_eligible={m:m+'_unrecovered' in allowed for m in METALS})


def extend(*,operating_mode='SCIENTIFIC',acknowledge_illustrative=False,progress=None):
    require(operating_mode=='REVIEW' and acknowledge_illustrative is True,'Explicit illustrative REVIEW required')
    pins = pinned()
    path = PRIOR/'phase_8_2_handoff.json'
    require(file_sha(path)==pins[path.relative_to(ROOT).as_posix()],'Untrusted original receipt')
    prior = Result.model_validate_json(path.read_bytes())
    require(prior.route==demo('joint') and prior.source.assumptions==demo_model()
            and prior.source.configuration==Settings() and tuple(prior.scope)==METALS,'Demo drift')
    est = simulate(reference(),operating_mode='REVIEW',acknowledge_illustrative=True,
                   estimation_package=prior.source.estimate).output.estimate
    cfg = Settings(**(prior.source.configuration.model_dump() | dict(iterations=SIZES[-1])))
    inputs,joint,physical = generate(est,bind(est,prior.source.assumptions),cfg,progress)
    require(all(np.array_equal(inputs['mass']*inputs[m],joint[m]) for m in METALS),'Alignment')
    run = SimpleNamespace(output=SimpleNamespace(configuration=cfg),joint=joint)
    timings = {}
    arrays,full,conv,diag = propagate(run,prior.route,prior.scope,timings)
    hashes = {}
    for name,data,expected in [('contained',joint,prior.source.joint_hash),('recovery',arrays,prior.joint_hash)]:
        actual = digest(data,SIZES[0])
        require(actual==expected,'Historical prefix mismatch '+name)
        hashes[name] = dict(prior=expected,prefix=actual,match=True,extended=digest(data,SIZES[-1]))
    stats,decisions,checks = {},{},{}
    targets = moments()
    historical = read_json(PRIOR/'convergence_analysis.json')['joint']
    for n in SIZES:
        stats[n] = {k:full[k] if n==SIZES[-1] else summarize(arrays[k][:n]) for k in OUTPUTS}
        decisions[n] = {k:checkpoint(conv[k],n,cfg) for k in OUTPUTS}
        checks[n] = analytical(stats[n],targets)
        if n==SIZES[0]:
            require(all(stats[n][k]==prior.statistics[k] and decisions[n][k]['criteria']==historical[k]['criteria']
                    and conv[k]['checkpoints'][:len(historical[k]['checkpoints'])]==historical[k]['checkpoints']
                    for k in OUTPUTS),'10k history changed')
        if progress:
            progress(f"{n}/{SIZES[-1]} prefix | {len(gate(stats[n],decisions[n])['statistics'])}/8 converged")
    require(all(decisions[SIZES[-1]][k]['status']==conv[k]['status'] for k in OUTPUTS),'Criteria drift')
    handoff = gate(stats[SIZES[-1]],decisions[SIZES[-1]]) | dict(
        version='8.1.1-joint-v1',mode='REVIEW',illustrative_only=True,scientific_approved=False,
        original_calculation=prior.calculation_id,estimated_input=est.result_fingerprint,
        route=prior.route.model_dump(mode='json'),configuration=cfg.model_dump(),
        assumptions=prior.source.assumptions.model_dump(mode='json'),hashes=hashes,
        scope=prior.scope,deterministic=prior.model_dump(mode='json',include={'materials','boundary','totals_g'}),
        original_balance=est.balance.model_dump(mode='json'),excluded=prior.diagnostics['excluded'],
        replay='extend_recovery.replay_allowed',joint_replay_available=True,
        limitations=['Synthetic rates independent of shared mass and composition',
                     'Tracked metals only','No product purity or saleability assumed',
                     'Only explicitly eligible output summaries and replay columns are released'])
    return dict(extended_simulation_statistics=stats,convergence_checkpoint_analysis=decisions,
                analytical_moment_validation=checks,joint_replay_verification=dict(hashes=hashes,
                historical_statistics_exact=True,shared_mass_verified=True,seed=cfg.seed),
                physical_mass_balance=dict(contained=physical,recovery=diag),
                phase_8_2_updated_handoff=handoff), arrays, timings


def replay_allowed(receipt, names, *, operating_mode='SCIENTIFIC', acknowledge_illustrative=False):
    """Recompute status independently. Never trust client flags or release a withheld column."""
    names = tuple(names)
    require(names and set(names)<=set(OUTPUTS) and all(receipt['eligible'].get(k) is True for k in names),
            'Withheld or unknown output')
    reports,arrays,_ = extend(operating_mode=operating_mode,acknowledge_illustrative=acknowledge_illustrative)
    trusted = reports['phase_8_2_updated_handoff']
    require(receipt==trusted and set(names)<=trusted['statistics'].keys(),'Withheld or changed receipt')
    return {k:arrays[k] for k in names}
