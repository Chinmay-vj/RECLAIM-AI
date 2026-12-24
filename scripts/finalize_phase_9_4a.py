"""Seal the interrupted 9.4A release once or independently verify it."""
import argparse
import io
import json
import time
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from unittest.mock import patch

import jsonschema
import numpy as np
import run_uncertainty_simulation as run
import validate_phase_9_4a as validation
from reclaim_ai.optimization.uncertainty94.diagnostics import scalar
from reclaim_ai.optimization.uncertainty94.registry import CFG, PIN, ROOT, OUT, digest, read, require
from reclaim_ai.optimization.uncertainty94.simulation import stats, frequency

manifest = OUT/'artifact_fingerprints.json'
start = time.monotonic()
hand = 'phase_9_4b_handoff'
schema = 'phase_9_4b_interface_schema'


def log(msg):
    print(f'{time.monotonic()-start:.2f}s {msg}', flush=True)


def get(name):
    return read(OUT/(name+'.json'))


def normalized(x):
    return json.loads(json.dumps(x, allow_nan=False))


def audit(r, cs):
    reg = get('regression_results')
    require([reg[k] for k in ('passed','historical','new','failure','error','skipped','exit_code')]
            == [507,489,18,0,0,0,0] and len(set(reg['cases']))==18 and len(reg['sources'])==18
            and all(digest(ROOT/p)==h for p,h in reg['sources'].items()), 'Regression provenance')
    for key, value in [('uncertainty_registry',run.registry(r)),('sensitivity_scenario_registry',run.profiles(r)),
                       ('representative_candidate_registry',{k:c.record() for k,c in cs.items()})]:
        require(get(key)==normalized(value),key)
    log('2/5 Reusing 507 passes, 0 failures. Checking 65 receipts')
    args = argparse.Namespace(demo='campaign',replay=True,output_dir=OUT)
    with redirect_stdout(io.StringIO()) as output:
        if manifest.exists():
            run.campaign(r,args,cs,run.Store(r,OUT,replay=True))
        else:
            # Re-derive validation tables in memory. Exclude run-dependent timings.
            def compare(name,data):
                old = get(name)
                new = normalized(data)
                for key in {'resume_validation':['production_replay_seconds'],
                            'reproducibility_validation':['seconds','replay'],
                            'performance_metrics':['replay','storage']}.get(name,[]):
                    old.pop(key)
                    new.pop(key)
                if name.endswith('_results') and isinstance(old,list):
                    old.sort(key=str)
                    new.sort(key=str)
                require(old==new,'Derived report drift '+name)
            with patch.object(validation,'save',compare), patch.object(validation,'export',lambda *a: None):
                validation.report(r,cs,args)
    require(output.getvalue().count('Verified checkpoint')==65,'Incomplete replay')
    log('3/5 65/65 reused. Checking 10 archives and scalar samples')
    banks = get('scenario_bank_manifest')
    for name,b in banks.items():
        with np.load(OUT/'scenarios'/(name+'.npz'),allow_pickle=False) as z:
            x = z['draws']
            require(z.files==['draws'] and x.dtype==np.float64 and x.shape==(b['meta']['n'],7)
                    and np.isfinite(x).all() and (x[:,0]>0).all() and (x[:,1:4].sum(1)<=1).all()
                    and all(((x[:,i]>=lo)&(x[:,i]<=hi)).all() for i,(lo,_,hi) in enumerate(r.dist.values())),name)
            if name=='bank_panel':
                panel = x
    data = get('candidate_simulation_statistics')['panel_10000']
    errors = []
    for labels in ['A','C','D','I','BEGHJKL']:
        name = 'remaining' if len(labels)>1 else 'expanded_'+labels
        keys = 'operating_profit profit_gain tracked feed_error gross_error feasible'.split()
        with np.load(OUT/'summaries'/(name+'.npz'),allow_pickle=False) as z:
            require(set(z.files)=={c+'_'+k for c in labels for k in keys},name)
            for c in labels:
                for k in keys:
                    x = z[c+'_'+k]
                    mask = k=='feasible'
                    require(x.shape==(10000,) and x.dtype==(np.bool_ if mask else np.float64)
                            and np.isfinite(x).all(),c+k)
                    require((frequency(x)==data[c]['events'][k] if mask else stats(x)==data[c]['metrics'][k]),c+k)
                    if k in keys[:3]:
                        for i in (0,4999,9999):
                            ref = scalar(r,cs[c],panel[i],run.profiles(r)['nominal'],0)
                            errors.append(abs(ref[k]-x[i]))
    require(max(errors)<=1e-10,'Scalar sample drift')
    log(f'10/10 archives passed. 99 scalar comparisons max {max(errors):.4g}')
    figs = OUT/'figures'
    png = sorted(figs.glob('*.png'))
    require(len(png)==len(list(figs.glob('*.svg')))==12 and all(
        ET.parse(p.with_suffix('.svg')).getroot().tag.endswith('svg') for p in png),'Figure pairs')
    v = get('scalar_batch_equivalence')
    h = get('phase_8_3_reproduction')
    conv = get('convergence_diagnostics')
    perf = get('performance_metrics')
    require(h['exact_statistics']==27 and max(h['errors'].values())==0 and
            all(h['receipt']['hashes'][k]==val for k,val in h['hashes'].items()),'Historical reproduction')
    require(v['scalar_checks']==2208 and v['neutral_targets']==4 and v['reversed_equal']
            and not (v['physical_disagreements'] or v['constraint_disagreements'])
            and max([*v['deterministic'].values(),*v['max_absolute'].values(),
                     *get('numerical_precision_validation')['maxima'].values(),
                     get('alternative_cost_validation')['max_error']])<=1e-10,'Numerical acceptance')
    require(len(conv['checkpoints'])==180 and conv['criteria']==r.config['convergence']
            and perf['accepted_evaluations']==6722944 and get('common_random_number_validation')['ratio']<1
            and get('physical_balance_validation')['failures']==0,'Diagnostics')
    return png


def deliverables(r,cs,png):
    conv = get('convergence_diagnostics')
    # Only reachable after all mandatory gates in audit() have passed.
    passed = """implementation_complete historical_integrity baseline_reproduction uncertainty_registry
    sampling_protocol scenario_bank_verified common_random_numbers_verified historical_simulation_reproduction
    deterministic_equivalence physical_accounting_validated economic_propagation_validated
    constraint_uncertainty_validated scalar_vectorized_equivalence batch_independence resume_support
    reproducibility convergence_assessed coefficient_sensitivity_analysis alternative_cost_analysis
    performance_assessed regression_accepted phase_9_4b_engineering_ready""".split()
    deferred = """robust_optimization_complete uncertainty_aware_optimization_complete
    independent_finalist_validation_complete topsis_ranking_complete scientific_process_model_validated
    environmental_impact_model_validated industrial_recommendation_ready continuous_global_optimality_proven
    full_optimization_complete""".split()
    flags = dict.fromkeys(passed,True) | dict.fromkeys(deferred,False)
    flags['convergence_established'] = not conv['unresolved']
    def doc(name):
        return (OUT/(name+'.md')).read_text(encoding='utf8')
    contract = dict(version='9.4A',source=r.source,configuration=CFG,prior_manifest=PIN,
        authorization=['REVIEW','--acknowledge-illustrative'],scientific_eligible=False,
        controls=['intensity','priority','effort'],control_type='float64[3] in [0,1], BALANCED priority 0.5',
        compatible={t:{e:p.id for e,p in g.items()} for t,g in r.groups.items()},
        candidates=get('representative_candidate_registry'),protocol=get('sampling_protocol'),
        banks={k:v['meta'] for k,v in get('scenario_bank_manifest').items()},
        profiles=get('sensitivity_scenario_registry'),workload=get('phase_9_4b_workload_projection'),
        outputs='float64[n] or bool[n] per candidate. Maximize operating_profit EUR/batch, profit_per_kg EUR/kg, Cu Au Ag and balanced_recovery fractions. Minimize resource_burden index. Invalid physics aborts.',
        rules={k:[vars(a) for a in c.problem.active] for k,c in cs.items()},
        formulation=doc('uncertainty_formulation'),contract=doc('phase_9_4b_developer_contract'),
        limitations=doc('mathematical_limitations')+doc('scientific_limitations'),
        unresolved=conv['unresolved'],readiness=flags)
    contract = normalized(contract)
    # Closed, release-specific values prevent accidentally mixing versions.
    spec = {'$schema':'https://json-schema.org/draft/2020-12/schema','type':'object',
            'required':list(contract),'additionalProperties':False,
            'properties':{k:{'const':v} for k,v in contract.items()}}
    return {hand:contract,schema:spec,'readiness':flags,'report':report(doc,png,conv)}

def report(doc,png,conv):
    text = """# Phase 9.4A | Uncertainty propagation under illustrative assumptions

## Decision

Engineering handoff is ready for a separately authorized study. The largest panel mean belongs to C, but its advantage over B is only EUR 0.00003829 per batch. Costs can reverse apparent improvements over A. Two E10 frequencies still lack the required stability. These results cannot select an industrial process.

## Recovery and provenance

The interruption left 158 reports and supporting files. Recovery used the supplied immutable backup audit (1,551 matching originals) without repeating it. No earlier task transcript was available. Acceptance follows the frozen upstream contract, configuration, implementation and recorded criteria. No campaign, timing run, plot or regression was repeated.

Review authenticated 65 Phase 8.3 dependencies, 67 from 9.1, 151 from 9.2, 349 from 9.3A and 616 from 9.3B under their existing historical rules. It checked the upstream schema and reconstructed problem identities. See [audit](historical_dependency_audit.json). Seed 42 reproduced the contained and recovery prefix hashes and 27 exact historical summaries across the 200,000-row reference. Gross, payable, expenditure, profit and margin discrepancies were zero. Mean recovered tracked mass was 154.844555 g. The neutral deterministic profit was EUR 23.78596009. The simulated mean need not equal the deterministic point.

## Implementation and inputs

registry.py authenticates the release and defines candidates. simulation.py transforms common draws in blocks. diagnostics.py checks the scalar calculation and historical compatibility. checkpoint.py binds each stage to its inputs and source. All 65 receipts replayed. Ten archives passed shape, dtype, finiteness and identity checks. Restart uses complete authenticated stages only. The resume fixture exercises interrupted work and rejects changed or corrupt inputs.

Independent triangular inputs follow the hypothetical historical model. Bounds and modes come from the [registry](uncertainty_registry.json). Archived Cu, Au and Ag quotes are respectively 8.29, 58251.97 and 712.51 EUR/kg. See [economic checks](economic_uncertainty_validation.json) for payable factors and costs.

Variable | Lower | Mode | Upper
---|---:|---:|---:
"""
    for k,(lo,mode,hi) in get('sampling_protocol')['variables'].items():
        text += f'{k} | {lo} | {mode} | {hi}\n'
    text += '\n'+doc('uncertainty_formulation')+'\n'+doc('recovery_extension_formulation')
    text += """
## Panel design and paired results

The panel covers a neutral control, deterministic challengers, constraint boundaries and stress cases. D and F share physical outcomes with distinct experiment roles. Each row uses the same panel prefix at its indicated size. Profit, central 95% outcome interval, mean standard error and paired gain are EUR per batch. Win means strictly above A. Tracked mass is in grams. Recovery and event columns are fractions. Burden is dimensionless.

Role | Source | Target | Controls
---|---|---|---
"""
    for k,c in get('representative_candidate_registry').items():
        text += f"{k} | {c['origin']} | {c['target']} | {c['controls']}\n"
    text += """
Role | n | Profit | P2.5 | P97.5 | MCSE | Gain | Gain SE | Win | Tracked | Cu | Au | Ag | Balanced | Burden | Joint pass
---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:
"""
    d = get('candidate_simulation_statistics')
    for group in ('panel_10000','expanded_100000'):
        for k,s in sorted(d[group].items()):
            m,e = s['metrics'],s['events']
            p,g = m['operating_profit'],m['profit_gain']
            vals = [p['mean'],p['p2.5'],p['p97.5'],p['mcse'],g['mean'],g['mcse'],
                    e['outperform']['frequency'],*[m[x]['mean'] for x in
                    ('tracked','Cu','Au','Ag','balanced_recovery','resource_burden')],e['feasible']['frequency']]
            text += f"{k} | {p['n']} | "+' | '.join(f'{v:.6f}' for v in vals)+'\n'
    text += """
C beat B in 5,096 of 10,000 rows. Paired mean SE was EUR 0.00001473. In the separate 32 × 1,024 CRN diagnostic the paired to independent variance ratio was 0.003203. Precision gains depend on covariance. E beat A more often than it met its fixed threshold. L failed jointly throughout despite valid material balances. See [individual rules](constraint_uncertainty_validation.json).

## Stability and model sensitivity

43 of 45 monitored series met the nested rule. The two exceptions below reached only one consecutive pass. Further independent sampling is needed before using them for chance constraints.

I metric | Draws | Frequency | MCSE | Absolute change | Streak
---|---:|---:|---:|---:|---:
"""
    for row in conv['checkpoints']:
        if row['candidate']+' '+row['metric'] in conv['unresolved']:
            text += '{metric} | {draws} | {value} | {mcse} | {change} | {consecutive}\n'.format(**row)
    text += """
The 50 shared-bank variants cover eight candidates each. The ranges below show mean gains over A in EUR. Reversals count sign changes relative to nominal on this same bank. They describe dependence on assumptions and have no probability interpretation.

Model | Candidate | Minimum | Maximum | Reversals
---|---|---:|---:|---:
"""
    for model in ('coefficient_sensitivity','alternative_cost'):
        rows = get(model+'_results')
        for k in sorted({x['label'] for x in rows}):
            gains = [x['gain'] for x in rows if x['label']==k]
            count = sum(x['reversed'] for x in rows if x['label']==k)
            text += f'{model} | {k} | {min(gains):.6f} | {max(gains):.6f} | {count}\n'
    text += """
E reversed under 11 coefficient profiles. Linear blending reversed E at every positive weight, G at 0.75 and 1, and D at 1. The maximum cost identity error was 5.66e-15 EUR.
"""
    text += '\n'+doc('alternative_cost_formulation')+"""
## Verification and resources

Across 2,208 scalar checks and 48,000 vector rows the maximum absolute discrepancy was 1.688e-13. Deterministic maximum was 3.020e-14 across twelve roles. Four neutral targets matched. Reversed order and partitions 1 × 256 and 5 × 777 agreed. Physical and constraint disagreements were zero. Recovery also checked three stored rows for each of eleven distinct decisions across profit, gain and tracked mass. Maximum error was 5.685e-14.

Residual | Maximum absolute
---|---:
"""
    for k,x in get('numerical_precision_validation')['maxima'].items():
        text += f'{k} | {x:.9g}\n'
    text += """
The authenticated combined receipt records 489 historical and 18 new passes in 15.588 s with zero failures, errors or skips. All 18 file digests matched.

Recorded work comprised 6,722,944 accepted evaluations, 4,233,216 profiling evaluations, 315,096 distinct saved draws and 65,536 diagnostic draws. The 128 × 10,000 kernel took 0.634956 s at 2,015,889 evaluations/s. Peak recorded memory was 812.484375 MiB. Recorded scenario, summary and checkpoint storage was 16,564,766, 2,549,919 and 20,913,809 bytes respectively. [Future estimates](phase_9_4b_workload_projection.json) include 20.24 s with statistics for 1,000 × 10,000 using measured rates. These projections omit future ranking and disk overhead.

## Research figures

[Contact sheet](preview.png)

"""
    for p in png:
        text += f'- [{p.stem}](figures/{p.name}) · [SVG](figures/{p.stem}.svg)\n'
    for name in ('scientific_limitations','mathematical_limitations','phase_9_4b_developer_contract','demonstration_guide'):
        text += '\n'+doc(name)+'\n'
    return text+"""
## Release record

Recovery began on main at 14abd532606e6e06a5f03e9b1d2002e688a0786a with no tracked differences and existing untracked work. Historical files were preserved. No numerical repair was needed. Added scripts/finalize_phase_9_4a.py and five files here including this report, [flags](readiness.json), [handoff](phase_9_4b_handoff.json), [schema](phase_9_4b_interface_schema.json) and [SHA256 manifest](artifact_fingerprints.json). The manifest excludes itself, interpreter caches, temporary files, external evidence, backups and Git metadata. Prior releases are independently pinned. Keep the manifest digest separately for trusted verification.
"""


def fingerprints():
    files = [p for p in OUT.rglob('*') if p.is_file() and p!=manifest and p.suffix!='.tmp']
    files.extend((ROOT/'src/reclaim_ai/optimization/uncertainty94').glob('*.py'))
    files.extend(ROOT/p for p in ['configs/phase_9_4a_demo.json','tests/test_uncertainty94.py',
        'scripts/run_uncertainty_simulation.py',*[f'scripts/{x}_phase_9_4a.py' for x in
        ('plot','validate','regression','finalize')]])
    result = {}
    for i,p in enumerate(sorted(files),1):
        result[p.relative_to(ROOT).as_posix()] = digest(p)
        if i%50==0 or i==len(files):
            log(f'5/5 SHA256 {i}/{len(files)}')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operating-mode',default='SCIENTIFIC')
    parser.add_argument('--acknowledge-illustrative',action='store_true')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--expected-sha256')
    args = parser.parse_args()
    log('1/5 Authenticating historical dependencies')
    r = run.Review(args.operating_mode,args.acknowledge_illustrative)
    if args.verify:
        if args.expected_sha256:
            require(digest(manifest)==args.expected_sha256.lower(),'Manifest drift')
    else:
        require(not manifest.exists() and not args.expected_sha256,'Use --verify')
    cs = run.panel(r)
    docs = deliverables(r,cs,audit(r,cs))
    log('4/5 Checking handoff consumer and release documents')
    for name,obj in docs.items():
        p = OUT/(name+('.md' if name=='report' else '.json'))
        if not args.verify and not p.exists():
            p.write_text(obj if name=='report' else json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
        require((p.read_text(encoding='utf8') if name=='report' else read(p))==obj,name)
    h = get(hand)
    jsonschema.validate(h,get(schema))
    c = h['candidates']['D']
    problem = r.groups[c['target']]['E2']
    restored = run.Candidate('D',problem,tuple(c['controls']),c['origin'])
    require(restored.record()['id']==c['id'] and h['banks']['bank_panel']['n']==100000,'Consumer')
    hashes = fingerprints()
    require(len(hashes)==173,'Release inventory')
    if not args.verify:
        run.write(manifest,hashes)
    require(read(manifest)==hashes,'Fingerprint mismatch')
    log(f'{len(hashes)} passed, 0 failures. Manifest SHA256 {digest(manifest)}')


if __name__=='__main__':
    main()



