"""Consolidate the measured release, including a paired comparison of the two leaders."""
from reclaim_ai.optimization.robust94.core import *


def report(high,cache):
    def get(k):
        return load(OUT/(k+'.json'))
    plan,w,s,a,final,sens,reg = map(get,['plan','workload','screening','analysis','finalists','sensitivity','regression'])
    f = a['fronts']
    i,j = [f[e]['compromise'] for e in ('R1','R3')]
    p = {}
    for file in (OUT/'refinement').glob('*.npz'):
        with np.load(file,allow_pickle=False) as z:
            for k in (i,j):
                if k in z.files:
                    p[k] = z[k]
    rng = np.random.default_rng(plan['bootstrap_seed'])
    diffs = []
    for _ in range(plan['bootstrap']):
        ix = rng.integers(25000,size=25000)
        diffs.append(cvar(p[j][ix])-cvar(p[i][ix]))
    delta = p[j]-p[i]
    comparison = dict(R3_minus_R1=float(high[j]['s']['tail']-high[i]['s']['tail']),
        tail_se=np.std(diffs,ddof=1),interval=np.percentile(diffs,[2.5,97.5]),
        mean_difference=delta.mean(),paired_se=delta.std(ddof=1)/len(delta)**.5)
    save(OUT/'paired_leaders.json',comparison)
    text = f"""# Phase 9.4B | Robust optimization under illustrative uncertainty

## Decision

Among the 127 refined decisions, R1 delivered EUR {high[i]['s']['profit']:.8f} mean profit and R3 delivered EUR {high[j]['s']['tail']:.8f} lower-tail profit. R3 sacrificed EUR {-delta.mean():.8f} in mean for EUR {comparison['R3_minus_R1']:.8f} in CVaR. Paired SE for the mean difference was {comparison['paired_se']:.8f}. The conditional paired bootstrap interval for the CVaR difference was [{min(comparison['interval']):.8f}, {max(comparison['interval']):.8f}] EUR. Selection used these same rows. Tiny differences require independent assessment.

At the primary 95% and stricter 99% joint requirements the conclusion is **No feasible candidate observed under this search budget.** At 90% there are provisional options. The study supports an independent assessment of {len(final)} frozen decisions. It cannot certify a process.

## Protocol and provenance

The external [Phase 9.4A manifest](../phase_9_4a/artifact_fingerprints.json) digest was {PIN}. The upstream verifier checked 173 entries, 65 receipts and 10 archives. Its combined receipt established the 507-test starting point. The [frozen plan](plan.json) records all upstream counts, exact configuration and calculation identities, the PCG64 seed ledger and the pilot. Scientific Mode fails closed. All numbers are ILLUSTRATIVE_SYNTHETIC_RESPONSE under REVIEW.

The optimization bank uses the existing demo transport with a separate Phase 9.4B identity in the plan, seed {plan['optimization_seed']}, distribution digest and zero-based row number. No existing role was reassigned. All candidates share seven independently sampled triangular coordinates in the archived order. Candidate comparisons use identical rows and nested prefixes. See [the inherited formulation](../phase_9_4a/uncertainty_formulation.md) and [material response](../phase_9_4a/recovery_extension_formulation.md). No independent validation bank was created.

The pilot exercised 128 requests in {plan['pilot']['seconds']:.3f} s including selection and checkpointing. The projected {plan['pilot']['estimated']:.2f} s justified five seeds for multi-objective work. Each of R1–R3 used 7, 19 and 42. R4–R9 added 73 and 101. Each of 39 runs used 32 members for 32 generations including initialization. R10 reuses results. Runs share initial conditions across experiment families for a given operator seed.

The historical pool includes the three 1,000-row screens, A–L, E4–E7 and 25 challenger roles including ten near and ten far within-run dominated rows. The 20 dominated roles map to {len(s['dominated'])} physical decisions. Three appear on each of the pooled R5, R6 and R7 fronts. Their former within-run status and different objective sets preclude attributing that change solely to uncertainty. No dominated GOLD challenger met the primary screen. Added 256 scrambled Sobol rows, corners and six perturbations around I. [Sources](sources.json) preserve all roles. Physical IDs hash the target and full little-endian float64 controls. Proposal archives preserve repeated requests. Cache scope includes the plan, source, bank, prefix and nominal cost/profile. Refinement recomputes full vectors for exact order statistics. Non-nominal models use separate evaluations.

## Mathematical formulation

For each row compute profit as payable quote value less mass-scaled costs. Maximize sample means of batch profit and applicable recovery fractions. Report mean expenditure, tracked grams and mean profit per kg separately from total profit divided by total feed kg. Balanced recovery is the mean of row-wise geometric means. Minimize deterministic dimensionless burden. The simulator checks mass closure, residual-only recovery, financial identities and valid physical states. Numerical or physical failures abort evaluation. Signed residuals use native units. Invalid rows cannot become favorable samples.

At tail probability α and confidence 1−α, sort profit ascending. Sum the first floor(nα) profits and add the fractional remaining weight times the next order statistic when needed. Divide by nα. Maximize this lower mean, equivalently minimize upper-tail loss for loss equal to negative profit. Primary α is .05. Refined diagnostics include .01 and .10. Quantiles use linear interpolation. Sample variance uses n−1. Mean MCSE is sample SD divided by √n. The gap is mean minus CVaR. [R10 data](comparison.csv) contain percentiles, paired gains and win rates. Full moment, event and constraint details are in the refinement receipts.

R1–R7 allow all targets. R2 bounds burden at 100 within 1e-10. R8 and R9 require GOLD. Each E10 row must satisfy expenditure ≤ EUR 25, profit ≥ EUR 23 per batch, Cu fraction ≥ .85 and burden ≤ 120 within 1e-10 native tolerance. Violation summaries use positive excess after tolerance and joint CV sums normalized group maxima. E10 diagnostics for GOLD are separate from unconstrained experiments. Other common diagnostic rows pass vacuously. Original anchor constraints are under historical_roles. Deterministic feasibility is recorded separately.

For k joint successes in n IID rows, empirical eligibility uses k/n ≥ threshold. Conservative eligibility uses the .05 beta quantile with shapes k and n−k+1, zero when k=0. The upper satisfaction bound uses the .95 quantile with shapes k+1 and n−k, one when k=n. These are separate one-sided limits. A threshold bracketed by these limits is ambiguous. Zero failures still allow a violation probability up to 1−.05^(1/n). Adaptive screening invalidates an independent certification interpretation.

NSGA-II uses tournament selection, bounded SBX (.9, index 15) and polynomial mutation (1/3, index 20). A target is inherited categorically with .1 probability of uniform redraw outside GOLD-only runs. BALANCED priority resets to .5. Continuous coordinates are intensity, priority and residual effort. Eligible solutions precede others. Ineligible E10 rows use lexicographic shortfall then mean normalized violation. No objective penalty is introduced. Because primary E10 eligibility remained empty, these runs explored reliability shortfalls and produced no eligible primary Pareto archive.

## Pooled and retained fronts

All maximized coordinates change sign internally. Hypervolume divides monetary axes by 40 and burden by 200, leaves fractions unchanged and uses a strictly worse fixed 1.1 per axis without clipping. Compare only identical axes and screens. Compromise minimizes maximum range-scaled distance from the observed ideal. Spacing is mean nearest-neighbour distance on fixed scales. Equal objective vectors survive. These are finite pooled fronts without continuous optimality guarantees.

Study | Axes | Initial 10k | Matched 10k | Refined 25k | Initial HV | Seed sizes
---|---|---:|---:|---:|---:|---:
"""
    for e,axes in AXES.items():
        v = s['initial'][e]
        sizes = [x['size'] for name,x in s['seeds'].items() if name.startswith(e+'_')]
        text += f"{e} | {', '.join(axes)} | {v['size']} | {a['matched10'][e]['size']} | {f[e]['size']} | {v.get('hv','—')} | {min(sizes)}–{max(sizes)}\n"
    text += """
R10 pairs the baseline, deterministic challengers and refined extremes. Refinement retained profit-spaced representatives, axis extremes, compromises, near-threshold GOLD rows, historical anchors and dominated controls. The 25k set does not exhaust the initial pool. See [initial and seed fronts](screening.json) and [matched fronts](analysis.json).

Prefix | Threshold | GOLD tested | Empirical | Conservative | Ambiguous | Conservative R8 / R9 front sizes
---|---:|---:|---:|---:|---:|---:
"""
    for n,group in [(10000,s['initial']),(25000,f)]:
        for t in LEVELS:
            v = group[f'R8_{t}_lo']
            text += f"{n} | {t} | {v['tested']} | {group[f'R8_{t}_p']['eligible']} | {v['eligible']} | {len(v['ambiguous'])} | {v['size']} / {group[f'R9_{t}_lo']['size']}\n"
    text += """
## R10 and frozen finalists

Batch economics in EUR. Joint frequency refers only to the separate GOLD E10 diagnostic. Original role feasibility is preserved in the refinement data.

Role | Target | Point | Mean | MCSE | CVaR 5% | Au | Balanced | Tracked g | Burden | E10
---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:
"""
    for k,v in final.items():
        h = high[k]
        x = h['s']
        vals = [h['deterministic']['metrics']['operating_profit'],x['profit'],x['sd']/25000**.5,x['tail'],x['Au'],x['balanced'],x['tracked'],x['burden']]
        text += v['roles'][0]+' | '+h['t']+' | '+' | '.join(f'{y:.6f}' for y in vals)+' | '+(str(x['chance']['p']) if h['t']=='GOLD' else '—')+'\n'
    text += """
Candidate I had historical expenditure and joint estimates .50024 and .43936 with one satisfactory transition. The optimization bank gave .506 and .4472 at 10k and .50344 and .44396 at 25k. Historical convergence remains unresolved. Across 127 matched decisions no relative mean change exceeded .002 and no relative CVaR change exceeded .005. Four joint frequency changes exceeded .002. One transition cannot meet the two-transition rule. The 400 paired bootstrap resamples with seed 946002 use identical row indices across seven shortlisted decisions. Percentile intervals and paired SEs in analysis.json describe conditional simulation precision only.

## Model sensitivity at 10k

Rows count strict pairwise order reversals versus nominal on the same 19 decisions. Membership changes count symmetric differences for R6. Profiles have no probability weights. Burden-only changes may alter fronts without changing monetary order.

Profile / linear weight | Mean | CVaR | 95% screen changes | R6 membership changes
---|---:|---:|---:|---:
"""
    for k,v in sens.items():
        text += f"{k} | {v['profit']} | {v['tail']} | {len(v['changes']['0.95'])} | {len(v['membership']['R6'])}\n"
    text += f"""
## Validation and performance

The combined suite passed {reg['passed']} tests including {reg['historical']} historical and {reg['new']} new in {reg['seconds']:.3f} seconds. No failures, errors or skips. Tests cover independent dominance and hypervolume oracles, confidence boundaries, authorization, replay and tampering. At smoke scale the interrupted generation-two population reproduced the complete four-generation archive, RNG and objectives exactly. Each production search writes an atomic latest complete receipt every four generations. Earlier cache references require the corresponding verified pool and earlier run deltas. [Regression provenance](regression.json).

Maximum absolute residuals from refined checks in native units were {a['residuals']}. Each decision used three scalar spot checks plus sorted tail references. The 1e-10 tolerance held.

The 3,266-decision pool and 39,936 evolutionary requests made {w['logical']:,} logical evaluations. {w['hits']:,} hits left {w['unique']:,} unique 10k evaluations and {w['scenarios']:,} physical rows in {w['seconds']:.3f} s ({w['scenarios']/w['seconds']:,.0f} rows/s). Refinement used {len(high)*25000:,} rows and sensitivity added {a['sensitivity_evaluations']:,}. Analysis took {a['seconds']:.3f} s. Peak recorded RSS across these stages was {max(w['memory']['peak'],a['memory']['peak']):.2f} MiB. These times exclude implementation, smoke tests, plotting, regression and release checks.

## Limits, handoff and reproduction

Illustrative responses, independent bounded inputs and fixed quotes do not establish laboratory recovery, individual PCB accuracy, environmental benefit or commercial performance. Search seeds characterize algorithm variability on one bank. They do not independently replicate scenario uncertainty. No TOPSIS, independent validation or downstream selection was performed.

See the [frozen roles](finalists.json), [independent assessment contract](phase_9_4c_developer_contract.md), [handoff](phase_9_4c_handoff.json), [schema](phase_9_4c_interface_schema.json), [readiness](readiness.json) and [PowerShell guide](demonstration_guide.md). The SHA256 inventory includes phase-owned code, configuration, tests and outputs. Its own bytes, interpreter caches outside the release, external evidence and Git metadata are excluded. Historical releases retain their own pins.

## Research figures

[Contact sheet](preview.png)

"""
    for file in sorted((OUT/'figures').glob('*.png')):
        text += f'- [{file.stem}](figures/{file.name}) · [SVG](figures/{file.stem}.svg)\n'
    (OUT/'report.md').write_text(text,encoding='utf8')

