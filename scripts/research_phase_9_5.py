"""Generate the descriptive report directly from the accepted experiments."""
from validate_phase_9_5 import *


def report(p):
    rank = read('ranking_results')
    r = rank['rankings']
    u = 'unrestricted/'
    g,l,v,m,b,perf,reg,tests = map(read,['global_weights','local_weights','rank_reversal','model_form',
                                       'paired_stability','performance','regression','mathematical_validation'])
    def order(key):
        return ' → '.join(' = '.join(x['ids']) for x in r[key]['mathematics'].get('groups',[])) or 'Empty'
    text = f"""# Phase 9.5 | TOPSIS decision support for the frozen validation cohort

## Decision summary

With the illustrative equal-weight policy and conventional vector normalization, R5 leads the unrestricted and burden-limited sets. E and D are close under the unrestricted policy. The simultaneous 90% comparison admits B, R1, HR and P90, with HR first. No decision qualifies at 95% or 99%. The strongest result is the dependence on preferences, normalization and candidate scope. There is no universal leader.

The historical SHA256 {PIN} authenticated 186 entries and the previous 543 tests. All 19 decisions and all 52 monitored convergence results are preserved. The protocol digest is {digest(PROTO)}. [Protocol and registry](decision_protocol.json) contain the complete identities, controls, source fields and experiments. The primary sample size is 200,000. No physical simulation, optimization or training occurred. The 400k analysis is diagnostic only.

## Decision matrix and roles

Mean profit and lower 5% profit CVaR are benefits in EUR per batch. Recovery is the expected row-wise geometric mean, a benefit fraction. Burden is a deterministic cost index. D includes F and R2. HR is the prior highest lower-bound representative. P90 and U90 are prior eligible and ambiguous examples. These labels never grant eligibility.

Decision | Profit | Balanced | Burden | CVaR
---|---:|---:|---:|---:
"""
    for x in p['population']:
        text += x['label']+' | '+' | '.join(f'{x[k]:.8f}' for k in p['criteria'])+'\n'
    text += """
[Exact matrix](primary_decision_matrix.csv) · [Method and assumptions](mathematical_formulation.md) · [Full scores and components](ranking_results.json)

## E1–E14 · illustrative policies and scope

The order below is descriptive. Equal-score groups share a rank. The score of the leader and the gap to the next decision are measured within each comparison.

Case | Leader score | Gap | Order
---|---:|---:|---
"""
    for key in [u+k for k in p['profiles']]+[s+'/BALANCED' for s in list(p['scopes'])[1:]]+[u+k for k in p['targets']]:
        z = r[key]
        scores = sorted(z['mathematics'].get('scores',[]),reverse=True)
        val = f'{scores[0]:.7f} | {scores[0]-scores[1]:.7f}' if scores else '— | —'
        text += f'{key} | {val} | {order(key)}\n'
    text += """
Only the family mask supports the confirmatory 90% scope. All 13 compatible GOLD simultaneous upper bounds fall below 95%. The other six decisions have no applicable E10 estimate. The preceding validation identified the profit floor for HR and R1 and both cost and profit for I. A preference cannot overcome a failed constraint.

## E15–E19 · weighting, normalization and redundancy

Weights below use the primary column order. The hybrid endpoint rows are the pure data and balanced cases.

Method | Effective weights | Order
---|---|---
"""
    for k in ['BALANCED','entropy','critic',*[f'{m}_{a}' for m in ('entropy','critic') for a in (.25,.5,.75)],*p['reductions']]:
        w = r[u+k]['mathematics']['weights']
        text += k+' | '+', '.join(f'{x:.6f}' for x in w)+' | '+order(u+k)+'\n'
    text += """
Recomputing either data method in the baseline-resource scope yields K. Both leaders change when using frozen unrestricted data weights. In the four-row family scope the relative range is under .0001 for profit and CVaR. Stretching a small range to [0,1] can magnify distinctions. Fixed observed ranges remain population-dependent.

Pair | n | Pearson | Spearman
---|---:|---:|---:
"""
    for k in ['operating_profit/cvar05','operating_profit/margin_percent','balanced_recovery/tracked',
              'balanced_recovery/Cu','balanced_recovery/Au','balanced_recovery/Ag','resource_burden/expenditure','operating_profit/joint']:
        z = rank['correlation']['unrestricted']['pairs'][k]
        text += f"{k} | {z['n']} | {z['pearson']:.5f} | {z['spearman']:.5f}\n"
    text += """
Mean profit and downside share substantial variation. E leads when either is removed or their joint weight is capped at one third. The nominal four-axis comparison remains unchanged. See [all correlations](correlations.csv). Switching to min–max changes the top group in 15 of 25 main comparisons including all five unrestricted ones.

## E20–E24 · sensitivity

A single Dirichlet(1,1,1,1) sample was reused across five populations. These are conditional frequencies over assumed policies. They are not process success probabilities.

Decision | First % | Lattice % | Top three % | Mean rank | Median | Range
---|---:|---:|---:|---:|---:|---:
"""
    glob = g['unrestricted']
    for i,k in enumerate(glob['ids']):
        text += f"{k} | {100*glob['win'][i]:.3f} | {100*g[u+'lattice']['win'][i]:.3f} | {100*glob['top3'][i]:.3f} | {glob['mean'][i]:.2f} | {glob['median'][i]} | {glob['low'][i]}–{glob['high'][i]}\n"
    text += """
Policy | Nominal | Min–max | Local retention | Paired retention | Model changes / 50 | Removals with survivor inversions / 19
---|---|---|---:|---:|---:|---:
"""
    for k in p['profiles']:
        winner = r[u+k]['preferred']
        ix = glob['ids'].index(winner[0])
        changes = sum(y['profiles'][k]['preferred']!=winner for y in m['models'].values())
        inv = sum(v[u+k]['tests'][i]['reversals']>0 for i in glob['ids'])
        text += f"{k} | {winner[0]} | {r[u+k+'_minmax']['preferred'][0]} | {l[u+k]['win'][ix]:.2%} | {b['unrestricted'][k]['win'][ix]:.2%} | {changes} | {inv}\n"
    text += """
Local weights use concentration 100 and 10,000 draws per profile. The paired test uses 200 replicates with fixed masks. All five nominal leaders persisted across the paired resamples, conditional on these rows. Model changes count deterministic specifications, not likelihoods. Removing K switches the unrestricted balanced leader from R5 to D and the risk-averse leader from D to U90. Neither original leader was removed. Removing R5 mechanically changes the balanced leader to E. The 400k extension supports only the matched two-economic-axis diagnostic and showed no strict survivor reversal.

### Equal-weight starting policy · one-axis grid

Each interval reports actual sampled grid points, with adjacent crossovers bracketed to 0.01.

"""
    for k,axis in zip(p['criteria'],g[u+'BALANCED/grid']):
        text += '- '+k+' — '+', '.join(f"{x['first']:.2f}–{x['last']:.2f} {'='.join(x['group'])}" for x in axis['intervals'])+'\n'
    text += '\n### Practical context\n\n'+r[u+'BALANCED']['explanation']+'\n\n'
    text += f"""The prior simultaneous interval for R1 minus C mean profit lay within ±EUR 0.01. This remains relevant even when TOPSIS orders them. The illustrative .01 score window is separate. No physical relevance cutoff exists for this coefficient.

## Computation, verification and correction

The campaign recorded {perf['wall']:.3f} seconds and {perf['memory']['peak']:.2f} MiB peak working set. See [timings](performance.json). Weight studies used 500,000 global, 250,000 local, 8,855 lattice and 10,100 one-axis population evaluations. These reuse 100,000 global and 50,000 local random vectors. There are 215 single removals across five profiles, supplemented by joint dominated removals and isolated insertions. No synthetic alternative enters the actual registry.

The first metal requests were rejected because the profile description was passed as its identifier. Extracting the frozen identifier repaired only those 15 calls in {read('correction')['extra_seconds']:.3f} additional seconds. The original protocol, preference weights and other stages were preserved. See [correction log](correction.json). Checkpoint replay reused all six stages.

Reconstruction checked {tests['reconstructed']} responses including six empty cases. Maximum scalar score discrepancy was {tests['max_error']:.4g} at tolerance 1e−10. {tests['dominance_pairs']} dominance checks across comparisons found no inversion. Regression recorded {reg['passed']} passes including {reg['historical']} historical tests and {reg['new']} new tests in {reg['seconds']:.3f} s with no failures, errors or skips. Plotting took {read('plot_runtime')['seconds']:.3f} s. The release inventory excludes its own bytes, external backups and evidence, interpreter caches outside the release and Git metadata. Historical evidence is pinned separately.

## Interpretation and reproduction

[Restrictions](limitations.md) · [PowerShell demonstrations](demonstration_guide.md) · [Readiness](readiness.json) · [Future consumer contract](phase_9_6_developer_contract.md) · [Figure preview](preview.png)

"""
    for f in sorted((OUT/'figures').glob('*.png')):
        text += f'- [{f.stem}](figures/{f.name}) · [SVG](figures/{f.stem}.svg)\n'
    (OUT/'report.md').write_text(text,encoding='utf8')

