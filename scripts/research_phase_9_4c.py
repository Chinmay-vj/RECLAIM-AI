"""Measured tables for the fixed cohort."""
from reclaim_ai.optimization.validation94.release import *


def report(p,gates):
    rows,run,perf,models,pairs,reg,errors = map(get,['evidence','primary_run','performance','sensitivity','paired_comparisons','regression','numerical_residuals'])
    text = f"""# Phase 9.4C | Independent validation of 19 frozen decisions

## Main findings

The historical deterministic evolutionary solution C and R1 are practically equivalent on mean profit. R3 retains a very small downside advantage over R1. Both differences fall inside the predeclared illustrative EUR 0.01 margin. D retains a material gain at the baseline burden. At the nominal GOLD requirements all 13 simultaneous upper bounds are below 95%. The feasible sets at 95% and 99% remain empty. This conclusion applies only to the frozen cohort under the illustrative model.

## Design and reproducibility

The trusted Phase 9.4B digest was {PIN_B}. Authentication covered 148 entries, the accepted consumer and all 19 physical identities. Prior regression coverage was 524 tests. No optimization or candidate reselection occurred. [Protocol](validation_protocol.json) SHA256 {digest(PROTOCOL)} was fixed before outcomes. See [source verification](historical_authentication.json), [scenario hashes](scenario_manifest.json) and [checkpoint diagnostics](convergence_analysis.json).

Seed 947101 identifies the new validation stream, separate from 946001 and previous streams. The existing PCG64 helper constructs one SeedSequence per named column from entropy comprising the seed and eight little-endian SHA256 words, with empty spawn key. The ledger records all names. The same row supplies one shared mass, three composition fractions and three base recoveries for every decision. The original independent triangular supports, mass closure, response transformations, historical quotes and payable fractions remain fixed. No uncharacterized material is allocated to metals. Independence follows the design assumption and stream construction. Hash differences check identity only.

Primary analysis uses the first 200,000 rows once per decision with nested 25k, 50k and 100k summaries. For the diagnostic extension the generator reproduced the first 200k input rows exactly before taking the next 200k, with no repeated primary decision evaluations. The extension archive has offset 200,000. The 400k endpoint monitors only the required precision series. The independent bootstrap uses seed 947102. Seed 947103 is reserved for test diagnostics.

## Statistical estimands

All profit figures use EUR per batch unless specified. Average row profit per kg differs from total profit divided by total feed kg. Balanced recovery averages the row-wise geometric mean. Mass is in grams. Burden is a fixed dimensionless proxy. [Full summaries](validation_results.json) include sample SD, variance, MCSE, mean intervals and eleven outcome percentiles. Percentile ranges describe simulated batches. They do not bound the expected value.

For tail mass α, average the floor(nα) smallest profits plus fractional weight on the next profit, dividing by nα. Maximize this lower mean at 5% with 1% and 10% secondary. Effective primary counts are 2,000, 10,000 and 20,000. Exact partition results were compared with sorted sums. For continuous profits the influence approximation uses q minus positive part of (q minus profit) divided by α, with q the empirical α quantile. Its sample SD divided by √n estimates SE. For paired differences subtract influence values row by row. A 10-replicate pilot was included in 1,000 paired resamples of seven candidates, one index vector at a time. Percentile intervals are exploratory and use no multiplicity adjustment.

Two distinct 5% families were frozen. Six paired two-sided asymptotic Wald tests use Holm adjustment and Bonferroni simultaneous intervals. The second family uses two-sided Clopper–Pearson intervals allocating .025/13 to each tail for 13 compatible GOLD decisions. The same bounds apply to all thresholds. Separate pointwise screens use a one-sided 95% lower bound. Zero observed failures still imply a positive one-sided upper failure bound of 1−.05^(1/n). There is no cross-family or sequential error claim. Sample selection on the old bank affects old estimates. Cross-bank standard errors combine independent marginal variances and remain descriptive after optimization selection.

## Primary estimates

P90 denotes the prior 90% compromise, U90 the ambiguous boundary, HR the prior highest lower-bound representative. R4–R6 refer to frozen compromises. D also represents F and R2. The matrix preserves every role. E10 is diagnostic for all GOLD decisions regardless of original study.

Alias | Target | Mean | MCSE | CVaR 5% | CVaR SE | Au | Balanced | Tracked g | Burden | Joint
---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:
"""
    for v in rows:
        text += v['label']+' | '+v['target']+' | '+' | '.join('—' if v[k] is None else f'{v[k]:.6f}' for k in
            ['operating_profit','profit_se','cvar05','tail_se','Au','balanced_recovery','tracked','resource_burden','joint'])+'\n'
    text += """
## Paired comparisons

The first six rows constitute the Holm family. The last three are exploratory. Win is the frequency of higher row profit or of a joint pass only for the first candidate. For CVaR comparisons it measures row profit wins, not the probability that a statistic is larger. Very small numerical p-values are shown as less than 1e−15.

Contrast | Difference | Relative % | SE | Interval | Holm p | Win
---|---:|---:|---:|---|---:|---:
"""
    for k,v in pairs.items():
        lo,hi = v['simultaneous']
        adj = '—' if 'holm' not in v else '<1e−15' if v['holm']<1e-15 else f"{v['holm']:.5g}"
        text += f"{k} | {v['delta']:.9f} | {v['relative']*100:.6f} | {v['se']:.8f} | [{lo:.8f}, {hi:.8f}] | {adj} | {v['row_win']:.6f}\n"
    text += """
The [historical comparison](historical_comparison.csv) shows one strict mean reversal, C versus R1, and one tail reversal, B versus R1. The R3 minus R1 CVaR difference increased from EUR 0.00029761 on the optimization bank to EUR 0.00037321 independently. Its paired bootstrap interval was [0.00032567, 0.00041855]. The corresponding independent mean sacrifice was EUR 0.00016085. The statistical distinction is small in engineering terms.

## Reliability and failure attribution

The E10 thresholds are EUR 25 maximum expenditure, EUR 23 minimum profit per batch, burden ≤120 and Cu ≥0.85. Positive excess is measured after 1e−10 native tolerance. Joint success requires every rule simultaneously. The table shows separate one-sided 95% endpoints and simultaneous intervals, in percent.

Alias | Observed | Point lower | Point upper | Family lower | Family upper | 90% family
---|---:|---:|---:|---:|---:|---
"""
    for v in rows:
        if v['joint'] is None:
            continue
        text += v['label']+' | '+' | '.join(f'{100*y:.5f}' for y in [v['joint'],*v['point_bounds'],*v['simultaneous']])+' | '+status(v['simultaneous'],.9)+'\n'
    text += """
At 90% eight pass empirically, seven pass the pointwise conservative screen and four pass familywise. Four family intervals cross 90%. No thresholds were relaxed. The [16-pattern counts](constraint_failure_patterns.csv) use 1 for violation in expenditure, profit, burden, Cu order. The [bottleneck analysis](constraint_bottlenecks.json) contains marginal, overlapping, exclusive and leave-one-out results, positive excess severity, conditional percentiles, and threshold curves in protocol grid order. Exclusive probabilities equal the gain from omitting that constraint. Null cutoff means other constraints alone prevent reaching that empirical target. Observed order-statistic cutoffs are given before native tolerance adjustment.

For HR and R1, profit alone accounts for 9.8035% failure. Holding all other thresholds fixed, HR reaches 96.767% at EUR 22 minimum profit and 94.012% at EUR 22.50. The observed 95% cutoff is about EUR 22.34025. These are hypothetical diagnostics. For I, cost alone fails in 44.632%, profit alone in 6.0585% and both in 5.303%. No single threshold change reaches 95% for I. L fails both cost and burden on every row.

## Stability and expansion

The precision gate requires the last two transitions within .002 relative for mean, .005 relative for 5% CVaR and .002 absolute for frequencies. Final 95% half-width caps are EUR .015, EUR .03 and .0025 respectively. All 52 monitored series pass at 200k and again at 400k. This covers 19 means, 19 primary tails, 13 joint frequencies and I expenditure. The 90% familywise ambiguity of C, R3, R4 and U90 triggered one fixed diagnostic extension. C, R3 and R4 pass at 400k while U90 remains ambiguous. This extra look cannot supersede primary eligibility.

I's historical expenditure and joint estimates were 50.024% and 43.936% in 9.4A, then 50.344% and 44.396% in 9.4B. The historical two-transition failure remains on record. Neither earlier sample is pooled with validation.

Independent n | Expenditure pass | Joint pass
---:|---:|---:
"""
    q = get('candidate_i_analysis')['independent']
    for x,y in zip(q['I_cost']['steps'],q['joint']['steps']):
        text += f"{x['n']} | {100*x['value']:.5f}% | {100*y['value']:.5f}%\n"
    text += """
The historical estimates differ from the primary validation estimates by less than two combined binomial SEs in these descriptive comparisons. Stability around 44% joint satisfaction does not establish eligibility.

## Assumption sensitivity

[All 50 specifications](sensitivity.json) share primary rows. The burden and economic variants reuse material outputs where unchanged. The reprocessing term is processing cost times cost_r times [λr + (1−λ)r²] times feed kg. The chance.mean field in sensitivity rows is an unused fitness placeholder, not a violation estimate. Use the nominal bottleneck table for severity. The table counts pair reversals and changed pointwise 95% eligibility. Profiles have no probability weights.

Profile | Mean | Tail | 95% changes | R6 membership changes
---|---:|---:|---:|---:
"""
    for k in ['weaker','lower_reprocessing','higher_processing','adverse','favourable','burden_i_1.2','burden_r_1.2','blend_0.25','blend_0.5','blend_0.75','blend_1']:
        v = models[k]
        text += f"{k} | {v['profit_reversals']} | {v['tail_reversals']} | {len(v['changed']['0.95'])} | {len(v['front_changes']['R6'])}\n"
    text += f"""
The favourable profile reproduces the earlier Candidate I classification change with 95.4105% joint satisfaction and a 95.3328% pointwise lower bound. Seven decisions pass this alternative screen. No alternative assumption changes the nominal result.

## Validation and workload

Eleven stratified scalar rows per candidate per block were checked against the historical scalar formulation. Maximum native discrepancies were {errors}. All recorded checks met 1e−10. Burden had no within-decision variation. The physical model enforces primary recovery, secondary recovery from residual only, remaining metal, tracked mass closure and separate uncharacterized material.

An implementation error initially used the lower beta probability for both confidence endpoints. The upper endpoints were corrected from retained counts, checked against beta survival quantiles and independent binomial tests, and every precision decision recomputed. R4 already triggered the extension in the original calculation. The corrected list adds three ambiguities. The protocol, draws, thresholds and primary outcomes never changed. Only the corrected receipts are authoritative. The compressed supersession log retains the original records for audit.

Primary prefixes represent 7,125,000 logical rows with 3,800,000 unique evaluations. Extension added 3,800,000. Sensitivity covered 190 million specification rows, including 76 million new physical rows. Bootstrap drew 200 million indices shared by seven decisions. No optimization campaign was repeated.

Initialization {run['init']:.3f} s, primary plus extension {run['seconds']:.3f} s, bootstrap {perf['diagnostics']['bootstrap']:.3f} s, profile calculations {perf['diagnostics']['profiles']:.3f} s. Diagnostic peak RSS {perf['diagnostics']['memory']['peak']:.2f} MiB. Timings exclude implementation, separate checks, corrections and plotting. The [combined regression](regression.json) recorded {reg['passed']} passes in {reg['seconds']:.3f} s with zero failures, errors and skips. Synthetic interruption replay and paired bootstrap continuation matched. SHA256 inventory excludes its own bytes, external evidence and backups, Git metadata and interpreter caches outside the release.

## Limits and use

All results depend on hypothetical triangular inputs, archived prices and illustrative response coefficients. The independent bank measures sampling uncertainty for fixed decisions. It cannot remove model bias, prove real process reliability, support individual-board predictions, measure environmental benefits or establish global optimality. No weights or ranking were computed. The [decision matrix](decision_evidence_matrix.csv) records null E10 fields outside GOLD. See [restrictions](phase_9_5_developer_contract.md), [handoff](phase_9_5_handoff.json), [readiness](readiness.json) and [replay guide](demonstration_guide.md).

## Research figures

[Contact sheet](preview.png)

"""
    for file in sorted((OUT/'figures').glob('*.png')):
        text += f'- [{file.stem}](figures/{file.name}) · [SVG](figures/{file.stem}.svg)\n'
    (OUT/'report.md').write_text(text,encoding='utf8')

