"""Paper tables and bounded interpretations of authenticated results."""
from .supplement import *
def handoff():
    rank=data('5','ranking_results')['rankings']
    near={}
    for name,x in rank.items():
        a=x.get('mathematics') or {}
        if x['status']!='RANKED':continue
        near[name]={k:a[k] for k in ['ids','groups','scores','weights','d_positive','d_negative']}
    put('near_tie_inputs.json',near)
    contract="""# 9.6B developer contract

Authorization for execution is separate. Authenticate the externally retained 9.6A manifest SHA256, resolve repository keys from project root, then authenticate the six historical releases and selected files in dependency_crosswalk.csv. Batch 1 paths resolve from the source in deferred_historical_requirements.json. Require explicit REVIEW acknowledgement. Validate the closed 9.5 interface schema, physical IDs, primary bank and examples. Use the typed request and response. Preserve decision masks, ties, nulls, empty sets, units and all roles. No selection using diagnostics.

First reconcile the optimizer runtime windows and hardware, memory and checkpoint costs. Do not infer speed from heterogeneous search logs. Then compare scalar scores and distances against near_tie_inputs.json within each historical scope. Preserve the 1e-12 tie rule and whole groups. Historical maximum scalar error 3.181344077063386e-12 passes 1e-10 numerical tolerance but exceeds tie tolerance. Explicitly test every adjacent boundary including perturbations, the 0.01 score window and display truncation before claiming stable ordering.

Check normalization, weight profiles and perturbations, profit and CVaR redundancy, rank reversal, eligibility dependence and empty scopes. Replay representative end-to-end decisions and trace each role to a physical row. Accept only with reconciled interfaces, no unexplained ordering change, documented limitations and comparable runtime evidence or explicit exclusions. Reuse the existing archives, 200k matrices, paired bootstrap, decision sweeps and diagnostic extension. No optimization, physical resampling or automatic handoff execution."""
    put('phase_9_6b_developer_contract.md',contract)
    paths=['near_tie_inputs.json','dependency_crosswalk.csv','representative_policy_matrix.csv','comparison_protocol.json','reliability_scope_analysis.csv','phase_9_6b_developer_contract.md']
    put('phase_9_6b_handoff.json',dict(started=False,inputs={(O/x).as_posix():sha(O/x) for x in paths},releases=pins(),schemas=['reports/phase_9_5/phase_9_6_interface_schema.json','reports/phase_9_4c/decision_evidence_schema.json'],near_tie_schema='object keyed by historical request, aligned ids scores weights distances and rank groups',bank=cfg['bank'],contract=contract))
def report():
    count=supplement()
    handoff()
    rq=[
    ('Matched quality','T03–05, reference_summary','Five seeds or one fixed Grid per condition','NSGA-II has the highest mean anchored HV in 6/6 cells. Original IGD favors NSGA-II on E8 and E10, Grid on E9. On E9 both budgets favor Grid when NSGA-II is omitted from the empirical reference and NSGA-II when either competitor is omitted. Reference membership matters.','Descriptive, no general superiority'),
    ('Budget and convergence','T07–08','Separate historical sizes and native sequences','Mean HV rises in eight of nine cells. E10 Grid falls by 0.0001465143. All nine mean IGDs decline. Final Grid changes for E5, E9 and E10 are 0.0001110081, 0.0004382150 and 0.0003107306. Only one of five final Sobol E5 changes passes. None pass E9 or E10. Later local refinement stability does not close native resolution uncertainty.','Two sizes cannot establish diminishing returns or asymptotic convergence'),
    ('Feasibility discovery','T06','Generated decisions within run','E10 mean feasible fractions at standard and extended sizes are 0.27808 and 0.28967 Grid, 0.30649 and 0.30748 Sobol, 0.91938 and 0.93495 NSGA-II. Adaptation concentrates evaluations in feasible regions.','Descriptive search behavior only'),
    ('Deterministic and robust selection','T09–10, T17','Fixed policies paired over 200,000 scenarios','Relative to A, deterministic burden-limited D gains 1.296767 EUR/batch and robust R1 gains 2.030611. R1 minus deterministic C is -0.000003159 EUR/batch, simultaneous interval [-0.000013161, 0.000006843], adjusted p 0.405. The interval lies within the illustrative margin.','Model-conditional for these decisions, confounded selection'),
    ('Economic, tail and recovery trade-offs','T09–11, T17','Paired primary outcomes','R3 minus R1 CVaR5 is +0.000373205 EUR/batch, simultaneous interval [0.000312, 0.000434], Holm p 6.74e-58. This is small by the illustrative margin. R1 gives up 0.000161 EUR/batch of mean profit when switching to R3. J reaches 0.96521 balanced recovery at burden 160 and mean 19.16549 versus A at 0.84886, 100 and 23.79302.','Strong conditional tail contrast, descriptive trade-offs'),
    ('Coefficient and cost dependence','T14–15, sensitivity_ranges','Same 19 controls, 50 specifications','Coefficient profit changes span -2.85540 to +2.68457 EUR/batch. The adverse case lowers J most. Blend 1 lowers I by 1.49110 and R1 joint probability by 0.901965. Its historical profit and tail reversal counts are 16 and 25. Favourable coefficients lift I by 0.51404 probability units. Nominal reliability conclusions do not automatically transfer.','Stress tests only, no probability on specifications'),
    ('Confidence masks','T12, failure_attribution','Exact GOLD intervals across 13 decisions','Of 19, five meet baseline burden. At 90% the empirical, pointwise and simultaneous sets contain 8, 7 and 4 decisions. B, R1, HR and P90 survive simultaneous bounds. No 95% or 99% set has a member. HR minus I joint probability is +46.19 percentage points. I fails cost alone on 44.632% and profit alone on 6.0585%, with 5.303% overlapping failures.','Conditional confidence for a fixed family only'),
    ('Scenario stability','T13','Nested common prefixes','All 52 monitored primary series pass their historical criteria. C joint probability moves from 0.901920 at 200k to 0.901870 at 400k. U90 moves from 0.900165 to 0.8999925. Four ambiguous primary family intervals triggered expansion. Diagnostic shifts cannot resolve primary eligibility.','Secondary convergence and independent replication unestablished'),
    ('Identifiable contributions','T16, near_tie_inputs','Twelve design audits','Method and mask contrasts are observable. Adding recovery changes the dimension, so A6 cannot isolate incremental HV. Historical unrestricted BALANCED changes leader from R5 to U90 under minmax. Unrestricted profit and CVaR Pearson correlation is 0.999421. Redundancy and preference sensitivity require 9.6B review.','No controlled causal attribution'),
    ('Statistical and practical support','T17–19','Two sign families plus separate historical contrasts','All 24 Holm sign results are 0.75. Five of six historical paired contrasts pass their own Holm threshold. Four also exceed the relevant illustrative margin. The R3 versus R1 tail gain is statistically detectable and small.','Underpowered optimizer evidence, model-conditional policy precision')]
    questions=[dict(id='RQ'+str(i+1),question=q,source=s,design=d,result=r,confidence_limit=l) for i,(q,s,d,r,l) in enumerate(rq)]
    put('research_questions.json',questions)
    finding='\n\n'.join(f"### {x['id']}  {x['question']}\n\n{x['design']} ({x['source']}). {x['result']} {x['confidence_limit']}." for x in questions)
    put('research_findings.md',finding)
    paper=[]
    for e,n,m in product(cases,[64,128],methods):
        vals={x['metric']:float(x['mean']) for x in rows('algorithm_summary') if x['e']==e and int(x['n'])==n and x['method']==m}
        paper.append(dict(case=e,budget=n*n,method=m,**{k:round(vals[k],7) for k in ['hv','igd','feasible_rate']}))
    table('tables/benchmark',paper)
    table('tables/tradeoffs',[{k:x[k] for k in ['label','target','operating_profit','cvar05','balanced_recovery','resource_burden','joint']} for x in rows('representative_policy_matrix')])
    table('tables/limitations',[dict(id=x['id'],limit=x['confidence_limit']) for x in questions])
    table('tables/conclusions',[dict(id=x['id'],result=x['result']) for x in questions])
    names='dependency_crosswalk comparison_eligibility algorithm_summary matched_algorithm_results algorithm_pairwise_comparisons feasibility_comparisons budget_sensitivity convergence_analysis representative_policy_matrix deterministic_robust_comparison tables/tradeoffs reliability_scope_analysis scenario_count_sensitivity coefficient_sensitivity cost_model_sensitivity ablation_matrix statistical_results effect_sizes tables/limitations tables/conclusions'.split()
    put('research_table_inventory.json',[dict(id=f'T{i:02}',path=n+'.csv',sha256=sha(O/(n+'.csv')),records=len(rows(n)),units='report.md metric definitions',paper='tables/benchmark.csv' if i in [3,4] else 'report.md') for i,n in enumerate(names,1)])
    bench='\n'.join('| '+' | '.join(map(str,x.values()))+' |' for x in paper)
    text=f"""# RECLAIM-AI 9.6A comparative evaluation

## Executive summary

The observed HV advantage of adaptive search coexists with reference-dependent distance comparisons. Differences between optimized economic policies are much smaller than their gains over A. Simultaneous confidence removes half the empirical 90% set. Nothing qualifies at the two higher levels. All findings concern ILLUSTRATIVE_SYNTHETIC_RESPONSE in academic REVIEW.

## Scope, evidence and design

The objective is to compare archived finite searches and selected fixed policies. The retrospective protocol was hashed before new comparative statistics. The evidence crosswalk contains {count} pinned records including the deferred register sources. 9.4A authenticates 9.3A/B through its dependency audit. 9.4B selection used optimization seed 946001 and prefixes 1k, 10k and 25k. Earlier historical and panel banks (42 and 94003) are separate. The 9.4C common primary bank uses seed 947101, identity {cfg['bank']}. The 9.5 schema, examples and identities were checked. No response model was refitted.

### Eligibility and metric definitions

Read T02 with eligibility_exclusions.csv. E8 maximizes profit and minimizes burden. E9 also maximizes expected-model deterministic balanced recovery at the search point. E10 maximizes profit and GOLD recovery and minimizes burden. Expenditure at most 25 and profit at least 23 EUR/batch, copper recovery at least 0.85 and burden at most 120 must all hold with historical 1e-10 tolerance. Burden is a dimensionless proxy. The separate baseline ceiling is 100. Intensity, priority where active and reprocessing use the recorded bounds.

Generated counts per target are 64 squared and 128 squared, including the initial NSGA-II population. E8/E9 combine four compatible targets, so totals are 16,384 and 65,536. E10 uses GOLD alone. Grid has one deterministic design, 16 cubed then 16 by 32 by 32 in three dimensions, square meshes in two. Sobol and NSGA-II use separate streams indexed by 7, 19, 42, 73, 101. Feasible rate divides by generated attempts before anchors. T04 adds actual anchor-inclusive attempts. Unique counts remove repeated decisions. Violation counts where retained follow cost, profit, burden, copper, with overlaps. Grid and Sobol lack full matched rejection logs. Target diagnostics recover separate NSGA-II external archives without adding anchors. Merged nondominance cannot reconstruct discarded target fronts. Runtime seconds and evaluations/s are historical context only.

For a maximand use (upper minus value)/range and for a minimand (value minus lower)/range. T02 holds fixed bounds. HV is the union volume of boxes from feasible nondominated normalized vectors to 1.1 on each axis. IGD averages Euclidean nearest distances from the empirical reference to the archive. Empty IGD is undefined. Compare only within one objective definition. Original 9.3A combines deterministic designs across budgets, so membership can favor included designs. Historical refined, pooled (including self and auxiliary meshes), and available holdout distances remain separate. Leave-out diagnostics remove one method at both sizes, collapse identical objective vectors and filter dominance. See reference_summary.csv. No reference proves global optimality.

### Benchmark means

| Case | Per target | Method | HV | IGD | Feasible fraction |
|---|---:|---|---:|---:|---:|
{bench}

### Policy and inference definitions

Controls and target determine identity. D includes F and two R2 roles. Labels describe historical selections from a limited set. A is fixed. C is a deterministic E8 archive choice. R1 and R3 target expected and tail profit. D versus C illustrates the cost of the baseline ceiling. HR, P90 and U90 trace earlier reliability selection. T10 lists left minus reference in the unrestricted set without scoring. Historical point profit, search-bank expectation and independent expectation remain distinct.

Operating profit, expenditure and lower-tail profit are EUR/batch. The lower 5% mean includes fractional mass at the order statistic boundary. Profit per kg averages row ratios, whereas ratio divides expected profit by expected feed in kg. Recovery averages the row geometric mean of three fractions. It differs from taking the geometric mean after averaging. T09 infers profit SD from mean SE times square root of 200,000. Probabilities and relative changes are fractions. Relative change divides by absolute nonzero reference. Nulls and empty cells are unavailable. Confidence uses one-sided exact 95% point bounds or two-sided exact Bonferroni bounds across 13 GOLD decisions. Ambiguity excludes confirmation. Empty scopes receive no scores.

The nested 25k, 50k, 100k and 200k checks use two successive changes and width limits from the historical validation protocol for means, tails, GOLD joint probabilities and I cost. A further 200k rows extend that stream for diagnostics only. Historical paired bootstrap evidence (1,000 replicates, seed 947102) remains exploratory. The coefficient grid includes nominal, individual perturbations and grouped stresses. The five cost blends share nominal, giving 46 + 5 - 1 specifications counted once.

{(O/'statistical_limitations.md').read_text()}

T05 reports method minus comparator. IGD reverses the direction for improvement. Win probability counts half ties within 1e-12. T07 uses extended minus standard per extra generated evaluation. Sample SD and linear IQR summarize stochastic runs. Archive size and unique counts describe coverage, not automatic quality. The frozen sign null is fair direction conditional on a non-tie. Holm compares ordered p values with progressively fewer remaining hypotheses at family alpha 0.05.

## Results by research question

{finding}

## Threats, limitations and deferred work

Historical selection, shared fronts, common inputs, finite meshes and retrospective inspection limit internal inference. Parameter stresses have no calibrated likelihood. Exact scenario intervals do not establish validity for real boards. Archived prices, hypothetical coefficients and proxy burden cannot demonstrate profitability, environmental benefit or industrial feasibility. Search overhead and caching differ. No controlled timing study, full regression or external calibration was attempted. The figures and tables are research outputs without publication approval.

See deferred_historical_requirements.json for Batch 1 IDs and reconstructed requirements. HC-1 remains an academic checkpoint. Batch 1R, licensing, human adjudication, dataset independence and independent scientific validation remain open or deferred as recorded. No historical closure follows from this release.

## Reproduction and handoff

From the repository root use the existing environment. The command validates cached stages and only computes missing or invalid work. Do not edit the protocol. Separate versioned amendments are required.

    python -B -u scripts/run_phase_9_6a.py --operating-mode REVIEW --acknowledge-illustrative --through 11

Read research_table_inventory.json and figure_inventory.json for T01–20 and F01–14. See figures/preview.png for review. The handoff contract covers scalar near-ties, normalization, preference dependence and future runtime measurement. Phase 9.6B has not started.

## Conclusion

These archives support conditional comparisons of observed fronts and selected policies. They leave the incremental recovery-objective effect, universal search superiority and physical reliability unresolved."""
    put('report.md',text)
def document(end):
    stage(11,report,[S/'research.py',S/'supplement.py'])
