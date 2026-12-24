from .core import *
def run():
    sup=get('8_3_1','historical_fingerprint_supersession')
    sources=[]
    for p,n,k in [('8_2','baseline','src/reclaim_ai/recovery/coverage.py'),('8_3','artifact_fingerprints','scripts/run_integrated_assessment.py'),('8_3','artifact_fingerprints','src/reclaim_ai/assessment/pipeline.py'),('8_2','artifact_fingerprints','src/reclaim_ai/economics/evidence.py'),('2','artifact_fingerprints','src/reclaim_ai/optimization/constraints.py')]:
        h=get(p,n)[k];a=sha(k)
        require(a==h or approved(k,h,a,sup['intentional']),'source '+k)
        sources.append(dict(phase=p,id=k,expected=h,observed=a,approved_supersession=a!=h,dependency=n,status='verified',role='point and constraint contracts'))
    put('interface_source_audit.json',sources)
    put('deferred_historical_requirements.json',get('6a','deferred_historical_requirements'))
    rq=read(O/'research_questions.json')
    findings='\n\n'.join(f"### {x['id']}  {x['question']}\n\n{x['finding']} {x['limitation']} Evidence in {x['evidence']}." for x in rq)
    put('research_findings.md',findings)
    limits="""All results apply to the accepted academic REVIEW demonstration. The literature fractions assume a hypothetical board matching the study population. Detection and OCR do not determine mass, part identity or composition. Physical response curves, cost terms and burden are illustrative. Burden has no carbon unit. Historical prices cannot support current profitability claims. No individual-board, industrial, human-preference or independent RAG validation follows.

The finite optimizer evidence uses one deterministic Grid design and five stochastic runs per cell. Shared labels do not imply matched streams. Runtime windows and hardware records differ. Archived Pareto unions are empirical and can favor contributors. No global optimum or universal algorithm advantage follows. The earlier Sobol quotation remains unattributed. No fabricated target-level fronts, memory values or timing components fill gaps.

Decimal arithmetic uses the serialized inputs. Numerical stability here cannot establish stability on new matrices near a tie. Preference draws explore a specified distribution, not the frequency of real choices or physical success. Paired resamples reuse common scenario rows. Conditional precision does not remove structural model error. The selected alternatives are a finite subset. Diagnostic cases cannot redefine primary eligibility.

Archived handoffs and component execution do not verify a live application. Early contracts have limited direct pins. Fixture failures test explicit proposed guards only. Licensing, dataset independence, human evaluation and unresolved historical requirements remain deferred in the register. Batch 1R remains paused."""
    put('statistical_and_scientific_limitations.md',limits)
    contract="""# Phase 9.6C developer handoff

Separate authorization is required. Verify the externally retained SHA256 of the sibling artifact_fingerprints.json and B14 receipt, backup payloads, frozen protocols, upstream identities and exact supersessions before consumption. No self-referential release hashes. Use the inventories and research questions from both 9.6 releases. Retain the verified E9 mean and the unresolved older quotation. Reconcile tables, signs, masks and primary bank before writing consolidated documentation in 9.6.8.

For 9.6.9 inspect actual discovery, parametrization, duplicate modules, environment and scope. Historical 562 and 9.6A 32 are context only. Collect and run one complete authorized regression including 9.6B. Order dependency and schema checks, deterministic mathematics, search fixtures, uncertainty and decision tests, then comparison, integration, figures and release checks. Preserve the database read-only contract, frozen releases and isolated test caches. Resolve all material mismatches before a final Git release. Verify working tree scope, excluded datasets and secrets, release hashes, receipt integrity and recovery copy. No standing staging or publication authorization.

Preserve the 200k primary and diagnostic separation, illustrative warnings, uncertainty, evidence provenance, empty scopes, full tie groups, ranking sensitivity and proposed interface gaps. Require explicit REVIEW acknowledgement and deny unsupported scientific requests. Neither live integration nor physical calibration has been established. The next application phase requires separate authorization and acceptance tests for all proposed adapters."""
    put('phase_9_6c_developer_contract.md',contract)
    put('phase_9_6c_handoff.json',dict(prior=cfg['prior'],current='artifact_fingerprints.json pinned externally by B14 release',protocol=sha(P),upstream=read(O/'historical_integrity.json')['releases'],research=rq,inventories={k:sha(O/k) for k in ['research_table_inventory.json','figure_inventory.json','validation_results.json','phase_10_interface_gaps.csv','proposed_corrections.json']},tests=dict(historical=562,prior=32,new=read(O/'targeted_test_results.json')['passed'],candidate_modules=sorted(x.as_posix() for x in Path('tests').glob('test*.py'))),limitations=limits,contract=contract,started=False))
    def markdown(data,columns):
        return '| '+' | '.join(columns)+' |\n|'+'---|'*len(columns)+'\n'+'\n'.join('| '+' | '.join(str(x[k]).replace('|','/') for k in columns)+' |' for x in data)
    b=read(O/'microbenchmark_results.json')
    p=read(O/'topsis_precision_validation.json')
    text=f"""# RECLAIM-AI 9.6B research evaluation

## Executive assessment

The three investigations support the existing extended Sobol result, matched proposal counts and the recorded TOPSIS order. Alternative definitions and eligible sets materially affect recommendations. This retrospective validation covers academic software evidence and bounded execution only.

## Provenance and method

The validation protocol was frozen at {sha(P)} before the new outcomes. The 9.6A release, checkpoint and 9.5 typed examples were verified. T01 records 435 verified entries plus three unpinned contextual snapshots. interface_source_audit.json adds five implementations including exact before and after records for the recovery coverage reader and integrated assessment launcher. Phase 7 handoffs passed schema checks, with limited independent provenance for their local copies. No unapproved replacement was accepted. See historical_integrity.json for parent identities.

## Computational evaluation

The extended E9 Sobol reconstruction used the original profit, geometric recovery and burden columns, fixed affine minimizing orientation and reference 1.1. An independent sweep integrates the area of the nondominated lower envelope between successive third-coordinate values. Exact duplicate removal preserves each volume. Each seed pools four compatible targets before measuring HV. Averaging targets would change the estimand. T02 records individual, unanchored and pooled-across-seeds diagnostics. Only the equal-seed anchored mean defines the primary result. The competing quotation understates the observed budget gain by about 0.0002007764, without changing the ordering or the accepted statistical comparisons. No correction to accepted tables or figures is supported. Withhold attribution of the earlier number.

### Attempts and fairness

{markdown(rows('budget_fairness'),['e','n','per_target','combined','actual_per_run','campaign_attempts'])}

Here n is the NSGA-II population and generation count. Initialization consumes n of n squared, then n times (n minus one) offspring. E8 and E9 use BALANCED, COPPER, GOLD and SILVER. E10 uses GOLD only. Count constraints separately from objective attempts. Four scalar rules apply per generated E10 row. Actual includes common anchors, campaign totals include one Grid and five runs each of Sobol and NSGA-II. Valid attempts match even though duplicate and feasible counts differ. Missing per-target archive sizes reflect irreversible merged filtering.

### Runtime boundaries, throughput and quality

{markdown(rows('tables/paper_cost'),['e','method','n','attempts','search_s','throughput','hv','igd','feasible_rate'])}

Search seconds include proposal evaluation and anchors. Evolution has additional selection, archiving and checkpoint work. Reported total adds merge and quality. Aggregate throughput averages per-run anchor-inclusive attempts divided by search time. T06–T09 distinguish generated feasible rates, historical windows and time per unit. Historical setup, CPU thread settings, isolated constraint cost, GPU memory and per-method peaks are incompletely recorded. No cross-method speedup or gain per comparable second is defensible. The robust historical workload evaluated 337,160,000 scenario-policy combinations in 151.695 s, including its own overhead. T10 separates bottlenecks. The 9.4A reported process high water was 812.484 MiB. Cache storage bytes are recorded separately. Historical windows are nested.

Fourfold generated budgets simultaneously change population and generations. Measured ratios in scalability_analysis.json do not isolate either effect. Target count and dimensions also vary together. Scenario and preference campaigns have distinct workloads. Matrix work for a fixed profile depends on rows and active columns. The bounded benchmark used one matrix initialization, three warm-ups and 15 timed batches of 100 per operation with perf_counter_ns. Initialization excludes interpreter startup and imports. The prepared-matrix cache was warm. No operating system caches were flushed.

{markdown([dict(operation=k,**v) for k,v in b['measurements'].items()],['operation','rows','median_ns','iqr_ns','min_ns','max_ns'])}

## Decision mathematics

Eligibility precedes scoring. In criterion order maximize mean EUR/batch, maximize expected row geometric recovery, minimize burden and maximize lower 5% profit CVaR. Supported metal profiles replace the recovery column explicitly. Normalize each varying column by its Euclidean length. Zero constant columns and renormalize active nonnegative weights. Select componentwise beneficial and adverse extrema of the weighted matrix. Each squared separation term is weight squared times squared normalized deviation. Closeness equals negative separation divided by the sum of separations. Empty scopes abstain, singletons have no comparative score, zero spread cannot yield a recommendation.

The 64-digit reference parses decimal JSON tokens directly. T11 covers 1,200 scores from 148 ranked cases. Six other replays were empty. Maximum errors follow.

{markdown([dict(stage=k,error=float(v)) for k,v in p['maxima'].items()],['stage','error'])}

The historical float scalar discrepancy of {p['scalar_max']} was reproduced. Maximum relative score error versus Decimal was {float(p['maximum_relative'])}. The largest absolute Decimal score discrepancy occurred for family 90% profit-oriented minmax. Subtraction across narrow ranges can amplify representation differences. The minimum observed adjacent gap exceeds twice the maximum scalar discrepancy plus the tie tolerance. Minimum winning gap was 0.00014490174. T12 checks every pair and both pathways. The adjacent gap rule includes equality at 1e-12. Chained neighbors can share a group even when the endpoints exceed that tolerance. Physical identifiers determine display within a group. Keep groups whole, compare before rounding and distinguish the descriptive 0.01 score window from the economic margin.

### Method dependence

Minmax scales oriented differences by observed range. Reference normalization uses unrestricted bounds. These transformations alter effective criterion scales and Euclidean trade-offs. In unrestricted vector order the five profile leaders are R5, U90, R6, K and D. Minmax changes them to U90, R3, H, E and U90. The unrestricted Pearson and Spearman values for mean and tail are 0.999421 and 0.940351. Their combined nominal balanced weight is 0.50. Omitting either or grouping economic influence changes R5 to E. Correlation alone cannot remove the distinct risk interpretation.

Entropy uses one minus normalized column entropy. CRITIC combines sample deviation and correlation conflict. Hybrids use alpha times preference plus the complementary data weight. Independent weight checks and endpoint tests cover the blend semantics. Entropy selects R5 for unrestricted balanced data, CRITIC selects E and the 0.75 preference CRITIC blend selects R5. Recomputed vector anchors after removing K change R5 to D with five survivor inversions. Across 200 single removals three leaders change while remaining available. An additional 25 combined removal diagnostics are separate. These are set effects, not arithmetic errors.

The shared global Dirichlet design has 100,000 draws, the lattice 1,771 points and local studies 10,000 draws each. Historical win and rank totals reconcile. The unrestricted global modal winner E has frequency 0.23437. R5 retains only 0.3452 of local balanced wins but all 200 paired resampling wins for this profile. Nine of 50 model specifications change the unrestricted balanced leader. T17 separates these dimensions and preserves one-at-a-time grid intervals. No preference campaign was repeated.

## Integration, units and traceability

T18 lists thirteen boundaries. Static vocabulary checks distinguish four waste classes and thirteen detector categories. OCR uncertainty cannot provide a verified identity. Historical citation IDs, source locators and applicability travel with a hypothetical whole-board basis. The archived original 100 g request is distinct from the explicit 1,000 g demonstration. The latter yields 171, 0.967 and 0.162 g contained Cu, Au and Ag. Uncharacterized mass remains 827.871 g. Efficiencies 0.90, 0.85 and 0.80 give 153.9, 0.82195 and 0.1296 g recovered. Geometric recovery is 0.84901847, distinct from the expected scenario-level geometric mean.

Divide recovered grams by 1,000 before multiplying by historical 2023 EUR/kg prices 8.29, 58,251.97 and 712.51. Gross 49.24837903750 EUR, payable fraction 0.95 and cost 23 EUR give deterministic profit 23.785960085625 EUR. The primary expectation is 23.79301949 EUR. CVaR averages the lowest 5% with fractional boundary mass. The point response uses intensity, target priority and residual-only reprocessing. Quadratic cost increments and dimensionless burden remain separate. All 19 controls passed bounded recovery and burden reconciliation.

Joint constraints retain expenditure at most 25 EUR, profit at least 23 EUR, copper recovery at least 0.85 and burden at most 120 with 1e-10 tolerance. The 200k independent bank alone supplies masks. The 400k extension is diagnostic. Exact one-sided 95% and two-sided Bonferroni intervals over 13 GOLD decisions yield seven and four 90% alternatives versus eight empirical. B, R1, HR and P90 survive the family rule. Ambiguous rows cannot confirm reliability. All higher scopes are empty.

{markdown(rows('integration_reference_cases'),['id','level','objective','status'])}

Level 1 covers static contracts. Level 2 replays archived policies. Level 3 uses bounded components or synthetic failure guards. Level 4 joins a verified point, archived selection, primary evaluation, eligible matrix and typed decision. It starts with the assumed physical basis, without claiming a live image-to-decision system. Levels 5 and 6 remain outside scope. T22 and traces/examples.md contain explanations and explicit unavailable transitions. T23 specifies 15 proposed domains and application_warning_requirements.json lists mandatory limitations. Never silently relax an empty scope.

## Research conclusions

{findings}

## Validity and deferred work

{limits}

## Reproduction and next release

From repository root set the process-only RECLAIM_EVIDENCE_DB to the approved Phase 6.1 SQLite baseline. The point reader uses read-only mode. Use the existing .venv-rag interpreter with -B -u scripts/run_phase_9_6b.py --operating-mode REVIEW --acknowledge-illustrative --through 13. The plot subprocess uses .venv and external MPLCONFIGDIR. Use the pinned verification command for accepted outputs. Source and input changes require a new scoped version. Preserve the original inventory and B14 receipt.

{contract}"""
    put('report.md',text)
