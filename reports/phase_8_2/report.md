# Phase 8.2 | Historical valuation and illustrative feasibility

For the hypothetical 1 kg input, the recovered metal content has a **historical theoretical value of €49.2484**. The separate refined-product teaching scenario yields **€23.7860 operating profit** at a **50.84% margin**. These figures depend on historical prices and synthetic recovery, payability and costs. The evidence cannot establish commercial profitability.

## Historical quotations

The complete corrected corpus matched the frozen Phase 6.6 fingerprint. Its 168 records include nine quotations and eight environmental measurements. The audit reused the read-only baseline and corrected additions. No external pricing service was contacted.

[Arduino study, page 7, Table 4](https://doi.org/10.3390/pr11071911) supplies the only complete source-checked metal set. The year 2023 is the valuation reference available in the corpus. The exact day, location and commodity purity are unspecified. The held Arduino composition cells remain excluded. All quoted values below are historical EUR/kg.

| Metal | Recovered g | EUR/kg | Theoretical EUR | Share |
|---|---:|---:|---:|---:|
| Cu | 153.9 | 8.29 | 1.275831 | 2.5906% |
| Au | 0.82195 | 58,251.97 | 47.8802067415 | 97.2219% |
| Ag | 0.1296 | 712.51 | 0.092341296 | 0.1875% |
| Tracked metals | 154.85155 | | 49.2483790375 | 100% |

The other six observations cover Cu, Au and Ag for 2024 and 2025. They are source-located US commodity reports with separate source identities. The inventory normalizes US cents per pound and USD per troy ounce using 0.45359237 kg per pound and 0.0311034768 kg per troy ounce. No exchange conversion, cross-source pooling, year averaging or current-price inference was made. The temporal comparison chart was skipped because there is no second compatible checked set. See the [eligibility matrix](historical_price_eligibility.json).

## Commercial boundary

The original custom selection route has unknown product classification. Its metal content supports a benchmark only. A separate teaching scenario assumes refinement without additional metal loss and a saleable product paying 95% of each metal's theoretical value. No second purity adjustment applies.

| Cost per kg PCB | Illustrative EUR |
|---|---:|
| Collection | 1.50 |
| Transportation | 2.00 |
| Processing | 12.00 |
| Electricity | 2.50 |
| Labour | 4.00 |
| Other operating costs | 1.00 |
| Total | 23.00 |

For these controls, processing covers hypothetical refining, consumables and residual handling. Their individual costs are unknown and counted only within that aggregate. This allocation is an explicit modelling choice. All six expenses vary with actual input kg. The verified corpus contains no applicable costs or sale terms.

Payable revenue is €46.785960085625. Subtracting operating expenses gives €23.785960085625. The maximum total spend at break-even is €46.785960085625 per kg. With other expenses fixed at €11/kg, the corresponding processing ceiling is €35.785960085625/kg. There is no period-specific fixed cost for estimating break-even throughput. A separate arithmetic test verifies positive contribution and time compatibility.

The high-cost control uses €60/kg processing and produces a €24.214039914375 operating loss. The exact break-even control returns zero. Zero revenue leaves margin undefined. Unknown costs withhold profit. A missing Ag quotation leaves a partial subtotal. Mixed currencies and duplicate costs are rejected. See [controls](profitability_validation.json) and [examples](examples/).

## Environmental benchmarks

The [mechanical treatment study, page 9](https://doi.org/10.3176/proc.2025.2s.03) reports 1,658.7 MJ of cumulative energy demand and 99.9 kg CO₂e of global warming potential per ton of processed PCBs. The normalization uses the requested metric-tonne convention of 1,000 kg. Per kg these become **1.6587 MJ**, **0.46075 kWh-equivalent** and **0.0999 kg CO₂e**. The kWh-equivalent describes the same energy quantity and cannot serve as a metered electricity expense.

The six source-located observations from the other study cover two electricity inputs, two waste quantities, one water input and one cradle-to-gate climate indicator. Water input does not establish consumption or withdrawal. Pretreatment, concentration and full-route measurements remain distinct. No factors qualify for the custom recovery route. [Environmental eligibility](environmental_eligibility.json) records each decision.

## Joint uncertainty and risk

The analysis verified the pinned Phase 8.1.1 receipt and replayed 100,000 rows once with seed 42. The contained and recovery hashes both matched. Revenue, expenses and the separate benchmark share the same sampled physical mass. Fixed study intensities were applied to identical kg draws in a separate mechanical study scenario. No factor was transferred to the custom route. The physical mass of each realization varies around 1 kg.

| Output | Mean | Sample SD | Central 95% model interval |
|---|---:|---:|---:|
| Theoretical value, EUR | 49.24259 | 2.28443 | 44.90042–53.73079 |
| Payable revenue and break-even spend, EUR | 46.78046 | 2.17021 | 42.65540–51.04425 |
| Expenses, EUR | 22.99998 | 0.09354 | 22.82189–23.17803 |
| Operating profit, EUR | 23.78049 | 2.16417 | 19.66695–28.03161 |
| Margin, % | 50.72891 | 2.28297 | 46.09901–54.92347 |
| Study energy demand, MJ | 1.658698 | 0.006746 | 1.645855–1.671539 |
| Study global warming potential, kg CO₂e | 0.099900 | 0.000406 | 0.099126–0.100673 |

All 100,000 simulated profits were positive. The observed negative fraction and sample expected loss, defined as mean max(−profit, 0), were zero. Conditional mean loss is undefined because there were no losses. The exact one-sided 95% binomial upper bound for the model loss probability is 0.002996%. This probability excludes changes in prices, costs, product quality and industrial performance.

The strongest Spearman associations with operating profit were Au composition (+0.8589), Au recovery efficiency (+0.4898), PCB mass (+0.0398), Cu composition (+0.0186), Cu recovery efficiency (+0.0095), Ag recovery efficiency (+0.0021) and Ag composition (+0.0010). Benchmark impacts depend linearly on mass alone. These rank correlations describe association and do not measure causation or variance shares.

### Independent checks

[Analytical validation](analytical_validation.json) compares each metal's scaled moments, the full recovered-mass covariance quadratic form for total value, the profit variance identity and scaled throughput moments for both benchmarks. Revenue-cost covariance was 0.01745833 EUR². Checks passed at relative tolerance 10⁻¹¹ and absolute tolerance 10⁻¹⁸. All balances and index checks passed.

The existing two-successive-checkpoint policy requires 0.2% mean precision and stability, 3% SD stability and 0.5% tail precision and stability. For zero-crossing outputs the 95th absolute percentile supplies the scale. No main scenario needed that adjustment. Probability bounds must lie within 0.002 absolute probability of the observed frequency for the final two checkpoints.

| Draws | Operating profit | Other financial summaries | Mechanical benchmark summaries |
|---:|---|---|---|
| 10,000 | Hold, mean and both tails | Pass | Pass |
| 25,000 | Hold, lower tail | Pass | Pass |
| 50,000 | Pass | Pass | Pass |
| 100,000 | Pass | Pass | Pass |

All new outputs passed the final criteria. The Phase 8.1.1 exclusions Cu_unrecovered and tracked_unrecovered remain in force. Their statistical summaries were not used in valuation, expenses, impacts or risk.

## Acceptance

[Regression](regression_test_results.json) passed 214 tests, including 40 new tests. The 48 Phase 6 fingerprints, 24 Phase 7 files, 73 Phase 8.1 files and 30 Phase 8.1.1 artifacts matched. [Measured active execution](performance_metrics.json) took 7.529 seconds, including 0.188 seconds for replay, 3.838 seconds for plotting and 2.821 seconds for the combined test process. Peak analysis working set was about 150 MiB.

The [review handoff](phase_8_3_handoff.json) passed [schema](phase_8_3_interface_schema.json) and round-trip checks. The custom route's environmental objectives remain null. Candidate names provide no weights or rankings. See [readiness](readiness.json), [figure preview](figures/preview.png), [PowerShell examples](demonstration_guide.md) and [limitations](scientific_limitations.md).
