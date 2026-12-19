# Phase 8.3 | Integrated academic assessment

**Use the 200,000-row integrated-v1 result for academic review.** This is the first authorized checkpoint at which all eight tracked recovery outputs meet the two-checkpoint rule. All financial and conditional environmental outputs pass as well. No feasible optimization problem has been established.

## Reference calculation

Phase 7 applies the conditional Jung Table 2 composition to 1,000 g of hypothetical memory PCB. The input contains 172.129 g of tracked metals. The other 827.871 g stays outside the tracked recovery balance. The single selection uses synthetic incoming-stage efficiencies.

| Metal | Contained g | Selected % | Selected g | Unrecovered g | Historical EUR/kg | Equivalent EUR |
|---|---:|---:|---:|---:|---:|---:|
| Cu | 171 | 90 | 153.9 | 17.1 | 8.29 | 1.275831 |
| Au | 0.967 | 85 | 0.82195 | 0.14505 | 58,251.97 | 47.8802067415 |
| Ag | 0.162 | 80 | 0.1296 | 0.0324 | 712.51 | 0.092341296 |
| Tracked | 172.129 | | 154.85155 | 17.27745 | | 49.2483790375 |

The 2023 Arduino study's Table 4 supplies the three historical metal quotations. The route ends at a selected stream of unknown product quality. A distinct commercial scenario assumes a refined product, unchanged metal content and 95% payability. Its payable amount is €46.785960085625. Collection, transport, processing, electricity, labour and other expenses total €23 per kg of original input. The resulting illustrative operating profit is **€23.785960085625**, with a **50.839953%** margin. The processing cost ceiling is €35.785960085625/kg at the other assumed expenses.

Separate study references are 1.6587 MJ of cumulative energy demand and 0.0999 kg CO₂e per kg of mechanically processed PCB. The equivalent 0.46075 kWh represents the same energy quantity. The custom route has no assigned environmental impacts.

## Joint validation

One 200,000-row sequence used seed 42, the existing PCG64 streams and the original triangular assumptions. The same sampled feed mass drives all compositions, proportional expenses and the distinct study benchmark calculation. Every row passed. Maximum tracked recovery balance error was 5.6844 × 10⁻¹⁴ g, with relative error at most 3.641 × 10⁻¹⁶. The input allocation residual reached 1.1369 × 10⁻¹³ g.

Both the contained and recovery arrays reproduced the archived 10,000 and 100,000 prefix hashes. The complete 100,000-row vector of Phase 8.2 economic and environmental outputs also matched its archived hash. No new intermediate checkpoint was introduced. The old 100,000-row release continues to withhold Cu and total loss.

| Nested draws | Recovered pass | Loss pass | Cu loss P2.5 precision | Total loss P2.5 precision | Profit |
|---:|---:|---:|---:|---:|---|
| 10,000 | 4/4 | 0/4 | 1.2661% | 1.3052% | Hold |
| 25,000 | 4/4 | 0/4 | 0.7940% | 0.7933% | Hold |
| 50,000 | 4/4 | 2/4 | 0.5189% | 0.5482% | Pass |
| 100,000 | 4/4 | 2/4 | 0.3779% | 0.3608% | Pass |
| 200,000 | 4/4 | 4/4 | 0.2992% | 0.2710% | Pass |

A pass requires two consecutive checkpoints meeting the existing 0.2% mean, 3% SD and 0.5% tail criteria. Mean and tail tests also require the associated precision bounds. The table shows maximum relative distances from P2.5 to its order-statistic band endpoints. At 50,000 the two lower bands exceeded 0.5%. At 100,000 and 200,000 both passed. No recovery output remains withheld in this version.

| Output | Mean | Central 95% model interval |
|---|---:|---:|
| Selected metal, g | 154.84455 | 141.14823–168.94415 |
| Unrecovered metal, g | 17.27591 | 10.57191–24.15127 |
| Historical equivalent, EUR | 49.24463 | 44.91612–53.71408 |
| Payable amount, EUR | 46.78240 | 42.67031–51.02837 |
| Expenses, EUR | 23.00003 | 22.82167–23.17847 |
| Operating profit, EUR | 23.78237 | 19.68273–28.01364 |
| Operating margin, % | 50.73148 | 46.12195–54.90939 |
| Separate study energy, MJ | 1.658702 | 1.645839–1.671571 |
| Separate study climate, kg CO₂e | 0.099900 | 0.099125–0.100675 |

The zero simulated losses give a one-sided 95% binomial upper bound of 0.001498% for the conditional model. Commercial loss risk remains unknown. Analytical checks covered recovery product moments, covariance across metals, revenue-cost covariance and fixed-intensity scaling. Scaling checks passed at 100, 500, 1,000 and 2,000 g. Fixed period expenses were tested separately. No financial cost is inferred from metal loss.

## Contract and acceptance

The registry exposes seven illustrative quantities with point estimates and converged joint summaries. Four route-specific environmental objectives remain unavailable. All eleven are blocked for optimization. The single-stage and three-stage scenarios differ in their final product and process boundary. None of the ten comparison fields supports a direct process comparison.

The combined regression passed 251 cases, including 37 new integrated tests. Historical fingerprints matched across all five earlier groups. The measured analysis and acceptance phases took 6.329 seconds in total, including the 1.598-second integrated CLI demonstration, 3.081-second regression process and 1.381-second figure generation. The timer excludes imports, documentation, the interruption, manual review and publication preparation. Timings for nested operations overlap.

See the [developer contract](phase_9_developer_contract.md), [missing requirements](phase_9_missing_requirements.md), [review commands](demonstration_guide.md) and [scientific limits](scientific_limitations.md). The numerical results, prefix hashes, detailed diagnostics and figures are retained locally.
