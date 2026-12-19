# Phase 8.1 | Material recovery in academic Review Mode

The joint teaching scenario recovered a mean **154.708 g** of tracked metal from a hypothetical 1000 g PCB input. Its central 95% model interval was **141.065–168.716 g**. The recovery efficiencies are synthetic. Scientific recovery and literature-based recovery remain blocked.

## Evidence decision

The corrected Phase 6.4.1 offline snapshot passed Phase 7's pinned hash and cohort checks. Screening all 80 current records found four recovery-category cells in one study. The earlier estimate of 19 was not reproduced in this cohort. [Table 5, PDF page 9](https://doi.org/10.3390/ma15051874) reports the following Cu concentrations by product size.

| Size class (mm) | Selected product | Cu grade |
|---|---|---:|
| >1.18 | Electrostatic conductive | 56.1% |
| 0.6–1.18 | Gravity heavy | 64.5% |
| 0.3–0.6 | Gravity heavy | 75.3% |
| <0.3 | Electrostatic conductive | 80.5% |

The denominator is the selected product mass. Recovery needs incoming metal mass and selected metal mass from the same experiment. No matched masses and feed grades establish that ratio. All four cells are blocked, leaving zero eligible final, stage-specific or conditional records and zero eligible studies. Au and Ag have no recovery observations in this cohort. See [evidence gaps](evidence_gap_analysis.json).

The [audit](evidence_audit.json) retains the measured units and locators. A through J distinguish final recovery, stage recovery, extraction, separation, grade, mass yield, composition, reference only, missing denominator and unsupported measurements. The 39 Arduino holds, five MMS references including Smelting AM2 Cu at 26.124%, and nine unquantified observations stay excluded. Only corrected IDs are searched. This is a local review artifact.

## Point controls

The [Jung Table 2](https://doi.org/10.2320/matertrans.M2017096) composition reference supplies Phase 7 contained masses only. The rates below come from the demonstration specification. The remaining 827.871 g stays uncharacterized.

| Metal | Contained g | Single rate | Selected g | Loss g | Three-stage rate | Final g | Loss g |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cu | 171 | 90% | 153.9 | 17.1 | 85.652% | 146.46492 | 24.53508 |
| Au | 0.967 | 85% | 0.82195 | 0.14505 | 83.808% | 0.81042336 | 0.15657664 |
| Ag | 0.162 | 80% | 0.1296 | 0.0324 | 78.5664% | 0.127277568 | 0.034722432 |
| Tracked | 172.129 | | 154.85155 | 17.27745 | | 147.402620928 | 24.726379072 |

Each stage takes only the preceding selected metal. The [flow table](multistage_validation.json) gives each Decimal input, rate, output, loss and residual. All residuals were zero. The single product is unspecified and the hybrid route ends at hypothetical purification. The [comparison](process_comparability.json) flags these different boundaries. No ranking follows.

Zero and unity controls selected 0 and 172.129 g. The 1 g capacitor control selected 0.0261 g of 0.029 g Cu. Gold remains unavailable and no complete total is emitted. Scientific, missing-rate, unacknowledged, grade and literature requests are blocked. Tests also reject incompatible chains and tampered inputs.

## Joint propagation and numerical checks

Each scenario used 10,000 aligned rows and seed 42. The shared Phase 7 mass persists across materials. Stable PCG64 streams keyed by route, stage and metal draw independent triangular efficiencies with half-width 0.05 for the single-stage uncertainty controls. Fixed efficiencies condition on their declared points. A separate run holds the contained masses fixed.

| Joint recovered | Mean g | Sample SD g | Central 95% model interval g |
|---|---:|---:|---:|
| Cu | 153.756165 | 7.169564 | 140.118925–167.796368 |
| Au | 0.822167 | 0.038512 | 0.748049–0.897834 |
| Ag | 0.129574 | 0.006205 | 0.117785–0.141613 |
| Tracked | 154.707907 | 7.169785 | 141.064927–168.716020 |

[Statistics](simulation_statistics.json) use sample-wise totals. [Analytical checks](analytical_validation.json) multiply independent raw moments through fourth order. A symmetric triangle of half-width h has variance h²/6 and fourth central moment 2.4 times variance squared. The product variance equals the product of second moments less the squared product mean. Mean and unbiased variance errors each had to stay within five theoretical sampling standard errors. Fixed outputs also passed row-wise and sample moment scaling checks.

All 40,000 route evaluations passed. They reuse shared draws and do not represent 40,000 independent PCB observations. Maximum absolute and relative balance errors were 5.685 × 10⁻¹⁴ g and 3.591 × 10⁻¹⁶ or less. The relative tolerance was 32 float64 epsilons. Replay reproduced every array exactly.

**Withhold all four joint unrecovered-mass summaries from downstream use.** The Phase 7 checkpoint, mean precision, SD and tail criteria passed for all primary recovered outputs. The joint losses failed convergence at 10,000 draws. See [diagnostics](convergence_analysis.json) and [limitations](scientific_limitations.md).

## Acceptance and handoff

The [combined regression](regression_test_results.json) passed 68 estimation, 44 simulation and 51 recovery tests. The 48 frozen Phase 6 fingerprints matched. All 24 files from commit 89c8d93 matched their baseline. Offline verification used no database client, embeddings or model inference.

The [timings](performance_metrics.json) cover a 7.264 s acceptance run, including 4.159 s plotting and 2.607 s regression wall time. The joint propagation kernel took 2.489 ms, excluding Phase 7, statistics and convergence. Peak validator working set was 123.1 MiB. Plotting used Matplotlib 3.11.2 and Pillow 13.0.0 in the separate plotting environment.

The [handoff](phase_8_2_handoff.json) supports review of recovered contained metal only. The nested source carries both Phase 7 fingerprints, evidence traces and the replay configuration. No subsequent phase was implemented. See [readiness](readiness.json), [commands](demonstration_guide.md) and [figure preview](preview.png).
