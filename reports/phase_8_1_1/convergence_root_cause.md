# Why four loss summaries failed at 10,000 draws

The declared independent recovery triangles have the same 0.05 half-width. For loss the multiplier is 1 − η. Its standard deviation equals that of η, while its mean falls to 0.10, 0.15 or 0.20. Relative sampling error therefore rises, especially near the lower loss tail. Cu dominates the tracked total. The evidence points to finite sample precision. No sampler, reference formula or convergence defect was found.

## Unchanged decision rule

The existing convergence function requires at least 5,000 draws and three checkpoints. Each of the last two checkpoints must pass every monitored test against its preceding checkpoint. At 10,000 the transitions are 2,500 to 5,000 and 5,000 to 10,000. Relative changes divide the absolute change by the magnitude of the new statistic.

- The mean must change by at most 0.2%. Its 1.96 × MCSE must also fit within 0.2% of the mean magnitude.
- Sample SD must change by at most 3%.
- P2.5 and P97.5 must each change by at most 0.5%. The larger distance from the estimate to either endpoint of its 95% binomial order-statistic band must also fit within 0.5% of that estimate.
- P50 is reported and tracked without a separate acceptance test.

[Checkpoint details](convergence_checkpoint_analysis.json) give values, absolute and relative changes, confidence bands, mean MCSE and pass flags. [Analytical checks](analytical_moment_validation.json) separately report deviations from exact moments.

| 10,000 draws | Mean g | SD g | MCSE g | P2.5 g | P50 g | P97.5 g |
|---|---:|---:|---:|---:|---:|---:|
| Cu_unrecovered | 17.08421 | 3.535155 | 0.035352 | 10.38462 | 17.05833 | 23.86873 |
| Au_unrecovered | 0.145244 | 0.020560 | 0.0002056 | 0.106724 | 0.144841 | 0.185268 |
| Ag_unrecovered | 0.032414 | 0.003569 | 0.0000357 | 0.025739 | 0.032333 | 0.039496 |
| tracked_unrecovered | 17.26186 | 3.535000 | 0.035350 | 10.55520 | 17.23838 | 24.05437 |

| Loss | Mean precision at 10k | P2.5 band at 10k | P97.5 band at 10k | P2.5 band at 50k | P2.5 band at 100k |
|---|---:|---:|---:|---:|---:|
| Cu | 0.4056% | 1.2661% | 0.9273% | 0.5189% | 0.3779% |
| Au | 0.2774% | 0.6752% | 0.4613% | 0.3540% | 0.2098% |
| Ag | 0.2158% | 0.6373% | 0.4046% | 0.2857% | 0.1818% |
| Tracked | 0.4014% | 1.3052% | 0.8632% | 0.5482% | 0.3608% |

At 10k all four failed mean precision and lower-tail precision. Cu and tracked also failed mean and lower-tail change. Au and Ag passed the individual upper-tail test at 10k but failed it at 5k. All four passed SD stability. At 100k every individual check passed. The 50k lower-band widths still invalidate the last pair for Cu and tracked loss. No threshold was changed and no further extension was attempted.

## Analytical controls

For either multiplier Q = η or Q = 1 − η, the expected mass is E[M]E[Q]. The variance is Var(M)Var(Q) + Var(M)E[Q]² + Var(Q)E[M]². Symmetric triangular variance is the squared half-width divided by six. To retain covariance, sum the independent concentration-times-multiplier terms first, then multiply their sum by the same random board mass. The raw moment expansion through order four gives sampling errors for the mean and unbiased sample variance. All 64 checks were within five theoretical standard errors. The largest deviation was 2.270 standard errors.
