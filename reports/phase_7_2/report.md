# Phase 7 engineering acceptance | Academic review only

Phase 7.1 turns eligible, traceable evidence and a compatible mass basis into Decimal contained masses. Phase 7.2 verifies that estimate again before applying any explicit review assumptions. Both stages preserve material-level exclusions. Scientific simulation, scientific release and production activation remain blocked or unchanged.

## Conditional reference and illustrative results

The Jung Table 2 reference at a hypothetical 1000 g gives 171 g Cu, 0.967 g Au and 0.162 g Ag. The characterized total is 172.129 g (0.172129 of the basis), leaving 827.871 g uncharacterized. The review model uses independent symmetric triangles with half-widths of 1% for mass and 10% for each concentration. Each row shares one mass across metals. These ranges are teaching assumptions.

| Output | Expected mean (g) | Simulated mean (g) | SD (g) | Central 95% model interval (g) | Expected variance (g²) | Sample variance (g²) |
|---|---:|---:|---:|---|---:|---:|
| Cu | 171 | 170.840371 | 6.940284 | 157.61033–183.97027 | 49.22316 | 48.16754 |
| Au | 0.967 | 0.967411 | 0.039177 | 0.892785–1.042565 | 0.00157409 | 0.00153484 |
| Ag | 0.162 | 0.161988 | 0.006581 | 0.149407–0.174496 | 0.0000441781 | 0.0000433038 |

Seed 42, 10,000 draws. Mean characterized mass was 171.96977 g and mean uncharacterized mass was 828.04009 g. Mean characterized fraction was 0.17196837. See simulation_statistics.json for linear quantiles, median, IQR, CV, both intervals and mean numerical standard errors.

For independent W and C with means w and c and variances v and u, E[WC] = wc and Var(WC) = vu + vc² + uw². Symmetric triangular variance equals squared half-width divided by six. The validation script expands the fourth central moment of the product to compute the sample variance standard error. Both moments passed a five-standard-error diagnostic for each metal at seeds 42 and 43 and for the 100,000-draw control. This checks implementation consistency only.

## Numerical and physical checks

All six outputs converged at 10,000 and 100,000 draws. Two consecutive shared-prefix comparisons must pass after at least 5000 draws. Relative limits are 0.2% for means, 3% for SD and 0.5% for both outer percentiles. The mean also requires 1.96 times its Monte Carlo standard error within tolerance. Both tails require binomial 95% order-statistic bounds within tolerance. These are engineering thresholds for this illustration. They allow more variation in spread and tail estimates than in means. Median changes are reported. Constant controls have no convergence or rank claim.

Absolute Spearman ranking with average ties placed each metal's own fraction first (Cu 0.99501, Au 0.99494, Ag 0.99502) and common mass second (0.08016, 0.08613, 0.09150). Remaining absolute correlations were below 0.012. These associations depend on the chosen ranges and dependence model.

Both runs had zero invalid rows and no resampling. Maximum absolute residual was 1.14 × 10⁻¹³ g. Rows 0, 4999 and 9999 agreed with Phase 7.1 Decimal calculations within 2.23 × 10⁻¹⁶ relative error. The allowance of 32 float64 epsilons covers conversion, multiplication and summation roundoff. Physical support is checked before generation and again by row. The first 10,000 joint rows matched the extended run exactly. Named PCG64 streams and fixed-size chunks preserve row alignment. Exact reproduction assumes the recorded environment. Runtime observations are excluded from calculation fingerprints.

## Integration and acceptance

The single focused regression passed 68 prior and 44 new tests without skips or failures. All 48 frozen release fingerprints and 30 Phase 7.1 files matched. No database writes, embeddings, retrieval runs or production changes occurred. The primary and extended runs took 0.0417 and 0.2240 seconds. Figure generation and verification took 3.343 seconds. Validation took 3.744 seconds excluding pytest. Peak validator working set was 127.2 MiB excluding the plotting child. See performance_metrics.json for measured stage timings.

Examples cover reference replay, illustrative sampling, blocked Scientific Mode, missing uncertainty, partial eligibility and fixed controls. The capacitor retains 0.029 g Cu and unavailable Au. Tests reject incompatible joint support, overlapping groups and tampered receipts, verify shared mass, and reproduce 0.4 g Cu across two disjoint synthetic lots. The nine PNG and SVG pairs cover four distributions, ranks, mean and tail stability, numerical precision and balance.

The Phase 8 review interface is ready for verified joint replay only. See demonstration_guide.md and scientific_limitations.md. No Phase 8 calculations were implemented.
