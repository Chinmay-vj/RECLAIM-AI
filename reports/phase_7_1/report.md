# Phase 7.1 deterministic contained-material estimation

**Ready for conditional Review Mode demonstrations.** Scientific sample estimation and scientific simulation remain blocked. The engine calculates contained mass only.

## Verified whole-PCB control

The published memory PCB population in [Jung et al.](https://doi.org/10.2320/matertrans.M2017096), PDF page 2, Table 2, reports Cu 17.1%, Au 0.0967% and Ag 0.0162%. The corresponding fractions are 0.171, 0.000967 and 0.000162. This control assumes the hypothetical input matches that population. No image or marking verifies the assumption.

| Hypothetical input (g) | Cu (g) | Au (g) | Ag (g) |
|---:|---:|---:|---:|
| 100 | 17.1 | 0.0967 | 0.0162 |
| 500 | 85.5 | 0.4835 | 0.081 |
| 1000 | 171 | 0.967 | 0.162 |
| 2000 | 342 | 1.934 | 0.324 |

For 1000 g, characterized mass is **172.129 g** and uncharacterized mass is **827.871 g**. The characterized fraction is 0.172129. All three requested metals are covered. No composition is assigned to the remainder. The 1 kg, 1000 g, 1000000 mg and 1000000000 microgram inputs agreed.

## Evidence and eligibility

The offline adapter pins the Phase 6.6 manifest, checks its 48 exact-byte SHA-256 entries and verifies the 80 corrected additions by their approved file digest. It uses the frozen Phase 6 schema, inventory validation and source replay. All three Jung IDs, locators and citations matched the Phase 6.6 acceptance receipt. This is offline evidence continuity, without a fresh paper audit or live database query. Packages requiring other baseline rows cannot be verified by this offline adapter and must be withheld.

Review requires explicit opt-in. The frozen Jung conditional control has an accepted Table 2 selection. Other unresolved alternatives require a more specific Phase 6 package. The Phase 7 mass is separately supplied, and the trace retains the original Phase 6 request mass. Missing input never falls back to the demonstration weight.

The partial case uses the actual Jung Table 3 separated capacitor fraction. For a hypothetical 1 g fraction Cu gives 0.029 g. Au is nd* and remains null. This establishes limited conditional literature coverage only. There is no verified mass or composition for an individual detected component. The four-item, 2.5 g per item, 10% Cu example is entirely illustrative and yields 1 g of contained Cu without citations.

All 39 Arduino holds, five MMS reference-only cells, nine unquantified cells and supersession exclusions were tested. Detected Smelting AM2 Cu remains 26.124% and cannot supply PCB composition. Approval and corroboration remain pending. No bounds, distributions or independence assumptions were invented.

## Arithmetic and reproducibility

The engine multiplies eligible grams by the unrounded mass fraction. It reuses Phase 6 normalization for compatible concentration units. Decimal arithmetic uses 160 significant digits for mass calculations and ratios. Input values have a 30-digit coefficient and exponent bounds of -30 through 30. Fractions and masses are compared before display rounding with zero tolerance. Display uses six decimal places in grams with ties to even. Tiny positive results are flagged below display resolution. Null and measured zero remain distinct.

Aggregation requires documented disjoint component groups, distinct mass references and physical member IDs. Shared members, alternative compositions for one population, whole-board/component overlap and excessive allocations fail closed. Disjointness and external count references are supplied declarations, not independently observed by the software. Partial totals include only characterized contributions. A supplied whole-sample ceiling includes unallocated mass in the remainder.

The stable result digest covers the structured result except the digest itself. Timing is kept separately. Revalidate source packages and recompute for authenticity. A digest alone only checks consistency.

## Acceptance

68 focused tests passed in 0.570 s with zero failures, skips or errors. Offline integration and report generation took 0.114 s internally, excluding interpreter startup. All six example outputs passed schema validation. Seven CLI invocations produced the expected decisions. The before and after checks matched all 48 frozen fingerprints. Database writes, embedding generation, model calls and production routing changes were zero.

[Demo guide](demonstration_guide.md) · [Evidence trace](evidence_traceability.json) · [Balance checks](mass_balance_validation.json) · [Readiness](readiness.json) · [Uncertainty handoff](phase_7_2_handoff.json)

The uncertainty interface carries point estimates, available source and physical uncertainty, optional illustrative notes, missing inputs and reasons for withholding simulation. Scientific release, sample applicability, independent corroboration, Arduino denominator verification, defensible uncertainty models and independent evaluation remain outstanding. No Phase 7.2 simulation was implemented.
