# Phase 8.1.1 | Complete evidence coverage and recovery convergence

**Use the 100,000-draw seed-42 handoff for six illustrative outputs.** Keep Cu and total unrecovered mass withheld. All four recovered quantities passed at every tested size. Au and Ag loss first passed at 50,000. The larger run improves precision without changing eligibility.

## Evidence coverage

The original audit reused an estimation input file containing only 80 additions. The verified read-only baseline restored 88 records. The 168-row union reproduced the frozen corpus hash. See [coverage diagnosis](evidence_coverage_root_cause.md) and [record decisions](complete_recovery_audit.json).

Two independent study groups supplied 15 stage extraction measurements and four concentrate grades. All 19 are blocked. There are zero eligible stage, final, conditional or scientifically approved rates. No compatible literature demonstration exists.

The [economic inventory](economic_evidence_inventory.json) has nine historical commodity quotations for Cu, Au and Ag from reference years 2023–2025. No processing costs were identified. The [environmental inventory](environmental_evidence_inventory.json) has three energy, two carbon, one water and two waste measurements. Four boundaries and two functional units are kept separate. No costs or impacts were calculated.

## Statistical acceptance

| Nested draws | Recovered Cu / Au / Ag / total | Cu loss | Au loss | Ag loss | Total loss |
|---:|---|---|---|---|---|
| 10,000 | All pass | Hold | Hold | Hold | Hold |
| 25,000 | All pass | Hold | Hold | Hold | Hold |
| 50,000 | All pass | Hold | Pass | Pass | Hold |
| 100,000 | All pass | Hold | Pass | Pass | Hold |

The last two decisions still reflect a lower-tail precision miss at 50,000. Read the [convergence diagnosis](convergence_root_cause.md) and [figures](preview.png).

| Released output | Mean g | Central 95% model interval g |
|---|---:|---:|
| Cu recovered | 153.872671 | 140.159421–167.959652 |
| Au recovered | 0.821855 | 0.747450–0.898803 |
| Ag recovered | 0.129567 | 0.117666–0.141923 |
| Tracked recovered | 154.824092 | 141.108645–168.915658 |
| Au unrecovered | 0.145004 | 0.106467–0.185095 |
| Ag unrecovered | 0.032379 | 0.025700–0.039385 |

All 100,000 draws passed physical checks. Maximum absolute recovery residual was 5.6844 × 10⁻¹⁴ g and maximum relative residual was 3.641 × 10⁻¹⁶. Both 10,000-row prefixes matched their original hashes exactly. The original checkpoint histories and statistical summaries matched. A handoff export error required replaying the identical bounded sequence. No additional unique draws were introduced.

[Acceptance](regression_test_results.json) passed all 174 tests, including 11 new tests. All 48 Phase 6 fingerprints, 24 Phase 7 files and 73 Phase 8.1 manifest entries matched. The [successful analysis and acceptance phases](performance_metrics.json) took 4.280 seconds combined, excluding imports, development attempts and manual review. Simulation and numerical checks took 0.212 seconds.

## Review interface

Use the [versioned handoff](phase_8_2_updated_handoff.json) and [readiness flags](readiness.json). To retrieve aligned permitted arrays, put the repository scripts directory on the Python import path, load the handoff as JSON and call `extend_recovery.replay_allowed(receipt, ['Cu_recovered', 'Au_unrecovered'], operating_mode='REVIEW', acknowledge_illustrative=True)`. Replay checks the original trusted estimate, regenerates the bounded sequence and compares the receipt before releasing requested columns. No raw samples are persisted. The original Phase 8.1 files remain unchanged.

[Scientific limitations](scientific_limitations.md) apply to every output. No later phase was implemented.
