# Why the first audit covered 80 records

Phase 8.1 called the Phase 7 estimation loader `_trusted()` through `recovery.eligibility.audit()`. That loader intentionally checks the release freeze, the byte digest of `reports/phase_6_4_1/corrected_evidence.jsonl`, its 80-row size and the corrected IDs from the change log. Those checks protect a narrow set of admissible estimation inputs. The file contains only additions. Reusing it as a complete inventory excluded the original 88 rows. The historical audit remains accurate for its stated snapshot.

## Reconstruction and verification

The Phase 6.4.1B builder combines the unchanged public baseline with corrected additions. The Phase 6.6 verifier computes SHA-256 over canonical JSON keyed by evidence ID, retaining every full record. Key order is sorted, separators compact and encoding ASCII escaped. File hashes and vector counts have different meanings.

The new audit opened the Phase 6.1 SQLite evidence store with mode=ro and query_only enabled. Its 88 rows reproduced the public baseline fingerprint. The 80 additions passed the unchanged Phase 7 checks. Database keys, record IDs and evidence fingerprints agreed. The sets were disjoint and all 50 replaced IDs were absent. The merged logical hash matched the frozen release manifest and review constant exactly.

`761f1c58c5b883b5895d195bbcbdc0d556359daba6f4a5e92c46e4b2b91aacbc`

The namespace, owner marker, payload manifest and embedding signature matched the archived corrected build for `reclaim_scientific_evidence_v2_641`. The release lists 1,067 vector points. No live vector check was needed. See [verification](complete_corpus_verification.json).

| Cohort | Composition | Recovery | Economic | Environmental | Total |
|---|---:|---:|---:|---:|---:|
| Baseline | 61 | 15 | 6 | 6 | 88 |
| Corrected additions | 71 | 4 | 3 | 2 | 80 |
| Complete | 132 | 19 | 9 | 8 | 168 |

## Recovery decision

The baseline adds one laboratory study of extraction. Five copper observations concern ground desktop motherboard material. Five gold and five silver observations concern a first-stage solid residue. The numerator is target metal dissolved. The denominator is total target metal in that stage sample. Thirteen observations have source_located status. The two precious-metal optimum summaries remain unresolved. The frozen Review policy requires source_checked status. The demonstration's whole memory-board input also differs from both experimental feeds. None can supply a conditional rate or a final product yield.

The other study supplies four source-checked copper grades of size-specific concentrate. Its denominator is product mass. Matched experiment-specific stream masses and feed grades are missing. Neither study supplies eligible final recovery. Replicates and optimum summaries do not establish additional independent studies.

The 39 Arduino holds, five reference-only MMS values including Smelting AM2 Cu at 26.124%, and nine unquantified observations remain restricted. The audit adapter never supplies new rows to the Phase 7 estimator.
