# Academic review release v1.0

**reclaim-scientific-rag-review-v1.0** is accepted for a local academic demonstration and a conditional Phase 7 handoff. Scientific release and disaster recovery remain open. No candidate was activated.

## What passed

A fresh YOLO11s pass on the previously approved validation tile found one connector. PaddleX initially lacked access to its runtime directory. The successful OCR retry used the fresh detection, four OCR calls and zero cache hits. Its inventory matched the Phase 5 fixture. This was a staged smoke test on a known tile, not a new accuracy evaluation or a run of the Phase 3 classifier.

Both paths passed inventory validation, request interpretation, read-only corrected retrieval, citation checks, eligibility checks and serialization. Three Jung Table 2 citations resolved. The same scenario ID and structured output were reproduced, excluding the request ID from the comparison. The individual-board estimate was blocked. No mass was inferred from the connector.

| Store | Records | Points |
|---|---:|---:|
| Production v1 | 88 | 711 |
| Archived v2 | 168 | 1067 |
| Review v2_641 | 168 | 1067 |

Before and after evidence and payload hashes matched Phase 6.4.1B. Index checks found no missing, orphaned, stale, incompatible or uncommitted points and no invalid references. All 50 superseded IDs were excluded in Review Mode. Source vector weight comparisons for v1 and v2 were reused. The existing review reader verified the corrected weights. No corpus embeddings were generated.

The saved native check took 3.919 s. All 65 focused tests passed in 0.699 s, with zero failures, errors or skips. These are recovered execution results. The verifier's subsequent path import cleanup and fixture-only receipt protection did not change the fresh-input checks. No new benchmark or native rerun was needed.

## Reproduce locally

Use the [demonstration guide](review_demonstration_guide.md) on the provisioned machine. The [manifest](release_manifest.json) pins working-tree bytes, including uncommitted files and local dependencies. The base revision alone does not reproduce them. The public selection excludes private data and runtime state.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/deploy_rag_databases_native.ps1 -Action rag-release66 -RagArguments --check-freeze
& C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe -u -m pytest -q tests/test_phase_6_6.py tests/test_phase_6_5.py --tb=short
```

The first command checks the frozen files before repeating the fixture path. Run the tests on a working copy to keep the original XML receipt intact. For rollback, stop using the explicit review action and retain the existing production route. No schema switch or database restore is needed.

The historical backup contains only public PostgreSQL evidence. A matched corrected backup and an isolated restore drill are outstanding. See the private local backup_recovery_status.json for scope and commands. See [limitations](scientific_limitations.md) and the [developer contract](phase_7_developer_contract.md).
