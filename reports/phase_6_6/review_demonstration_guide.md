# Four-minute academic demonstration

Run PowerShell from the repository root on the configured Windows workstation. Use the existing .venv-rag interpreter, native PostgreSQL on 5432 and Qdrant on 6333, and the original Windows account with its DPAPI credentials. The local Phase 5 fixture, interface schema, correction history, deployment receipts and approved candidate are required. A public checkout alone is insufficient. The structured demo does not require Ollama, a GPU or a reranker.

## Before presenting

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/deploy_rag_databases_native.ps1 -Action status
```

Only if the existing configured services are stopped, run the following and recheck status. The up action can initialize missing state. Never use it to repair a missing deployment during a demo.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/deploy_rag_databases_native.ps1 -Action up
```

## 0:00–1:00  From images to observations

The project helps assess PCB recycling evidence when board composition is unknown. EfficientNet-B0 handles classification upstream. YOLO11s locates components and PaddleOCR records visible markings. Show the Phase 5 inventory fixture with one connector. Counts and ambiguous markings provide context. They cannot establish mass or metal content.

## 1:00–2:15  Retrieve a conditional scenario

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "& ./scripts/deploy_rag_databases_native.ps1 -Action rag-review -RagArguments @('--operating-mode','REVIEW','--demo')"
```

Explain the explicit REVIEW opt-in. SCIENTIFIC remains the default. The reader checks the paired corrected schema and collection, then selects one compatible literature population. The 100 g input is hypothetical. Show the three evidence IDs, original units, DOI, table, locator and alternatives. The [Jung study](https://doi.org/10.2320/matertrans.M2017096), page 2, Table 2 reports Cu 17.1%, Au 0.0967% and Ag 0.0162%. Those measurements describe the study material.

## 2:15–3:30  Show the refusal

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "& ./scripts/deploy_rag_databases_native.ps1 -Action rag-review -RagArguments @('--operating-mode','REVIEW','--inventory','reports/phase_5_4/phase_6_validation_example.json','--query','Report published copper for whole PCB; then estimate silver mass in my PCB.')"
```

Read the conclusions separately. The literature reference can be returned. The individual silver mass lacks verified inputs and must be withheld. This is an inventory-based demonstration. The command does not run fresh detection.

## 3:30–4:00  Explain the handoff

Point out material-specific permissions, unknown uncertainty and the disabled sample and Monte Carlo flags. Phase 7 may later consume eligible hypothetical inputs. No material masses, simulation or economics are produced here.

If routing, identity, service or fingerprint checks fail, stop and compare the local manifest and receipts. Do not fall back to an old candidate. For DPAPI errors use the original authorized account. For schema errors use the original Phase 5 handoff object and check its version. Do not log secrets.

Only stop the project services if you started them and no other session needs them.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/deploy_rag_databases_native.ps1 -Action stop
```
