# Phase 9 developer contract

The local phase_9_handoff.json validates against [phase_9_interface_schema.json](phase_9_interface_schema.json). The nested assessment carries the request, physical estimate, selected streams, separate commercial boundary, conditional study benchmarks, source graph, joint receipt, risk, sensitivity and per-output statuses. Schema versions are phase9-review-v1 and integrated-v1. The assessment engine is 8.3.0.

## Safe consumption

1. Use the project environment with the source tree and local verified fixtures available. Import Request, Assessment, Contract, assess, evaluate and replay from reclaim_ai.assessment. Default mode is SCIENTIFIC and blocks this demonstration. Explicit REVIEW and acknowledgement are required for the illustrative path.
2. Validate the complete contract using Contract.model_validate_json. A digest checks internal consistency. Only the pinned source replay establishes correspondence to the original evidence and calculation. Reject unknown IDs, changed fingerprints, different units, altered scope and incompatible boundaries.
3. Join only rows with identical sample identity, seed, version, length and zero-based row position. The current length is 200,000. The physical mass, recovered outputs, financial quantities and benchmark columns share row order. No mixing with previous versions or reconstruction from marginal percentiles is permitted.
4. Keep point availability, converged uncertainty, scientific applicability and optimization eligibility independent. An absent value is null. Never substitute a penalty, zero or infinity. Pass only approved names to replay. The method recomputes the pinned sequence on demand and checks the assessment ID. Retain the returned arrays together for one downstream execution.
5. Reject every optimization request under this contract. The typed variables list is empty and capped at zero entries. A later decision model requires a new validated contract version. The deterministic evaluator accepts a fixed Request with an empty variable mapping. No efficiency, cost, price or approval field can be supplied as a candidate.

```python
from pathlib import Path
from reclaim_ai.assessment import Contract, evaluate, Request

receipt = Contract.model_validate_json(
    Path("reports/phase_8_3/phase_9_handoff.json").read_bytes()
)
point = evaluate(Request(operating_mode="REVIEW", acknowledge_illustrative=True,
                         financial="profit", benchmark="mechanical-study"), {})
assert point.finance.profit == receipt.assessment.finance.profit
assert not receipt.variables
```

For an authorized future replay, call `replay(receipt.assessment.model_dump_json(), ["gross", "profit"], operating_mode="REVIEW", acknowledge_illustrative=True)`. This is a full joint calculation. For inspection only, read the saved statistics.

## Objective conventions

| ID | Direction | Unit | Interpretation |
|---|---|---|---|
| tracked_recovered | Maximize | g | Sum of selected Cu, Au and Ag |
| Cu_efficiency, Au_efficiency, Ag_efficiency | Maximize | fraction | Selected share of the corresponding incoming metal |
| gross | Maximize | historical EUR | Selected kg × compatible 2023 quotations |
| profit | Maximize | EUR | Hypothetical payable amount less disjoint expenses |
| cost | Minimize | EUR | Total illustrative operating expenditure |
| energy, carbon, water, waste | Minimize | MJ, kg CO₂e, L, kg | Selected route indicators, all unavailable |

Point functional unit is 1 kg of initial PCB. Simulated amounts vary with sampled batch size. The separate mechanical benchmarks cannot fill the environmental fields. The route product remains unknown under the distinct illustrative commercial scenario. Optimization eligibility is false throughout.

Fixed uniform payability makes payable revenue proportional to gross. At fixed revenue, profit and expenditure vary in opposite directions. A fixed denominator can make mass and recovery fraction redundant. MJ and kWh-equivalent measure the same energy. These relationships require review before selecting objectives. Nothing has been removed or ranked.
