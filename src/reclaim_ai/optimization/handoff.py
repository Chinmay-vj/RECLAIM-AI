"""Phase 9.3 data envelope only. Consumers must replay the problem."""
import json
from typing import Literal
from .schemas import Strict, Comparison
from .objectives import Spec, Objective
from .constraints import Rule


class Handoff(Strict):
    version: Literal['barmo-interface-9.2']
    spec: Spec
    problem_id: str
    checkpoint: str
    axes: tuple[str,...]
    lower: tuple[float,...]
    upper: tuple[float,...]
    objectives: tuple[Objective,...]
    constraints: tuple[Rule,...]
    reference: Comparison
    reference_F: tuple[float,...]
    reference_G: tuple[float,...]
    reference_CV: float
    reference_feasible: bool
    scientific_eligible: Literal[False]
    optimization_executed: Literal[False]


def handoff(problem):
    example = problem.reference()
    batch = problem.evaluate_batch([problem.center])
    return Handoff(version='barmo-interface-9.2',spec=problem.spec,problem_id=problem.id,
        checkpoint=example['metadata']['checkpoint'],axes=problem.axes,
        lower=(0.,)*len(problem.axes),upper=(1.,)*len(problem.axes),
        objectives=tuple(problem.registry[n] for n in problem.names),constraints=problem.active,
        reference=Comparison.model_validate_json(json.dumps(example['comparison'])),
        reference_F=tuple(batch.F[0].tolist()),reference_G=tuple(batch.G[0].tolist()),
        reference_CV=float(batch.CV[0]),reference_feasible=bool(batch.feasible[0]),
        scientific_eligible=False,optimization_executed=False)
