"""Validate the review contract and seal the local Phase 9.3A artifact inventory."""
import argparse
from pathlib import Path
from time import time,perf_counter
from typing import Literal
import json
from jsonschema import Draft202012Validator
from pydantic import BaseModel,ConfigDict,Field
import numpy as np
from run_deterministic_optimization import (ROOT,OUT,EXPERIMENTS,TARGETS,authenticate,
                                           problems,digest,CLASS,active,identity)
from reclaim_ai.optimization.baseline import require
from reclaim_ai.optimization.response_model import COLUMNS
from reclaim_ai.optimization.search93.space import OLD,PIN,CONFIG
from reclaim_ai.optimization.search93.campaign import versions
from regression_phase_9_3a import fingerprints
from validate_phase_9_3a import read,save

Hash = str
Case = Literal['E1','E2','E3','E4','E5','E6','E7','E8','E9','E10']


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid',allow_inf_nan=False,strict=True)


class Score(Strict):
    size: int = Field(gt=0)
    objective_duplicates: int
    minimum: list[float]
    maximum: list[float]
    best: float | None
    baseline_member: bool
    baseline_feasible: bool
    baseline_dominated: bool
    hv: float | None
    unique: int
    feasible: int
    infeasible: int
    fraction: float
    dominated_unique: int
    target_counts: dict[str,int]


class Candidate(Strict):
    experiment: Case
    id: str = Field(pattern='^[a-f0-9]{64}$')
    problem: str = Field(pattern='^[a-f0-9]{64}$')
    reason: str
    design: int
    supplemental: bool
    target: Literal['BALANCED','GOLD','COPPER','SILVER']
    x: list[float] = Field(min_length=2,max_length=3)
    full: list[float] = Field(min_length=3,max_length=3)
    mass_g: Literal[1000.0]
    metrics: dict[str,float]
    recovered_g: list[float]
    original: list[float]
    F: list[float]
    normalized: list[float]
    feasibility: dict
    change: dict


class Result(Strict):
    classification: Literal['ILLUSTRATIVE_SYNTHETIC_RESPONSE']
    scientific_eligible: Literal[False]
    scores: dict[Case,Score]
    examples: dict[Case,list[Candidate]]
    archive_sha256: str = Field(pattern='^[a-f0-9]{64}$')


class Contract(Strict):
    version: Literal['barmo-9.3a']
    classification: Literal['ILLUSTRATIVE_SYNTHETIC_RESPONSE']
    scientific_eligible: Literal[False]
    checkpoint: str = Field(pattern='^[a-f0-9]{64}$')
    config_sha256: str
    columns: list[str] = Field(min_length=21,max_length=21)
    targets: list[str]
    problem_ids: dict[str,dict[Case,Hash]]
    files: dict[str,Hash]
    archive: Literal['search_fronts.npz']
    reference: Literal[1.1]
    rank: Literal[1]
    seeds: list[int]
    nominal_matched: list[int]
    scores: dict[Case,Score]
    unresolved_grid: list[Case]
    future_nsga_ii_executed: Literal[False]


def validate(model,obj,name):
    model.model_validate(obj)
    schema = model.model_json_schema()
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(obj)
    save(name,schema)


def finish(mode,ack,backup):
    start = perf_counter()
    ctx,history = authenticate(mode,ack)
    groups = problems(ctx)
    print('[15/15] final validation and handoff',flush=True)
    receipt = read('regression_results')
    require(receipt['historical']==402 and receipt['new']>0 and receipt['sources']==fingerprints()
            and not any(receipt[k] for k in ('error','skipped','failure','exit_code')),'Regression failure')
    require(digest(backup)==read('backup_verification')['manifest_sha256'],'Backup receipt drift')
    for name,h in json.loads(backup.read_bytes())['hashes'].items():
        require(digest(ROOT/name)==h==digest(backup.parent/name),'Backup drift '+name)
    result = read('optimization_results')
    require(set(result['scores'])==set(result['examples'])==set(EXPERIMENTS),'Incomplete experiment registry')
    validate(Result,result,'optimization_result_schema')
    require(result['archive_sha256']==digest(OUT/'search_fronts.npz'),'Archive drift')
    require(read('resume_validation')['verified_prefixes']==112,'Missing resume audit')
    require(max(read('numerical_precision_validation')['max_abs'].values())<=1e-10,'Precision')
    require(read('physical_validation')['invalid']==0,'Physical failure')
    require(all(v==0 for v in read('baseline_reproduction')['differences'].values()),'Baseline drift')
    require(len(read('matched_budget_comparison'))==2,'Missing protocol')
    require(all(len(list((OUT/'figures').glob('*.'+ext)))==20 for ext in ('svg','png')),'Missing plots')
    with np.load(OUT/'search_fronts.npz',allow_pickle=False) as data:
        for e,score in result['scores'].items():
            f = data[e]
            require(read('pareto_validation')['oracle'][e]['matched'] and len(f)==score['size'] and
                    score['feasible']+score['infeasible']==score['unique'] and
                    score['dominated_unique']+len(f)==score['feasible'],'Count mismatch')
            if e in ('E8','E9','E10'):
                with np.load(OUT/'fronts'/(e+'.npz'),allow_pickle=False) as file:
                    require(np.array_equal(f,file['rows']),'Front archive mismatch')
            for item in result['examples'][e]:
                p = groups[item['target']][e]
                s = p.evaluate_candidate(item['x'])
                row = np.array([TARGETS.index(item['target']),*item['full']])
                require(np.any((f[:,:4]==row).all(1)),'Missing archive example')
                require(s['feasibility']==item['feasibility'] and s['metrics']==item['metrics']
                        and item['problem']==p.id and item['id']==identity(p,row)
                        and s['feasibility']['feasible'] and item['experiment']==e,'Example mismatch')
    files = ['search_fronts.npz','optimization_results.json','optimization_result_schema.json',
             'experiment_registry.json','search_space_definition.json','search_budget_registry.json',
             'baseline_reproduction.json','matched_budget_comparison.json','reference_front_analysis.json',
             'grid_search_results.json','sobol_search_results.json','phase_9_3b_developer_contract.md',
             'search_summary.json','fronts/E8.npz','fronts/E9.npz','fronts/E10.npz']
    contract = dict(version='barmo-9.3a',classification=CLASS,scientific_eligible=False,checkpoint=PIN,
        config_sha256=digest(CONFIG),columns=['target_code','intensity','priority','effort',*COLUMNS,
        'balanced_recovery','design','supplemental_anchor'],targets=list(TARGETS),
        problem_ids={t:{e:p.id for e,p in g.items()} for t,g in groups.items()},
        files={k:digest(OUT/k) for k in files},archive='search_fronts.npz',reference=1.1,rank=1,
        seeds=[42,7,19,73,101],nominal_matched=[2560,16384],scores=result['scores'],
        unresolved_grid=[e for e,v in read('grid_convergence')['changes']['J12_0'].items() if not v['stable']],
        future_nsga_ii_executed=False)
    validate(Contract,contract,'phase_9_3b_interface_schema')
    save('phase_9_3b_handoff',contract)
    require(Contract.model_validate(read('phase_9_3b_handoff'))==Contract.model_validate(contract),'Contract replay')
    for name in ('report','search_methodology','mathematical_limitations','scientific_limitations',
                 'demonstration_guide','phase_9_3b_developer_contract'):
        require((OUT/(name+'.md')).stat().st_size>300,'Missing documentation')
    for file in OUT.glob('*.json'):
        json.loads(file.read_bytes(),parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
    perf = read('performance_metrics')
    perf.update(final_checks_s=perf_counter()-start,
        backup_start_through_acceptance_wall_s=time()-backup.stat().st_mtime+perf['backup_s'],
        wall_scope='From the verified backup start through contract checks including development and review, excluding final hashing.')
    save('performance_metrics',perf)
    ok = ('phase_9_3a_implementation_complete historical_integrity_preserved verified_local_backup_complete '
          'baseline_reproduced search_space_ready grid_search_ready sobol_search_ready feasibility_first_search_ready '
          'candidate_deduplication_ready pareto_filtering_ready independent_pareto_validation_passed '
          'matched_budget_comparison_complete mandatory_experiments_addressed deterministic_optimization_executed '
          'illustrative_pareto_front_available independent_solution_validation_passed search_stability_assessed '
          'resume_support_verified phase_9_3b_engineering_ready')
    disabled = ('nsga_ii_optimization_complete uncertainty_aware_optimization_complete topsis_ranking_complete '
        'scientific_process_model_validated environmental_impact_model_validated industrial_recommendation_ready '
        'continuous_global_optimality_proven full_optimization_complete')
    save('readiness',dict.fromkeys(ok.split(),True)|dict.fromkeys(disabled.split(),False))
    paths = [*ROOT.glob('scripts/*_phase_9_3a.py'),OLD/'artifact_fingerprints.json',
             ROOT/'scripts/phase8_paths.py',ROOT/'scripts/regression_phase_9_2.py',
             *[f for f in OUT.rglob('*') if f.is_file() and f.name!='artifact_fingerprints.json'
               and 'demos' not in f.relative_to(OUT).parts]]
    pins = fingerprints()|{f.relative_to(ROOT).as_posix():digest(f) for f in sorted(paths)}
    save('artifact_fingerprints',pins)
    for path,h in read('artifact_fingerprints').items():
        require(digest(ROOT/path)==h,'Integrity drift '+path)
    print('PASS',len(pins),'SHA-256 entries',len(ok.split()),'engineering flags',len(disabled.split()),
          'restrictions',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--operating-mode',default='SCIENTIFIC')
    parser.add_argument('--acknowledge-illustrative',action='store_true')
    parser.add_argument('--backup-manifest',type=Path,required=True)
    a = parser.parse_args()
    finish(a.operating_mode,a.acknowledge_illustrative,a.backup_manifest)
