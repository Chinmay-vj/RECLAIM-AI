"""Build tables from signed run receipts. Seal only after all release checks pass."""
import csv
import time
import jsonschema
import subprocess
from run_evolutionary_optimization import *
from study93b import load_arrays, identity


def get(key):
    return read(OUT/(key+'.json'))


def save(key,data):
    write(OUT/(key+'.json'),data)


def table(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(vals):
    a = np.array(vals)
    return dict(n=len(vals),mean=float(a.mean()),median=float(np.median(a)),
        sd=float(a.std(ddof=1)) if len(a)>1 else None,min=float(a.min()),max=float(a.max()),
        iqr=float(np.diff(np.quantile(a,[.25,.75]))[0]),values=vals)


def aggregate(groups):
    records = get('matched_budget_comparison')
    bias = get('reference_front_bias_analysis')
    archive = read(OLD/'phase_9_3b_handoff.json')
    histories = {}
    registry = {}
    timings = defaultdict(float)
    runs = {}
    search_peak = 0.
    replay_seconds = 0.
    start = clock()
    for n,e,m,seed,key in jobs():
        r = records[key]
        require(r['sha256']==digest(OUT/'fronts'/(key+'.npz')),'Front drift')
        if m!='NSGA':
            continue
        ps = select(groups,e)
        snapshots = []
        for p in ps:
            name = f'{e}_{n}_{seed}_{p.spec.target}'
            path = OUT/'checkpoints'/(name+'.npz')
            before = clock()
            rec,data = evolution(p,e,n,n,seed,path,replay=True)
            replay_seconds += clock()-before
            registry[name] = rec['signature']['config']
            runs[name] = rec['history'][-1]
            search_peak = max(search_peak,rec['peak_MiB'])
            for k,v in rec['timings'].items():
                timings[k] += v
            snapshots.append(data['normalized'].copy())
            snapshots[-1][~data['feasible']] = np.nan
            pop = {k:v[data['ids']] for k,v in data.items() if k in
                   ('rows','F','original','normalized','CV','G','feasible')}
            pack(OUT/'populations'/(name+'.npz'),dict(pop,rank=data['rank'],crowding=data['crowding']))
            write(OUT/'histories'/(name+'.json'),rec['history'])
        target = archive['scores'][e]['hv']*.9995
        snapshots_hv = {}
        for g in [1,*range(32,n+1,32)]:
            z = np.vstack([block[:g*n] for block in snapshots])
            snapshots_hv[g*n] = hypervolume(z[np.isfinite(z).all(1)])
        require(abs(snapshots_hv[n*n]-r['generated']['hv'])<=1e-10,'Replay HV mismatch')
        histories[key] = dict(generated_only_hv=snapshots_hv,threshold=target,
            first_observed_per_target=next((k for k,v in snapshots_hv.items() if v>=target),None))
    require(len(runs)==90 and sum(v['generated'] for v in runs.values())==921600,'Run totals')
    save('reproducibility_analysis',dict(verified_runs=len(runs),replay_and_export_seconds=clock()-start,
        seconds_checkpoint_replay=replay_seconds,final_merged_hv_checked=len(histories),
        description='Checkpoint replay excludes exports. Exports and convergence checks are nested in release build.'))
    save('generation_history_summary',runs)
    save('seed_registry',dict(generator='NumPy PCG64',runs=registry,
            sobol={k:v['streams'] for k,v in records.items() if v['method']=='Sobol'}))
    save('algorithm_configuration',dict(standard=get('standard')['counts'],extended=get('extended')['counts'],
        example=next(iter(records.values()))['signature'],ref=1.1,seeds=SEEDS,interval=32))
    save('experiment_registry',{k:{e:p.metadata() for e,p in g.items()} for k,g in groups.items()})
    save('evolutionary_search_results',dict(classification=archive['classification'],scientific_eligible=False,
        standard=get('standard')['runs'],extended=get('extended')['runs']))
    save('convergence_analysis',histories)
    save('candidate_accounting',{k:{i:v[i] for i in ('nominal','actual','unique','unique_outcomes',
        'anchors','anchor_duplicates','duplicates','cache_hits','regeneration','physical_failures')} |
        dict(initial=v['n']*(1 if v['e']=='E10' else 4) if v['method']=='NSGA' else 0,
             offspring=(v['n']-1)*v['n']*(1 if v['e']=='E10' else 4) if v['method']=='NSGA' else 0)
        for k,v in records.items()})
    save('final_population_summary',{k:v['final'] for k,v in records.items() if v['method']=='NSGA'})
    save('external_archive_summary',{k:dict(anchored=v['anchored'],generated=v['generated']) for k,v in records.items()})
    save('feasibility_analysis',{k:dict(fraction=v['feasible_fraction'],physical_failures=v['physical_failures']) for k,v in records.items()})
    save('baseline_improvement_analysis',{k:v['improvements'] for k,v in records.items()})
    save('diversity_analysis',{k:dict(spacing=v['spacing_mean'],sd=v['spacing_sd'],igd=bias[k],
        ranges=(np.subtract(v['anchored']['maximum'],v['anchored']['minimum'])/
        np.subtract(archive['scores'][v['e']]['maximum'],archive['scores'][v['e']]['minimum'])).tolist())
        for k,v in records.items()})
    rows,summary = [],{}
    for key,v in records.items():
        q = v['anchored']
        row = {k:v[k] for k in ('e','n','method','seed','nominal','actual','unique','duplicates',
               'anchors','feasible_fraction','total_seconds','peak_MiB','per_second','spacing_mean')}
        row.update(hv=q['hv'],raw_hv=v['generated']['hv'],population_hv=v['final']['hv'],
            historical_gap=archive['scores'][v['e']]['hv']-q['hv'],front=q['size'],profit=q['maximum'][0],
            burden=q['minimum'][-1],recovery=q['maximum'][1] if v['e']!='E8' else None,
            igd=bias[key]['original'],pooled_igd=bias[key]['pooled'],holdout_igd=bias[key].get('holdout'))
        rows.append(row)
        summary.setdefault(key.rsplit('_',1)[0],[]).append(row)
    table('algorithm_comparison',rows)
    table('seed_results',[row for row in rows if row['seed']])
    save('hypervolume_analysis',rows)
    metrics = ['hv','raw_hv','igd','feasible_fraction','total_seconds','front','spacing_mean','profit','burden','pooled_igd']
    analysis = {k:{metric:stats([v[metric] for v in group]) for metric in metrics}
                for k,group in summary.items()}
    save('preliminary_statistical_analysis',analysis)
    table('principal_results',[dict(design=k,replicates=len(summary[k]),nominal=summary[k][0]['nominal'],
          **{metric:v['mean'] for metric,v in terms.items()}) for k,terms in analysis.items()])
    validation = get('independent_solution_validation')
    save('numerical_precision_validation',dict(tolerance=1e-10,errors=validation['errors'],
        checkpoint_error=validation['checkpoint_error'],scalar=validation['scalar_count']))
    reg = get('regression_results')
    require(reg['historical']==471 and reg['new']>=18 and reg['exit_code']==0 and
            not any(reg[k] for k in ['error','failure','skipped']),'Regression incomplete')
    for path,h in reg['sources'].items():
        require(digest(ROOT/path)==h,'Tested source changed '+path)
    for key,patterns in dict(evolutionary_operator=['variation','scalar_operator','tournament'],
        constrained_domination=['oracle_survival','equivalent','physical_failure'],
        non_dominated_sorting=['oracle_survival','benchmarks'],crowding_distance=['crowding','oracle_survival'],
        resume=['resume','source_and_receipt']).items():
        cases = [name for name in reg['cases'] if any(term in name for term in patterns)]
        require(cases,'Missing tests')
        save(key+'_validation',dict(passed=cases,source='tests/test_evolution93.py',receipt='regression_results.json'))
    timing = dict(search_peak_MiB=search_peak,validation_peak_MiB=validation['peak_MiB'],
        validation_seconds=validation['overall_seconds'],nsga_nested=timings,
        nsga_evaluations_per_second=921600/timings['evaluation'],standard_seconds=get('standard')['seconds'],
        extended_seconds=get('extended')['seconds'],screen_seconds=get('uncertainty_candidate_registry')['seconds'],
        regression_seconds=reg['seconds'],render_seconds=get('figure_runtime')['seconds'],
        authentication_seconds=get('historical_dependency_audit')['total_seconds'],
        baseline_seconds=get('baseline_reproduction')['seconds'],refinement_seconds={
        k:v['seconds'] for k,v in dict(get('pareto_refinement_results'),E5=get('copper_refinement_results')).items()},
        methods={m:sum(v['total_seconds'] for v in records.values() if v['method']==m)
                 for m in ('Grid','Grid25','Grid26','Sobol','NSGA')})
    save('performance_metrics',timing)
    return rows,analysis

def contracts(groups):
    h = read(OLD/'phase_9_3b_handoff.json')
    cu = get('copper_refinement_results')
    multi = get('pareto_refinement_results')
    save('convergence_reassessment',dict(threshold=.0001,local_only=True,
        historical_unresolved=h['unresolved_grid'],stable={k:v['stable'] for k,v in dict(multi,E5=cu).items()}))
    registry = {}
    for file in sorted((OUT/'screening').glob('*.npz')):
        e = file.stem.split('_')[0] if file.stem!='challengers' else 'E9'
        data = load_arrays(file)
        rows = data['rows']
        if 'indices' in data:
            source = OLD/'search_fronts.npz' if e=='E8' else OUT/'fronts'/f'refined_{e}.npz'
            with np.load(source,allow_pickle=False) as z:
                require(np.array_equal(rows,z['E8' if e=='E8' else 'rows'][data['indices']]),'Screen mismatch')
        registry[file.stem] = [identity(groups[TARGETS[int(row[0])]][e],row) for row in rows]
    save('screening/identifiers',registry)
    handoff = dict(classification=h['classification'],scientific_eligible=False,prior_manifest=PIN,
        assumptions={f.name:digest(f) for f in sorted((ROOT/'configs').glob('phase_9_[123]*demo.json'))},
        evidence=h['checkpoint'],mass_g=1000,columns=h['columns'],targets=list(TARGETS),
        problem_ids=h['problem_ids'],historical=h['scores'],baseline=get('baseline_reproduction')['reference']['metrics'],
        studies='experiment_registry.json',archives='fronts',screening='screening/identifiers.json',
        full_historical='reports/phase_9_3a/search_fronts.npz',refinement=multi,copper=cu['best'],
        comparison='algorithm_comparison.csv',challengers=get('uncertainty_candidate_registry'),
        proposed_pilot_draws=[2048,8192,32768],uncertainty_executed=False)
    for key,value in [('phase_9_4_interface',handoff),('evolutionary_result',get('evolutionary_search_results'))]:
        types = {dict:'object',list:'array',str:'string',int:'integer',bool:'boolean',float:'number'}
        schema = dict(type='object',required=list(value),additionalProperties=False,
                      properties={k:dict(type=types[type(v)]) for k,v in value.items()})
        schema['properties']['classification'] = dict(const='ILLUSTRATIVE_SYNTHETIC_RESPONSE')
        schema['properties']['scientific_eligible'] = dict(const=False)
        if key=='evolutionary_result':
            for part in ['standard','extended']:
                schema['properties'][part].update(minProperties=45,maxProperties=45,
                    additionalProperties=dict(type='object',required=['summary','spec','population','external',
                        'baseline','seed','algorithm','status'],properties=dict(algorithm=dict(const='NSGA-II'),
                        summary=dict(type='object',required=['generated','feasible','best','external_hv','population_hv']))))
        else:
            schema['properties'].update(mass_g=dict(const=1000),uncertainty_executed=dict(const=False),
                columns=dict(const=h['columns']),prior_manifest=dict(const=PIN))
        jsonschema.validate(value,schema)
        save(key+'_schema',schema)
    save('phase_9_4_handoff',handoff)


def seal():
    print('Checking release gates',flush=True)
    validation = get('independent_solution_validation')
    require(validation['checkpoint_rows']==921600 and max(validation['errors'].values())<=1e-10
            and validation['checkpoint_error']<=1e-10 and len(validation['certificates'])==74,'Validation')
    require(get('historical_dependency_audit')['phase93a']==349 and get('backup_verification')['entries']==622
            and len(get('backup_verification')['original_and_backup'])==8,'Dependencies')
    require(len(get('analytical_benchmark_results'))==5 and len(get('candidate_screening_analysis'))==12
            and all(v['mandatory'] for v in get('candidate_screening_analysis').values()),'Study missing')
    require(len(get('matched_budget_comparison'))==72 and len(get('seed_registry')['runs'])==90,'Design')
    for ext in ['svg','png']:
        require(len(list((OUT/'figures').glob('*.'+ext)))==15,'Figures')
    require((OUT/'preview.png').exists(),'Preview')
    for name in ['report','algorithm_formulation','refinement_methodology','mathematical_limitations',
                 'scientific_limitations','demonstration_guide','phase_9_4_developer_contract']:
        require((OUT/(name+'.md')).stat().st_size>200,'Missing '+name)
    flags = dict.fromkeys(('phase_9_3b_implementation_complete historical_integrity_preserved existing_backup_verified '
        'baseline_reproduced nsga2_implementation_complete evolutionary_operators_verified constrained_domination_verified '
        'non_dominated_sorting_verified crowding_distance_verified environmental_selection_verified '
        'analytical_benchmarks_completed targeted_refinement_completed multi_seed_campaign_complete '
        'matched_budget_comparison_complete external_archive_verified independent_solution_validation_passed '
        'candidate_screening_complete reproducibility_verified resume_support_verified phase_9_3_engineering_complete '
        'phase_9_4_engineering_ready').split(),True)
    flags.update(dict.fromkeys(('robust_optimization_complete uncertainty_aware_optimization_complete topsis_ranking_complete '
        'scientific_process_model_validated environmental_impact_model_validated industrial_recommendation_ready '
        'continuous_global_optimality_proven full_optimization_complete').split(),False))
    stable = get('convergence_reassessment')['stable']
    flags.update(copper_local_stability_established=stable['E5'],e9_archive_stability_established=stable['E9'],
        e10_archive_stability_established=stable['E10'])
    save('readiness',flags)
    timing = get('performance_metrics')
    timing.update(observed_acceptance_window_seconds=time.time()-min(f.stat().st_ctime for f in
                  (OUT/'checkpoints').glob('*.npz')),window='Windows first surviving checkpoint creation through pre-seal, including development and idle time')
    save('performance_metrics',timing)
    paths = [*sorted((ROOT/'src/reclaim_ai/optimization/evolution93').glob('*.py')),
        ROOT/'tests/test_evolution93.py',*[ROOT/'scripts'/name for name in ('study93b.py','run_evolutionary_optimization.py',
        'plot_phase_9_3b.py','regression_phase_9_3b.py','finalize_phase_9_3b.py')],
        *sorted(f for f in OUT.rglob('*') if f.is_file() and f.name!='artifact_fingerprints.json')]
    save('artifact_fingerprints',{p.relative_to(ROOT).as_posix():digest(p) for p in paths})


if __name__=='__main__':
    cli = parser()
    cli.add_argument('--seal',action='store_true')
    cli.add_argument('--verify',action='store_true')
    a = cli.parse_args()
    print('Authenticating release',flush=True)
    _,groups,_ = setup(a.operating_mode,a.acknowledge_illustrative)
    if not a.verify:
        require(not (OUT/'artifact_fingerprints.json').exists(),'Sealed release')
        aggregate(groups)
        contracts(groups)
        if a.seal:
            seal()
    if a.seal or a.verify:
        pins = get('artifact_fingerprints')
        for name,h in pins.items():
            require(digest(ROOT/name)==h,'Drift '+name)
        print('Verified SHA-256',len(pins),flush=True)

