"""Assemble measured diagnostics from verified immutable receipts."""
import csv
from collections import defaultdict
from run_uncertainty_simulation import *
from reclaim_ai.optimization.uncertainty94.simulation import stats, frequency


def save(name,data):
    write(OUT/(name+'.json'),data)


def export(name,rows):
    path = OUT/'summaries'/(name+'.csv')
    with path.open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def convergence(r,expanded):
    limits = r.config['convergence']
    rows,unresolved = [],[]
    for label,series in expanded.items():
        prior = {}
        consecutive = defaultdict(int)
        for n,s in series.items():
            m = s['metrics']
            entries = {k:(m[k]['mean'],m[k]['mcse'],'mean_relative') for k in
                ['operating_profit','tracked','Cu_recovered','Au_recovered','Ag_recovered']}
            entries['profit_gain'] = (m['profit_gain']['mean'],m['profit_gain']['mcse'],'gain_absolute_EUR')
            for k in ['p2.5','p5','p10']:
                entries[k] = (m['operating_profit'][k],None,'tail_relative')
            for k,item in s['events'].items():
                if k=='feasible' or k.startswith('pass_'):
                    p = item['frequency']
                    entries[k] = (p,(p*(1-p)/int(n))**.5,'frequency_absolute')
            for key,(v,se,rule) in entries.items():
                delta = None
                if key in prior:
                    delta = abs(v-prior[key])
                    if rule.endswith('relative'):
                        require(abs(prior[key])>1e-8,'Relative criterion undefined')
                        delta /= abs(prior[key])
                    consecutive[key] = consecutive[key]+1 if delta<=limits[rule] else 0
                rows.append(dict(candidate=label,draws=int(n),metric=key,value=v,mcse=se,
                    change=delta,criterion=rule,tolerance=limits[rule],consecutive=consecutive[key]))
                prior[key] = v
        unresolved += [label+' '+key for key in prior if consecutive[key]<limits['consecutive']]
    save('convergence_diagnostics',dict(criteria=limits,checkpoints=rows,unresolved=unresolved,
        interpretation='Descriptive nested stability. Not independent validation or a stopping guarantee.'))
    export('convergence',rows)
    print('Unresolved transitions',unresolved,flush=True)


def report(r,cs,a):
    guard(r)
    require(not (OUT/'artifact_fingerprints.json').exists(),'Sealed')
    a.demo,a.replay,a.output_dir = 'campaign',True,OUT
    start = clock()
    replay = campaign(r,a,cs,Store(r,OUT,replay=True))
    replay_seconds = clock()-start
    receipts = {p.stem:read(p) for p in (OUT/'checkpoints').glob('*.json')}
    def get(name):
        return receipts[name]['result']
    banks = {k:v['result'] for k,v in receipts.items() if k.startswith('bank_')}
    save('scenario_bank_manifest',banks)
    save('sampling_protocol',dict(config=r.config,variables=dict(r.dist),streams='PCG64 named SHA-256 substreams',
        scenario_identity='bank ID and zero-based row',diagnostic_seeds=[[94100,94131],[94200,94231]]))
    save('historical_distribution_audit',dict(inputs=dict(r.dist),phase83=read(HIST/'joint_replay_validation.json'),
         assumption_factors=read(ROOT/'reports/phase_9_1/assumption_sensitivity.json')['factors']))
    save('phase_8_3_reproduction',get('historical'))
    save('baseline_reproduction',dict(point=cs['A'].record(),historical=get('historical')['prefix']['200000']))
    v = get('validation')
    save('scalar_batch_equivalence',v)
    save('deterministic_equivalence',dict(maxima=v['deterministic'],tolerance=v['tolerance']))
    save('batch_partition_validation',dict(partitions=v['partitions'],reversed_equal=v['reversed_equal'],
                                          checksums=get('performance')['trials']))
    save('recovery_uncertainty_validation',dict(targets=v['neutral_targets'],exact_neutral=True,
        checks={k:x for k,x in v['max_absolute'].items() if k[:2] in METALS}))
    expanded = {k:get('expanded_'+k)['prefixes'][k] for k in 'ACDI'}
    convergence(r,expanded)
    small = {k:series['10000'] for k,series in expanded.items()} | get('remaining')['results']
    # Criterion E is the same physical decision as E2 with a separate unconstrained E1 affiliation.
    require(cs['D'].controls==cs['F'].controls and cs['D'].problem.spec.target==cs['F'].problem.spec.target
            and not cs['F'].problem.active and small['D']['events']['feasible']['frequency']==1,'Alias semantics')
    import copy
    small['F'] = copy.deepcopy(small['D'])
    small['F']['metrics'].pop('G_max_resource_burden')
    small['F']['events'].pop('pass_max_resource_burden')
    large = {k:s['100000'] for k,s in expanded.items()}
    save('candidate_simulation_statistics',dict(panel_10000=small,expanded_100000=large,alias='F uses D outcomes'))
    table,paired = [],[]
    for data in (small,large):
        for k,s in sorted(data.items()):
            m = s['metrics']
            row = dict(label=k,n=m['feed']['n'],point=cs[k].record()['metrics']['operating_profit'],
                **{x:m[x]['mean'] for x in ['operating_profit','expenditure','profit_per_kg','tracked',
                'Cu','Au','Ag','balanced_recovery','resource_burden']},lower=m['operating_profit']['p2.5'],
                upper=m['operating_profit']['p97.5'],feasible=s['events']['feasible']['frequency'],
                negative=s['events']['negative']['frequency'],ratio_of_means=s['ratio_of_means'])
            table.append(row)
            paired.append(dict(label=k,**m['profit_gain'],outperform=s['events']['outperform']['frequency']))
    export('candidate_simulation_statistics',table)
    export('paired_baseline_comparison',paired)
    with np.load(OUT/'summaries/expanded_C.npz',allow_pickle=False) as c, np.load(
            OUT/'summaries/remaining.npz',allow_pickle=False) as b:
        diff = c['C_operating_profit']-b['B_operating_profit']
    save('paired_baseline_comparison',dict(rows=paired,C_minus_B_10000=stats(diff),C_above_B=frequency(diff>0)))
    save('common_random_number_validation',get('crn'))
    with np.load(OUT/'scenarios/bank_historical.npz',allow_pickle=False) as z:
        draws = z['draws']
    save('feed_mass_validation',dict(historical=stats(draws[:,0]),positive=bool((draws[:,0]>0).all()),
                                    scaling_tests_g=[100,500,1000,2000]))
    save('composition_validation',dict(marginals={m:stats(draws[:,j+1]) for j,m in enumerate(METALS)},
        tracked_fraction=stats(draws[:,1:4].sum(1)),uncharacterized_g=stats(draws[:,0]*(1-draws[:,1:4].sum(1)))))
    items = [get('historical')['neutral']]
    for item in receipts.values():
        items.extend(item['result'].get('results',{}).values())
    errors = {k:max(max(abs(x['metrics'][k]['min']),abs(x['metrics'][k]['max'])) for x in items)
              for k in ('feed_error','metal_error','metal_relative','profit_error','gross_error','payable_error')}
    require(max(errors.values())<=1e-10 and all(x['events']['physical_valid']['frequency']==1 for x in items),
            'Physical or economic residual')
    save('numerical_precision_validation',dict(maxima=errors,scalar=max(v['max_absolute'].values()),tolerance=1e-10))
    save('physical_balance_validation',dict(maxima=errors,failures=0,summary_rows=sum(x['metrics']['feed']['n'] for x in items),
         tracked=get('historical')['neutral']['metrics']['tracked']))
    save('economic_uncertainty_validation',dict(errors=errors,normalization_gaps={k:x['normalization_gap'] for k,x in large.items()},
         original_costs=dict(r.costs),prices=r.p._prices,payable=r.p._pay))
    save('objective_uncertainty_validation',{k:dict(balanced=s['metrics']['balanced_recovery'],
        geometric_of_means=float(np.cbrt(np.prod([s['metrics'][m]['mean'] for m in METALS]))),
        burden=s['metrics']['resource_burden']) for k,s in small.items()})
    save('constraint_uncertainty_validation',{k:dict(events=x['events'],cv=x['metrics']['CV'],
        signed={key:v for key,v in x['metrics'].items() if key.startswith('G_')}) for k,x in (small|large).items()})
    variants = [v['result'] for k,v in receipts.items() if k.startswith('variant_')]
    require(len(variants)==50 and len({v['bank'] for v in variants})==1,'Sensitivity bank mismatch')
    nominal = get('variant_nominal_0')['results']
    by_cost,by_coefficient = [],[]
    for item in variants:
        for k,x in item['results'].items():
            m = x['metrics']
            base = nominal[k]['metrics']
            row = dict(profile=item['profile'],weight=item['weight'],label=k,n=item['n'],
                mean_profit=m['operating_profit']['mean'],gain=m['profit_gain']['mean'],
                reversed=bool(m['profit_gain']['mean']*base['profit_gain']['mean']<0),
                feasible=x['events']['feasible']['frequency'])
            for key in ['operating_profit','expenditure','Cu','Au','Ag','balanced_recovery','resource_burden']:
                row['change_'+key] = m[key]['mean']-base[key]['mean']
            for key in m:
                if key.startswith('G_'):
                    row['slack_'+key[2:]] = -m[key]['mean']
                    row['slack_change_'+key[2:]] = base[key]['mean']-m[key]['mean']
            if item['profile']=='nominal':
                by_cost.append(row)
            if not item['weight']:
                by_coefficient.append(row)
    for name,rows in [('alternative_cost',by_cost),('coefficient_sensitivity',by_coefficient)]:
        save(name+'_results',rows)
        export(name,rows)
    factor = r.costs['processing']*r.p._k['cost_r']
    differences = []
    for row in by_cost:
        c = cs[row['label']]
        effort = c.controls[2]
        expected = factor*row['weight']*effort*(1-effort)*nominal[c.label]['metrics']['feed']['mean']/1000
        differences += [abs(row['change_expenditure']-expected),abs(row['change_operating_profit']+expected)]
    require(max(differences)<1e-10,'Cost identity')
    save('alternative_cost_validation',dict(k=factor,max_error=max(differences),maximum_per_kg=factor/4,
        derivative_at_zero={str(w):factor*w for w in r.config['weights']},reversals=[x for x in by_cost if x['reversed']]))
    save('random_stream_validation',dict(ids={k:v['meta']['id'] for k,v in banks.items()},
        unique_contents=len(set(v['meta']['content'] for v in banks.values())),tests=['test_streams','test_historical_prefix'],
        historical_prefixes=get('historical')['hashes']))
    save('reproducibility_validation',dict(replay=replay,seconds=replay_seconds,receipts=len(receipts),
         interrupted_fixture='test_resume',comparison='exact summary and arrays'))
    tests=read(OUT/'regression_results.json')
    require('test_resume' in tests['cases'] and tests['exit_code']==0,'Resume test')
    save('resume_validation',dict(fixture='test_resume',stage_reuse=True,changed_input_rejected=True,
         missing_and_corrupt_rejected=True,production_replay_seconds=replay_seconds))
    save('statistical_validation',dict(quantiles='linear',variance='ddof=1',fixture='test_statistics',
         zero_events_upper95={str(n):1-.05**(1/n) for n in (4096,10000,100000,200000)},
         mean_intervals='normal approximation, simulation precision only'))
    save('assumption_register',dict(historical=PIN,stochastic=list(r.dist),sensitivity=list(profiles(r)),
        dependence='Independent named inputs, paired candidate realizations',calibrated=False,
        unavailable=['industrial impacts','distribution over coefficients','live prices']))
    trials = get('performance')['trials']
    export('performance',trials)
    save('memory_scaling_analysis',trials)
    best = max((v for v in trials if v['candidates']==128),key=lambda v:v['per_second'])
    projection = []
    for size,n in [(1000,10000),(1000,25000),(10,200000)]:
        cb = min(size,best['cb'])
        while estimated_mib(cb,best['sb'],n,75)>1024:
            cb //= 2
        projection.append(dict(candidates=size,n=n,cb=cb,sb=best['sb'],estimated_mib=estimated_mib(cb,best['sb'],n,75),
            kernel_seconds=n*size/best['per_second'],with_statistics_seconds=n*size/get('remaining')['per_second']))
    save('phase_9_4b_workload_projection',dict(trial=best,projections=projection,executed=False))
    times = defaultdict(float)
    for v in receipts.values():
        for k,t in v['result'].get('timings',{}).items():
            times[k]+=t
    stages = {k:v['seconds'] for k,v in receipts.items()}
    save('performance_metrics',dict(stages=stages,components=dict(times),trial=best,
        sensitivity_seconds=sum(v for k,v in stages.items() if k.startswith('variant_')),
        regression=tests['seconds'],replay=replay_seconds,peak_MiB=max(v['peak'] for v in trials),
        serialization=read(OUT/'campaign_timings.json'),authentication=read(OUT/'historical_dependency_audit.json')['seconds94'],
        profile_evaluations=get('performance')['evaluations'],unique_saved_draws=sum(v['meta']['n'] for v in banks.values()),
        diagnostic_draws=get('crn')['unique_draws'],accepted_evaluations=sum(v['result'].get('evaluations',0)
            for v in receipts.values())+v94_count(receipts),
        storage={sub:sum(f.stat().st_size for f in (OUT/sub).glob('*')) for sub in ['scenarios','summaries','checkpoints']}))
    print('Summary validation passed',errors,flush=True)


def v94_count(receipts):
    return receipts['validation']['result']['total_evaluations']+receipts['historical']['result']['rows']


if __name__=='__main__':
    a = parser().parse_args()
    print('Validating campaign receipts',flush=True)
    r = Review(a.operating_mode,a.acknowledge_illustrative)
    t = clock()
    cs = panel(r)
    initialization = clock()-t
    report(r,cs,a)
    save('report_runtime',dict(candidate_initialization=initialization,total_seconds=clock()-t))

