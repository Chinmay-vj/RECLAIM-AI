"""Assemble the fixed sample and diagnostic evidence without new outcomes."""
import csv
from .diagnostics import *


def get(name):
    return load(OUT/(name+'.json'))


def export(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for v in rows for k in v)))
        w.writeheader()
        w.writerows({k:json.dumps(x,default=default) if isinstance(x,(dict,list)) or x is None else x for k,x in v.items()} for v in rows)


def receipts(r,p):
    cs = candidates(r,p)
    blocks = {}
    for name,prefix in [('primary','main_'),('extension','extra_')]:
        if name=='extension' and not get('primary_run')['expanded']:
            continue
        meta = checkpoint(CP/(name+'.json'),sign(name))
        raw = unpack(CP/(name+'.npz'),meta['hash'])['draws']
        b = Bank(r,p['primary'],p['seed'],_saved=raw)
        require(meta['meta']==b.meta and all(sha256(raw[:int(n)].tobytes()).hexdigest()==h
            for n,h in meta['prefixes'].items()),'Scenario identity')
        blocks[name] = {a:checkpoint(CP/(prefix+a+'.json'),sign(prefix+a,c.label,b.meta['id'])) for a,c in cs.items()}
        if name=='primary':
            data = data_for(r,p,b,cs)
    models = {f.stem[12:]:checkpoint(f,diagkey(f.stem[12:])) for f in sorted(CP.glob('sensitivity_*.json'))}
    require(len(models)==50,'Sensitivity inventory')
    boot = checkpoint(CP/'bootstrap.json',diagkey('bootstrap'))
    return blocks,data,models,boot


def eligibility(v):
    out = dict(unrestricted=True,baseline_resource=bool(v['baseline_burden_slack']>=-1e-10))
    for t in LEVELS:
        for mode in ('empirical','point','family'):
            state = v['joint']['classification'][str(t)][mode] if v['gold'] else None
            out[mode+'_'+str(t)] = state if mode=='empirical' or state is None else state=='pass'
    return out


def compare(p,data,boot):
    result = {}
    primary = p['pairs']
    for a,b,m in primary+p['exploratory']:
        key = 'feasible' if m=='joint' else 'operating_profit'
        n = len(primary) if [a,b,m] in primary else 1
        result[f'{a}-{b}-{m}'] = paired(data[a][key],data[b][key],m,n,p['practical']['probability' if m=='joint' else 'EUR'])
    for k,y in zip(result,holm([v['p'] for v in list(result.values())[:len(primary)]])):
        result[k]['holm'] = y
    vals = np.array(boot['values']).T
    require(vals.shape==(7,1000),'Bootstrap count')
    def desc(x):
        return dict(se=x.std(ddof=1),ci=np.percentile(x,[2.5,97.5]),positive=(x>0).mean())
    draws = dict(zip(p['bootstrap'],vals))
    for a,b,m in primary+p['exploratory']:
        if m=='tail':
            result[f'{a}-{b}-{m}']['paired_bootstrap'] = desc(draws[a]-draws[b])
    return result,{k:desc(v) for k,v in draws.items()}


def previous(p):
    old = {}
    reverse = {v:k for k,v in p['ids'].items()}
    for f in (B/'refinement').glob('*.json'):
        high = load(f)['state']['high']
        with np.load(f.with_suffix('.npz'),allow_pickle=False) as z:
            for k in set(high)&reverse.keys():
                v = high[k]
                s = v['s']
                x = z[k]
                ref = p['candidates'][k]
                require(v['t']==ref['target'] and v['x']==ref['controls'] and v['deterministic']['id']==ref['record']
                    and abs(x.mean()-s['profit'])<1e-10 and abs(cvar(x)-s['tail'])<1e-10,'Old identity')
                old[reverse[k]] = dict(point=v['deterministic']['metrics'],mean=s['profit'],tail=s['tail'],
                  se=s['sd']/np.sqrt(len(x)),tail_se=influence(x,.05).std(ddof=1)/np.sqrt(len(x)),
                  joint=s['chance']['p'] if v['t']=='GOLD' else None,balanced=s['balanced'],Au=s['Au'],tracked=s['tracked'])
    require(len(old)==19,'Missing optimization summaries')
    return old


def published_models(models):
    clean = json.loads(json.dumps(models))
    for model in clean.values():
        for row in model['rows'].values():
            if 'chance' in row:
                row['chance'].pop('mean',None)
    return clean


def assemble(r,p):
    start = clock()
    blocks,data,models,boot = receipts(r,p)
    main = blocks['primary']
    new = blocks.get('extension',main)
    old = previous(p)
    v = {a:z['rows'][-1] for a,z in main.items()}
    pairs,bootstrap_stats = compare(p,data,boot)
    save(OUT/'paired_comparisons.json',pairs)
    save(OUT/'bootstrap_analysis.json',dict(results=bootstrap_stats,seconds=boot['seconds'],pilot=boot['pilot_seconds'],
        replicates=len(boot['values']),seed=p['bootstrap_seed']))
    masks = {k:eligibility(x) for k,x in v.items()}
    save(OUT/'candidate_eligibility.json',masks)
    save(OUT/'validation_results.json',v)
    save(OUT/'convergence_analysis.json',{name:{a:z['precision'] for a,z in states.items()} for name,states in blocks.items()})
    save(OUT/'scenario_manifest.json',{k:load(CP/(k+'.json'))['state'] for k in blocks})
    save(OUT/'joint_reliability.json',{k:dict(joint=x['joint'],marginals=x['marginals']) for k,x in v.items() if x['gold']})
    save(OUT/'constraint_bottlenecks.json',{k:z['failure'] for k,z in main.items() if z['failure']})
    export('constraint_failure_patterns',[dict(label=k,bits_cost_profit_burden_Cu=format(i,'04b')[::-1],count=n,
             frequency=n/p['primary']) for k,z in main.items() if z['failure'] for i,n in enumerate(z['failure']['counts'])])
    export('checkpoint_metrics',[dict(label=a,n=x['n'],**{k:y['value'] for k,t in z['precision'].items()
        for y in t['steps'] if y['n']==x['n']}) for a,z in new.items() for x in z['rows']])
    save(OUT/'candidate_i_analysis.json',dict(historical={'9.4A':[.50024,.43936],'9.4B':[.50344,.44396]},
         independent=new['I']['precision'],historical_convergence=False))
    save(OUT/'numerical_residuals.json',{k:max(x['errors'][k] for z in blocks.values() for x in z.values())
         for k in main['A']['errors']})
    save(OUT/'sensitivity.json',published_models(models))
    matrix,historical = [],[]
    for a,k in p['ids'].items():
        ref,x,o = p['candidates'][k],v[a],old[a]
        m,t = x['metrics'],x['risk']['0.05']
        avg = m['operating_profit']
        joint = x.get('joint')
        comp = dict(label=a,id=k,point=o['point']['operating_profit'],optimization=o['mean'],validation=avg['mean'],
            opt_tail=o['tail'],validation_tail=t['value'],opt_joint=o['joint'],validation_joint=joint['p'] if joint else None,
            point_balanced=o['point']['balanced_recovery'],opt_balanced=o['balanced'],validation_balanced=m['balanced_recovery']['mean'],
            old_se=o['se'],new_se=avg['se'],old_tail_se=o['tail_se'],new_tail_se=t['se'])
        for name,diff in [('profit',independent(avg['mean'],o['mean'],avg['se'],o['se'])),
            ('tail',independent(t['value'],o['tail'],t['se'],o['tail_se'])),
            ('joint',independent(joint['p'],o['joint'],joint['se'],np.sqrt(o['joint']*(1-o['joint'])/25000)) if joint else {})]:
            comp.update({name+'_'+q:y for q,y in diff.items()})
        historical.append(comp)
        matrix.append(dict(label=a,id=k,**ref,**{k:y['mean'] for k,y in m.items()},
            profit_se=avg['se'],profit_ci=avg['ci'],ratio=x['ratio'],negative=x['negative']['p'],
            cvar01=x['risk']['0.01']['value'],cvar05=t['value'],cvar10=x['risk']['0.1']['value'],tail_se=t['se'],
            joint=joint['p'] if joint else None,point_bounds=joint['one'] if joint else None,
            simultaneous=joint['simultaneous'] if joint else None,eligibility=masks[a],
            unresolved=failures({a:main[a]['precision']}),sensitivity_95=[name for name,z in models.items() if a in z['changed']['0.95']],
            limitations='Illustrative only. Exclude unresolved required metrics. GOLD only for E10.'))
    export('historical_comparison',historical)
    export('decision_evidence_matrix',matrix)
    save(OUT/'evidence.json',matrix)
    def order_changes(u,w):
        return [[a,b] for i,a in enumerate(u) for b in list(u)[i+1:] if (u[a]-u[b])*(w[a]-w[b])<0]
    save(OUT/'ranking_stability.json',{name:order_changes({x['label']:x[u] for x in historical},{x['label']:x[w] for x in historical})
       for name,u,w in [('mean','optimization','validation'),('tail','opt_tail','validation_tail'),('deterministic','point','validation')]})
    save(OUT/'historical_authentication.json',dict(prior=PIN_B,release_entries=len(load(B/'artifact_fingerprints.json')),
        verified_ids=p['ids'],old=old,upstream=load(B/'plan.json')['historical']))
    primary,diag = get('primary_run'),get('diagnostic_run')
    save(OUT/'performance.json',dict(primary=primary,diagnostics=diag,assembly_seconds=clock()-start,
        primary_logical=len(main)*sum(p['checkpoints']),primary_unique=len(main)*p['primary'],
        profiles=len(models)*len(main)*p['primary'],additional_physical=diag['physical']*len(main)*p['primary'],
        bootstrap_indices=p['replicates']*p['primary'],memory=memory()))
    progress(6,'Evidence complete',19,19,start)


if __name__=='__main__':
    raise SystemExit('Use scripts/assemble_phase_9_4c.py')

