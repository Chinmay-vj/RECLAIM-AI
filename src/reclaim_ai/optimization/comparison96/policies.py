"""Conditional evaluation of fixed, unique decisions."""
from .analysis import *
from scipy.stats import beta
fields=['operating_profit','cvar05','balanced_recovery','resource_burden','expenditure','Cu','Au','Ag','joint']
def difference(a,b):
    return {k:None if a[k] is None or b[k] is None else a[k]-b[k] for k in fields}
def physical(rows,bank):
    require(bank==cfg['bank'] and len(rows)==len({x['id'] for x in rows})==19,'physical population')
    for x in rows:
        require((x['joint'] is None)==(x['target']!='GOLD'),'applicability')
    return {x['label']:x for x in rows}
def policies():
    rows=data('4c','evidence')
    pop=physical(rows,data('4c','scenario_manifest')['primary']['meta']['id'])
    hist={r['id']:r for r in csvrows(file('4c','historical_comparison.csv'))}
    candidates=data('4a','phase_9_4b_handoff')['candidates']
    boot=data('4c','bootstrap_analysis')['results']
    for x in rows:
        l=x['label']
        x.update(zip(['intensity','priority','reprocessing'],x['controls']))
        x.update(source=candidates[l]['origin'] if l in candidates else '9.4B robust selection '+str(x['roles']),bank=cfg['bank'],profit_sd_eur_batch=x['profit_se']*np.sqrt(200000),baseline_delta=difference(x,pop['A']),historical_comparison=hist[x['id']],bootstrap=boot.get(l))
    table('representative_policy_matrix',rows)
    pairs=data('4c','paired_comparisons')
    out=[]
    for a,b in product(pop,pop):
        if a==b:continue
        d=difference(pop[a],pop[b])
        out.append(dict(left=a,reference=b,scope='unrestricted',**d,relative={k:relative(v,pop[b][k]) if v is not None else None for k,v in d.items()},paired={k:v for k,v in pairs.items() if k.startswith(a+'-'+b+'-')}))
    table('deterministic_robust_comparison',out)
def cp(k,n,alpha):
    require(0<=k<=n and n>0,'counts')
    return [beta.ppf(alpha,k,n-k+1) if k else 0,beta.isf(alpha,k+1,n-k) if k<n else 1]
def scope(rows,s):
    ids=[x['label'] for x in rows if x['eligibility'][s] is True]
    return dict(scope=s,members=ids,count=len(ids),status='ELIGIBLE_SET' if ids else 'NO_ELIGIBLE_ALTERNATIVE',excluded=[x['label'] for x in rows if x['eligibility'][s] is False],unavailable=[x['label'] for x in rows if x['eligibility'][s] is None])
def sensitivity():
    rows=data('4c','evidence')
    scopes=[scope(rows,k) for k in rows[0]['eligibility']]
    require([s['count'] for s in scopes]==[19,5,8,7,4]+[0]*6 and scopes[4]['members']==['B','R1','HR','P90'],'masks')
    joint=data('4c','joint_reliability')
    patterns=csvrows(file('4c','constraint_failure_patterns.csv'))
    failures=[];errors=[]
    for x in rows:
        l=x['label']
        require(x['eligibility']['baseline_resource']==(x['resource_burden']<=100+1e-10),'resource')
        if l not in joint:continue
        q=joint[l]['joint'];k=q['k'];n=q['n']
        require(n==200000 and k/n==x['joint'],'joint')
        for method,alpha,key in [('point',.05,'one'),('family',.025/len(joint),'simultaneous')]:
            bounds=cp(k,n,alpha)
            errors.extend(abs(np.subtract(bounds,q[key])))
            for level,cl in q['classification'].items():
                require(x['eligibility'][method+'_'+level]==(bounds[0]>=float(level)) and cl['empirical']==(k/n>=float(level))==x['eligibility']['empirical_'+level],'mask')
        pats={r['bits_cost_profit_burden_Cu']:int(r['count']) for r in patterns if r['label']==l}
        require(sum(pats.values())==n and pats['0000']==k,'patterns')
        failures.append(dict(label=l,joint=k/n,exclusive=[pats[b]/n for b in ['1000','0100','0010','0001']],overlap=sum(v for b,v in pats.items() if b.count('1')>1)/n,patterns=pats,marginals=joint[l]['marginals'],classes=q['classification']))
    require(max(errors)<1e-10,'CP')
    table('failure_attribution',failures)
    table('reliability_scope_analysis',scopes)
    c=data('4c','convergence_analysis')
    traj=[]
    for role,collection in c.items():
        for l,series in collection.items():
            for k,v in series.items():
                for step in v['steps']:
                    if role=='primary' or step['n']==400000:
                        traj.append(dict(role=role,label=l,metric=k,final_pass=v['passed'],**step))
    require(len(traj)==260,'prefixes')
    table('scenario_count_sensitivity',traj)
    sens=data('4c','sensitivity');nom=sens['nominal']['rows']
    summary={}
    for name in ['coefficient','cost_model']:
        out=[]
        for spec,v in sens.items():
            if spec!='nominal' and spec.startswith('blend')!=(name=='cost_model'):continue
            for l,r in v['rows'].items():
                def flat(a):return {**{k:b for k,b in a.items() if k!='chance'},'joint':a.get('chance',{}).get('p')}
                a,b=flat(r),flat(nom[l])
                d={k:y-b[k] if y is not None else None for k,y in a.items()}
                out.append(dict(spec=spec,label=l,**a,**{'delta_'+k:y for k,y in d.items()},profit_reversals=v['profit_reversals'],tail_reversals=v['tail_reversals'],changed=v['changed'],front_changes=v['front_changes']))
        require(len(out)==19*(46 if name=='coefficient' else 5),'variants')
        table(name+'_sensitivity',out)
        summary[name]={}
        for k in a:
            validrows=[x for x in out if x[k]!=None]
            key='delta_'+k
            extreme=max(validrows,key=lambda x:abs(x[key]))
            summary[name][k]=dict(range=[min(x[k] for x in validrows),max(x[k] for x in validrows)],delta=[min(x[key] for x in validrows),max(x[key] for x in validrows)],maximum_absolute=abs(extreme[key]),label=extreme['label'],spec=extreme['spec'])
    put('sensitivity_ranges.json',dict(**summary,cp_error=max(errors),unique=len(sens)))
def proceed(end):
    stage(5,policies,[S/'policies.py'])
    if end>=6:stage(6,sensitivity)
    if end>=7:
        from .statistics import finish
        finish(end)
