"""Target-only diagnostic and evidence crosswalk for the research tables."""
from .statistics import *
def supplement():
    reg=read(O/'evidence_registry.json')
    extras={**read(O/'archive_checks.json')['extra_pinned_inputs'],**read(O/'validation_results.json')['extra_pinned_inputs']}
    inv=data('3b','artifact_fingerprints')
    t=time.time()
    out=[];refs={}
    for i,x in enumerate(rows('target_external')):
        e=x['e'];name='_'.join(x[k] for k in ('e','n','seed','target'))
        p=file('3b','checkpoints/'+name+'.npz').as_posix()
        extras[p]=check(p,inv[p])
        if e not in refs:
            with np.load(file('3a','fronts/'+e+'.npz')) as ar:refs[e]=ar['normalized']
        with np.load(p) as a:
            ok=a['feasible']
            z=np.unique(a['normalized'][ok],axis=0)
            z=z[front(z)]
            q=json.loads(x['external'])
            require(abs(hypervolume(z)-q['hv'])<1e-10 and ok.sum()==int(x['feasible']),'external '+name)
            out.append(dict(**x,archive=q['size'],minimum=q['minimum'],maximum=q['maximum'],hv=q['hv'],igd_against_original_union=igd(refs[e],z),per_second=int(x['generated'])/float(x['seconds']),eligibility='DESCRIPTIVE_ONLY'))
        if (i+1)%15==0:progress('A11 target archives',i+1,90,t)
    table('target_diagnostics',out)
    m=pins()
    for p,h in extras.items():
        phase='3b' if 'phase_9_3b' in p else '3a'
        reg.append(dict(path=p,sha256=h,release=m[phase],phase=phase,status='authenticated',role='archive validation',category='npz',eligibility='target diagnostics' if phase=='3b' else 'original IGD',limitation='empirical',correction='none'))
    for path,h in [('release/batch_1_work_register.csv','528a9037103d25f7af036a02c18628c58001a0281f2244382397ff90268909f9'),('hc_5_documentation/reports/requirements_traceability.csv','4ba62e2609773c2988f17d8fb50c7ac61483cbb52421a859d2d4abae8a109522')]:
        reg.append(dict(phase='Batch 1',path=path,sha256=h,release=read(O/'deferred_historical_requirements.json')['manifest'],status='verified at extraction',role='deferral',category='csv',eligibility='no outcome analysis',limitation='historical status only',correction='none'))
    table('dependency_crosswalk',reg)
    extra=[]
    for label,kind,reason in [
        ('Target-only NSGA','DESCRIPTIVE_ONLY','Separate unanchored external archives against original union. Grid/Sobol merged archives discard within-target dominated records.'),
        ('Grid25 and Grid26','SENSITIVITY_ONLY','Different extended meshes outside matched design, retained in historical pooled diagnostic.'),
        ('Native 9.3A','DESCRIPTIVE_ONLY','Grid levels and Sobol powers are different designs.'),
        ('Runtime','DESCRIPTIVE_ONLY','Search includes anchor evaluation and method-specific bookkeeping. Total adds merge and quality. No common controlled wall-clock window.'),
        ('Primary policy','COMMON_SCENARIO_POLICY_COMPARISON','Target and three controls define identity. 19 fixed decisions, shared bank. Different selection provenance.'),
        ('GOLD masks','DIRECTLY_COMPARABLE','Same 13 decisions and rules, empirical and exact confidence definitions vary.'),
        ('Sensitivity','SENSITIVITY_ONLY','Nested prefixes, extension, coefficient and cost cases are dependent.'),
        ('Incremental E9 HV','NOT_IDENTIFIABLE','Changed dimension and front.'),
        ('Decision ranking','DESCRIPTIVE_ONLY','Existing scoped evidence only. Cross-scope scores excluded.')]:
        extra.append(dict(comparison=label,classification=kind,reason=reason))
    table('eligibility_exclusions',extra)
    d=read(O/'reference_front_sensitivity.json')
    summary=[]
    for e,n,m in product(cases,[64,128],methods):
        keys=[x['key'] for x in rows('matched_algorithm_results') if x['e']==e and int(x['n'])==n and x['method']==m]
        summary.append(dict(e=e,n=n,method=m,**{k:np.mean([d['historical'][q][k] for q in keys]) for k in d['historical'][keys[0]]},**{'without_'+k:np.mean([d['leave_out'][e+' without '+k]['igd'][q] for q in keys]) for k in methods}))
    table('reference_summary',summary)
    return len(reg)
