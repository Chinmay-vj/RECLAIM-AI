"""Explicit evidence classes and exact fixed-reference comparisons."""
from .analysis import *
from math import comb
def sign(w,l):
    n=w+l
    return min(1.,2*sum(comb(n,j) for j in range(min(w,l)+1))/2**n)
def holm(values):
    a=np.array(values)
    require(np.all((a>=0)&(a<=1)),'probabilities')
    idx=np.argsort(a)
    out=np.empty(len(a))
    out[idx]=np.minimum(1,np.maximum.accumulate(a[idx]*np.arange(len(a),0,-1)))
    return out
def practical(d,margin,p):
    if margin is None:return 'practical margin unavailable'
    sig=p is not None and p<=.05
    if abs(d)>=margin:return 'supported and notable' if sig else 'notable but inconclusive'
    return 'supported but small' if sig else 'neither established'
def classify(i):
    return ['MATCHED_ALGORITHM_COMPARISON','RETROSPECTIVE_COMPARISON',*['PAIRED_POLICY_COMPARISON']*3,'NOT_IDENTIFIABLE','RETROSPECTIVE_COMPARISON',*['SENSITIVITY_ANALYSIS']*4,'DESCRIPTIVE_ONLY'][i-1]
def rows(n):return csvrows(O/(n+'.csv'))
def ablate():
    pop={r['label']:r for r in data('4c','evidence')}
    summary=rows('algorithm_summary')
    def hv(m,n):return float(next(x['mean'] for x in summary if x['method']==m and x['n']==str(n) and x['metric']=='hv' and x['e']=='E10'))
    def pol(l,k='operating_profit'):return pop[l][k]
    def var(spec,l,name):
        r=next(x for x in rows(name+'_sensitivity') if x['spec']==spec and x['label']==l)
        return float(r['profit'])
    ranks=data('5','ranking_results')['rankings']
    items=[
    ('Search strategy','Grid','NSGA and Sobol','sampling, adaptation, streams','E10 standard budget','run, 1+5+5','algorithm_pairwise_comparisons','NSGA HV',hv('Grid',64),hv('NSGA',64),'finite designs, five seeds'),
    ('Evaluation budget','standard','extended','population, generations, streams','E10 NSGA','run, 5+5','budget_sensitivity','HV',hv('NSGA',64),hv('NSGA',128),'no isolated budget effect'),
    ('Uncertainty modelling','C','R1','search and controls','primary rows','200000 paired','deterministic_robust_comparison','mean EUR/batch',pol('C'),pol('R1'),'distinct selection pipelines'),
    ('Risk objective','R1','R3','controls and objective','primary rows','200000 paired','deterministic_robust_comparison','CVaR5 EUR/batch',pol('R1','cvar05'),pol('R3','cvar05'),'selected representatives'),
    ('Burden limit','A','D','search and controls','burden 100','200000 paired','deterministic_robust_comparison','mean EUR/batch',pol('A'),pol('D'),'fixed vs optimized, see also C vs D'),
    ('Balanced recovery','E8','E9','objective dimension and front','same target set','two spaces','algorithm_summary','incremental HV',None,None,'different dimensions preclude HV subtraction'),
    ('Constraints','unrestricted','baseline resource','membership','same primary population','19 policies','reliability_scope_analysis','count',19,5,'set restriction only, no causal policy effect'),
    ('Confidence','empirical','family 90%','confidence rule','GOLD primary','13 policies','reliability_scope_analysis','count',8,4,'pointwise intermediate, correlated masks'),
    ('Coefficients','nominal','adverse','multiple coefficients','J primary','46 specifications','coefficient_sensitivity','mean EUR/batch',pol('J'),var('adverse','J','coefficient'),'grouped illustrative stress'),
    ('Cost formulation','quadratic','blend 1','cost curve','I primary','5 specifications','cost_model_sensitivity','mean EUR/batch',pol('I'),var('blend_1','I','cost_model'),'no calibrated blend'),
    ('Scenario count','200k','400k diagnostic','sample length','C fixed','nested prefixes','scenario_count_sensitivity','joint fraction',pol('C','joint'),data('4c','convergence_analysis')['extension']['C']['joint']['steps'][-1]['value'],'shared first half'),
    ('Decision method','vector','minmax','normalization','unrestricted BALANCED','19 policies','9.5 ranking_results.json','leader',ranks['unrestricted/BALANCED']['preferred'],ranks['unrestricted/BALANCED_minmax']['preferred'],'weighting and rank reversal require 9.6B')]
    out=[]
    for i,(question,ref,alt,changed,control,n,source,metric,a,b,limit) in enumerate(items,1):
        d=b-a if isinstance(a,(float,int)) else None
        paired=data('4c','paired_comparisons')[{3:'R1-C-profit',4:'R3-R1-tail',5:'D-A-profit'}[i]] if i in (3,4,5) else None
        out.append(dict(id='A'+str(i),question='How sensitive is '+metric+' to '+question+'?',intended=question,reference=ref,comparison=alt,actual=changed,controlled=control,unit_sample=n,evidence=source,metric=metric,before=a,after=b,delta=d,relative=relative(d,a) if d!=None else None,uncertainty=paired or ('seed spread T03' if i<3 else 'no independent replication'),method='paired Wald Holm' if paired else 'sign T17' if i==1 else 'descriptive',practical=practical(d,.01,paired['holm']) if paired else 'unestablished',confounding_limit=limit,classification=classify(i),strength='conditional paired evidence' if paired else 'no isolated effect' if i==6 else 'descriptive only'))
    table('ablation_matrix',out)
def stats():
    pairs=rows('algorithm_pairwise_comparisons')
    out=[]
    for k in ('hv','igd'):
        group=[v for v in pairs if v['against']=='Grid' and v['metric']==k]
        ps=[sign(int(x['wins']),int(x['losses'])) for x in group]
        require(len(ps)==12,'family')
        for x,p,adj in zip(group,ps,holm(ps)):
            out.append(dict(test=x['e']+'_'+x['n']+'_'+x['method']+'-Grid',metric=k,family=k,tests=len(ps),p=p,holm=adj,alpha=.05,effective=5-int(x['ties']),ties=x['ties'],delta=float(x['delta']),relative=float(x['relative']),assumption='independent fair non-tied signs',result='supported' if adj<=.05 else 'inconclusive',practical='unestablished'))
    for k,v in data('4c','paired_comparisons').items():
        confirm='holm' in v
        out.append(dict(test=k,metric=k.split('-')[-1],family='9.4C paired' if confirm else 'exploratory',tests=6 if confirm else None,alpha=.05 if confirm else None,effective=200000,assumption='common IID model rows, historical Wald',result=('supported' if v['holm']<=.05 else 'inconclusive') if confirm else 'exploratory',practical=practical(v['delta'],v['margin'],v.get('holm')),**v))
    table('statistical_results',out)
    table('effect_sizes',pairs+[x for x in out if x['effective']==200000])
    table('practical_significance',[{k:x.get(k) for k in ['test','metric','family','delta','margin','simultaneous','equivalent','result','practical']} for x in out])
    put('statistical_limitations.md',"""Five independent optimizer streams per stochastic cell are assumed for signs against fixed Grid. Even five unanimous signs give two-sided p = 0.0625. Endpoint-specific Holm adjustment uses 12 tests each. No practical HV or IGD margin is calibrated. Cross-products describe dominance, never sample size. Common labels do not pair streams.

Historical six paired Wald contrasts use a separate Holm family. Recorded zero p values reflect numerical underflow. Three additional contrasts and percentile bootstrap intervals are exploratory. Simultaneous intervals inside +/-0.01 EUR/batch or +/-0.002 joint probability support historical illustrative proximity. Failure to reject alone does not. A decision score window of 0.01 is unrelated. Nested prefixes, targets, candidates, aliases and bootstrap draws are dependent. All uncertainty is conditional on the model.""")
def finish(end):
    stage(7,ablate,[S/'statistics.py'])
    if end>=8:stage(8,stats)
    if end>=9:
        from .reporting import deliver
        deliver(end)
