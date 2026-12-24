from .core import *
def budget(e,n):return n*n*(1 if e=='E10' else 4)
def run():
    d=get('3b','matched_budget_comparison')
    targets={(x['e'],x['n'],x['seed'],x['target']):x for x in csv.DictReader(path('6a','target_diagnostics.csv').open())}
    full=[];combined=[];fair=[]
    for key,x in d.items():
        e,n,m,s=[x[k] for k in ['e','n','method','seed']]
        if m not in ('Grid','Sobol','NSGA'):continue
        labs=['GOLD'] if e=='E10' else ['BALANCED','COPPER','GOLD','SILVER']
        b=n*n;total=budget(e,n);rep=1 if m=='Grid' else 5
        require(x['nominal']==total and x['physical_failures']==0 and x['actual']==total+x['anchors'] and x['unique']+x['duplicates']==total,'budget')
        f=round(total*x['feasible_fraction'])
        combined.append(dict(key=key,e=e,n=n,method=m,seed=s,targets=len(labs),per_target=b,generated=total,valid=total,invalid=0,anchors=x['anchors'],actual=x['actual'],duplicates=x['duplicates'],unique=x['unique'],feasible=f,archive=x['anchored']['size'],replicates=rep,campaign_generated=rep*total,campaign_including_anchors=rep*x['actual']))
        for a in labs:
            ns=m=='NSGA'
            v=targets.get((e,str(n),str(s),a))
            if ns:require(int(v['generated'])==b,'target size')
            u=int(v['unique']) if ns else b if not x['duplicates'] else None
            count=b if e!='E10' else f
            full.append(dict(key=key,e=e,method=m,target=a,seed=s,nominal=b,population=n if ns else None,generations=n if ns else None,initial=n if ns else None,offspring=b-n if ns else None,attempted=b,valid=b,invalid=0,duplicates=b-u if u!=None else None,unique=u,feasible=count,unique_feasible=int(v['unique_feasible']) if ns else count if u==b else None,archive=int(v['archive']) if ns else x['generated']['size'] if e=='E10' else None,constraint_scalar_checks=b*4 if e=='E10' else 0,target_count=len(labs),combined=total,replicates=rep,campaign=total*rep))
    for e in ('E8','E9','E10'):
        for n in [64,128]:
            r=[x for x in combined if x['e']==e and x['n']==n]
            require(len(r)==11 and len({x['actual'] for x in r})==1 and all(sorted(x['seed'] for x in r if x['method']==m)==([0] if m=='Grid' else [7,19,42,73,101]) for m in ['Grid','Sobol','NSGA']),'replication')
            fair.append(dict(e=e,n=n,per_target=n*n,combined=budget(e,n),actual_per_run=r[0]['actual'],campaign_attempts=sum(x['actual'] for x in r),attempts='EXACT_ATTEMPT_BUDGET_MATCH',valid='EXACT_VALID_EVALUATION_MATCH',cost='UNMATCHED_COMPUTATIONAL_COST',limitation='Unequal unique decisions, feasible counts, replicates and overhead. Counts before common anchors unless actual.'))
    table('evaluation_budget_matrix',full)
    table('combined_budget',combined)
    table('budget_fairness',fair)
