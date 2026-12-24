from .precision import *
from itertools import combinations,permutations
from ..decision95.topsis import groups,solve
T=D('1e-12')
def relation(x,t=T):return 0 if abs(x)<=t else 1 if x>0 else -1
def classify(a,b):
    if a==b:return 'STABLE_TIE' if not a else 'STABLE_STRICT_ORDER'
    return 'ORDER_INVERSION' if a*b else 'TIE_TO_STRICT_CHANGE' if not a else 'STRICT_TO_TIE_CHANGE'
def order(scores,physical):
    out=[];prev=None
    for i,l in enumerate(sorted(scores,key=lambda k:-scores[k])):
        if prev is None or prev-scores[l]>T:out.append(dict(rank=i+1,ids=[]))
        out[-1]['ids'].append(l);prev=scores[l]
    for x in out:x['ids'].sort(key=physical.get)
    return out
def boundaries():
    samples=[0.,np.spacing(.5),.5e-12,1e-12,np.nextafter(1e-12,np.inf),2e-12]
    obs=[len(groups([v,0],['A','B'])) for v in samples]
    require(obs==[1,1,1,1,2,2],'threshold')
    chain=dict(A=0.,B=.75e-12,C=1.5e-12)
    for p in permutations(chain):require(groups([chain[k] for k in p],p)==[dict(rank=1,ids=['A','B','C'])],'chain')
    cases=[]
    for w in [[1,1,1,1],[1e-80,1,1,0],[1e80,1,0,0]]:
        x=[[1e-200,1,1,1],[2e-200,1+1e-13,1,1],[1e-200,1,1,1]]
        z=solve(x,['X','Y','Z'],w)
        require(z['status']=='RANKED' and z['scores'][0]==z['scores'][2],'small')
        cases.append(dict(weights=w,scores=z['scores']))
    return dict(gaps=samples,groups=obs,chain=chain,permutations=6,rule='adjacent chaining, endpoints can exceed pair tolerance. Group IDs sorted by physical digest in interface.',small=cases)
def run():
    with localcontext() as ctx:
        ctx.prec=64
        compare()
def compare():
    prec=read(O/'topsis_precision_validation.json')
    ranks=get('5','ranking_results')['rankings']
    physical={x['label']:x['id'] for x in get('5','decision_protocol')['population']}
    scalar_scores={(x['case'],x['label']):float(x['scalar']) for x in rows('topsis_score_comparison')}
    out=[];checks=[];wins=[]
    for k,x in prec['cases'].items():
        d=dict(zip(x['ids'],map(D,x['scores'])))
        v=ranks[k];a=v['mathematics'];z=dict(zip(a['ids'],a['scores']))
        expected=order(d,physical);winner=expected[0]['ids'];runner=expected[1]['ids']
        best=winner[0]
        eps=max(D(x['errors']['scores']),D(str(prec['scalar_max'])))
        gaps=[]
        for i,j in combinations(d,2):
            old=z[i]-z[j];new=d[i]-d[j];sc=scalar_scores[k,i]-scalar_scores[k,j]
            gaps.append(abs(new))
            rel=relation(old,1e-12)
            out.append(dict(case=k,left=i,right=j,stored_gap=old,decimal_gap=new,scalar_gap=sc,status=classify(rel,relation(new)),scalar_status=classify(rel,relation(sc,1e-12)),pair_error_bound=2*eps,bound_clear=abs(abs(new)-T)>2*eps))
        near={i for i in d if i not in winner and d[best]-d[i]<=D('.01')}
        display=[l for g in expected if g['rank']<=v['evidence']['request']['limit'] for l in g['ids']]
        checks.append(dict(case=k,min_gap=min(gaps),max_error=x['errors']['scores'],groups_match=expected==a['groups'],near_match=near==set(v['evidence']['near']),display_match=display==v['alternatives'],pairs=len(gaps)))
        wins.append(dict(case=k,stored=v['preferred'],decimal=winner,runner=runner,stored_gap=z[best]-z[runner[0]],gap=d[best]-d[runner[0]],changed=set(winner)!=set(v['preferred'])))
    table('pairwise_tie_analysis',out);table('ranking_consistency',checks);table('winner_stability',wins)
    put('numerical_boundary_tests.json',boundaries())
    summary=dict(pairs=len(out),min_gap=min(x['min_gap'] for x in checks),min_lead=min(x['gap'] for x in wins),ties=sum(x['status']=='STABLE_TIE' for x in out),crossings=sum('CHANGE' in x['status'] for x in out),inversions=sum(x['status']=='ORDER_INVERSION' for x in out),scalar_changes=sum(not x['scalar_status'].startswith('STABLE') for x in out),uncertain=sum(not x['bound_clear'] for x in out),winners_changed=sum(x['changed'] for x in wins),group_or_display_changes=sum(not all(x[q] for q in ['groups_match','near_match','display_match']) for x in checks))
    print(summary)
    put('discrepancy_register.json',dict(topsis=summary,sobol=read(O/'sobol_e9_reconciliation.json'),budget=rows('budget_fairness')))
