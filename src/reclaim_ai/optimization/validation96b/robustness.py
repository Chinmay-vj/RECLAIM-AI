from .ranking import *
from scipy.stats import spearmanr
def run():
    with localcontext() as ctx:
        ctx.prec=64
        assess()
def assess():
    p=decimal_file('decision_protocol')
    pop={x['label']:x for x in p['population']}
    physical={k:x['id'] for k,x in pop.items()}
    rank=get('5','ranking_results')['rankings']
    glob=get('5','global_weights');local=get('5','local_weights')
    model=get('5','model_form');paired=get('5','paired_stability')
    tables=defaultdict(list)
    for scope,ids in p['scopes'].items():
        if not ids:continue
        x=matrix(pop,ids,p['criteria'])
        y=np.asarray(x,float)
        corr=np.corrcoef(y.T)[0,3];rho=spearmanr(y[:,0],y[:,3]).statistic
        old=get('5','ranking_results')['correlation'][scope]['pairs']['operating_profit/cvar05']
        require(abs(corr-old['pearson'])<1e-10 and abs(rho-old['spearman'])<1e-10,'correlation')
        def leader(k):return rank[scope+'/'+k]['preferred']
        for k in ['BALANCED',*p['reductions']]:
            a=rank[scope+'/'+k]['mathematics'];w=a['weights']
            tables['criterion_redundancy'].append(dict(scope=scope,variant=k,pearson=corr,spearman=rho,weights=w,economic_weight=w[0]+w[3],winner=leader(k),groups=a['groups']))
        for name,v in rank.items():
            if not name.startswith(scope+'/'):continue
            q=v['evidence']['request'];a=v['mathematics'];w=a['weights']
            residual=None
            if q['method']!='preference':
                info=v['evidence']['data_weights']['weights']
                alpha=q['alpha'] if q['method'].startswith('hybrid') else 0.
                pref=np.array(p['profiles'][q['profile']],float)
                residual=max(abs(alpha*pref+(1-alpha)*np.array(info)-w))
                require(residual<1e-12,'blend')
            tables['profile_consistency'].append(dict(case=name,method=q['method'],profile=q['profile'],weights=w,alpha=q['alpha'],residual=residual,winner=v['preferred'],groups=a['groups']))
        for profile,weights in p['profiles'].items():
            key=scope+'/'+profile;base=rank[key]
            for kind in ['minmax','reference']:
                other=rank.get(key+'_'+kind)
                if other:tables['normalization_sensitivity'].append(dict(case=key,scope=scope,profile=profile,kind=kind,vector=base['preferred'],alternative=other['preferred'],changed=base['preferred']!=other['preferred']))
            orig=compute(x,weights)
            before=dict(zip(ids,orig['scores']))
            rev=get('5','rank_reversal')[key]
            changed=0;reversed_pairs=0
            for label,h in rev['tests'].items():
                if label=='synthetic':continue
                removed=rev['dominated'] if label=='all_dominated' else [label]
                keep=[i for i in ids if i not in removed]
                if len(keep)<2:continue
                a=compute(matrix(pop,keep,p['criteria']),weights)
                after=dict(zip(keep,a['scores']));groups2=order(after,physical)
                inversions=sum(relation(after[i]-after[j])*relation(before[i]-before[j])<0 for i,j in combinations(keep,2))
                require(set(groups2[0]['ids'])==set(h['preferred']) and inversions==h['reversals'],'removal '+key+label)
                switch=groups2[0]['ids']!=base['preferred']
                changed+=int(switch and not h['winner_removed'] and label in ids)
                reversed_pairs+=inversions
                tables['rank_reversal_validation'].append(dict(case=key,removed=label,remaining=keep,initial=base['preferred'],updated=groups2[0]['ids'],winner_removed=h['winner_removed'],changed=switch,inversions=inversions,rank_changes=h['changed'],scores_before={l:before[l] for l in keep},scores_after=after,order_after=groups2,**{k:[orig[k],a[k]] for k in ['positive','negative','anchors']}))
            for study,q in [('Dirichlet',glob[scope]),('lattice',glob[scope+'/lattice']),('local',local[key]),('paired',paired[scope][profile])]:
                require(q['ids']==ids and abs(sum(q['win'])-1)<1e-10,'win accounting')
                if study!='paired':
                    require(all(sum(r)==q['n'] for r in q['rank_counts']) and abs(sum(q['top3'])-3)<1e-10,'frequency')
                if study=='Dirichlet':require(q['n']==100000,'global n')
                if profile=='BALANCED' or study in ['local','paired']:
                    tables['preference_sensitivity'].append(dict(scope=scope,profile=profile if study in ['local','paired'] else None,study=study,n=q.get('n'),ids=ids,win=q['win'],most_frequent=ids[np.argmax(q['win'])],maximum=max(q['win'])))
            grid=glob[key+'/grid']
            require(all(len(z['scores'])==101 for z in grid),'OAT')
            switches=sum(v['profiles'][profile]['preferred']!=base['preferred'] for v in model['models'].values()) if scope=='unrestricted' else None
            tables['decision_robustness'].append(dict(case=key,numerical_gap=read(O/'discrepancy_register.json')['topsis']['min_gap'],tie_and_winner_changes=read(O/'discrepancy_register.json')['topsis']['winners_changed'],winner=base['preferred'],local_win=local[key]['win'][ids.index(base['preferred'][0])],normalization_change=base['preferred']!=leader(profile+'_minmax'),removal_switches=changed,removal_inversions_including_combined=reversed_pairs,paired_win=paired[scope][profile]['win'][ids.index(base['preferred'][0])],model_changes=switches,scope_diff=base['preferred']!=rank['unrestricted/'+profile]['preferred'],redundancy_switches=sum(leader(k)!=leader(profile) for k in p['reductions']) if profile=='BALANCED' else None,one_at_time=[z['intervals'] for z in grid]))
    for name,records in tables.items():table(name,records)
    print({k:len(v) for k,v in tables.items()})
