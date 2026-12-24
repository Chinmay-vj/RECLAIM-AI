from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from reclaim_ai import phase9_paths as portable
import sys,os
from reclaim_ai.optimization.validation96b.core import *
if __name__ == '__main__':
    portable.configure()
    authorize(sys.argv[1],sys.argv[2:]==['--acknowledge-illustrative'])
    check(P,(O/'protocol.sha256').read_text())
    for i in range(3,11):verify(Path.cwd(),read(receipt(i))['outputs'])
    os.environ['MPLCONFIGDIR']=str(portable.workspace()/'phase_9_6b/mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image,ImageChops
    from collections import Counter
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'svg.hashsalt':'96B','svg.fonttype':'none','text.color':'#163253'})
    F=O/'figures';F.mkdir(exist_ok=True)
    inv=[];t=time.perf_counter()
    sheet=Image.new('RGB',(1050,1200),'white')
    colors=['#006DA8','#C64B04','#008362']
    def page(title,n=1):
        global fig,axes
        fig,axes=plt.subplots(1,n,figsize=(10,5.2),layout='constrained',squeeze=False)
        fig.suptitle(f'F{len(inv)+1:02}   '+title,fontsize=15,weight='bold')
        for a in axes[0]:a.grid(axis='y',color='#dce5ee')
        return axes[0][0] if n==1 else axes[0]
    def save(src,caption):
        i=len(inv)+1;h={}
        for ext in ['svg','png']:
            p=F/f'F{i:02}.{ext}'
            fig.savefig(p,dpi=300,bbox_inches='tight',pad_inches=.18,metadata={'Date':None} if ext=='svg' else {})
            h[p.as_posix()]=sha(p)
        inv.append(dict(id=f'F{i:02}',title=fig._suptitle.get_text(),source=src,caption=caption,files=h))
        plt.close(fig)
        im=Image.open(p).convert('RGB')
        box=ImageChops.difference(im,Image.new('RGB',im.size,'white')).getbbox()
        require(box and min(box[:2])>2 and box[2]<im.width-2 and box[3]<im.height-2,'clipping')
        im.thumbnail((348,198));sheet.paste(im,((i-1)%3*350,(i-1)//3*200))
        progress('B11 figures',i,18,t)
    def bars(a,l,v,y):
        a.bar(range(len(l)),v,color=[colors[i%3] for i in range(len(l))])
        a.set(xticks=range(len(l)),xticklabels=l,ylabel=y)
    cost=rows('quality_cost_analysis');methods=['Grid','Sobol','NSGA']
    a=page('Generated attempts per run across all three methods')
    for i,k in enumerate(['per_target','combined']):
        a.bar(np.arange(6)+.34*i,[int(x[k]) for x in rows('budget_fairness')],.33,label=k,color=colors[i])
    a.set(xticks=np.arange(6)+.17,xticklabels=[x+' '+s for x in ['E8','E9','E10'] for s in ['S','X']],ylabel='Generated evaluations');a.legend()
    save('T05','Identical counts for Grid, Sobol and NSGA-II. S standard, X extended. E10 GOLD only. Anchors separate.')
    a=page('Extended E10 evaluation accounting')
    for i,k in enumerate(['generated','unique','feasible']):
        a.bar(np.arange(3)+.24*i,[np.mean([int(x[k]) for x in rows('combined_budget') if x['method']==m and x['e']=='E10' and x['n']=='128']) for m in methods],.23,color=colors[i],label=k)
    a.set(xticks=np.arange(3)+.24,xticklabels=methods,ylabel='Mean generated count');a.legend()
    save('T04','Before anchors, one Grid and five runs per stochastic method.')
    for metric,title,y in [('search_s','Historical search windows','Search seconds'),('per_sec','Historical throughput','Attempts / second')]:
        for a,e in zip(page(title,3),['E8','E9','E10']):
            for j,m in enumerate(methods):
                for n in [64,128]:
                    v=[float(x[metric]) for x in rows('runtime_results') if x['method']==m and x['e']==e and int(x['n'])==n]
                    a.scatter(j+(.17 if n==128 else -.17)+np.arange(len(v))*.02,v,color=colors[n==128],marker='s' if n==64 else 'o',label=str(n*n) if j==0 else None)
            a.set(title=e,xticks=range(3),xticklabels=methods,ylabel=y,ylim=(0,None))
        a.legend()
        save('T06–07','Generated budget per target in legend. Includes anchors and differing overhead, no controlled speedups. Individual runs.')
    for a,e in zip(page('Quality at each generated budget',3),['E8','E9','E10']):
        for j,m in enumerate(methods):
            v=[float(x['hv']) for x in cost if x['e']==e and x['method']==m]
            a.scatter([0,1],v,color=colors[j],label=m,marker=['s','o','^'][j])
        a.ticklabel_format(useOffset=False)
        a.set(title=e,xticks=[0,1],xticklabels=['4096','16384'],xlabel='Per target',ylabel='Mean anchored HV')
    a.legend()
    save('T09','Compare within each objective space. Two budgets per method, no fitted trend.')
    a=page('Selected historical cost windows')
    bars(a,['Serialization','Robust workload','Profiles','Paired stability'],[float(x['seconds']) for x in rows('computational_bottlenecks')],'Seconds')
    save('T10','Separate workload boundaries. Windows cannot be added or used for speedups.')
    a,b=page('Observed workload and resource use',2)
    v=read(O/'microbenchmark_results.json')['measurements']
    a.scatter([x['rows'] for k,x in v.items() if k.startswith('score')],[x['median_ns']/1000 for k,x in v.items() if k.startswith('score')])
    a.set(xlabel='Eligible decisions',ylabel='Warm median microseconds')
    bars(b,['4A','4B','4C','4C diag','5','6A'],[float(x['peak_MiB']) for x in rows('memory_results')[-6:]],'Process MiB')
    save('T08 and microbenchmark_results.json','Left warm fixed matrices. Right historical process peaks except sampled 6A. No asymptotic claim.')
    a=page('Decimal versus operational scores')
    v=rows('topsis_score_comparison')
    for j,k in enumerate(['vector','minmax','reference']):
        z=[float(x['absolute']) for x in v if x['kind']==k]
        a.scatter(range(len(z)),z,s=9,label=k,color=colors[j])
    a.axhline(1e-12,color='black',ls='--',label='tie tolerance for context');a.legend();a.set(xlabel='Score index within method',ylabel='Absolute error')
    save('T11','1200 scores. A score error alone does not determine a pairwise crossing.')
    a=page('Within-configuration pairwise gaps')
    v=np.abs([float(x['decimal_gap']) for x in rows('pairwise_tie_analysis')])
    a.hist(v,bins=np.logspace(-13,0,55),color=colors[0]);a.set_xscale('log');a.axvline(1e-12,color=colors[1],ls='--',label='Tie boundary');a.legend();a.set(xlabel='Absolute score gap, log scale',ylabel='Pair count')
    save('T12','Logarithmic bins cover the tolerance and 6119 observed gaps across 148 configurations.')
    rob=rows('decision_robustness')
    a=page('Local preference and paired evidence')
    for i,key in enumerate(['local_win','paired_win']):a.scatter(range(25),[float(x[key]) for x in rob],label=key,color=colors[i])
    a.legend();a.set(xlabel='Scope and profile index in T17',ylabel='Nominal winner frequency',ylim=(-.04,1.15))
    save('T17','Local preferences and paired resampling are distinct conditional experiments.')
    a=page('Leader changes under alternative scaling')
    for i,k in enumerate(['minmax','reference']):
        groups=[[x for x in rows('normalization_sensitivity') if x['kind']==k and x['profile']==p] for p in get('5','decision_protocol')['profiles']]
        a.bar(np.arange(5)+.32*i,[sum(x['changed']=='True' for x in g)/len(g) for g in groups],.31,label=k,color=colors[i])
    a.set(xticks=np.arange(5)+.16,xticklabels=['Balanced','Profit','Recovery','Resource','Risk'],ylabel='Fraction changing winner',ylim=(0,1.2));a.legend()
    save('T14','Five minmax and four reference comparisons per profile versus vector.')
    a=page('Mean profit and downside correlation')
    for i,k in enumerate(['pearson','spearman']):
        a.bar(np.arange(5)+.3*i,[float(x[k]) for x in rows('criterion_redundancy') if x['variant']=='BALANCED'],.29,label=k,color=colors[i])
    a.set(xticks=np.arange(5)+.15,xticklabels=['All','Resource','Empirical','Point','Family'],ylabel='Correlation',ylim=(-1,1.1));a.legend()
    save('T15','Within-scope correlations. Small eligible sets limit interpretation.')
    a=page('Alternative removal and retained ordering')
    v=[x for x in rows('rank_reversal_validation') if x['removed']!='all_dominated']
    for i,s in enumerate(['True','False']):
        a.scatter([j for j,x in enumerate(v) if x['winner_removed']==s],[int(x['inversions']) for x in v if x['winner_removed']==s],label='Winner removed' if not i else 'Winner retained in set',s=16,color=colors[i])
    a.set(xlabel='Single removal index',ylabel='Inverted survivor pairs');a.legend()
    save('T16','Individual exclusions only, fixed preference and recomputed vector normalization.')
    a=page('Separate decision sensitivity indicators')
    a.grid(False)
    a.imshow([[x['normalization_change']=='True',int(x['removal_switches'])>0,float(x['local_win'])<.5,x['scope_diff']=='True'] for x in rob],aspect='auto',cmap='Blues')
    a.set(xticks=range(4),xticklabels=['Minmax change','Removal switch','Local win < 50%','Scope change'],yticks=range(2,25,5),yticklabels=['All','Resource','Empirical','Point','Family'])
    save('T17','Dark cells indicate the named condition. Five profiles per scope in protocol order. No aggregate score.')
    def flow(title,labels,src,cap):
        a=page(title);a.axis('off')
        for i,l in enumerate(labels):
            y=.92-.205*i
            a.text(.5,y,l,ha='center',va='center',fontsize=12,bbox=dict(boxstyle='round,pad=.55',fc='#E2F1F7',ec=colors[0]))
            if i:a.annotate('',xy=(.5,y+.054),xytext=(.5,y+.15),arrowprops=dict(arrowstyle='->',color=colors[1]))
        save(src,cap)
    flow('Evidence lineage',['Physical basis and source IDs','Contained and recovered grams','Historical payable value and cost','Archived controls and independent bank','Scope, preference and explanation'],'T18 and T22','Joined historical evidence. No live inference.')
    a=page('Integration case coverage')
    bars(a,['Historical replay','Component or fixture','Joined academic trace'],[sum(int(x['level'])==i for x in rows('integration_reference_cases')) for i in [2,3,4]],'Cases')
    save('T20','Levels 2–4 only. No production or physical validation.')
    flow('Eligibility before scoring',['Primary bank only','GOLD applicability for E10','Apply requested confidence mask','Empty set → abstain and stop','Otherwise score eligible rows only'],'reliability_integration.json','No automatic relaxation. Empty 95% and 99% sets.')
    a=page('Proposed application contracts requiring integration')
    a.axis('off')
    for i,x in enumerate(rows('phase_10_interface_gaps')):
        a.text(.03+i//8*.51,.94-.116*(i%8),x['domain']+'   •   '+x['validation'],fontsize=9)
    save('T23','All domains remain proposed. Each line states a required check.')
    sheet.save(F/'preview.png');put('figure_inventory.json',inv)
