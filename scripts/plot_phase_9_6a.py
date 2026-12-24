"""Publication plots from frozen, stage-verified tables."""
import os,sys
sys.path.insert(0,'src')
from reclaim_ai.optimization.comparison96.statistics import *
authorize(sys.argv[1] if len(sys.argv)>1 else '',sys.argv[2:]==['--acknowledge-illustrative'])
check(P,(O/'protocol.sha256').read_text())
for i in range(3,9):
    for name,h in read(receipt(i))['outputs'].items():check(name,h)
os.environ['MPLCONFIGDIR']=str((O/'plot_cache').resolve())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageChops
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.axisbelow':True,'axes.labelcolor':'#213850','text.color':'#193247','svg.hashsalt':'96','svg.fonttype':'none','axes.formatter.useoffset':False})
F=O/'figures';F.mkdir(exist_ok=True)
colors=['#0072B2','#D55E00','#008565','#8B5599','#515D6E']
titles=['Anchored hypervolume','Distance to the original empirical front','E10 feasible proposals','Hypervolume change with budget','Strict native convergence','Burden and expected profit','Expected and lower-tail profit','Balanced recovery and profit','Selected policy contrasts','Decision eligibility','Why GOLD decisions fail','Nested validation precision','Response and cost stress','What the evidence can isolate']
sources=['matched_algorithm_results']*3+['budget_sensitivity','convergence_analysis']+['representative_policy_matrix']*3+['statistical_results','reliability_scope_analysis','failure_attribution','scenario_count_sensitivity','coefficient_sensitivity + cost_model_sensitivity','ablation_matrix']
inventory=[];start=time.time()
sheet=Image.new('RGB',(1050,5*205),'white')
def page(i,n=1):
    global fig,axes
    fig,axes=plt.subplots(1,n,figsize=(10,5.15),layout='constrained',squeeze=False)
    fig.suptitle(f'F{i:02}    {titles[i-1]}',fontsize=15,fontweight='bold')
    for a in axes[0]:a.grid(axis='y',color='#dee5eb')
    return axes[0]
def save(i,caption):
    id=f'F{i:02}'
    paths={}
    for ext in ['png','svg']:
        p=F/(id+'.'+ext)
        fig.savefig(p,dpi=320,bbox_inches='tight',pad_inches=.16,metadata={'Date':None} if ext=='svg' else {})
        paths[p.as_posix()]=sha(p)
    plt.close(fig)
    im=Image.open(F/(id+'.png')).convert('RGB')
    box=ImageChops.difference(im,Image.new('RGB',im.size,'white')).getbbox()
    require(box and box[0]>1 and box[1]>1 and box[2]<im.width-1 and box[3]<im.height-1,'edge clipping')
    im.thumbnail((348,200))
    sheet.paste(im,((i-1)%3*350,(i-1)//3*205))
    inventory.append(dict(id=id,title=titles[i-1],source=sources[i-1],paths_sha256=paths,rq=[1,1,3,2,2,5,5,5,4,7,7,8,6,9][i-1],caption=caption,processing=caption,limitations='Illustrative finite evidence only. No generalization beyond shown scope.'))
    progress('A09 '+id,i,14,start)
runs=rows('matched_algorithm_results')
for i,k in enumerate(['hv','igd','feasible_rate'],1):
    es=cases if i!=3 else ['E10']
    for a,e in zip(page(i,len(es)),es):
        for j,m in enumerate(methods):
            for u,n in enumerate(['64','128']):
                v=[float(x[k]) for x in runs if x['method']==m and x['n']==n and x['e']==e]
                a.scatter(u+(j-1)*.23+np.linspace(-.055,.055,len(v))*(len(v)>1),v,marker=['s','o','^'][j],color=colors[j],label=m if not u else None,s=30)
        a.set(xticks=[0,1],xticklabels=['4,096','16,384'],xlabel='Proposals per target',title=e,ylabel=['HV','IGD','Feasible fraction'][i-1])
        if i==3:a.set_ylim(0,1.05)
    axes[0][0].legend(fontsize=8)
    save(i,'One Grid observation and five seeds per stochastic method and budget. Horizontal offsets separate observations. Compare within panels only.')
a=page(4)[0]
for j,m in enumerate(methods):
    a.bar(np.arange(3)+(j-1)*.24,[float(x['delta']) for x in rows('budget_sensitivity') if x['method']==m and x['metric']=='hv'],.24,color=colors[j],label=m)
a.set(xticks=range(3),xticklabels=cases,ylabel='Extended minus standard mean HV');a.axhline(0,c='black',lw=.7);a.legend()
save(4,'Mean differences for five runs at each size or one fixed Grid. Different objective spaces have separate categories.')
for a,e in zip(page(5,3),['E5','E9','E10']):
    for j,m in enumerate(['grid','sobol']):
        for u,lev in enumerate([[21,51,101],[12,14,16]][j]):
            v=[abs(float(x['delta']))/float(x['threshold']) for x in rows('convergence_analysis') if x['method']==m and x['e']==e and int(x['level'])==lev]
            a.scatter(np.full(len(v),u+j*.15),v,color=colors[j],label=m if u==0 else None)
    a.set_yscale('symlog',linthresh=1);a.axhline(1,ls='--',color='grey')
    a.set(title=e,xticks=range(3),xticklabels=['21 / 12','51 / 14','101 / 16'],xlabel='Grid level / Sobol power',ylabel='Absolute change / threshold')
axes[0][0].legend()
save(5,'Successive absolute changes divided by frozen tolerance. Dashed line marks one. One Grid and five Sobol streams, first level has no difference.')
pop=rows('representative_policy_matrix')
for i,k,label in [(6,'resource_burden','Burden index'),(7,'cvar05','Lower 5% CVaR (EUR/batch)'),(8,'balanced_recovery','Expected geometric recovery fraction')]:
    a=page(i)[0]
    for j,group in enumerate(['A','Historical','Robust selection']):
        r=[x for x in pop if (0 if x['label']=='A' else 1 if len(x['label'])==1 else 2)==j]
        a.errorbar([float(x[k]) for x in r],[float(x['operating_profit']) for x in r],yerr=[1.96*float(x['profit_se']) for x in r],fmt=['s','o','^'][j],label=group,color=colors[j],alpha=.8)
    a.set(xlabel=label,ylabel='Expected profit (EUR/batch)');a.legend()
    save(i,'19 fixed physical decisions on 200,000 primary rows. Vertical normal 95% mean intervals often smaller than markers. Overlap and shared roles possible.')
for a,sel in zip(page(9,2),[['D-A-profit','R1-A-profit','R3-A-tail'],['R1-C-profit','R3-R1-tail']]):
    for j,k in enumerate(sel):
        r=next(x for x in rows('statistical_results') if x['test']==k)
        lo,hi=json.loads(r['simultaneous']);a.hlines(j,lo,hi,color=colors[0],lw=3);a.scatter(float(r['delta']),j,c=colors[1])
    a.axvline(0,color='grey',ls='--');a.set(yticks=range(len(sel)),yticklabels=sel,xlabel='Difference (EUR/batch)',ylim=(-.6,len(sel)-.4))
save(9,'Five historical economic contrasts on 200,000 shared rows with simultaneous 95% intervals. Panel scales differ. Tail means lower 5% CVaR.')
a=page(10)[0];sc=rows('reliability_scope_analysis')
a.barh([x['scope'] for x in sc],[int(x['count']) for x in sc],color=colors[0]);a.set(xlabel='Physical decisions',xticks=range(0,20,2));a.invert_yaxis()
save(10,'Count true masks once per physical decision, 19 total and 13 GOLD. Zero means no eligible alternative.')
a=page(11)[0];fail=rows('failure_attribution');bottom=np.zeros(len(fail))
for j,label in enumerate(['Cost','Profit','Burden','Cu','Multiple']):
    y=[json.loads(x['exclusive'])[j] if j<4 else float(x['overlap']) for x in fail]
    a.bar([x['label'] for x in fail],y,bottom=bottom,color=colors[j],label=label);bottom+=y
a.legend(ncol=5);a.set(ylabel='Failure probability',ylim=(0,1.16))
save(11,'Exclusive failures plus multiple-rule failures on primary rows, 13 GOLD policies. Stacks sum to joint failure.')
for a,k in zip(page(12,3),['profit','tail','joint']):
    for x in rows('scenario_count_sensitivity'):
        if x['metric']==k:a.scatter(int(x['n'])/1000,float(x['half']),s=14,c=colors[int(x['role']=='extension')],alpha=.65)
    a.set(title=k,xlabel='Thousands of scenarios',ylabel='95% half-width (fraction)' if k=='joint' else '95% half-width (EUR/batch)')
save(12,'19 means and tails, 13 joint probabilities. Blue nested primary prefixes, orange 400k diagnostic only. Prefixes are dependent.')
for a,name in zip(page(13,2),['coefficient','cost_model']):
    r=rows(name+'_sensitivity')
    for j,x in enumerate(pop):
        v=[float(y['delta_profit']) for y in r if y['label']==x['label']]
        a.hlines(j,min(v),max(v),color=colors[0]);a.scatter(v,[j]*len(v),s=7,color=colors[1],alpha=.45)
    a.set(yticks=range(19),yticklabels=[x['label'] for x in pop],title=name.replace('_',' '),xlabel='Profit change (EUR/batch)')
save(13,'Changes from nominal for 19 fixed decisions. 46 coefficient cases and five blends share nominal. Ranges are stress cases, not confidence intervals.')
a=page(14)[0];abl=rows('ablation_matrix');classes=list(dict.fromkeys(x['classification'] for x in abl))
for i,x in enumerate(abl):a.scatter(classes.index(x['classification']),i,c=colors[i%5],s=70)
a.set(yticks=range(12),yticklabels=[x['id']+'  '+x['intended'] for x in abl],xticks=range(6),xticklabels=['Matched','Retrospective','Paired','Unidentified','Sensitivity','Descriptive'],xlim=(-.6,5.6));a.invert_yaxis()
save(14,'Twelve study families, categorical design labels with no ordinal strength scale. No causal identification inferred.')
sheet.save(F/'preview.png')
put('figure_inventory.json',inventory)
