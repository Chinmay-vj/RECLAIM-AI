"""Authenticated parent sends measured plotting data to a separate Matplotlib interpreter."""
import json
from pathlib import Path
import sys
import subprocess
from time import perf_counter
import numpy as np


def prepare():
    from run_evolutionary_optimization import parser,setup,OUT,read,require,write
    from reclaim_ai.optimization.evolution93.operators import sbx,mutate,rank,crowd
    from phase8_paths import plot_python
    a = parser().parse_args()
    _,groups,_ = setup(a.operating_mode,a.acknowledge_illustrative)
    require(not (OUT/'artifact_fingerprints.json').exists(),'Sealed release')
    start = perf_counter()
    payload = {key:read(OUT/(key+'.json')) for key in ['candidate_screening_analysis','matched_budget_comparison',
        'copper_refinement_results','pareto_refinement_results','analytical_benchmark_results','reference_front_bias_analysis']}
    payload['base'] = groups['BALANCED']['E1'].reference()['metrics']
    payload['fronts'] = {}
    for key in payload['matched_budget_comparison']:
        if '128' in key and key.endswith(('_42','Grid_0')):
            with np.load(OUT/'fronts'/(key+'.npz'),allow_pickle=False) as z:
                rows = z['rows']
                payload['fronts'][key] = rows[np.linspace(0,len(rows)-1,min(len(rows),1800),dtype=int)][:,[16,17,18,5]].tolist()
    name = OUT/'checkpoints/E10_128_42_GOLD'
    payload['history'] = read(name.with_suffix('.json'))['history']
    with np.load(name.with_suffix('.npz'),allow_pickle=False) as z:
        rows = z['rows']
        payload['initial'] = rows[:128].tolist()
        payload['final'] = rows[z['ids']].tolist()
        payload['external'] = z['external'][::3].tolist()
        f = z['F'][:128,[0,2]]
        r = rank(f,np.zeros(len(f)))
        c = crowd(f,r)
        payload['example'] = np.column_stack([r,np.where(np.isinf(c),-1,c)]).tolist()
        rng = np.random.default_rng(93)
        x = rows[:128,1:4]
        y = sbx(x[:64],x[64:],rng,.9,15)
        payload['variation'] = np.column_stack([x[:,0],y[:,0],mutate(y,rng,1/3,20)[:,0]]).tolist()
    print('Rendering measured panels',flush=True)
    subprocess.run([str(plot_python()),str(Path(__file__).resolve()),'--render-stdin','--operating-mode','REVIEW','--acknowledge-illustrative'],
                   input=json.dumps(payload,allow_nan=False).encode(),check=True,cwd=OUT)
    write(OUT/'figure_runtime.json',dict(seconds=perf_counter()-start))


def draw(d):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    import xml.etree.ElementTree as ET
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'bold','axes.titlepad':10,'axes.edgecolor':'#8b9aa9','axes.labelcolor':'#19324b',
        'text.color':'#18344e','axes.grid':True,'grid.alpha':.19,'axes.axisbelow':True,'svg.fonttype':'none'})
    blue,orange,green = '#295ea0','#c35122','#007a68'
    colors = dict(Grid=blue,Sobol=orange,NSGA=green)
    names = dict(Grid='Grid',Sobol='Sobol',NSGA='NSGA-II')
    dest = Path('figures')
    dest.mkdir(exist_ok=True)
    thumbs = []
    def panels(title,n=2):
        fig,ax = plt.subplots(1,n,figsize=(12,4.9),squeeze=False)
        fig.subplots_adjust(left=.085,right=.967,bottom=.205,top=.77,wspace=.38 if n==3 else .3)
        fig.text(.04,.905,title,fontsize=17,weight='bold')
        return ax[0]
    def finish(key,note):
        fig = plt.gcf()
        fig.text(.04,.04,'ILLUSTRATIVE SYNTHETIC RESPONSE     /     '+note,fontsize=9,color='#456176')
        print(key,flush=True)
        for ext in ['png','svg']:
            file = dest/(key+'.'+ext)
            fig.savefig(file,dpi=170)
            if ext=='png':
                with Image.open(file) as im:
                    im.load()
                    thumbs.append(im.convert('RGB').resize((480,196)))
            else:
                if not ET.parse(file).getroot().tag.endswith('svg'):
                    raise ValueError(file)
        plt.close(fig)
    def labels(a,title,x,y):
        a.set(title=title,xlabel=x,ylabel=y)
    def legend(a):
        a.legend(fontsize=8,framealpha=.92,loc='best')
    def line(a,x,y,label,color=green):
        a.plot(x,y,'o-',ms=4,lw=1.6,label=label,color=color)
    a, = panels('NSGA-II   /   From random decisions to a feasible archive',1)
    a.axis('off')
    for j,t in enumerate(['Uniform start','Evaluate once','Rank by feasibility','Crowding','Survive']):
        x = .09+j*.205
        a.text(x,.75,t,ha='center',va='center',bbox=dict(boxstyle='round,pad=.7',fc='#e1f3ee',ec=green))
        if j:
            a.annotate('',xy=(x-.078,.75),xytext=(x-.128,.75),arrowprops=dict(arrowstyle='->',color=green))
    a.annotate('',xy=(.295,.65),xytext=(.91,.65),arrowprops=dict(arrowstyle='->',connectionstyle='arc3,rad=-.28',color=blue))
    a.text(.60,.19,'Tournament  →  bounded crossover  →  mutation  →  combine with parents after evaluation',ha='center',color=blue)
    a.text(.5,-.04,'All feasible evaluations  →  external archive for analysis only',ha='center',weight='bold')
    finish('01_workflow','Educational diagram   ·   Independent target streams   ·   Supplementary anchors enter analysis only')
    x,y,z = [np.array(d[k]) for k in ('initial','final','external')]
    a,b = panels('Selection and variation   /   Operator examples')
    r,c = np.array(d['example']).T
    for mask,label,color in [(r==0,'Rank 1',green),(r==1,'Rank 2',blue),(r>1,'Later',orange)]:
        a.scatter(x[mask,17],x[mask,16],s=22,c=color,label=label)
    a.scatter(x[(r==0)&(c<0),17],x[(r==0)&(c<0),16],s=85,facecolors='none',edgecolors='black',label='Boundary')
    labels(a,'Projected ranks and crowding boundaries','Burden index','Profit (EUR)')
    legend(a)
    v = np.array(d['variation'])
    b.scatter(v[:,0],v[:,1],s=13,label='After SBX',color=blue)
    b.scatter(v[:,0],v[:,2],s=11,label='After mutation',color=orange)
    b.plot([0,1],[0,1],'k:',lw=1)
    labels(b,'Bounded variation','Parent intensity','Offspring intensity')
    legend(b)
    finish('02_operators','Educational projection of GOLD initial sample   ·   Constraints omitted in ranking example   ·   Separate operator draws')
    a,b = panels('Local refinement   /   Fixed budgets and independent checks')
    cu = d['copper_refinement_results']
    line(a,range(5),[0]+[100*(l['best'][4]-cu['previous'][4]) for l in cu['levels']],'COPPER')
    labels(a,'E5  ·  Gain over historical recovery','Mesh level','Change (percentage points)')
    for e,color in [('E9',blue),('E10',orange)]:
        line(b,range(1,6),[l['delta']*1e6 for l in d['pareto_refinement_results'][e]['levels']],e,color)
    b.axhline(100,ls=':',color='black',label='Threshold')
    b.set_xticks(range(1,6),['1','2','3','4','Holdout'])
    labels(b,'Incremental hypervolume','Local round or independent check','Change × 1,000,000')
    legend(b)
    finish('03_refinement','Level zero uses the accepted E5 point   ·   Holdout excluded from the refined archives')
    base = d['base']
    profit = base['operating_profit']
    a,b = panels('E10   /   Evolution under four constraints')
    for ax,pairs in [(a,[(x,'Initial',orange),(y,'Final',green)]),(b,[(z,'External',blue),(y,'Final',green)])]:
        for block,name,color in pairs:
            ax.scatter(block[:,17],block[:,16],s=10,label=name,color=color,alpha=.7)
        ax.scatter([100],[profit],marker='*',s=90,color='black',label='Baseline')
        labels(ax,'Initial and final populations' if ax==a else 'Archive and final population','Burden index','Profit (EUR)')
        legend(ax)
    finish('04_populations','NSGA-II   ·   GOLD   ·   Seed 42   ·   N = 128   ·   Initial includes infeasible points   ·   Every third external row shown')
    cases = ['E8','E9','E10']
    for e in cases:
        a,b = panels(e+'   /   '+dict(E8='Operating profit and burden',E9='Balanced recovery trade-offs',E10='Constrained gold recovery')[e])
        for m,color in colors.items():
            f = np.array(d['fronts'][e+'_128_'+m+('_0' if m=='Grid' else '_42')])
            a.scatter(f[:,1],f[:,0],s=8,alpha=.56,color=color,label=names[m])
        a.scatter([100],[profit],marker='*',s=105,color='black',label='Baseline')
        labels(a,'Anchored archives','Burden index','Profit (EUR)')
        legend(a)
        if e=='E8':
            b.scatter(f[:,1],f[:,0]-profit,c=green,s=7)
            b.axhline(0,ls=':',color='k')
            labels(b,'NSGA-II relative to baseline','Burden index','Profit change (EUR)')
        else:
            sc=b.scatter(f[:,1],f[:,0],c=100*f[:,2 if e=='E9' else 3],cmap='viridis',s=9)
            b.scatter([100],[profit],marker='*',s=90,color='black')
            b.figure.colorbar(sc,ax=b,label=('Balanced' if e=='E9' else 'Gold')+' recovery (%)')
            labels(b,'NSGA-II third objective','Burden index','Profit (EUR)')
        finish('05_'+e,'16,384 per target   ·   Seed 42 for stochastic methods   ·   Up to 1,800 equally spaced archive rows   ·   Star marks baseline')
    h = d['history']
    budget = [v['generated'] for v in h]
    a,b,c = panels('E10   /   Population dynamics',3)
    a.plot(budget,[v['population_hv'] for v in h],color=green,label='Population')
    snapshots = [v for v in h if v['external_hv']!=None]
    line(a,[v['generated'] for v in snapshots],[v['external_hv'] for v in snapshots],'External',blue)
    labels(a,'Hypervolume','Evaluations','Normalized HV')
    legend(a)
    for ax,k,title in [(b,'fraction','Feasible fraction'),(c,'diversity','Mean control SD')]:
        ax.plot([v['g'] for v in h],[v[k] for v in h],color=green)
        labels(ax,title,'Population',title)
    finish('06_history','NSGA-II   ·   GOLD   ·   Seed 42   ·   N = 128   ·   No anchors   ·   First population is initialization')
    results = d['matched_budget_comparison']
    rows = list(results.values())
    def subset(e,m,n):
        return [v for v in rows if v['e']==e and v['method']==m and v['n']==n]
    def hv(v):
        return v['anchored']['hv']
    for k,title in [('seed','Five independent streams per stochastic method'),('budget','Quality versus nominal proposals per target'),
                    ('time','Quality versus measured search time'),('distance','Coverage of the historical archive')]:
        axes = panels(title,3)
        for ax,e in zip(axes,cases):
            for j,(m,color) in enumerate(colors.items()):
                sets = [subset(e,m,n) for n in [64,128]]
                if k=='seed':
                    vals = [hv(v) for v in sets[1]]
                    if m=='Grid':
                        ax.axhline(vals[0],ls=':',color=color,label='Grid')
                    else:
                        ax.scatter(np.arange(5),vals,color=color,label=names[m])
                        ax.boxplot(vals,positions=[5+j],widths=.5,showfliers=False,medianprops=dict(color=color))
                    ax.set_xticks([0,1,2,3,4,6,7],['42','7','19','73','101','S','N'])
                    xlabel = 'Seed and distributions'
                elif k=='time':
                    for index,group in enumerate(sets):
                        ax.scatter([v['total_seconds'] for v in group],[hv(v) for v in group],color=color,
                             marker=['o','^'][index],label=names[m] if index==0 else None)
                    ax.set_xscale('log')
                    ticks = [.02,.05,.1,.2] if e=='E8' else ([.1,.3,1] if e=='E9' else [.02,.05,.1,.3,.6])
                    ax.set_xticks(ticks,[str(t) for t in ticks])
                    ax.xaxis.set_minor_formatter(plt.NullFormatter())
                    xlabel = 'Seconds (log scale)'
                else:
                    vals = [np.mean([hv(v) if k=='budget' else d['reference_front_bias_analysis'][key]['original']
                            for key,v in results.items() if v in group]) for group in sets]
                    line(ax,[4096,16384],vals,names[m],color)
                    ax.set_xticks([4096,16384])
                    xlabel = 'Proposals per target'
            labels(ax,e,xlabel,'Mean IGD' if k=='distance' else 'Normalized HV')
            ax.ticklabel_format(axis='y',useOffset=False)
            ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        axes[-1].legend(loc='upper center',bbox_to_anchor=(.5,1.27),ncol=3,fontsize=8)
        finish('07_'+k,dict(seed='Extended budget   ·   S = Sobol, N = NSGA-II   ·   Seed labels identify independent streams, not paired observations',
            time='Circles = standard   ·   Triangles = extended   ·   NSGA-II includes generation diagnostics and checkpoints',
            budget='Anchored archive HV   ·   Means across five stochastic seeds   ·   Grid uses one design per budget',
            distance='Normalized nearest-neighbour distance, lower is better   ·   Historical reference includes Grid and Sobol')[k])
    a,b = panels('Screening   /   Coverage retained at smaller budgets')
    for e,color in zip(cases,colors.values()):
        vals = [d['candidate_screening_analysis'][e+'_'+str(i)] for i in [250,500,1000,2000]]
        for ax,k in [(a,'retention'),(b,'igd')]:
            line(ax,[v['count'] for v in vals],[v[k] for v in vals],e,color)
    labels(a,'Fraction of full hypervolume','Retained candidates','HV ratio')
    labels(b,'Mean distance to retained set','Retained candidates','Normalized IGD')
    legend(a)
    finish('08_screening','E8 capped at its full size   ·   E9 and E10 use refined archives   ·   Additional challengers held separately')
    a,b = panels('Analytical validation and computational cost')
    for j,(name,items) in enumerate(d['analytical_benchmark_results'].items()):
        for item in items:
            a.plot([j-.15,j+.15],[item['initial'],item['final']],color=blue,alpha=.6,marker='o',ms=3)
    a.set_yscale('log')
    a.set_xticks(range(5),list(d['analytical_benchmark_results']))
    labels(a,'Initial (left) to final (right)','Benchmark','Mean residual (log scale)')
    parts = ['evaluation','survival_inclusive','crossover','mutation','serialization','hv','archive']
    values = [sum(v['timings'][k] for v in rows if v['method']=='NSGA') for k in parts]
    b.barh(['Evaluation','Survival','SBX','Mutation','Checkpoint','HV','Archive'],values,color=green)
    labels(b,'NSGA-II measured components','Seconds across runs','')
    finish('09_validation','Five benchmark seeds   ·   Residual definitions differ by problem   ·   Timings exclude unlisted overhead')
    a,b = panels('Resources   /   Observed process memory and throughput')
    for ax,k,unit in [(a,'peak_MiB','Process high-water mark (MiB)'),(b,'per_second','Evaluations / second')]:
        for j,m in enumerate(colors):
            group = [v[k] for v in rows if v['method']==m]
            ax.scatter(np.full(len(group),j),group,color=colors[m],alpha=.65)
        ax.set_xticks(range(3),names.values())
        labels(ax,'Comparison process' if ax==a else 'Search including diagnostics','Method',unit)
    finish('10_resources','Memory accumulates over the comparison process   ·   It cannot be attributed to a method in isolation')
    sheet = Image.new('RGB',(960,196*((len(thumbs)+1)//2)),'#eeeeee')
    for j,im in enumerate(thumbs):
        sheet.paste(im,(480*(j%2),196*(j//2)))
    sheet.save('preview.png')


if __name__=='__main__':
    if sys.argv[1:]==['--render-stdin','--operating-mode','REVIEW','--acknowledge-illustrative']:
        draw(json.load(sys.stdin))
    else:
        prepare()


