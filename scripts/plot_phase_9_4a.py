"""Render verified summary data with the existing plotting environment."""
from pathlib import Path
import sys
import json
import subprocess
from time import perf_counter
import numpy as np


def prepare():
    from run_uncertainty_simulation import Review, Store, parser, OUT, read, write, require, METALS
    from phase8_paths import plot_python
    a = parser().parse_args()
    r = Review(a.operating_mode,a.acknowledge_illustrative)
    require(not (OUT/'artifact_fingerprints.json').exists(),'Sealed')
    start = perf_counter()
    def report(k):
        return read(OUT/(k+'.json'))
    store = Store(r,OUT,replay=True)
    b = store.bank('bank_panel',100000,94003,'panel')
    def hist(x):
        count,edges = np.histogram(x,40)
        return [count.tolist(),edges.tolist()]
    histograms = {k:hist(x[:10000]) for k,x in zip(b.meta['columns'],b.raw.T)}
    profits = {}
    for name in ['expanded_A','expanded_C','expanded_D','expanded_I','remaining']:
        receipt = read(OUT/'checkpoints'/(name+'.json'))
        from run_uncertainty_simulation import digest
        require(digest(OUT/receipt['archive'])==receipt['sha256'],'Plot input drift')
        with np.load(OUT/receipt['archive'],allow_pickle=False) as z:
            for k in z.files:
                if k.endswith('operating_profit'):
                    profits[k[0]] = hist(z[k])
            if name=='expanded_D':
                histograms['gain'] = hist(z['D_profit_gain'])
            if name=='expanded_A':
                histograms['tracked'] = hist(z['A_tracked'])
                histograms['available'] = hist(b.available[:10000].sum(1))
    data = dict(hist=histograms,profit=profits,dist=dict(r.dist),k=r.costs['processing']*r.p._k['cost_r'],
        base=report('representative_candidate_registry'),panel=report('candidate_simulation_statistics')['panel_10000'],
        events=report('constraint_uncertainty_validation')['I']['events'],res=report('numerical_precision_validation'),
        conv=report('convergence_diagnostics')['checkpoints'],trials=report('memory_scaling_analysis'),
        sensitivity=report('coefficient_sensitivity_results'),cost=report('alternative_cost_results'),
        crn=report('common_random_number_validation'),coeff=list(r.p._k),
        historic=report('phase_8_3_reproduction')['prefix'],old=read(OUT.parent/'phase_8_3/extended_simulation_statistics.json'))
    subprocess.run([str(plot_python()),str(Path(__file__).resolve()),'--render','--operating-mode','REVIEW',
         '--acknowledge-illustrative'],input=json.dumps(data,allow_nan=False).encode(),cwd=OUT,check=True)
    write(OUT/'plot_runtime.json',dict(seconds=perf_counter()-start))


def render(d):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    import xml.etree.ElementTree as ET
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
        'grid.alpha':.18,'axes.axisbelow':True,'axes.titleweight':'bold','axes.titlepad':10,
        'axes.edgecolor':'#a1aeba','text.color':'#16344c','axes.labelcolor':'#16344c','svg.fonttype':'none'})
    blue,teal,amber,red = '#285a9a','#007b70','#bd6909','#b44049'
    colors = dict(zip('ABCDEFGHIJKL',[blue,'#746b8d',teal,amber,'#864d91',amber,'#a95336','#586372',red,
                                    '#665087','#547730','#584039']))
    metals = {'Cu':'#b05224','Au':'#b58800','Ag':'#566b8b'}
    folder = Path('figures')
    folder.mkdir(exist_ok=True)
    thumbs = []
    def panels(title,n=2):
        fig,axes = plt.subplots(1,n,figsize=(12.6,5.3),squeeze=False)
        fig.subplots_adjust(left=.092,right=.964,bottom=.21,top=.785,wspace=.37)
        fig.text(.04,.91,title,fontsize=17,weight='bold')
        return axes[0]
    def finish(key,note):
        print('Rendering',key,flush=True)
        fig = plt.gcf()
        fig.text(.04,.045,'ILLUSTRATIVE SYNTHETIC RESPONSE     /     '+note,fontsize=9,color='#405d76')
        for ext in ['png','svg']:
            path = folder/(key+'.'+ext)
            fig.savefig(path,dpi=160)
            if ext=='png':
                with Image.open(path) as image:
                    image.load()
                    thumbs.append(image.convert('RGB').resize((504,212)))
            else:
                if not ET.parse(path).getroot().tag.endswith('svg'):
                    raise ValueError('SVG structure')
        plt.close(fig)
    def labels(a,title,x,y):
        a.set(title=title,xlabel=x,ylabel=y)
    def line(a,x,y,k):
        a.plot(x,y,'o-',ms=4,color=colors[k],label=k)
    def show(a):
        a.legend(fontsize=8,loc='best')
    def stair(a,h,color,name,scale=1):
        a.stairs(h[0],np.array(h[1])*scale,color=color,label=name,lw=1.8)
    def distribution(a,k,color,name,scale=1):
        stair(a,d['hist'][k],color,name,scale)
        a.axvline(d['dist'][k][1]*scale,color='black',lw=1,ls=':')
    a, = panels('Simulation architecture   /   One draw, shared across decisions',1)
    a.axis('off')
    for index,(name,detail) in enumerate([('Scenario bank','Feed mass, fractions\nand baseline recovery'),
            ('Candidate response','Log odds, then residual\nreprocessing'),
            ('Accounting','Metal balance, EUR\nand signed constraints'),('Diagnostics','Paired gains, quantiles\nand feasibility')]):
        x = .12+index*.25
        a.text(x,.67,name,fontsize=12,ha='center',weight='bold',color=teal)
        a.text(x,.43,detail,ha='center',va='center',bbox=dict(boxstyle='round,pad=.9',fc='#e9f5f3',ec=teal))
        if index:
            a.annotate('',xy=(x-.10,.43),xytext=(x-.15,.43),arrowprops=dict(arrowstyle='->',color=blue))
    a.text(.5,.05,'Fixed coefficient and cost variants reuse one bank. Each variant is summarized separately.',ha='center')
    finish('01_architecture','Educational diagram   ·   Independent named input streams   ·   No random model weights')
    a,b = panels('Feed accounting   /   Shared variation in mass and available metal')
    distribution(a,'mass',blue,'Mass')
    labels(a,'Feed mass','Grams per batch','Draw count')
    for key,c in [('available',blue),('tracked',teal)]:
        stair(b,d['hist'][key],c,'Available' if key=='available' else 'Recovered')
    labels(b,'Three tracked metals at neutral controls','Grams per batch','Draw count')
    show(b)
    finish('02_mass','10,000 shared draws   ·   Triangular mass 990 / 1,000 / 1,010 g   ·   Dotted line marks the mode')
    for mode,title in [('composition','Metal composition   /   Relative variation around historical fractions'),
                       ('recovery','Primary recovery   /   Neutral decision distributions')]:
        axes = panels(title,3)
        for a,(m,c) in zip(axes,metals.items()):
            key = m if mode=='composition' else m+'_efficiency'
            scale = 100 if mode=='recovery' or m=='Cu' else 1e6
            distribution(a,key,c,m,scale)
            labels(a,m,'Percent' if scale==100 else 'mg / kg of feed','Draw count')
            a.xaxis.set_major_locator(MaxNLocator(5))
        finish('03_'+mode,'10,000 shared draws   ·   Dotted modes   ·   Triangular inputs with '+
            ('±10% relative width' if mode=='composition' else '±5 percentage points'))
    a,b = panels('Historical compatibility   /   Replaying the seed-42 baseline')
    for k,c in [('profit',teal),('gross',blue)]:
        ref = d['old'][k]['mean']
        a.plot(['10k','100k','200k'],[100*(x[k]['mean']-ref) for x in d['historic'].values()],'o-',label=k,color=c)
    a.axhline(0,ls=':',color='black')
    labels(a,'Change from archived 200k mean','Nested draws','Euro cents per batch')
    show(a)
    keys = ['gross','revenue','cost','profit']
    y = np.arange(4)
    b.scatter([d['old'][k]['mean'] for k in keys],y,s=100,facecolors='none',edgecolors=blue,label='Archived')
    b.scatter([d['historic']['200000'][k]['mean'] for k in keys],y,s=14,c=red,label='Reproduced')
    b.set_yticks(y,['Gross','Payable','Cost','Profit'])
    labels(b,'Full bank means','EUR per batch','')
    show(b)
    finish('04_reproduction','200,000 historical draws   ·   Overlapping markers indicate identical means')
    a,b = panels('Operating profit   /   Representative configurations')
    for k in 'ACDI':
        stair(a,d['profit'][k],colors[k],k)
    labels(a,'Original quadratic cost','Profit (EUR per batch)','Draw count')
    show(a)
    for j,k in enumerate('ABCDEGHIJKL'):
        m = d['panel'][k]['metrics']['operating_profit']
        b.hlines(j,m['p2.5'],m['p97.5'],color=colors[k],lw=2)
        b.scatter(m['mean'],j,color=colors[k],s=20,label='Mean' if j==0 else None)
        b.scatter(d['base'][k]['metrics']['operating_profit'],j+.18,color='black',marker='|',s=42,label='Point' if j==0 else None)
    b.set_yticks(range(11),list('ABCDEGHIJKL'))
    labels(b,'Central 95% simulation intervals','Profit (EUR per batch)','Role')
    show(b)
    finish('05_profit','10,000 paired draws   ·   A neutral, C evolutionary profit, D equal burden, I constrained gold   ·   F duplicates D')
    a,b = panels('Paired comparisons   /   Profit gain and joint feasibility')
    stair(a,d['hist']['gain'],amber,'D minus A')
    a.axvline(0,ls=':',color='black')
    labels(a,'E2 gain over neutral  ·  10,000 draws','EUR per batch','Draw count')
    keys = ['pass_max_expenditure_eur','pass_min_profit_eur','pass_min_cu_recovery','pass_max_resource_burden','feasible']
    vals = [100*d['events'][k]['frequency'] for k in keys]
    bars = b.barh(['Expense','Profit','Copper','Burden','Joint'],vals,color=[blue]*4+[red])
    b.bar_label(bars,fmt='%.2f%%',padding=4)
    b.set_xlim(0,122)
    labels(b,'E10 gold  ·  100,000 draws','Pass frequency (%)','')
    finish('06_constraints','Original quadratic cost   ·   Observed frequencies are conditional on the specified illustrative bank')
    a,b = panels('Response sensitivity   /   E10 gold decision')
    data = [v for v in d['sensitivity'] if v['label']=='I']
    def find(name):
        return next(x for x in data if x['profile']==name)
    factors = [.8,.9,1,1.1,1.2]
    for m,c in metals.items():
        a.plot([-20,-10,0,10,20],[100*find('nominal' if f==1 else 'rate_'+str(f))['change_'+m]
                for f in factors],'o-',label=m,color=c)
    labels(a,'Residual effectiveness','Rate perturbation (%)','Recovery change (percentage points)')
    show(a)
    pairs = [(name,find(name+'_0.8')['change_operating_profit'],find(name+'_1.2')['change_operating_profit']) for name in d['coeff']]
    pairs.sort(key=lambda v:abs(v[2]-v[1]))
    for j,(name,low,high) in enumerate(pairs):
        b.barh(j,low,color=blue,label='−20%' if not j else None)
        b.barh(j,high,color=amber,label='+20%' if not j else None)
    b.set_yticks(range(len(pairs)),[v[0] for v in pairs])
    b.axvline(0,color='black',lw=.7)
    labels(b,'One coefficient at a time','Mean profit change (EUR per batch)','')
    show(b)
    finish('07_coefficients','4,096 shared draws   ·   Changes from nominal   ·   Zero bars for burden coefficients reflect fixed economic inputs')
    a,b = panels('Model form   /   Pricing residual reprocessing')
    x = np.linspace(0,1,101)
    for w in [0,.25,.5,.75,1]:
        a.plot(x,d['k']*(w*x+(1-w)*x*x),label=f'{w:g}')
    labels(a,'Reprocessing contribution by linear weight','Effort','EUR per kg of feed')
    show(a)
    for k in 'CDEGI':
        series = sorted([v for v in d['cost'] if v['label']==k],key=lambda v:v['weight'])
        line(b,[v['weight'] for v in series],[v['gain'] for v in series],k)
    b.axhline(0,color='black',ls=':')
    labels(b,'Mean gain over neutral','Linear weight','EUR per batch')
    show(b)
    finish('08_cost','Left shows analytical curves   ·   Right uses 4,096 paired draws   ·   Weight zero preserves the original quadratic')
    a,b = panels('Estimator precision   /   Paired and independent streams')
    for key,color in [('paired',teal),('independent',blue)]:
        a.scatter(np.arange(1,33),d['crn'][key],s=18,label=key,color=color)
    labels(a,'E2 mean gain  ·  1,024 draws per bank','Repetition','EUR per batch')
    show(a)
    for key,c in [('feasible',red),('pass_max_expenditure_eur',blue)]:
        items = [x for x in d['conv'] if x['candidate']=='I' and x['metric']==key]
        b.errorbar([v['draws']/1000 for v in items],[100*v['value'] for v in items],
            yerr=[196*v['mcse'] for v in items],color=c,fmt='o-',capsize=3,label='Joint' if c==red else 'Expense')
    labels(b,'E10 nested checkpoints','Draws (thousands)','Pass frequency (%)')
    show(b)
    finish('09_precision','32 repetitions on the left   ·   Right bars show ±1.96 Monte Carlo standard errors, conditional on the model')
    a,b = panels('Computation   /   Candidate and scenario chunk sizes')
    labels_x = [str(v['cb'])+' × '+str(v['sb']) for v in d['trials']]
    for ax,key,unit,scale in [(a,'per_second','Million evaluations per second',1e-6),(b,'sampled_rss','MiB',1)]:
        ax.barh(np.arange(6),[v[key]*scale for v in d['trials']],color=[blue]*3+[teal]*3)
        ax.set_yticks(np.arange(6),labels_x)
        labels(ax,'Kernel throughput' if ax==a else 'Maximum sampled process RSS',unit,'')
    finish('10_resources','Blue 32 × 4,096 workload   ·   Green 128 × 10,000   ·   Candidate × scenario chunks   ·   Excludes full quantiles')
    a,b = panels('Numerical checks   /   Stability and identity residuals')
    for k in 'ACDI':
        group = [v for v in d['conv'] if v['candidate']==k and v['metric']=='operating_profit']
        line(a,[v['draws']/1000 for v in group],[v['value'] for v in group],k)
    labels(a,'Nested estimates','Draws (thousands)','Mean profit (EUR per batch)')
    show(a)
    keys = ['feed_error','metal_error','gross_error','payable_error','profit_error']
    b.barh(['Feed (g)','Metal (g)','Gross (EUR)','Payable (EUR)','Profit (EUR)'],[d['res']['maxima'][k]/1e-10 for k in keys],color=teal)
    b.set_xscale('log')
    b.axvline(1,ls=':',color='black')
    labels(b,'Largest observed absolute residual','Fraction of numerical tolerance (log scale)','')
    finish('11_residuals','Original cost for nested checkpoints   ·   Reference line on right marks the 1e−10 native-unit tolerance')
    sheet = Image.new('RGB',(1008,212*((len(thumbs)+1)//2)),'#e9eef0')
    for j,image in enumerate(thumbs):
        sheet.paste(image,((j%2)*504,(j//2)*212))
    sheet.save('preview.png')


if __name__=='__main__':
    if sys.argv[1:]==['--render','--operating-mode','REVIEW','--acknowledge-illustrative']:
        render(json.load(sys.stdin))
    else:
        prepare()
