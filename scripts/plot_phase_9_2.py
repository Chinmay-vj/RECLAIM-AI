"""Review-only plots of saved diagnostics, never a search or fitted feasible region."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

OUT = Path(__file__).resolve().parents[1]/'reports/phase_9_2'
FIG = OUT/'figures'
TEAL,ORANGE,BLUE = '#006b69','#b34821','#384b91'


def read(name):
    return json.loads((OUT/(name+'.json')).read_bytes())


def finish(fig,name,title):
    fig.suptitle(title,x=.08,y=.98,ha='left',weight='bold',fontsize=15)
    fig.text(.08,.018,'BARMO  9.2    /    ILLUSTRATIVE SYNTHETIC RESPONSE    /    REVIEW    /    1 kg PCB',
             fontsize=8,color='#455167')
    fig.tight_layout(rect=(.025,.055,.99,.94))
    for ext in ('png','svg'):
        fig.savefig(FIG/(name+'.'+ext),dpi=180,metadata={'Date':None} if ext=='svg' else {})
    plt.close(fig)
    print('Rendered',name,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operating-mode',choices=['REVIEW'],required=True)
    p.add_argument('--acknowledge-illustrative',action='store_true',required=True)
    p.parse_args()
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
                         'svg.hashsalt':'barmo92','font.size':10})
    report = read('objective_dependency_analysis')
    rows = report['records']
    selected = [next(r for r in rows if r['label']==name) for name in
                ('Balanced ref','Balanced low','Balanced high','Balanced repeat','Balanced mixed',
                 'Copper priority','Gold priority','Silver priority','Gold full')]
    labels = ['Reference','Low intensity','High intensity','Reprocess','Mixed','Cu priority',
              'Au priority','Ag priority','Au full']
    y = np.arange(len(labels))
    def values(key,data=selected):
        return np.array([r['metrics'][key] for r in data])
    def panels(name,title,delta=False):
        fig,axes = plt.subplots(1,3,sharey=True,figsize=(10,5.7))
        for ax,k,unit in zip(axes,['operating_profit','balanced_recovery','resource_burden'],
                             ['Profit (EUR)','Balanced (%)' if not delta else 'Balanced (pp)','Burden (index)']):
            v = values(k)*(100 if k=='balanced_recovery' else 1)
            if delta:
                v -= v[0]
                ax.barh(y,v,color=[TEAL if x>=0 else ORANGE for x in v])
            else:
                ax.scatter(v,y,c=TEAL,s=47)
            ax.axvline(v[0],ls=':',color='#283548')
            ax.set(xlabel=unit,yticks=y,yticklabels=labels)
            ax.grid(axis='y',alpha=.17)
        axes[0].invert_yaxis()
        finish(fig,name,title)
    panels('01_levels','Objective values for fixed demonstrations')
    def scatter(name,title,x,ykey,xlabel,ylabel,mask=False):
        fig,ax = plt.subplots(figsize=(8,5.3))
        for label,color in ([(True,TEAL),(False,ORANGE)] if mask else
                            zip(['Balanced','Gold','Copper','Silver'],[TEAL,ORANGE,BLUE,'#99416f'])):
            subset = [r for r in rows if (r['feasibility']['feasible'] if mask else r['label'].split()[0])==label]
            ax.scatter(values(x,subset),values(ykey,subset),color=color,alpha=.78,s=58,
                       label=('Feasible' if label else 'Violates limits') if mask else label)
        ax.scatter(values(x)[0],values(ykey)[0],s=150,marker='D',edgecolors='black',
                   facecolors='none',label='Reference')
        ax.set(xlabel=xlabel,ylabel=ylabel)
        ax.legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
        ax.grid(alpha=.2)
        finish(fig,name,title)
    scatter('02_profit','Profit and burden across process targets','resource_burden',
            'operating_profit','Resource burden (index)','Operating profit (EUR)')
    for name,title,keys,legend in [
        ('03_metals','Recovery by metal',['Cu','Au','Ag'],['Cu','Au','Ag']),
        ('04_means','Equal-weight and worst-metal diagnostics',['arithmetic','balanced_recovery','minimum'],
         ['Arithmetic','Geometric','Minimum'])]:
        fig,ax = plt.subplots(figsize=(9,5.6))
        for offset,k,text,color in zip([-.2,0,.2],keys,legend,[TEAL,ORANGE,BLUE]):
            ax.scatter(values(k)*100,y+offset,color=color,s=40,label=text)
        ax.set(yticks=y,yticklabels=labels,xlabel='Recovery (%)')
        ax.invert_yaxis()
        ax.grid(alpha=.16)
        ax.legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
        finish(fig,name,title)
    panels('05_changes','Changes from the same-mass reference',True)
    rules = ['Budget','Profit','Burden','Cu','Au','Ag']
    for name,key,title in [('06_limits','feasible','Individual limits   /   teal passes, orange fails'),
                          ('07_violations','normalized','Tolerance-adjusted violations by limit')]:
        a = np.array([[v[key] for v in r['feasibility']['constraints'].values()] for r in selected])
        fig,ax = plt.subplots(figsize=(9,5.8))
        binary = key=='feasible'
        im = ax.imshow(a,aspect='auto',cmap=ListedColormap([ORANGE,TEAL]) if binary else 'Blues')
        ax.set(yticks=y,yticklabels=labels,xticks=np.arange(6),xticklabels=rules)
        for (j,k),v in np.ndenumerate(a):
            text = ('Pass' if v else 'Fail') if binary else f'{v:.3f}'
            ax.text(k,j,text,ha='center',va='center',color='white' if binary or v>.55*a.max() else 'black')
        if not binary:
            fig.colorbar(im,ax=ax,label='Dimensionless violation')
        finish(fig,name,title)
    fig,ax = plt.subplots(figsize=(9,8))
    labels2 = ['Profit','Cost','Gross','Payable','Cu','Au','Ag','Balanced','Tracked','Loss','Burden']
    a = np.array(report['pooled']['pearson'])
    im = ax.imshow(a,cmap='RdBu',vmin=-1,vmax=1)
    ax.set_xticks(range(11),labels2,rotation=45,ha='right')
    ax.set_yticks(range(11),labels2)
    for (j,k),v in np.ndenumerate(a):
        ax.text(k,j,f'{v:.2f}',fontsize=8,ha='center',va='center',color='white' if abs(v)>.65 else 'black')
    fig.colorbar(im,ax=ax,label='Pearson r',shrink=.75)
    finish(fig,'08_correlations','Pooled diagnostic correlations with repeated centers')
    fig,axes = plt.subplots(1,3,figsize=(10,4.8),sharey=True)
    for ax,k,j,text in zip(axes,['operating_profit','balanced_recovery','resource_burden'],[0,-2,-1],
                           ['Profit (EUR)','Balanced fraction','Burden index']):
        x = values(k,rows)
        z = [r['normalized'][j] for r in rows]
        ax.scatter(x,z,color=TEAL)
        ax.scatter(x[0],z[0],facecolors='none',edgecolors=ORANGE,s=110,label='Reference')
        ax.set_xlabel(text)
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Normalized minimization score')
    axes[0].legend(frameon=False,loc='upper left')
    finish(fig,'09_normalization','Fixed bounds preserve objective direction')
    scatter('10_cost','Overlapping expense and exposure measures','resource_burden','expenditure',
            'Resource burden (index)','Operating expenditure (EUR)')
    scatter('11_feasibility','Six simultaneous limits on isolated demonstrations','balanced_recovery',
            'operating_profit','Balanced recovery fraction','Operating profit (EUR)',True)
    fig,ax = plt.subplots(figsize=(8,5.2))
    timings = read('performance_metrics')['batches']
    for key,text,color in [('phase91_per_s','9.1 numerical path',BLUE),('phase92_per_s','9.2 with constraints',TEAL)]:
        ax.loglog([a['n'] for a in timings],[a[key] for a in timings],marker='o',label=text,color=color)
    ax.set(xlabel='Rows per call',ylabel='Measured rows per second')
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    finish(fig,'12_throughput','Like-for-like numerical workload by batch size')


if __name__=='__main__':
    main()
