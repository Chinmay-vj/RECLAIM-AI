"""Static diagnostics from saved Phase 9.1 review data."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/'reports/phase_9_1'
OUT = ROOT/'figures'
COLORS = ['#02696a','#bc592b','#464d99','#852d66','#506634']


def read(name):
    return json.loads((ROOT/(name+'.json')).read_bytes())


def finish(fig,name,title):
    fig.suptitle(title,fontsize=15,fontweight='bold',x=.12,ha='left',y=.98)
    fig.text(.12,.015,'BARMO  9.1    /    ILLUSTRATIVE SYNTHETIC RESPONSE    /    1 kg PCB    /    REVIEW',
             fontsize=8,color='#45576a')
    fig.tight_layout(rect=(.04,.06,.99,.94))
    for ext in ('png','svg'):
        fig.savefig(OUT/(name+'.'+ext),dpi=190,metadata={'Date':None} if ext=='svg' else {})
    plt.close(fig)
    print('Rendered',name,flush=True)


def lines(name,title,xlabel,ylabel,ys,labels,ref=.5):
    fig,ax = plt.subplots(figsize=(8,4.9))
    ax.axvline(ref,color='#566472',ls=':',lw=1.5,label='Reference')
    for y,label,color in zip(ys,labels,COLORS):
        ax.plot(np.linspace(0,1,101),y,label=label,color=color,lw=2.3)
        ax.scatter(ref,y[round(ref*100)],color=color,zorder=4,edgecolor='white')
    ax.set(xlabel=xlabel,ylabel=ylabel)
    ax.legend(frameon=False,ncol=2)
    finish(fig,name,title)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operating-mode',choices=['REVIEW'],required=True)
    p.add_argument('--acknowledge-illustrative',action='store_true',required=True)
    p.parse_args()
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
                         'grid.alpha':.18,'svg.hashsalt':'barmo91','axes.axisbelow':True})
    data = {k:np.array(v).T for k,v in read('response_analysis')['values'].items()}
    i,r = data['intensity'],data['residual']
    metals = ['Copper','Gold','Silver']
    lines('01_recovery','Primary recovery rises with intensity','Processing intensity','Recovery (%)',
          100*i[:3],metals)
    lines('02_cost','Processing expenditure increases convexly','Processing intensity','Operating cost (EUR)',
          [i[11]],['Expenditure'])
    lines('03_profit','Payable value and effort costs compete','Processing intensity','Operating profit (EUR)',
          [i[12]],['Profit'])
    lines('04_priority','Gold priority trades off copper and silver','Gold priority','Recovery (%)',
          100*data['gold'][:3],metals)
    lines('05_increment','Additional recovery comes from residual inventory','Reprocessing effort',
          'Additional recovery (percentage points)',100*(r[:3]-r[:3,:1]),metals,0)
    lines('06_residual','Less tracked metal remains unrecovered','Reprocessing effort','Tracked residual (g)',
          [r[6:9].sum(axis=0)],['Cu + Au + Ag'],0)
    fig,ax = plt.subplots(figsize=(8,4.9))
    for y,name,ref,color in zip([i[13],data['gold'][13],r[13]],['Intensity','Gold priority','Reprocessing'],[.5,.5,0],COLORS):
        ax.plot(np.linspace(0,1,101),y,label=name,color=color,lw=2.3)
        ax.scatter(ref,100,color=color,edgecolor='white',zorder=4)
    ax.axhline(100,ls=':',color='gray',label='Reference')
    ax.set(xlabel='Control value',ylabel='Dimensionless index')
    ax.legend(frameon=False)
    finish(fig,'07_proxy','Burden responds differently to each control')
    cases = read('baseline_comparison')
    fig,axes = plt.subplots(1,3,figsize=(10,5))
    labels = ['baseline','gold','balanced','high']
    for ax,key,label in zip(axes,('total_recovered_g','profit_eur','resource_index'),
                            ('Tracked metal (g)','Profit (EUR)','Burden index')):
        values = [float(cases[n]['candidate'][key]) for n in labels]
        ax.bar(labels,values,color=COLORS[:4])
        ax.axhline(values[0],ls=':',color='black')
        ax.set_title(label)
        ax.tick_params(axis='x',rotation=35)
        ax.bar_label(ax.containers[0],fmt='%.2f',fontsize=8)
        ax.set_ylim(0,max(values)*1.2)
    finish(fig,'08_comparison','Selected demonstrations and reference levels')
    sensitivity = read('assumption_sensitivity')
    fig,axes = plt.subplots(1,2,figsize=(10,5))
    for ax,name in zip(axes,['gold','high']):
        for (group,row),color in zip(sensitivity['cases'][name].items(),COLORS):
            ax.plot([-20,-10,0,10,20],row['profit_delta_eur'],marker='o',label=group,color=color)
        ax.axhline(0,color='black',ls=':')
        ax.axvline(0,color='gray',ls=':')
        ax.set(title=name.title(),xlabel='Coefficient group change (%)',ylabel='Profit vs baseline (EUR)')
    axes[1].legend(fontsize=8,frameon=False)
    finish(fig,'09_sensitivity','Profit sensitivity with historical prices held fixed')
    grid = read('variable_interaction_analysis')['balanced']
    fig,ax = plt.subplots(figsize=(8,5.3))
    ax.grid(False)
    image = ax.imshow(grid,origin='lower',extent=(-.05,1.05,-.05,1.05),aspect='auto',cmap='viridis')
    ax.scatter(.5,0,marker='D',c='white',edgecolor='black',label='Reference')
    ax.legend(loc='upper left')
    ax.set(xlabel='Processing intensity',ylabel='Reprocessing effort')
    fig.colorbar(image,ax=ax,label='Tracked recovery (g)')
    finish(fig,'10_interaction','Balanced controls share a finite residual inventory')


if __name__=='__main__':
    main()
