"""Render the authenticated campaign's illustrative results in the plotting environment."""
from pathlib import Path
import argparse
import json
import xml.etree.ElementTree as ET
from time import perf_counter
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm

OUT = Path(__file__).resolve().parents[1]/'reports/phase_9_3a'
FIG = OUT/'figures'
TEAL,BLUE,ORANGE,INK = '#006d69','#375596','#b14519','#172c43'


def read(name):
    return json.loads((OUT/(name+'.json')).read_bytes())


def chart(title,subtitle,size=(8.6,5.5)):
    fig,ax = plt.subplots(figsize=size)
    fig.text(.09,.932,title,fontsize=16,weight='bold',color=INK)
    fig.text(.09,.877,subtitle,fontsize=9,color='#364f67')
    fig.text(.09,.024,'BARMO   /   9.3A     •     ILLUSTRATIVE SYNTHETIC RESPONSE     •     REVIEW     •     1 kg PCB',
             fontsize=8,color='#435b70')
    ax.grid(alpha=.15)
    return fig,ax


def finish(fig,name):
    fig.tight_layout(rect=(.025,.06,.99,.855))
    for ext in ('png','svg'):
        fig.savefig(FIG/(name+'.'+ext),dpi=170,metadata={'Date':None} if ext=='svg' else {})
    plt.close(fig)
    print('Rendered',name,flush=True)


def ref(ax,x,y):
    ax.scatter(x,y,marker='D',s=74,facecolor='white',edgecolor=INK,lw=1.6,label='Reference',zorder=9)


def main():
    start = perf_counter()
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
                        'font.size':10,'svg.hashsalt':'barmo93a'})
    r = read('search_summary')
    runs = r['runs']
    f = np.load(OUT/'search_fronts.npz')
    data = np.load(OUT/'plot_inputs.npz')
    b = r['baseline']
    profit = b['operating_profit']
    gm = b['balanced_recovery']
    for name,title,key,sub in [('01_grid','Deterministic grid coverage','grid','21 × 21 grid'),
                               ('02_sobol','Scrambled Sobol coverage','sobol','1,024 generated points, seed 42')]:
        fig,ax = chart(title,'BALANCED   /   priority fixed at 0.5   /   '+sub)
        x = data[key]
        ax.scatter(*x.T,s=9,color=TEAL,label='Generated')
        ax.scatter(*data['anchors'].T,marker='s',facecolors='none',edgecolors=ORANGE,s=90,label='Common anchors')
        ref(ax,.5,0)
        ax.set(xlabel='Processing intensity',ylabel='Reprocessing effort')
        ax.legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
        finish(fig,name)
    X = data['slice']
    fig,ax = chart('Intensity and reprocessing interact','GOLD   /   priority fixed at 0.5   /   five effort slices')
    for j in (0,10,25,40,50):
        ax.plot(X[:,j,0],100*X[:,j,3],label=f'Effort {j/50:.1f}',color=plt.cm.viridis(.12+.72*j/50))
    ref(ax,.5,gm*100)
    ax.set(xlabel='Processing intensity',ylabel='Balanced recovery (%)')
    ax.legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
    finish(fig,'03_response')
    for k,title,unit,name in [(2,'Gold recovery','Recovery (%)','04_gold'),(4,'Operating profit','EUR','05_profit'),
                              (5,'Resource burden','Index','06_burden')]:
        fig,ax = chart(title+' across the control grid','GOLD   /   priority fixed at 0.5   /   51 × 51 evaluated slice')
        ax.grid(False)
        z = X[:,:,k]*(100 if k==2 else 1)
        im = ax.pcolormesh(X[:,:,0],X[:,:,1],z,shading='nearest',cmap='viridis')
        fig.colorbar(im,ax=ax,label=unit)
        ref(ax,.5,0)
        ax.set(xlabel='Processing intensity',ylabel='Reprocessing effort',ylim=(-.035,1.015))
        ax.legend(loc='upper left',fontsize=8)
        finish(fig,name)
    fig,ax = chart('Where the four custom limits hold','E10   /   GOLD   /   priority fixed at 0.5   /   grid points only')
    for ok,label,color,marker in [(0,'Violates limits',ORANGE,'x'),(1,'Feasible',TEAL,'o')]:
        rows = X[X[:,:,6]==ok]
        ax.scatter(rows[:,0],rows[:,1],s=8,c=color,marker=marker,label=label,lw=.65)
    ref(ax,.5,0)
    ax.set(xlabel='Processing intensity',ylabel='Reprocessing effort')
    ax.legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
    finish(fig,'07_feasibility')
    winners = np.vstack([f['E'+str(i)][0] for i in range(1,8)])
    labels = ['E1  Profit','E2  Capped profit','E3  Burden','E4  Gold','E5  Copper','E6  Silver','E7  Balanced']
    y = np.arange(7)
    for k,title,unit,name,base in [(16,'Operating profit','Operating profit (EUR)','08_profit',profit),
                                    (18,'Balanced recovery','Recovery (%)','10_balanced',gm*100),
                                    (17,'Synthetic burden','Burden (index)','11_burden',100)]:
        fig,ax = chart(title+' at the single-objective results','E3 shows the first of five ties in archive order. Dashed line marks the reference.')
        v = winners[:,k]*(100 if k==18 else 1)
        ax.hlines(y,base,v,color='#90a4b8',lw=2)
        ax.scatter(v,y,s=55,color=TEAL)
        ax.axvline(base,ls='--',color=INK)
        for j,value in enumerate(v):
            left = value<base
            ax.annotate(f'{value:.3f}',(value,j),xytext=(-9 if left else 9,0),textcoords='offset points',
                        va='center',ha='right' if left else 'left',fontsize=9)
        ax.set(yticks=y,yticklabels=labels,xlabel=unit)
        ax.margins(x=.18,y=.1)
        ax.invert_yaxis()
        finish(fig,name)
    fig,ax = chart('Recovery under the EUR 23 expenditure cap','E4–E6   /   each row maximizes a different metal over its own process target')
    for j,(label,color) in enumerate(zip(['Reference','E4  Gold','E5  Copper','E6  Silver'],[INK,ORANGE,TEAL,BLUE])):
        a = np.array([b[n] for n in ('Cu','Au','Ag')]) if not j else winners[j+2,4:7]
        ax.scatter(a*100,np.arange(3)+.13*(j-1.5),color=color,s=52,label=label,marker='D' if not j else 'o')
    ax.set(yticks=range(3),yticklabels=['Copper','Gold','Silver'],xlabel='Recovery (%)')
    ax.legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
    ax.margins(y=.18)
    finish(fig,'09_metals')
    for e,title,name,col,label in [('E8','Profit and burden','12_profit_front',None,None),
             ('E9','Profit, balanced recovery and burden','13_three_front',18,'Balanced recovery (%)'),
             ('E10','Constrained GOLD solutions','14_custom_front',5,'Gold recovery (%)')]:
        rows = f[e]
        ids = np.unique(np.r_[np.linspace(0,len(rows)-1,min(6500,len(rows)),dtype=int),
                              rows.argmin(0),rows.argmax(0)])
        text = f'{e}   /   {len(ids):,} of {len(rows):,} non-dominated rows within the evaluated set'
        fig,ax = chart(title,text)
        a = rows[ids]
        if col:
            im = ax.scatter(a[:,17],a[:,16],c=a[:,col]*100,s=8,cmap='viridis',rasterized=True)
            fig.colorbar(im,ax=ax,label=label)
        else:
            ax.scatter(a[:,17],a[:,16],s=8,color=TEAL)
        ref(ax,100,profit)
        ax.set(xlabel='Resource burden (index)',ylabel='Operating profit (EUR)')
        ax.legend(loc='lower right')
        finish(fig,name)
    fig,ax = chart('Grid resolution and observed profit','E1 and E2   /   independent grids across all four targets')
    for e,label,c in [('E1','E1  Uncapped',TEAL),('E2','E2  Burden ≤ 100',BLUE)]:
        ax.plot([11,21,51,101],[runs[k]['scores'][e]['best'] for k in ['J00_0','J01_0','J02_0','J12_0']],
                marker='o',label=label,c=c)
    ax.set(xticks=[11,21,51,101],xlabel='Points per active dimension',ylabel='Best feasible profit (EUR)')
    ax.legend(loc='center right',frameon=False)
    finish(fig,'15_grid_convergence')
    fig,ax = chart('Sobol budget and capped profit','E2   /   nested scrambled prefixes   /   all targets with common anchors')
    for j,seed in enumerate([42,7,19,73,101],3):
        ax.plot(range(4),[runs[f'J{j:02}_{k}']['scores']['E2']['best'] for k in range(4)],
                marker='o',label=f'Seed {seed}')
    ax.set(xticks=range(4),xticklabels=['1,024','4,096','16,384','65,536'],
           xlabel='Generated points per target',ylabel='Best feasible profit (EUR)')
    ax.legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
    finish(fig,'16_sobol_convergence')
    fig,ax = chart('Matched budgets and front coverage','E8–E10   /   positive difference favours grid   /   common normalized reference 1.1')
    for j,tag in enumerate((8,10)):
        diff = [runs[f'J{tag:02}_0']['scores'][e]['hv']-runs[f'J{tag+1:02}_0']['scores'][e]['hv']
                for e in ('E8','E9','E10')]
        ax.barh(np.arange(3)+.33*(j-.5),diff,.31,label=['2,560 generated','16,384 generated'][j],color=[BLUE,TEAL][j])
    ax.set(yticks=range(3),yticklabels=['E8','E9','E10'],xlabel='Grid minus Sobol hypervolume')
    ax.legend(frameon=False)
    finish(fig,'17_matched')
    fig,ax = chart('Changes from the historical reference','Signed changes   /   positive values favour the objective   /   first E3 tie shown')
    z = np.c_[winners[:,16]-profit,(winners[:,4:7]-[b[n] for n in ('Cu','Au','Ag')])*100,(winners[:,18]-gm)*100,100-winners[:,17]]
    im = ax.imshow(z/np.max(abs(z),axis=0),aspect='auto',cmap='RdBu',vmin=-1,vmax=1)
    ax.grid(False)
    for (i,j),v in np.ndenumerate(z):
        text = f'{v:+.5f}' if 0<abs(v)<.001 else f'{v:+.3f}'
        ax.text(j,i,text,ha='center',va='center',color='white' if abs(im.get_array()[i,j])>.55 else INK)
    ax.set(xticks=range(6),xticklabels=['Profit €','Cu pp','Au pp','Ag pp','Mean pp','Burden ↓ %'],
           yticks=range(7),yticklabels=labels,xlabel='Colour scaled independently by column maximum absolute change')
    finish(fig,'18_changes')
    fig,ax = chart('Neutral target aliases in native grids','Share of generated labelled rows reusing an identical neutral response')
    vals = [100*runs[k]['total']['cache_hits']/runs[k]['total']['generated'] for k in ['J00_0','J01_0','J02_0','J12_0']]
    ax.bar(['11','21','51','101'],vals,color=TEAL,width=.62)
    ax.set(xlabel='Points per active dimension',ylabel='Cached rows (%)')
    finish(fig,'19_aliases')
    fig,ax = chart('Measured throughput and elapsed search time','Native grids and largest Sobol prefixes   /   four target times summed per design')
    for tags,c,label in [(['J00_0','J01_0','J02_0','J12_0'],TEAL,'Grid'),([f'J{i:02}_3' for i in range(3,8)],BLUE,'Sobol')]:
        s = [sum(x['elapsed'] for x in runs[k]['counts'].values()) for k in tags]
        ax.scatter(s,[runs[k]['total']['evaluated']/v for k,v in zip(tags,s)],label=label,c=c,s=54)
    ax.set(xscale='log',xlabel='Target search time (s, log scale)',ylabel='Numerical evaluations / search second')
    ax.legend(frameon=False)
    finish(fig,'20_runtime')
    sheet = Image.new('RGB',(1680,1360),'white')
    paths = sorted(FIG.glob('*.png'))
    if len(paths)!=20:
        raise ValueError('Expected twenty figures')
    for j,path in enumerate(paths):
        ET.parse(path.with_suffix('.svg'))
        with Image.open(path) as img:
            img.load()
            img.thumbnail((420,272))
            sheet.paste(img,(420*(j%4),272*(j//4)))
    sheet.save(OUT/'preview.png')
    print('Verified PNG and SVG pairs',len(paths),'elapsed',perf_counter()-start,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--operating-mode',choices=['REVIEW'],required=True)
    p.add_argument('--acknowledge-illustrative',required=True,action='store_true')
    p.parse_args()
    main()
