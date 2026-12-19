"""Noninteractive local renderer for a single reviewed synthetic run."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from PIL import Image
import numpy as np

INK='#152d40'
TEAL='#00796e'
RUST='#ad481b'
BLUE='#275daf'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#93a5ad','axes.labelcolor':INK,'text.color':INK,
                     'axes.titleweight':'bold','svg.fonttype':'none','axes.axisbelow':True,
                     'xtick.color':INK,'ytick.color':INK,'axes.grid':True,'grid.alpha':.18})


def render(folder,out):
    receipt=json.loads((folder/'receipt.json').read_text(encoding='utf8'))
    if receipt['scenario_type']!='ILLUSTRATIVE_ONLY' or not receipt['simulation_ready']:
        raise ValueError("Only acknowledged illustrative results")
    data=np.load(folder/'joint.npz',allow_pickle=False)
    n=receipt['configuration']['iterations']
    names={'Cu':'Copper','Au':'Gold','Ag':'Silver','characterized_g':'Total characterized mass'}
    metals=list(receipt['sensitivity'])

    def page(title,cols=1):
        fig,axs=plt.subplots(1,cols,figsize=(10.2,5.8))
        fig.subplots_adjust(left=.12,right=.955,bottom=.21,top=.77,wspace=.38)
        fig.text(.065,.92,title,fontsize=18,weight='bold')
        fig.text(.065,.85,f'HYPOTHETICAL INPUTS   /   Illustrative simulation only     •     {n:,} joint draws',color=RUST,weight='bold')
        fig.text(.065,.04,'RECLAIM-AI     /     Contained material     •     Model assumptions are not measured board variability.',fontsize=9,color=INK)
        return fig,axs

    def save(fig,name):
        for ext in ('png','svg'):
            path=out/(name+'.'+ext)
            fig.savefig(path,dpi=225,bbox_inches='tight',pad_inches=.18)
            if path.stat().st_size<1000:
                raise ValueError("Empty plot")
            if ext=='png':
                with Image.open(path) as image:
                    image.verify()
            else:
                ET.parse(path)
        plt.close(fig)

    for metal in [*metals,'characterized_g']:
        s=receipt['statistics'][metal]
        fig,ax=page(names[metal]+'  /  contained mass distribution')
        vals=data[metal]
        ax.hist(vals,bins=48 if np.ptp(vals)>0 else 1,density=True,color='#9ccbc6',edgecolor='white',linewidth=.45)
        for value,label,col,style in [(s['mean'],'Mean',INK,'-'),(s['median'],'Median',BLUE,':'),
                (s['central95'][0],'P2.5',RUST,'--'),(s['central95'][1],'P97.5',RUST,'-.')]:
            ax.axvline(value,color=col,ls=style,lw=2,label=f'{label}   {value:.6g} g')
        ax.set(xlabel='Contained mass (g)',ylabel='Probability density (1/g)')
        ax.legend(fontsize=9,framealpha=.96,loc='upper right')
        save(fig,'distribution_'+metal)

    fig,ax=page('Sensitivity  /  Spearman rank association')
    labels=list(receipt['normalized_units'])
    grid=np.full((len(metals),len(labels)),np.nan)
    for i,m in enumerate(metals):
        for row in receipt['sensitivity'][m]:
            if row['rho'] is not None:
                grid[i,labels.index(row['input'])]=row['rho']
    ax.grid(False)
    im=ax.imshow(grid,vmin=-1,vmax=1,cmap='RdBu',aspect='auto')
    ax.set_xticks(range(len(labels)),labels,rotation=20 if len(labels)>5 else 0)
    ax.set_yticks(range(len(metals)),metals)
    for (i,j),v in np.ndenumerate(grid):
        ax.text(j,i,'n/a' if np.isnan(v) else f'{v:+.3f}',ha='center',va='center',color='white' if abs(v)>.65 else INK)
    fig.colorbar(im,ax=ax,label='Signed correlation')
    save(fig,'sensitivity')
    for name,title,ylabel in [('mean','Mean convergence','Change from final mean (%)'),
                              ('tails','Tail percentile convergence','Change from final percentile (%)'),
                              ('precision','Numerical precision','Mean standard error / mean (%)')]:
        fig,ax=page(title)
        plotted=False
        for m,color in zip(metals,[TEAL,RUST,BLUE]):
            points=receipt['convergence'][m]['checkpoints']
            if not points:
                continue
            for field,style in ([('low','-'),('high','--')] if name=='tails' else [('mean','-')]):
                ref=points[-1]['values'][field]
                if ref==0:
                    continue
                y=[100*(p['mean_mcse']/p['values']['mean'] if name=='precision' else p['values'][field]/ref-1) for p in points]
                ax.plot([p['n'] for p in points],y,marker='o',ms=4,ls=style,color=color,
                        label=m+({'low':' P2.5','high':' P97.5'}.get(field,'')))
                plotted=True
        if plotted:
            ax.set_xscale('log')
            ax.legend(ncols=3,fontsize=9)
        else:
            ax.text(.5,.5,'Not applicable to constant outputs',transform=ax.transAxes,ha='center')
        ax.set(xlabel='Shared prefix length (draws)',ylabel=ylabel)
        save(fig,'convergence_'+name)
    fig,ax=page('Physical balance  /  numerical residuals')
    z=data['residual_g']
    scale=1e12
    ax.hist(z*scale,bins=31 if np.ptp(z) else 1,color=TEAL)
    ax.set(xlabel='Characterized + uncharacterized − basis (picograms)',ylabel='Draw count')
    ax.text(.98,.94,f'Maximum absolute residual   {max(abs(z)):.3g} g',transform=ax.transAxes,ha='right',va='top',
            bbox=dict(facecolor='white',edgecolor='none',alpha=.92))
    save(fig,'mass_balance')
    print(f'Validated {len(metals)+6} figure pairs (PNG / SVG)',flush=True)


if __name__=='__main__':
    render(Path(sys.argv[1]),Path(sys.argv[2]))
