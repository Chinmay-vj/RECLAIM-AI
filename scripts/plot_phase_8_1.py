"""Render validated arrays in the project's plotting environment."""
import sys
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','svg.fonttype':'none','axes.axisbelow':True})
blue, green, orange = '#254664','#00796e','#bb5525'


def render(path, out):
    r = json.loads(path.read_bytes())
    a = np.load(path.with_suffix('.npz'))
    metals = r['scope']
    values = r['materials']
    stages = r['route']['stages']
    prefix = path.stem
    label = 'Illustrative recovery assumptions — not experimentally validated'

    def canvas(title,n=1):
        fig, axes = plt.subplots(1,n,figsize=(max(7,4.2*n),4.6),squeeze=False)
        fig.suptitle(f'{prefix}  /  {title}',fontsize=15,fontweight='bold',color=blue,y=.965)
        fig.text(.5,.035,label,ha='center',color=orange)
        return fig,axes[0]

    def save(fig,name):
        fig.tight_layout(rect=(.012,.09,.988,.91),w_pad=2)
        base = out/(prefix+'_'+name)
        for ext in ('png','svg'):
            target = base.with_suffix('.'+ext)
            fig.savefig(target,dpi=190,bbox_inches='tight',pad_inches=.18)
            if ext=='png':
                with Image.open(target) as im:
                    im.verify()
            else:
                ET.parse(target)
        plt.close(fig)

    for name,title,fields in [('contained','Contained and selected metal',['contained','recovered']),
                              ('balance','Selected and unrecovered metal',['recovered','unrecovered'])]:
        fig,axes = canvas(title,len(metals))
        for ax,m in zip(axes,metals):
            heights = [float(values[m][k+'_g']) for k in fields]
            bars = ax.bar([k.capitalize() for k in fields],heights,width=.62,
                          color=[blue,green] if name=='contained' else [green,orange])
            ax.bar_label(bars,fmt='%.5g',padding=4)
            ax.set(title=m,ylabel='Metal mass (g)',ylim=(0,max(heights)*1.2 or 1))
        save(fig,name)
    if len(stages)>1:
        fig,axes = canvas('Selected stream and loss at each stage',len(metals))
        for m,ax in zip(metals,axes):
            flows = values[m]['flows']
            x = np.arange(len(flows))
            selected = [float(f['output_g']) for f in flows]
            losses = [float(f['loss_g']) for f in flows]
            ax.bar(x,selected,color=green,label='Selected')
            ax.bar(x,losses,bottom=selected,color=orange,label='Stage loss')
            for i,h in enumerate(selected[:-1]):
                ax.plot([i+.4,i+.6],[h,h],color=blue)
            ax.set(xticks=x,xticklabels=[str(i+1) for i in x],xlabel='Stage number',
                   title=m,ylabel='Incoming metal (g)',ylim=(0,1.29*float(flows[0]['input_g']) or 1))
            ax.legend(ncol=2,fontsize=9,loc='upper center',frameon=False)
        save(fig,'flow')
        fig,(ax,) = canvas('Incoming metal selected by stage')
        grid = np.array([[float(f['efficiency'])*100 for f in values[m]['flows']] for m in metals])
        ax.imshow(grid,cmap='Blues',vmin=0,vmax=100,aspect='auto')
        for (i,j),v in np.ndenumerate(grid):
            ax.text(j,i,f'{v:g}%',ha='center',va='center',color='white' if v>55 else blue)
        ax.set(xticks=range(len(stages)),xticklabels=[s['id'] for s in stages],
               yticks=range(len(metals)),yticklabels=metals)
        save(fig,'efficiencies')
    if not a.files:
        return
    for m in metals:
        fig,(ax,) = canvas(m+' recovered metal')
        x = a[m+'_recovered']
        ax.hist(x,bins=44,color=green,edgecolor='white',linewidth=.5)
        for i,q in enumerate(np.quantile(x,[.025,.975])):
            ax.axvline(q,color=orange,ls='--',label='Central 95% limits' if not i else None)
        ax.set(xlabel='Recovered metal (g)',ylabel='Realizations')
        ax.legend(frameon=False)
        save(fig,m)
    fig,(ax,) = canvas('Maximum absolute balance error per draw')
    x = a['max_residual_g']
    ax.hist(x*1e15,bins=35,color=blue)
    ax.set(xlabel='Absolute residual (10⁻¹⁵ g)',ylabel='Realizations')
    save(fig,'residuals')
    fig,axes = canvas('Running mean of recovered mass',len(metals))
    for m,ax in zip(metals,axes):
        x = a[m+'_recovered']
        n = np.arange(1,len(x)+1)
        ax.plot(n,np.cumsum(x)/n,color=green,label='Running mean')
        ax.axhline(x.mean(),color=orange,ls='--',label='Full run')
        ax.set(xscale='log',xlabel='Realizations',ylabel='Mean (g)',title=m)
        ax.ticklabel_format(axis='y',useOffset=False)
        ax.legend(frameon=False,fontsize=9)
    save(fig,'convergence')


if __name__=='__main__':
    folder = Path(sys.argv[2])
    folder.mkdir(parents=True,exist_ok=False)
    for path in Path(sys.argv[1]).glob('*.json'):
        render(path,folder)
