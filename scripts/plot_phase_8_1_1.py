"""Render only the two new diagnostics from saved prefix checks."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image

D = Path(__file__).resolve().parents[1]/'reports/phase_8_1_1'
data = json.loads((D/'convergence_checkpoint_analysis.json').read_bytes())
folder = D/'figures'
folder.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':11,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
navy,green,rust = '#183856','#08766a','#a64425'
labels = ['10k','25k','50k','100k']
metals = ['Cu','Au','Ag','tracked']


def finish(fig,name):
    fig.text(.5,.025,'Illustrative recovery assumptions — not experimentally validated  |  Seed 42',
             color=rust,ha='center',fontsize=10)
    fig.tight_layout(rect=(.015,.075,.985,.93))
    for ext in ('png','svg'):
        path = folder/(name+'.'+ext)
        if path.exists():
            raise FileExistsError(path)
        fig.savefig(path,dpi=180,bbox_inches='tight',pad_inches=.18)
        if ext=='png':
            with Image.open(path) as im:
                im.verify()
        else:
            ET.parse(path)
    plt.close(fig)


fig,axes = plt.subplots(2,2,figsize=(11,7.4),sharex=True,sharey=True)
fig.suptitle('Unrecovered metal  /  Precision at each individual checkpoint',weight='bold',color=navy)
for ax,m in zip(axes.flat,metals):
    points = [row[m+'_unrecovered']['last_two'][-1] for row in data.values()]
    for label,color,marker,v in [
        ('Mean',navy,'o',[p['mean_relative_half_width']/.002 for p in points]),
        ('P2.5',rust,'s',[p['tail_relative_half_width']['low']/.005 for p in points]),
        ('P97.5',green,'^',[p['tail_relative_half_width']['high']/.005 for p in points])]:
        ax.plot(labels,v,color=color,marker=marker,label=label,lw=2)
    ax.axhline(1,color='#555555',ls='--',lw=1)
    ax.set(title=m if m!='tracked' else 'Tracked total',ylim=(0,3.05))
    if ax in axes[:,0]:
        ax.set_ylabel('Half-width / allowed limit')
    if ax in axes[1]:
        ax.set_xlabel('Nested draws')
axes[0,0].legend(frameon=False,ncol=3,fontsize=9,loc='upper right')
finish(fig,'unrecovered_precision')

fig,axes = plt.subplots(1,2,figsize=(11,4.6))
fig.suptitle('Eligibility after two consecutive checkpoint tests',weight='bold',color=navy)
for ax,suffix in zip(axes,('recovered','unrecovered')):
    grid = [[row[m+'_'+suffix]['status']=='CONVERGED' for row in data.values()] for m in metals]
    ax.imshow(grid,cmap=ListedColormap([rust,green]),vmin=0,vmax=1,aspect='auto')
    for i,row in enumerate(grid):
        for j,v in enumerate(row):
            ax.text(j,i,'Pass' if v else 'Hold',color='white',ha='center',va='center',weight='bold')
    ax.set(xticks=range(4),xticklabels=labels,yticks=range(4),yticklabels=['Cu','Au','Ag','Total'],
           title=suffix.capitalize()+' mass',xlabel='Nested draws')
finish(fig,'recovered_vs_unrecovered')
