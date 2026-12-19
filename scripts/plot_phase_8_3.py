"""New integrated diagnostics only. Reads summary JSON, never raw simulation arrays."""
from pathlib import Path
import sys
import json
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image, ImageStat

base,folder = map(Path,sys.argv[1:])
folder.mkdir(exist_ok=False,parents=True)
a = json.loads((base/'integrated_assessment_results.json').read_bytes())
history = json.loads((base/'extended_convergence_analysis.json').read_bytes())['recovery']
navy,green,rust,light = '#183755','#087466','#a33921','#e8edf2'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'svg.fonttype':'none'})
names = []


def page(title,subtitle):
    fig,ax = plt.subplots(figsize=(10.2,6.2))
    fig.suptitle(title,y=.96,color=navy,fontsize=17,weight='bold')
    fig.text(.5,.875,subtitle,ha='center',color=navy)
    fig.text(.5,.035,'Illustrative recovery and operating assumptions  •  Historical 2023 EUR quotations',
             color=rust,ha='center',fontsize=10)
    fig.subplots_adjust(left=.12,right=.95,bottom=.175,top=.8)
    return fig,ax


def save(fig,name):
    for ext in ('png','svg'):
        target = folder/(name+'.'+ext)
        fig.savefig(target,bbox_inches='tight',pad_inches=.22,dpi=175)
        if ext=='png':
            with Image.open(target) as im:
                assert im.width>1300 and im.height>800 and ImageStat.Stat(im.convert('L')).stddev[0]>5
        else:
            ET.parse(target)
    names.append(name)
    plt.close(fig)


fig,ax = page('Lower-tail precision for the two previously withheld losses',
              'P2.5 order-statistic band  •  Two consecutive checkpoints must pass  •  Seed 42')
labels = [str(int(n)//1000)+'k' for n in history]
for k,label,color,marker,offset in [('Cu_unrecovered','Copper',navy,'o',-19),
                                   ('tracked_unrecovered','Tracked total',green,'s',10)]:
    y = [100*v[k]['last_two'][-1]['tail_relative_half_width']['low'] for v in history.values()]
    ax.plot(labels,y,marker=marker,color=color,lw=2.5,label=label)
    for j,val in enumerate(y):
        ax.annotate(f'{val:.3f}%',(j,val),xytext=(0,offset),textcoords='offset points',
                    ha='center',color=color,fontsize=10)
ax.axhline(.5,color=rust,ls='--',label='0.5% limit')
ax.set(xlabel='Nested joint realizations',ylabel='Maximum relative distance to P2.5 (%)',ylim=(0,1.55))
ax.legend(frameon=False,loc='upper right')
ax.grid(axis='y',alpha=.16)
save(fig,'loss_tail_precision')

fig,ax = page('Which outputs can enter a decision model?',
              'Single selection  •  1 kg nominal input  •  Separate study benchmarks cannot fill route gaps')
fig.subplots_adjust(left=.34)
rows = a['objectives']
grid = [[int(o[k]) for k in ('point_available','monte_carlo_eligible','optimization_eligible')] for o in rows]
ax.imshow(grid,cmap=ListedColormap([light,green]),vmin=0,vmax=1,aspect='auto')
for i,row in enumerate(grid):
    for j,ok in enumerate(row):
        ax.text(j,i,'Available' if ok else ('Blocked' if j==2 else 'Unavailable'),
                color='white' if ok else navy,ha='center',va='center',fontsize=10)
ax.set(xticks=[0,1,2],xticklabels=['Point estimate','200k simulation','Optimization'],
       yticks=range(len(rows)),yticklabels=[r['display_name'] for r in rows])
ax.tick_params(length=0,pad=8)
save(fig,'objective_eligibility')

fig,ax = page('From tracked metal to a hypothetical commercial result',
              'Point model per 1 kg PCB  •  Only selected metal enters valuation')
ax.axis('off')
fig.subplots_adjust(left=.04,right=.96)
t = a['tracked_totals_g']
f = a['finance']
items = [('Contained',t['contained_g'],'g'),('Selected',t['recovered_g'],'g'),
         ('Theoretical value',a['valuation']['total'],'EUR'),('Payable',f['revenue'],'EUR')]
for j,(title,value,unit) in enumerate(items):
    x = .12+.25*j
    ax.text(x,.72,f'{title}\n{float(value):.4f} {unit}',transform=ax.transAxes,ha='center',
            va='center',linespacing=1.7,color='white',weight='bold',
            bbox=dict(boxstyle='round,pad=.8',fc=navy if j<2 else green,ec='none'))
    if j:
        ax.annotate('',xy=(x-.102,.72),xytext=(x-.15,.72),xycoords='axes fraction',
                    arrowprops=dict(arrowstyle='->',color=navy,lw=1.7))
for j,s in enumerate(['827.871 g outside\ntracked scope','17.27745 g\nunrecovered','2023 metal prices\nper selected kg','95% payable\nrefined scenario']):
    ax.text(.12+.25*j,.415,s,transform=ax.transAxes,ha='center',va='center',color=navy)
ax.text(.5,.115,f"Payable less {float(f['costs']):.2f} EUR expenses  =  {float(f['profit']):.4f} EUR operating profit",
        transform=ax.transAxes,ha='center',color=green,weight='bold',fontsize=14)
save(fig,'integrated_flow')

preview = Image.new('RGB',(1260,281),'white')
for j,name in enumerate(names):
    with Image.open(folder/(name+'.png')) as im:
        im.thumbnail((417,278))
        preview.paste(im,(j*420,0))
preview.save(folder/'preview.png')
