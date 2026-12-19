"""Offline publication figures. Read summaries or temporary CLI arrays."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageStat
import numpy as np

base,folder = map(Path,sys.argv[1:])
folder.mkdir(parents=True,exist_ok=False)
cli = (base/'result.json').exists()


def read(name):
    return json.loads((base/(name+'.json')).read_bytes())


r = read('result' if cli else 'phase_8_3_handoff')
checks = read('checks' if cli else 'convergence_analysis')
stats = r['statistics']
hist = read('histograms') if not cli else {k:np.histogram(x,bins=55)
        for k,x in np.load(base/'arrays.npz').items() if k in ('gross','profit')}
blue,teal,gold,rust = '#183955','#087967','#ad7207','#ae402c'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.axisbelow':True,'svg.fonttype':'none','axes.labelcolor':blue,
                     'axes.spines.left':False,'axes.spines.bottom':False,'text.color':blue})
figures = []


def page(title,env=False,n=1):
    fig,axes = plt.subplots(1,n,figsize=(9.5,5.6),squeeze=False)
    fig.suptitle(title,color=blue,weight='bold',fontsize=16,y=.965)
    note = ('Mechanical study  •  2025  •  processed PCB  •  separate conditional benchmark'
            if env else f"{r['scenario']}  •  2023 EUR  •  1 kg nominal PCB input  •  illustrative recovery")
    fig.text(.5,.886,note,ha='center',fontsize=10)
    if env:
        footer = 'Study-specific intensities  •  No application to the custom recovery route'
    else:
        footer = 'Historical quotations — not current market prices.'
        if r['commercial']:
            footer += '\nIllustrative operating assumptions — not verified industrial profitability.'
    fig.text(.5,.025,footer,color=rust,ha='center',fontsize=10)
    fig.subplots_adjust(left=.13,right=.94,bottom=.22,top=.81,wspace=.35)
    return fig,axes[0]


def save(fig,name):
    fig.canvas.draw()
    for ext in ('png','svg'):
        target = folder/(name+'.'+ext)
        fig.savefig(target,dpi=170,bbox_inches='tight',pad_inches=.2)
        if ext=='png':
            with Image.open(target) as im:
                assert im.width>1200 and im.height>700 and ImageStat.Stat(im.convert('L')).stddev[0]>5
        else:
            ET.parse(target)
    figures.append(name)
    plt.close(fig)


def bars(ax,names,values,label,colors):
    x = np.arange(len(names))
    rect = ax.bar(x,values,color=colors,width=.58)
    ax.bar_label(rect,fmt='%.4g',padding=4)
    ax.set(xticks=x,xticklabels=names,ylabel=label)
    ax.axhline(0,color=blue,lw=.8)
    ax.grid(axis='y',alpha=.18)
    ax.margins(y=.2)


lines = r['valuation']['materials']
metals = list(lines)
if lines:
    fig,(ax,) = page('Historical theoretical metal value')
    bars(ax,metals,[float(x['gross']) for x in lines.values()],'Point value (EUR)',[teal,gold,blue])
    save(fig,'metal_value')
    fig,(ax,) = page('Shares of tracked mass and theoretical value')
    x = np.arange(len(lines))
    total = sum(float(i['mass_g']) for i in lines.values())
    for shift,field,scale,label,color in [(-.19,'mass_g',100/total,'Recovered mass',blue),
                                         (.19,'percent_of_subtotal',1,'Value',teal)]:
        rect = ax.bar(x+shift,[float(i[field])*scale for i in lines.values()],.36,label=label,color=color)
        ax.bar_label(rect,fmt='%.2f',padding=4)
    ax.set(xticks=x,xticklabels=metals,ylabel='Share of included metals (%)',ylim=(0,115))
    ax.legend(frameon=False,loc='upper right')
    save(fig,'contributions')

f = r['financial']
if f['profit'] is not None:
    costs = [x for x in r['commercial']['costs'] if x['amount'] is not None]
    fig,(ax,) = page('Illustrative operating expenses')
    fig.subplots_adjust(left=.22)
    rect = ax.barh([x['category'].title() for x in costs],[float(x['amount']) for x in costs],color=teal)
    ax.bar_label(rect,fmt='%.2f',padding=6)
    ax.margins(x=.18)
    ax.set_xlabel('Expense (EUR/kg PCB)')
    save(fig,'operating_expenses')
    fig,(ax,) = page('Hypothetical refined-product scenario')
    bars(ax,['Payable revenue','Expenses','Operating profit'],[float(f[k]) for k in ('revenue','costs','profit')],
         'Point amount (EUR)',[blue,rust,teal])
    save(fig,'profit_bridge')
    fig,(ax,) = page('Operating profit reaches zero at the payable amount')
    cost,rev = float(f['costs']),float(f['revenue'])
    x = np.linspace(0,max(cost,rev)*1.35,150)
    ax.plot(x,rev-x,color=blue,lw=2)
    ax.axhline(0,color=rust,ls='--')
    ax.scatter([cost,rev],[rev-cost,0],c=[teal,rust],s=55,zorder=4)
    ax.annotate(f'Cost {cost:.2f}',(cost,rev-cost),xytext=(10,10),textcoords='offset points')
    ax.annotate(f'Break-even {rev:.2f}',(rev,0),xytext=(-100,-24),textcoords='offset points')
    ax.set(xlabel='Total expenses (EUR/kg PCB)',ylabel='Operating profit (EUR/kg PCB)')
    save(fig,'break_even')

for k,(counts,edges) in hist.items():
    fig,(ax,) = page('Simulated '+('historical metal value' if k=='gross' else 'illustrative operating profit'))
    ax.stairs(counts,edges,fill=True,color=teal)
    for j,v in enumerate(stats[k]['central95']):
        ax.axvline(v,color=rust,ls='--',label='Central 95% limits' if j==0 else None)
    ax.set(xlabel=f"EUR per sampled PCB input  •  {stats[k]['n']:,} draws",ylabel='Realizations')
    ax.legend(frameon=False,loc='upper left',fontsize=9)
    save(fig,k+'_distribution')

if 'profit' in r['sensitivity']:
    fig,(ax,) = page('Operating profit sensitivity')
    fig.subplots_adjust(left=.26)
    ranks = r['sensitivity']['profit'][::-1]
    names = [z['input'].replace('_',' ') if '_' in z['input'] else
             ('PCB mass' if z['input']=='mass' else z['input']+' composition') for z in ranks]
    rect = ax.barh(names,[z['rho'] for z in ranks],color=blue)
    ax.bar_label(rect,fmt='%.4f',padding=4)
    ax.set(xlabel='Spearman rank correlation  •  association only',xlim=(-.03,1.05))
    save(fig,'profit_sensitivity')

bench = r['benchmarks']
if bench:
    fig,axes = page('Reported intensities per kilogram of processed PCB',True,len(bench))
    for ax,i in zip(axes,bench):
        energy = i['metric']=='cumulative_energy_demand'
        bars(ax,['Cumulative energy demand' if energy else 'Global warming potential'],
             [float(i['value_per_kg'])],i['unit']+'/kg PCB',[teal if energy else blue])
    save(fig,'study_benchmarks')
    for i in bench:
        k = i['metric']
        if k not in stats:
            continue
        s = stats[k]
        fig,(ax,) = page('Conditional '+k.replace('_',' '),True)
        q = s['percentiles']
        for left,right,y,label,color in [('p2.5','p97.5',1,'Central 95%',blue),('p5','p95',0,'Central 90%',teal)]:
            ax.plot([q[left],q[right]],[y,y],lw=5,color=color,solid_capstyle='round')
            for v in [q[left],q[right]]:
                ax.text(v,y+.12,f'{v:.6g}',ha='center')
        ax.axvline(s['median'],ls='--',color=rust,label='Median')
        ax.set(yticks=[0,1],yticklabels=['90%','95%'],ylim=(-.5,1.65),
               xlabel=i['unit']+' per sampled feed  •  100,000 draws around 1 kg  •  fixed intensity')
        ax.margins(x=.18)
        ax.ticklabel_format(axis='x',useOffset=False)
        ax.legend(frameon=False,loc='upper left')
        save(fig,k+'_intervals')

for env,keys,title in [(False,['gross','revenue','cost','profit'],'Economic mean precision'),
                        (True,[i['metric'] for i in bench],'Mechanical benchmark mean precision')]:
    keys = [k for k in keys if k in stats]
    if not keys:
        continue
    fig,(ax,) = page(title,env)
    for j,k in enumerate(keys):
        pts = [p for p in checks[k]['checkpoints'] if p['n']>=10000]
        ax.plot([str(p['n']//1000)+'k' for p in pts],
                [196*p['mean_mcse']/abs(p['values']['mean']) for p in pts],
                color=[blue,teal,rust,gold][j],marker=['o','s','^','D'][j],ms=9-j*1.5,
                ls=['-','--',':','-.'][j],label=k.replace('_',' '))
    ax.axhline(.2,color='#555555',ls='--',label='0.2% threshold')
    ax.set(xlabel='Nested draws  •  relative precision only',ylabel='1.96 × MCSE / |mean| (%)',ylim=(0,None))
    if env:
        ax.set_yscale('log')
        ax.set_ylim(.001,.35)
    ax.legend(frameon=False,ncol=2,fontsize=9,loc='best')
    save(fig,'environmental_convergence' if env else 'economic_convergence')

preview = Image.new('RGB',(1260,255*((len(figures)+2)//3)),'white')
for j,name in enumerate(figures):
    with Image.open(folder/(name+'.png')) as im:
        im.thumbnail((418,251))
        preview.paste(im,(420*(j%3),255*(j//3)))
preview.save(folder/'preview.png')
(folder/'index.json').write_text(json.dumps(dict(figures=figures,
    skipped={'temporal_comparison':'No second compatible checked price set'}),indent=2)+'\n',encoding='utf8')
