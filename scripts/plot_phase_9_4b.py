"""Render previously authenticated illustrative summaries, without evaluating candidates."""
import argparse
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import xml.etree.ElementTree as ET

parser = argparse.ArgumentParser()
parser.add_argument('--operating-mode',choices=['REVIEW'],required=True)
parser.add_argument('--acknowledge-illustrative',action='store_true',required=True)
parser.parse_args()
root = Path(__file__).resolve().parents[1]/'reports/phase_9_4b'
if (root/'artifact_fingerprints.json').exists():
    raise ValueError('Sealed')
folder = root/'figures'
folder.mkdir(exist_ok=True)
def get(k):
    return json.loads((root/(k+'.json')).read_bytes())


a,s,final,sens,w = map(get,['analysis','screening','finalists','sensitivity','workload'])
high,profits,low,runs = {},{},{},{}
for path in sorted((root/'refinement').glob('*.json')):
    high.update(json.loads(path.read_bytes())['state']['high'])
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as z:
        profits.update({k:z[k] for k in z.files if k in final})
for path in sorted((root/'checkpoints').glob('*.json')):
    state = json.loads(path.read_bytes())['state']
    low.update(state['delta'])
    if 'history' in state:
        runs[path.stem] = state['history']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                    'axes.titleweight':'bold','axes.titlecolor':'#153858','axes.grid':True,
                    'grid.alpha':.17,'axes.axisbelow':True,'svg.fonttype':'none'})
blue,red,green = '#126495','#cf5837','#048271'
images = []
def page(name,left,right):
    global fig,ax,bx,title
    title = name
    fig,(ax,bx) = plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for p,t in zip((ax,bx),(left,right)):
        p.set_title(t,loc='left',pad=12)


def finish():
    for ext in ('svg','png'):
        fig.savefig(folder/(title+'.'+ext),dpi=180)
    plt.close(fig)
    ET.parse(folder/(title+'.svg'))
    im = Image.open(folder/(title+'.png')).convert('RGB')
    im.thumbnail((600,230))
    images.append(im)
    print('Figure',len(images),'/ 11',title,flush=True)


keys = list(dict.fromkeys([s['anchors'][k] for k in 'ACDI']+[a['fronts'][e]['compromise'] for e in ('R1','R2','R3')]))
names = [next((label for label in 'ACDI' if s['anchors'][label]==k),final[k]['roles'][0].split()[0]) for k in keys]
def values(ids,m,source=high):
    return np.array([source[k]['s'][m] for k in ids])


def pair(p,labels,y,z,u,v):
    ix = np.arange(len(labels))
    p.bar(ix-.18,y,.36,color=blue,label=u)
    p.bar(ix+.18,z,.36,color=red,label=v)
    p.set_xticks(ix,labels)
    p.legend(loc='lower left',fontsize=8)


page('01_design','01   |   Common-scenario optimization','02   |   Operating profit · EUR / batch')
ax.axis('off')
for i,label in enumerate(['Authenticated historical pool + Sobol','Shared PCG64 scenarios · 10,000 rows',
                          'NSGA-II · mean, CVaR and reliability','Pooled fronts → 25,000-row prefix','Frozen shortlist · independent test pending']):
    ax.text(.5,.9-.2*i,label,ha='center',va='center',transform=ax.transAxes,bbox=dict(boxstyle='round,pad=.6',fc='#e2f1f6',ec=blue))
    if i<4:
        ax.text(.5,.8-.2*i,'↓',ha='center',va='center',transform=ax.transAxes)
pair(bx,names,[high[k]['deterministic']['metrics']['operating_profit'] for k in keys],values(keys,'profit'),'Deterministic','Mean')
finish()
page('02_tail','03   |   Profit distributions · EUR / batch','04   |   Lower-tail profit · EUR / batch')
for k,label in zip(keys[:4],names):
    ax.hist(profits[k],bins=55,histtype='step',density=True,label=label)
ax.legend()
ax.set_ylabel('Density')
pair(bx,names,[high[k]['s']['percentiles']['5'] for k in keys],values(keys,'tail'),'5th percentile','CVaR 5%')
finish()


def scatter(p,e,m,other):
    ids = s['initial'][e]['ids']
    if not ids:
        p.text(.5,.5,'No feasible candidate observed',ha='center',transform=p.transAxes)
        return
    t = p.scatter(values(ids,m,low),values(ids,other,low),s=8,c=values(ids,'Au' if e=='R8' else 'balanced',low),cmap='viridis')
    fig.colorbar(t,ax=p,label='Au fraction' if e=='R8' else 'Balanced fraction')
    p.set_xlabel('Expected profit · EUR / batch')


page('03_fronts','05   |   R4 · CVaR 5% · EUR / batch','06   |   R5 · Resource burden index')
scatter(ax,'R4','profit','tail')
from matplotlib.ticker import MaxNLocator
ax.xaxis.set_major_locator(MaxNLocator(4))
ax.yaxis.set_major_locator(MaxNLocator(5))
scatter(bx,'R5','profit','burden')
finish()
page('04_recovery','07   |   R6 · Resource burden index','08   |   R8 · 90% conservative · refined')
scatter(ax,'R6','profit','burden')
ids = a['fronts']['R8_0.9_lo']['ids']
t = bx.scatter(values(ids,'profit'),values(ids,'burden'),c=values(ids,'Au'),s=18)
fig.colorbar(t,ax=bx,label='Au fraction')
bx.set_xlabel('Expected profit · EUR / batch')
bx.set_ylabel('Burden index')
bx.text(.04,.94,'95% and 99% fronts empty',transform=bx.transAxes,va='top')
bx.margins(y=.2)
finish()
gold = [k for k in high if high[k]['t']=='GOLD']
best = max(gold,key=lambda k:high[k]['s']['chance']['lo'])
def chance(k):
    return high[k]['s']['chance']
page('05_reliability','09   |   E10 marginal pass frequencies','10   |   E10 joint satisfaction · refined')
pair(ax,['Cost','Profit','Burden','Cu'],*[ [v['p'] for v in chance(k)['marginal'].values()] for k in (keys[3],best)],'I','Best lower bound')
bx.hist([chance(k)['p'] for k in gold],bins=20,color=blue)
bx.axvline(.95,color=red,ls='--',label='95%')
bx.legend()
bx.set_ylabel('Candidate count')
finish()
page('06_screen','11   |   Eligible GOLD counts · 10k','12   |   Joint reliability versus profit · 25k')
pair(ax,['90%','95%','99%'],*[[s['initial'][f'R8_{t}_{m}']['eligible'] for t in (.9,.95,.99)] for m in ('p','lo')],'Empirical','Lower bound')
bx.scatter(values(gold,'profit'),[chance(k)['p'] for k in gold],s=12,color=blue)
bx.set_xlabel('Expected profit · EUR / batch')
finish()
page('07_tradeoff','13   |   Balanced recovery fraction','14   |   Downside versus mean sacrifice · EUR')
pair(ax,names,[high[k]['deterministic']['metrics']['balanced_recovery'] for k in keys],values(keys,'balanced'),'Deterministic','Mean')
ids = a['fronts']['R4']['ids']
k = a['fronts']['R1']['compromise']
bx.scatter(high[k]['s']['profit']-values(ids,'profit'),values(ids,'tail')-high[k]['s']['tail'],color=green)
bx.set_xlabel('Mean sacrificed versus R1')
bx.xaxis.set_major_locator(MaxNLocator(4))
bx.set_ylabel('CVaR improvement versus R1')
finish()
page('08_search','15   |   R4 best mean profit · EUR / batch','16   |   R4 fixed-reference hypervolume')
for name,history in runs.items():
    if name.startswith('R4_'):
        ax.plot(range(1,33),[h['best'] for h in history],label=name[3:])
        bx.scatter(name[3:],s['seeds'][name]['hv'],color=blue)
ax.set_xlabel('Generation')
ax.legend(title='Seed',fontsize=7)
bx.set_xlabel('Operator seed')
finish()
page('09_precision','17   |   Mean shift · 25k minus 10k · EUR','18   |   Coefficients · pair reversals')
ax.hist(values(high,'profit')-values(high,'profit',low),bins=20,color=blue)
ax.set_ylabel('Candidate count')
profiles = [k for k in sens if not k.startswith('nominal')]
y = np.arange(len(profiles))
bx.barh(y,[sens[k]['profit'] for k in profiles],color=blue,label='Mean')
bx.scatter([sens[k]['tail'] for k in profiles],y,color=red,label='CVaR')
bx.set_yticks(y,[k.split('/')[0] for k in profiles])
bx.legend()
finish()
page('10_cost','19   |   Reprocessing blend · EUR / batch','20   |   Peak working set · MiB')
for k,label in zip(keys[:4],names):
    ax.plot([0,.25,.5,.75,1],[v['values'][k]['profit'] for p,v in sens.items() if p.startswith('nominal')],label=label)
ax.set_xlabel('Linear weight')
ax.legend()
bx.bar(['Pilot','Search','Analysis'],[get('plan')['pilot']['memory']['peak'],w['memory']['peak'],a['memory']['peak']],color=blue)
bx.set_xlabel(f"Search throughput {w['scenarios']/w['seconds']:,.0f} rows/s")
finish()
page('11_shortlist','21   |   Search and pool requests','22   |   Finalists · profit and CVaR · EUR')
ax.bar(['Physical','Cache hits'],[w['unique'],w['hits']],color=[blue,green])
pts = bx.scatter(values(final,'profit'),values(final,'tail'),c=values(final,'burden'),cmap='viridis')
fig.colorbar(pts,ax=bx,label='Burden index')
bx.set_xlabel('Expected profit')
bx.set_ylabel('CVaR 5%')
finish()
preview = Image.new('RGB',(1200,6*235),'white')
for j,im in enumerate(images):
    preview.paste(im,((j%2)*600,(j//2)*235))
preview.save(root/'preview.png')

