"""Figures from stored validation evidence only."""
from pathlib import Path
import argparse
import json
import csv
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
import xml.etree.ElementTree as ET
matplotlib.use('Agg')
parser = argparse.ArgumentParser()
parser.add_argument('--operating-mode',required=True,choices=['REVIEW'])
parser.add_argument('--acknowledge-illustrative',action='store_true',required=True)
parser.parse_args()
out = Path(__file__).resolve().parents[1]/'reports/phase_9_4c'
if (out/'artifact_fingerprints.json').exists():
    raise ValueError('Sealed')
folder = out/'figures'
folder.mkdir(exist_ok=True)
def get(k):
    return json.loads((out/(k+'.json')).read_bytes())


p,matrix,conv,bottles,sens,pairs,perf = map(get,['validation_protocol','evidence','convergence_analysis',
    'constraint_bottlenecks','sensitivity','paired_comparisons','performance'])
rows = {v['label']:v for v in matrix}
with (out/'historical_comparison.csv').open() as src:
    hist = {r['label']:r for r in csv.DictReader(src)}
allids = list(rows)
gold = list(bottles)
sel = ['A','D','I','C','R1','R3','HR']
blue,red,green,amber = '#165483','#bf472a','#007e78','#bd8100'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
                     'grid.alpha':.19,'axes.axisbelow':True,'axes.titlecolor':'#163953','axes.titleweight':'bold',
                     'svg.fonttype':'none','axes.formatter.useoffset':False})
images = []
def page(name,left,right):
    global fig,a,b,title
    title = name
    fig,(a,b) = plt.subplots(1,2,figsize=(11.8,4.4),layout='constrained')
    for ax,desc in zip((a,b),(left,right)):
        ax.set_title(desc,pad=12,loc='left')


def finish():
    for ext in ['png','svg']:
        fig.savefig(folder/(title+'.'+ext),dpi=180)
    plt.close(fig)
    ET.parse(folder/(title+'.svg'))
    im = Image.open(folder/(title+'.png')).convert('RGB')
    im.thumbnail((610,230))
    images.append(im)
    print('Validated',len(images),'/12',title,flush=True)


def col(k,ids=allids):
    return np.array([rows[x][k] for x in ids])


def lines(ax,names,metric,shift=False):
    for x in names:
        steps = conv['extension'][x][metric]['steps']
        vals = np.array([v['value'] for v in steps])
        ax.plot(range(5),vals-vals[3] if shift else 100*vals,marker='.',label=x)
    ax.axvspan(3.03,4.1,color='#eef1f3')
    ax.set_xticks(range(5),['25k','50k','100k','200k','400k*'])
    ax.set_xlabel('Nested rows     * diagnostic only')
    if len(names)>1:
        ax.legend(fontsize=8,ncols=2)


page('01_design','01   |   Independent validation','02   |   Random stream separation')
for ax,labels in [(a,['19 frozen decisions · no reselection','One common independent bank','25k → 50k → 100k → 200k primary','400k diagnostic · paired continuation','Evidence matrix · restrictions retained']),
                  (b,['946001 · optimization excluded','947101 · seven named PCG64 streams','One shared mass draw per row','947102 · paired bootstrap indices','947103 · reserved diagnostics'])]:
    ax.axis('off')
    for i,label in enumerate(labels):
        ax.text(.5,.9-.2*i,label,ha='center',va='center',transform=ax.transAxes,
                bbox=dict(boxstyle='round,pad=.6',fc='#e9f3f6',ec=blue))
finish()
page('02_stability','03   |   Mean shift from 200k · EUR / batch','04   |   CVaR 5% shift from 200k · EUR / batch')
lines(a,['A','I','D','R1'],'profit',True)
lines(b,['A','I','D','R3'],'tail',True)
finish()
page('03_precision','05   |   E10 joint satisfaction · %','06   |   Candidate I · expenditure pass %')
lines(a,['HR','U90','C'],'joint')
a.axhline(90,ls='--',color=red)
lines(b,['I'],'I_cost')
finish()
page('04_history','07   |   Candidate I · joint satisfaction %','08   |   Operating profit · EUR / batch')
lines(a,['I'],'joint')
for k,marker,color in zip(['point','optimization','validation'],['o','+','x'],[blue,red,green]):
    b.scatter(sel,[float(hist[x][k]) for x in sel],marker=marker,color=color,label=k)
b.legend()
finish()
page('05_downside','09   |   Profit density · EUR / batch','10   |   Worst-fraction mean · EUR / batch')
for x in ['A','D','R3']:
    with np.load(out/'checkpoints'/('main_'+x+'.npz'),allow_pickle=False) as z:
        a.hist(z['operating_profit'],bins=70,density=True,histtype='step',label=x)
a.legend()
for k,c in zip(['cvar01','cvar05','cvar10'],[red,blue,green]):
    b.plot(sel,col(k,sel),'o',color=c,label=k[-2:]+'%')
b.legend()
finish()
page('06_pairs','11   |   Paired differences · simultaneous 95%','12   |   Expected recovery fractions')
for idx,k in enumerate(['R1-A-profit','D-A-profit','R3-A-tail']):
    rec = pairs[k]
    a.errorbar(rec['delta'],idx,xerr=(rec['simultaneous'][1]-rec['delta']),fmt='o',color=blue,capsize=5)
a.set_yticks(range(3),['R1 − A mean','D − A mean','R3 − A tail'])
a.set_xlabel('EUR / batch · intervals may be narrower than marks')
for k in ['Cu','Au','Ag','balanced_recovery']:
    b.plot(sel,col(k,sel),'o',label=k.replace('_recovery',''))
b.legend(ncols=2,fontsize=8)
finish()
page('07_scope','13   |   Burden versus balanced recovery','14   |   Joint satisfaction · simultaneous 95%')
fig.colorbar(a.scatter(col('resource_burden'),col('balanced_recovery'),c=col('operating_profit'),s=40),ax=a,label='EUR / batch')
a.set_xlabel('Dimensionless index')
a.set_ylabel('Balanced fraction')
for i,x in enumerate(gold):
    v = rows[x]
    l,h = v['simultaneous']
    b.errorbar(100*v['joint'],i,xerr=100*(h-l)/2,fmt='.',capsize=3,color=blue)
b.set_yticks(range(len(gold)),gold)
for val in [90,95,99]:
    b.axvline(val,color=red,ls='--',lw=.8)
b.set_xlabel('GOLD · %')
finish()
page('08_patterns','15   |   Marginal failure probability','16   |   Complete failure patterns')
rules = ['Cost','Profit','Burden','Cu']
for ax,vals,names in [(a,[[q['marginal'] for q in bottles[x]['rules'].values()] for x in gold],rules),
        (b,[bottles[x]['probabilities'] for x in gold],[format(i,'04b')[::-1] for i in range(16)])]:
    fig.colorbar(ax.imshow(vals,aspect='auto',cmap='Blues',vmin=0,vmax=1),ax=ax)
    ax.grid(False)
    ax.set_xticks(range(len(names)),names,rotation=60 if ax==b else 0)
    ax.set_yticks(range(len(gold)),gold)
b.set_xlabel('Cost, profit, burden, Cu · 1 means failed')
finish()
page('09_bottlenecks','17   |   Exclusive and overlapping failures','18   |   Counterfactual minimum profit')
offset = np.zeros(len(gold))
for j,label in enumerate(rules+['Multiple']):
    val = np.array([bottles[x]['multiple'] if j==4 else list(bottles[x]['rules'].values())[j]['exclusive'] for x in gold])
    a.barh(gold,val,left=offset,label=label)
    offset += val
a.legend(fontsize=7,ncols=3,loc='lower right')
for x in ['HR','I','D']:
    b.plot(p['thresholds'][1],bottles[x]['rules']['min_profit_eur']['curve'],'o-',label=x)
b.axhline(.95,color=red,ls='--')
b.set_xlabel('Minimum EUR / batch · other thresholds fixed')
b.set_ylabel('Joint probability')
b.legend()
finish()
page('10_sensitivity','19   |   Pairwise order reversals','20   |   Cost blend · mean EUR / batch')
models = ['weaker','higher_processing','lower_reprocessing','adverse','favourable']
a.barh(models,[sens[k]['profit_reversals'] for k in models],color=blue,label='Profit')
a.scatter([sens[k]['tail_reversals'] for k in models],models,color=red,label='CVaR')
a.legend()
for x in ['A','I','R1','D']:
    b.plot(p['weights'],[sens[k]['rows'][x]['profit'] for k in ['nominal','blend_0.25','blend_0.5','blend_0.75','blend_1']],label=x)
b.set_xlabel('Linear weight')
b.legend()
finish()
page('11_evidence','21   |   Mean difference relative to C · µEUR','22   |   Independent finalist evidence')
for k in ['optimization','validation']:
    a.plot(['B','R1','C'],[(float(hist[x][k])-float(hist['C'][k]))*1e6 for x in ['B','R1','C']],'o-',label=k)
a.legend()
fig.colorbar(b.scatter(col('operating_profit'),col('cvar05'),c=col('resource_burden'),s=42),ax=b,label='Burden')
b.set_xlabel('Mean EUR / batch')
b.set_ylabel('CVaR 5% EUR / batch')
finish()
page('12_cost','23   |   90% familywise classifications','24   |   Recorded computation · seconds')
for i,stage in enumerate(['primary','extension']):
    lohi = [get('checkpoints/'+('main_' if i==0 else 'extra_')+x)['state']['rows'][-1]['joint']['classification']['0.9']['family'] for x in gold]
    a.bar(np.arange(3)+.36*i,[lohi.count(k) for k in ('pass','ambiguous','shortfall')],.36,label=stage)
a.set_xticks(np.arange(3)+.18,['Pass','Ambiguous','Shortfall'])
a.legend()
a.set_ylabel('GOLD decisions')
d = perf['diagnostics']
b.bar(['Primary + extra','Bootstrap','Sensitivity'],[perf['primary']['seconds'],d['bootstrap'],d['profiles']],color=[blue,green,red])
b.set_xlabel(f"Diagnostic peak RSS {d['memory']['peak']:.1f} MiB")
finish()
preview = Image.new('RGB',(1220,6*235),'white')
for j,im in enumerate(images):
    preview.paste(im,((j%2)*610,(j//2)*235))
preview.save(out/'preview.png')

