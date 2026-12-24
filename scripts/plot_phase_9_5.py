"""Render stored policy diagnostics with the plotting environment."""
from pathlib import Path
import argparse,json,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import xml.etree.ElementTree as ET
import hashlib

start = time.perf_counter()
cli = argparse.ArgumentParser()
cli.add_argument('--operating-mode',choices=['REVIEW'],required=True)
cli.add_argument('--acknowledge-illustrative',required=True,action='store_true')
cli.parse_args()
out = Path(__file__).resolve().parents[1]/'reports/phase_9_5'
folder = out/'figures'
if (out/'artifact_fingerprints.json').exists():
    raise ValueError('Sealed')
folder.mkdir(exist_ok=True)


def get(k):
    path = out/(k+'.json')
    receipt = out/'checkpoints'/path.name
    if receipt.exists() and hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads(receipt.read_bytes())['digest']:
        raise ValueError('Stage drift')
    return json.loads(path.read_bytes())


p,d,g,l,v,m,perf = map(get,['decision_protocol','ranking_results','global_weights','local_weights','rank_reversal','model_form','performance'])
profiles = list(p['profiles'])
labels = ['Balanced','Profit','Recovery','Resource','Downside']
ids = p['scopes']['unrestricted']
u = 'unrestricted/'
r = d['rankings']
criteria = ['Profit','Recovery','Burden','CVaR']
blue,green,red = '#155a86','#008177','#c65531'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
    'grid.alpha':.18,'axes.axisbelow':True,'axes.titlecolor':'#153950','axes.titleweight':'bold','svg.fonttype':'none'})
images = []


def page(name,t1,t2):
    global fig,a,b,title
    title = name
    fig,(a,b)=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,t in zip((a,b),(t1,t2)):
        ax.set_title(t,loc='left',pad=9)


def finish():
    for ext in ['png','svg']:
        fig.savefig(folder/(title+'.'+ext),dpi=180)
    plt.close(fig)
    ET.parse(folder/(title+'.svg'))
    im = Image.open(folder/(title+'.png')).convert('RGB')
    im.thumbnail((620,250))
    images.append(im)
    print(len(images),'/14 verified',title,flush=True)


def mat(name):
    return r[u+name]['mathematics']


def heat(ax,x,names,cols,lo,hi,cmap='Blues'):
    ax.grid(False)
    fig.colorbar(ax.imshow(x,aspect='auto',vmin=lo,vmax=hi,cmap=cmap),ax=ax)
    ax.set_yticks(range(len(names)),names,fontsize=8)
    ax.set_xticks(range(len(cols)),cols)


def ranking(ax,key):
    z = mat(key)
    ix = np.argsort(-np.array(z['scores']))
    ax.barh(np.array(ids)[ix],np.array(z['scores'])[ix],color=[green]+[blue]*18)
    ax.invert_yaxis()
    ax.set_xlim(0,1)
    ax.tick_params(axis='y',labelsize=8)
    ax.set_xlabel('Relative closeness')


page('01_scope','01   |   Decision workflow','02   |   Eligibility before ranking')
a.axis('off')
for i,t in enumerate(['19 fixed decisions · primary 200k evidence','Choose scope and exclude ineligible rows',
                      'Select policy weights and recovery axis','Normalize → weight → measure distances','Shared ranks and sensitivity evidence']):
    a.text(.5,.91-.2*i,t,transform=a.transAxes,ha='center',va='center',bbox=dict(boxstyle='round,pad=.6',fc='#eef6f8',ec=blue))
b.barh(['All','Burden ≤ 100','90% empirical','90% pointwise','90% family','95% family','99% family'],
       [len(p['scopes'][k]) for k in list(p['scopes'])[:5]+['family_0.95','family_0.99']],color=green)
b.invert_yaxis()
b.set_xlabel('Physical decisions')
finish()
page('02_matrix','03   |   Evidence · benefit-oriented display scale','04   |   Raw criterion Pearson correlation')
z = np.array(mat('BALANCED_minmax')['normalized'])
heat(a,z,ids,criteria,0,1)
corr = np.corrcoef(np.array(mat('BALANCED')['original']).T)
heat(b,corr,criteria,criteria,-1,1,'RdBu')
for i in range(4):
    for j in range(4):
        b.text(i,j,f'{corr[j,i]:.3f}',ha='center',va='center',color='white' if abs(corr[j,i])>.65 else 'black')
finish()
page('03_policy','05   |   Vector-normalized dispersion','06   |   Illustrative policy weights')
a.bar(criteria,np.std(mat('BALANCED')['normalized'],axis=0,ddof=1),color=blue)
a.set_ylabel('Sample SD')
heat(b,list(p['profiles'].values()),labels,criteria,0,.6)
finish()
page('04_methods','07   |   Data weights · 19 alternatives','08   |   Balanced ideal distances')
for i,k in enumerate(['entropy','critic']):
    a.bar(np.arange(4)+.35*i,mat(k)['weights'],.35,label=k.upper(),color=[blue,green][i])
a.set_xticks(np.arange(4)+.175,criteria)
a.legend()
for k in ['d_positive','d_negative']:
    b.scatter(mat('BALANCED')[k],ids,label=k.replace('d_',''))
b.legend()
b.set_xlabel('Euclidean distance')
finish()
for i in [0,2,4]:
    page(f'0{5+i//2}_policy',f'{9+i:02}   |   '+labels[i]+' profile',f'{10+i:02}   |   '+(labels[i+1]+' profile' if i<4 else '90% conservative · balanced'))
    ranking(a,profiles[i])
    if i<4:
        ranking(b,profiles[i+1])
    else:
        for scope,mark in [('point_0.9','o'),('family_0.9','x')]:
            z = r[scope+'/BALANCED']['mathematics']
            b.scatter(z['scores'],z['ids'],label=scope,marker=mark)
        b.legend()
        b.set_xlim(0,1)
        b.set_xlabel('Closeness within each scope only')
    finish()
page('08_limits','15   |   Empty 95% reliability scope','16   |   Metal-specific recovery profiles')
gold = [x for x in p['population'] if x['joint'] is not None]
a.scatter([x['simultaneous'][1] for x in gold],[x['label'] for x in gold],color=blue,label='Family upper bound')
a.axvline(.95,ls='--',color=red,label='Requirement')
a.legend(loc='lower left')
order = np.array([np.argsort(np.argsort(-np.array(mat(k)['scores'])))+1 for k in p['targets']])
heat(b,order.T,ids,p['targets'],1,19,'viridis_r')
finish()
page('09_hybrid','17   |   Rank by weighting method','18   |   Hybrid transition · balanced preference')
heat(a,np.array([np.argsort(np.argsort(-np.array(mat(k)['scores'])))+1 for k in ('BALANCED','entropy','critic')]).T,
     ids,['Policy','Entropy','CRITIC'],1,19,'viridis_r')
for method,color in [('entropy',green),('critic',blue)]:
    for name,style in [('E','--'),('R5','-')]:
        keys = [method]+[method+'_'+str(t) for t in p['alpha'][1:-1]]+['BALANCED']
        b.plot(p['alpha'],[mat(k)['scores'][ids.index(name)] for k in keys],style+'o',color=color,label=method+' '+name)
b.set_ylim(0,1)
b.set_xlabel('Preference share')
b.set_ylabel('Closeness')
b.legend(ncols=2)
finish()
page('10_weights','19   |   Profit weight · proportional remainder','20   |   Global first-place share')
grid = np.array(g[u+'BALANCED/grid'][0]['scores'])
for name in ['E','R5','D','U90','HR','C']:
    a.plot(np.linspace(0,1,101),grid[:,ids.index(name)],label=name)
a.legend(ncols=3)
a.set_ylim(0,1)
a.set_xlabel('Profit weight · 0.01 grid')
a.set_ylabel('Closeness')
b.barh(ids,np.array(g['unrestricted']['win'])*100,color=green)
b.set_xlabel('Percent of uniform simplex draws')
finish()
page('11_dispersion','21   |   Uniform weights · rank frequency','22   |   Local first-place share')
heat(a,np.array(g['unrestricted']['rank_counts'])[:,1:]/p['global_n'],ids,range(1,20),0,1)
heat(b,np.array([l[u+k]['win'] for k in profiles]).T,ids,labels,0,1)
finish()
page('12_reversal','23   |   Normalization · preferred identities','24   |   One removal · survivor reversals')
a.axis('off')
table = a.table(cellText=[[name,r[u+k]['preferred'][0],r[u+k+'_minmax']['preferred'][0]] for name,k in zip(labels,profiles)],
            colLabels=['Policy','Vector','Min–max'],loc='center',cellLoc='center')
table.scale(1,2.3)
arr = np.array([[v[u+k]['tests'][i]['reversals'] for k in profiles] for i in ids])
heat(b,arr,ids,labels,0,arr.max(),'Oranges')
b.set_ylabel('Removed decision')
finish()
page('13_models','25   |   Reduced and grouped · rank','26   |   Model specifications changing leader')
heat(a,np.array([np.argsort(np.argsort(-np.array(mat(k)['scores'])))+1 for k in ('BALANCED','without_tail','without_mean','grouped')]).T,
     ids,['All','No tail','No mean','Grouped'],1,19,'viridis_r')
b.bar(labels,[sum(spec['profiles'][k]['preferred']!=r[u+k]['preferred'] for spec in m['models'].values()) for k in profiles],color=red)
b.set_ylim(0,len(m['models']))
b.set_ylabel('Count of 50 fixed specifications')
finish()
page('14_context','27   |   Balanced · leader and nearby alternatives','28   |   Measured stage times')
for name in ['R5','E','D']:
    a.bar(name,mat('BALANCED')['scores'][ids.index(name)],color=blue)
a.set_ylim(0,1)
a.set_ylabel('Closeness · illustrative window 0.01')
b.barh(['Ranking','Global + grids','Local','Removals','Model profiles','Paired rows'],list(perf['stages'].values()),color=green)
b.set_xlabel('Seconds · original campaign')
finish()
preview = Image.new('RGB',(1240,7*255),'white')
for i,im in enumerate(images):
    preview.paste(im,((i%2)*620,(i//2)*255))
preview.save(out/'preview.png')
Image.open(out/'preview.png').load()
(out/'plot_runtime.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,pairs=len(images))))

