"""Frozen, model-conditional decision inputs. No process simulation."""
from hashlib import sha256
from pathlib import Path
import json
import csv
from time import perf_counter as clock
import numpy as np
import psutil
from ..baseline import authorize, require, ROOT

PRIOR = ROOT/'reports/phase_9_4c'
OUT = ROOT/'reports/phase_9_5'
CFG = ROOT/'configs/phase_9_5_demo.json'
PROTO = OUT/'decision_protocol.json'
LOCK = OUT/'protocol.sha256'
MAN = OUT/'artifact_fingerprints.json'
PIN = '24f762af3593c987025640878693261fcdf35a9e8a850cbf96d38b765d5815f5'
HERE = Path(__file__).parent


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def convert(v):
    if isinstance(v,np.ndarray):
        return v.tolist()
    if isinstance(v,np.generic):
        return v.item()
    raise TypeError(type(v))


def encode(v):
    return json.dumps(v,allow_nan=False,default=convert,ensure_ascii=False)


def identity(v):
    return sha256(encode(v).encode()).hexdigest()


def save(path,v):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(encode(v),encoding='utf8')
    tmp.replace(path)


def export(name,rows):
    path = OUT/(name+'.csv')
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def memory():
    info = psutil.Process().memory_info()
    return dict(rss=info.rss/2**20,peak=getattr(info,'peak_wset',info.rss)/2**20)


def historical(name):
    path = PRIOR/name
    pins = load(PRIOR/'artifact_fingerprints.json')
    require(digest(path)==pins[path.relative_to(ROOT).as_posix()],'Prior drift '+name)
    return load(path)


def build():
    cfg = load(CFG)
    require(digest(PRIOR/'artifact_fingerprints.json')==PIN==cfg['prior'] and
            digest(PRIOR/'validation_protocol.json')==cfg['validation'],'Release pin')
    hand = historical('phase_9_5_handoff.json')
    rows = historical('evidence.json')
    gates = historical('readiness.json')
    require(hand['evidence']==rows and hand['primary']==200000 and gates['phase_9_5_engineering_ready']
            and not gates['scientific_process_model_validated'] and not gates['primary_reliability_feasibility_observed']
            and historical('regression.json')['passed']==543,'Historical contract')
    masks = historical('candidate_eligibility.json')
    conv = historical('convergence_analysis.json')['primary']
    require(sum(z['passed'] for v in conv.values() for z in v.values())==52,'Unresolved primary metrics')
    require(len(rows)==len({x['id'] for x in rows})==len(masks)==19,'Physical duplicates')
    for x in rows:
        k = sha256(x['target'].encode()+np.array(x['controls'],dtype='<f8').tobytes()).hexdigest()
        require(k==x['id'] and x['eligibility']==masks[x['label']] and not x['unresolved'],'Identity')
        require((x['target']=='GOLD')==(x['joint'] is not None),'Scope availability')
    scopes = {s:[x['label'] for x in rows if x['eligibility'][s] is True] for s in rows[0]['eligibility']}
    require(list(map(len,scopes.values()))==[19,5,8,7,4,0,0,0,0,0,0] and
            scopes['family_0.9']==['B','R1','HR','P90'],'Eligibility mismatch')
    fields = historical('decision_evidence_schema.json')['fields']
    names = ['Expected profit','Expected geometric recovery','Resource burden proxy','Lower-tail 5% profit',
             'Copper recovery','Gold recovery','Silver recovery','Expected expenditure','Expected tracked mass',
             'Mean margin','Negative profit probability','E10 joint reliability','Simultaneous 95% lower bound']
    keys = cfg['criteria']+['Cu','Au','Ag','expenditure','tracked','margin_percent','negative','joint','simultaneous']
    registry = {f'C{i+1}':dict(**fields[k],name=n,source=k,component=0 if k=='simultaneous' else None,
        evidence='phase_9_4c/evidence.json',availability=sum(x[k] is not None for x in rows),
        scope='GOLD only' if i>=11 else 'all',missing='null excludes required comparison',
        restriction='Exclude unresolved mandatory metrics. Only mean profit, CVaR5 and GOLD joint probability have individual monitored series here.')
        for i,(k,n) in enumerate(zip(keys,names))}
    registry['C13']['direction']='benefit'
    return dict(**cfg,config_sha256=digest(CFG),population=rows,scopes=scopes,registry=registry,
                evidence_sha256=digest(PRIOR/'evidence.json'),prior_counts=dict(entries=186,regression=543,converged=52))


def authenticated(mode,ack):
    authorize(mode,ack)
    require(digest(PROTO)==LOCK.read_text().strip(),'Protocol lock')
    p = load(PROTO)
    require(p==build(),'Protocol drift')
    return p

