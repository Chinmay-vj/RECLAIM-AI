"""Bind the upstream selection before sampling. No outcomes in this module."""
from ..robust94.core import *
from ..robust94.release import consume
from ..uncertainty94.registry import Review, profiles, METALS

B = OUT
OUT = ROOT/'reports/phase_9_4c'
CFG = ROOT/'configs/phase_9_4c_demo.json'
PIN_B = '3e0861953c7eb637cb35b414f8dcc55f26c411c22d7f6735df23fdb302fac7bd'
PROTOCOL = OUT/'validation_protocol.json'
LOCK = OUT/'protocol.sha256'


def context(args):
    r = Review(args.operating_mode,args.acknowledge_illustrative)
    require(digest(B/'artifact_fingerprints.json')==PIN_B,'Historical manifest drift')
    return r


def frozen(r):
    h = load(B/'phase_9_4c_handoff.json')
    require(consume(r,h,load(B/'phase_9_4c_interface_schema.json'))==19 and
            h['candidates']==load(B/'finalists.json') and h['registry_sha256']==digest(B/'finalists.json'),'Selection')
    ids = {}
    for k,v in h['candidates'].items():
        role = v['roles'][0]
        label = {'highest GOLD lower bound':'HR','eligible 0.9':'P90','ambiguous 0.9':'U90'}.get(role,role.split()[0])
        ids[label] = k
    require(len(ids)==19,'Alias collision')
    stage = r.p._model.source.route
    names = ['variable/'+k if not k.endswith('_efficiency') else f'recovery/{stage.id}/{stage.stages[0].id}/{k[:2]}' for k in r.dist]
    cfg = load(CFG)
    streams = {name:[cfg['seed'],*map(int,np.frombuffer(sha256(name.encode()).digest(),dtype='<u4'))] for name in names}
    require(len({cfg['seed'],cfg['bootstrap_seed'],cfg['diagnostic_seed']})==3 and
            all(947000<=cfg[k]<948000 for k in ('seed','bootstrap_seed','diagnostic_seed')),'Stream namespace')
    return dict(**cfg,prior=PIN_B,registry=h['registry_sha256'],candidates=h['candidates'],ids=ids,
                upstream=h['prohibited_bank'],model=r.source,law=dict(r.dist),prices=list(r.p._prices),
                payable=list(r.p._pay),costs=dict(r.costs),rules=h['E10_GOLD'],profiles=profiles(r),
                weights=h['cost_weights'],streams=streams,spawn_key=[],generator='PCG64 SeedSequence entropy by column, row index starts at zero')


def authenticate(r):
    require(digest(PROTOCOL)==LOCK.read_text().strip(),'Protocol digest mismatch')
    p = load(PROTOCOL)
    require(fingerprint(p)==fingerprint(frozen(r)),'Protocol drift')
    return p


def candidates(r,p):
    return {a:candidate(r,p['candidates'][k]['target'],p['candidates'][k]['controls']) for a,k in p['ids'].items()}

