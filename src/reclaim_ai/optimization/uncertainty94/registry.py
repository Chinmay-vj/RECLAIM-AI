"""Evidence boundary, fixed historical distributions and candidate panel."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter as clock
from types import MappingProxyType
import json
import jsonschema
import numpy as np
from ..baseline import ROOT, require, METALS, authorize
from ..evolution93.engine import setup, OUT as PRIOR, OLD, read, digest, TARGETS
from ..search93.space import identity
from ..problem import Problem
from extend_recovery import demo_model

OUT = ROOT/'reports/phase_9_4a'
HIST = ROOT/'reports/phase_8_3'
CONFIG = ROOT/'configs/phase_9_4a_demo.json'
PIN = '0a0b4e35e5e138100d33abfdcf570b6d5a1cb350432af4668a8bd80146c7cf21'
CFG = 'f6f660826d65cb32a5dc52430165c80e91456d204cf2eba54f655f03a21ed2fa'
BACKUP = 'ff0492c156c49aefeb2c885a1433a55aaf09d625d16fbff613905d47f321bb31'
COLUMNS = ('mass',*METALS,*(m+'_efficiency' for m in METALS))


def fingerprint(obj):
    return sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True,init=False,eq=False)
class Review:
    def __init__(self,mode='SCIENTIFIC',ack=False):
        start = clock()
        authorize(mode,ack)
        require(digest(CONFIG)==CFG and digest(PRIOR/'artifact_fingerprints.json')==PIN,'Manifest or config drift')
        ctx,groups,audit = setup(mode,ack)
        pins = read(PRIOR/'artifact_fingerprints.json')
        require(len(pins)==616,'Release size')
        for path,h in pins.items():
            require(digest(ROOT/path)==h,'Historical drift '+path)
        historical = read(HIST/'artifact_fingerprints.json')
        for name in ['extended_simulation_statistics.json','joint_replay_validation.json','extended_convergence_analysis.json']:
            path = HIST/name
            require(digest(path)==historical[path.relative_to(ROOT).as_posix()],'Phase 8.3 drift '+name)
        hand = read(PRIOR/'phase_9_4_handoff.json')
        jsonschema.validate(hand,read(PRIOR/'phase_9_4_interface_schema.json'))
        require(read(PRIOR/'readiness.json')['phase_9_4_engineering_ready'] and
                hand['prior_manifest']==audit['pin'] and hand['problem_ids']==
                {t:{e:p.id for e,p in g.items()} for t,g in groups.items()},'Handoff mismatch')
        p = groups['BALANCED']['E1']
        a = p._model.source
        require(len(a.route.stages)==1 and len(set(p._pay))==1,'Unsupported historical boundary')
        coeff = read(ROOT/'configs/phase_9_1_demo.json')['coefficients']
        require(dict(p._k)=={k:v['value'] for k,v in coeff.items()},'Coefficient mismatch')
        dist = {v.id:(v.lower,v.point,v.upper) for v in demo_model().variables}
        dist.update({m+'_efficiency':tuple(a.route.stages[0].efficiencies[m].triangular_fraction) for m in METALS})
        require(tuple(dist)==COLUMNS and dist['mass']==(990,1000,1010),'Unexpected variable order')
        sources = {f.name:digest(f) for f in sorted(Path(__file__).parent.glob('*.py'))}
        audit.update(phase93b=len(pins),manifest93b=PIN,configuration=CFG,seconds94=clock()-start)
        for name,value in dict(ctx=ctx,groups=MappingProxyType({t:MappingProxyType(g) for t,g in groups.items()}),
            p=p,dist=MappingProxyType(dist),costs=MappingProxyType({k:float(v) for k,v in p._ref.costs_eur.items()}),
            source=fingerprint([sources,PIN,CFG,np.__version__]),audit=audit).items():
            object.__setattr__(self,name,value)

    @property
    def config(self):
        require(digest(CONFIG)==CFG,'Changed assumptions')
        return read(CONFIG)


def guard(review):
    require(type(review) is Review and type(getattr(review,'p',None)) is Problem,'Authenticated REVIEW required')


def registry(review):
    guard(review)
    items = {}
    def add(name,meaning,unit,value,bounds,category,origin,triangle=None):
        items[name] = dict(id=name,description=meaning,unit=unit,nominal=value,bounds=bounds,
            physical_bounds=bounds if category=='stochastic' else 'Model domain only',
            category=category,provenance=origin,calibrated=False,probabilistic=triangle is not None,
            sensitivity_only=category=='sensitivity',distribution='triangular' if triangle else None,
            parameters=list(triangle) if triangle else None,method='PCG64 named stream' if triangle else 'fixed per profile',
            dependence='Independent input stream, shared across decisions' if triangle else 'No probability assigned',
            targets=list(TARGETS),variants=['quadratic','linear blend'],classification='Illustrative only',
            version='9.4A',configuration=CFG)
    for name,v in review.dist.items():
        mass = name=='mass'
        add(name,'Positive feed mass' if mass else ('Primary baseline recovery' if '_' in name else 'Feed mass fraction'),
            'g' if mass else 'fraction',v[1],[0,None] if mass else [0,1],'stochastic',
            'Phase 8.1.1 route' if '_' in name else 'Phase 7.2 demo_model',v)
    for k,v in read(ROOT/'configs/phase_9_1_demo.json')['coefficients'].items():
        add(k,v['role'],v['units'],v['value'],v['range'],'sensitivity','Phase 9.1 coefficient registry')
    for m,price in zip(METALS,review.p._prices):
        add('price_'+m,'Archived 2023 metal price','EUR/kg metal',price,[price,price],'evidence','Phase 8.2 valuation')
    for k,value in review.costs.items():
        add('base_'+k,k+' charge','EUR/kg feed',value,[value,value],'assumption','Phase 8.2 commercial')
    add('payable','Payable revenue fraction','fraction',review.p._pay[0],[0,1],'assumption','Phase 8.2 commercial')
    add('lambda','Linear reprocessing weight','fraction',0,[0,1],'sensitivity','Phase 9.4A cost variant')
    add('industrial_impacts','Unavailable measured burden conversion','unavailable',None,None,'unsupported','No calibration')
    return items


def check_registry(review,provided):
    require(fingerprint(provided)==fingerprint(registry(review)),'Unknown or altered registry entry')


def profiles(review):
    guard(review)
    base = dict(review.p._k)
    result = {'nominal':base}
    def variant(name,changes):
        result[name] = base | {k:base[k]*factor for k,factor in changes.items()}
    for k in base:
        for f in review.config['factors']:
            if f!=1:
                variant(f'{k}_{f:g}',{k:f})
    variant('weaker',dict(strength=.8,tilt=.8,rate=.8))
    variant('higher_processing',dict(cost_i=1.2,cost_p=1.2))
    variant('lower_reprocessing',dict(rate=.8))
    for name,x,y in [('adverse',.8,1.2),('favourable',1.2,.8)]:
        variant(name,dict(strength=x,tilt=x,rate=x,cost_i=y,cost_p=y,cost_r=y))
    limits = registry(review)
    for profile in result.values():
        for k,v in profile.items():
            lo,hi = limits[k]['bounds']
            require(lo<=v<=hi,'Coefficient bounds')
    return result


@dataclass(frozen=True)
class Candidate:
    label: str
    problem: Problem
    controls: tuple
    origin: str

    def __post_init__(self):
        require(type(self.problem) is Problem and type(self.controls) is tuple and len(self.controls)==3,
                'Invalid candidate')
        require(all(np.isfinite(v) and 0<=v<=1 for v in self.controls) and
                (self.problem.target or self.controls[1]==.5),'Invalid priority or bounds')

    def record(self):
        p = self.problem
        x = self.controls if p.target else self.controls[::2]
        s = p.evaluate_candidate(x)
        return dict(label=self.label,id=identity(p,np.array([0.,*self.controls])),controls=list(self.controls),
            target=p.spec.target,origin=self.origin,problem=p.id,metrics=s['metrics'],
            constraints=[r.model_dump(mode='json') for r in p.active],feasible=s['feasibility']['feasible'])


def panel(review):
    guard(review)
    def from_row(label,e,row,origin):
        return Candidate(label,review.groups[TARGETS[int(row[0])]][e],tuple(row[1:4]),origin)
    with np.load(PRIOR/'screening/challengers.npz',allow_pickle=False) as z:
        refs = z['rows']
    data = read(PRIOR/'independent_solution_validation.json')['records']
    def best(e,metric):
        return max((v for v in data if v['reason'].startswith(e+'_') and '_NSGA_' in v['reason']
                    and v['reason'].endswith('archive')),key=lambda v:v['metrics'][metric])
    candidates = {}
    for label,j,e in [('A',0,'E1'),('B',1,'E1'),('D',2,'E2'),('E',3,'E3'),('F',4,'E1')]:
        candidates[label] = from_row(label,e,refs[j],f'9.3B screening/challengers row {j} / {e}')
    for label,e,metric in [('C','E8','operating_profit'),('I','E10','Au')]:
        v = best(e,metric)
        c = Candidate(label,review.groups[v['target']][e],tuple(v['full']),v['reason'])
        require(c.record()['id']==v['id'],'Candidate identity drift')
        candidates[label] = c
    with np.load(PRIOR/'fronts/refined_E5.npz',allow_pickle=False) as z:
        candidates['G'] = from_row('G','E5',z['rows'][0],'Refined E5')
    with np.load(PRIOR/'screening/E9_1000.npz',allow_pickle=False) as z:
        rows = z['rows']
    for label,idx in [('H',np.flatnonzero(rows[:,0]==3)[len(rows[rows[:,0]==3])//2]),
                      ('J',np.argmax(rows[:,3])),('K',np.argmin(rows[:,1]))]:
        candidates[label] = from_row(label,'E9',rows[idx],f'E9_1000 row {idx}')
    with np.load(PRIOR/'checkpoints/E10_64_42_GOLD.npz',allow_pickle=False) as z:
        j = np.argmax(z['CV'])
        candidates['L'] = from_row('L','E10',z['rows'][j],f'E10_64_42_GOLD proposal {j}')
    require(candidates['F'].controls==candidates['D'].controls,'Criterion E alias changed')
    return dict(sorted(candidates.items()))

