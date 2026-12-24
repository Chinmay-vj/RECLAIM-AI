"""Fixed-budget categorical NSGA-II and generation-boundary recovery."""
from collections import defaultdict
from itertools import product
from time import perf_counter as clock
from scipy.stats import qmc
from ..evolution93.operators import survive, tournament, sbx, mutate
from ..uncertainty94.registry import panel, PRIOR
from ..search93.space import identity
from .core import *


def pool(r,cfg):
    rows = {}
    def add(t,x,role,source=None):
        x = list(map(float,x))
        if t=='BALANCED':
            x[1] = .5
        c = candidate(r,t,x)
        rows.setdefault(c.label,dict(t=t,x=x,roles=[]))['roles'].append([role,source])
    anchors = panel(r)
    for label,c in anchors.items():
        add(c.problem.spec.target,c.controls,label,c.record()['id'])
    ids = load(PRIOR/'screening/identifiers.json')
    for key in ('challengers','E8_1000','E9_1000','E10_1000'):
        with np.load(PRIOR/'screening'/(key+'.npz'),allow_pickle=False) as z:
            for j,row in enumerate(z['rows']):
                t = TARGETS[int(row[0])]
                p = r.groups[t]['E9' if key=='challengers' else key.split('_')[0]]
                require(identity(p,row)==ids[key][j],'Source mismatch')
                add(t,row[1:4],f'{key}/{j}',ids[key][j])
    with np.load(ROOT/'reports/phase_9_3a/search_fronts.npz',allow_pickle=False) as z:
        for e in ['E4','E5','E6','E7']:
            row = z[e][0]
            t = TARGETS[int(row[0])]
            add(t,row[1:4],e,identity(r.groups[t][e],row))
    for j,t in enumerate(TARGETS):
        for i,x in enumerate(qmc.Sobol(3,seed=cfg['sobol_seed']+j).random_base2(6)):
            add(t,x,'Sobol/'+str(i))
        for x in product([0.,1.],repeat=3):
            add(t,x,'corner')
    for shift in np.vstack([np.eye(3),-np.eye(3)]):
        add('GOLD',np.clip(anchors['I'].controls+.001*shift,0,1),'boundary I')
    return rows


def variation(pop,rank,crowd,rng,gold):
    n = len(pop)
    a,b = rng.integers(n,size=(2,n))
    parents = pop[tournament(rank,crowd,a,b,rng.random(n)<.5)]
    t = parents[:,0].copy()
    if not gold:
        change = rng.random(n)<.1
        t[change] = rng.integers(4,size=change.sum())
    x = mutate(sbx(*np.split(parents[:,1:],2),rng,.9,15),rng,1/3,20)
    x[t==TARGETS.index('BALANCED'),1] = .5
    return np.column_stack([t,x])


def evolve(e,seed,n,total,fetch,path,key,stop=None):
    rng = np.random.default_rng(seed)
    gold = e in ('R8','R9')
    archive,history = [],[]
    pop = np.empty((0,4))
    if path.exists():
        state = checkpoint(path,key)
        archive,history = state['archive'],state['history']
        pop = np.array(state['pop'])
        rng.bit_generator.state = state['rng']
        rank = np.array(state['rank'])
        crowd = np.array([np.inf if v is None else v for v in state['crowd']])
        fetch.restore(state['delta'],archive)
    for gen in range(len(history)+1,total+1):
        if gen==1:
            tags = np.full(n,TARGETS.index('GOLD')) if gold else np.arange(n)%4
            new = np.column_stack([tags,rng.random((n,3))])
            new[tags==TARGETS.index('BALANCED'),2] = .5
        else:
            new = variation(pop,rank,crowd,rng,gold)
        ids = fetch.add(new)
        archive.extend(ids)
        union = np.vstack([pop,new])
        labels = [pid(TARGETS[int(x[0])],x[1:]) for x in union]
        f,cv = fitness([fetch.cache[k]['s'] for k in labels],e)
        idx,rank,crowd = survive(f,cv,n,rng,defaultdict(float))
        pop = union[idx]
        ok = idx[cv[idx]==0]
        history.append(dict(generation=gen,eligible=len(ok),front=int(((rank==0)&(cv[idx]==0)).sum()),
                            best=-f[ok,0].min() if len(ok) else None))
        if gen%4==0 or gen==total or gen==stop:
            state = dict(pop=pop,rng=rng.bit_generator.state,rank=rank,crowd=[v if np.isfinite(v) else None for v in crowd],
                         archive=archive,history=history,delta=fetch.delta,experiment=e,seed=seed)
            checkpoint(path,key,state)
            fetch.log(path.stem,gen,total,history[-1])
        if gen==stop:
            break
    return state


class Cache:
    def __init__(self,r,b,draws):
        self.r,self.b,self.draws = r,b,draws
        self.cache,self.delta = {},{}
        self.logical = 0
        self.start = clock()
        self.expected = 0

    def restore(self,delta,ids):
        self.delta = delta
        self.cache.update(delta)
        self.logical += len(ids)
        require(all(k in self.cache for k in ids),'Missing cache dependency')

    def add(self,rows):
        cs = [candidate(self.r,TARGETS[int(row[0])],row[1:]) for row in rows]
        self.logical += len(cs)
        todo = {c.label:c for c in cs if c.label not in self.cache}
        if todo:
            for c,s,d in evaluate(self.r,self.b,list(todo.values()),self.draws):
                self.cache[c.label] = self.delta[c.label] = dict(t=c.problem.spec.target,x=c.controls,s=s)
        return [c.label for c in cs]

    def log(self,name,i,total,h):
        elapsed = clock()-self.start
        count = len(self.cache)
        print(f'{name} generation/batch {i}/{total} candidates {count} scenarios {count*self.draws} hits {self.logical-count} '
              f'elapsed {elapsed:.1f}s ETA {elapsed*max(0,self.expected-self.logical)/max(1,self.logical):.1f}s '
              f'RSS/peak MiB {memory()} eligible/front/best {h} checkpoint {name} OK',flush=True)


def signature(r,b):
    return dict(bank=b.meta,model=r.source,prior=PIN,config=digest(CFG),profile='nominal',weight=0,
                prefix=10000,sources={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('core.py'),
                ROOT/'scripts/run_robust_optimization.py']})


def execute(r,b,out,plan,rows):
    cache = Cache(r,b,10000)
    jobs = plan['jobs']
    n,g = plan['population'],plan['generations']
    cache.expected = len(rows)+len(jobs)*n*g
    paths = out/'checkpoints'
    key = fingerprint(plan)
    poolrows = [[TARGETS.index(v['t']),*v['x']] for v in rows.values()]
    count = math.ceil(len(rows)/128)
    print('3/5 screening mixed targets',flush=True)
    for i in range(count):
        name = f'pool_{i:02}'
        path = paths/(name+'.json')
        sig = fingerprint([key,name])
        if path.exists():
            state = checkpoint(path,sig)
            cache.restore(state['delta'],state['archive'])
        else:
            cache.delta = {}
            ids = cache.add(poolrows[i*128:(i+1)*128])
            checkpoint(path,sig,dict(delta=cache.delta,archive=ids))
        cache.log(name,i+1,count,'unconstrained pool')
    for j,(e,seed) in enumerate(jobs):
        cache.delta = {}
        name = f'{e}_{seed}'
        print('4/5 NSGA-II',j+1,'/',len(jobs),name,'GOLD' if e in ('R8','R9') else 'categorical',flush=True)
        evolve(e,seed,n,g,cache,paths/(name+'.json'),fingerprint([key,name]))
    save(out/'workload.json',dict(logical=cache.logical,unique=len(cache.cache),hits=cache.logical-len(cache.cache),
         scenarios=len(cache.cache)*10000,seconds=clock()-cache.start,memory=memory(),search=len(jobs)*n*g))
    print('5/5 Optimization complete',load(out/'workload.json'),flush=True)

