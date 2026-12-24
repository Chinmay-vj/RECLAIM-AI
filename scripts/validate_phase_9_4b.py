"""Reconstruct all proposal archives, refine and compare on nested prefixes."""
from run_robust_optimization import *
from reclaim_ai.optimization.uncertainty94.simulation import _constraints
from scipy.spatial import cKDTree
import csv


def restore(out,r,b):
    plan = load(out/'plan.json')
    require(plan['signature']==signature(r,b),'Calculation drift')
    with np.load(out/'optimization.npz',allow_pickle=False) as z:
        require(np.array_equal(z['draws'],b.raw),'Bank drift')
    sources = load(out/'sources.json')
    require(fingerprint(sources)==plan['pool_digest'],'Historical pool drift')
    cache,runs,origins = {},{},defaultdict(list)
    names = [f'pool_{i:02}' for i in range(math.ceil(len(sources)/128))]
    names += [f'{e}_{seed}' for e,seed in plan['jobs']]
    for name in names:
        state = checkpoint(out/'checkpoints'/(name+'.json'),fingerprint([fingerprint(plan),name]))
        require(not cache.keys() & state['delta'].keys(),'Duplicate cache')
        cache.update(state['delta'])
        if not name.startswith('pool'):
            require(len(state['history'])==plan['generations'] and len(state['archive'])==1024,'Incomplete search')
            runs[name] = state
            for k in set(state['archive']):
                origins[k].append(name)
        require(all(k in cache for k in state['archive']),'Missing proposals')
    require(all(pid(v['t'],v['x'])==k for k,v in cache.items()),'Identity')
    return plan,sources,cache,runs,origins


def measure(cache,e,level=.95,method='lo'):
    gold = e in ('R8','R9')
    keys = [k for k,v in cache.items() if not gold or v['t']=='GOLD']
    rows = [cache[k]['s'] for k in keys]
    f,cv = fitness(rows,e,level,method)
    ids = efficient(f,cv)
    labels = [keys[i] for i in ids]
    result = dict(tested=len(keys),eligible=int((cv==0).sum()),size=len(ids),ids=labels,
                  dominated=int((cv==0).sum()-len(ids)),axes=AXES[e])
    if gold:
        result['ambiguous'] = [k for k,s in zip(keys,rows) if s['chance']['lo']<=level<=s['chance']['hi']]
    if not labels:
        return result | dict(message='No feasible candidate observed under this search budget.')
    z = f[ids]/[dict(profit=40,tail=40,burden=200).get(k,1) for k in AXES[e]]
    scale = np.ptp(z,axis=0)
    dist = ((z-z.min(0))/np.where(scale==0,1,scale)).max(1)
    result.update(extremes={k:labels[z[:,i].argmin()] for i,k in enumerate(AXES[e])},
                  compromise=labels[dist.argmin()],ranges={k:[min(v),max(v)] for k in AXES[e]
                  for v in [[cache[i]['s'][k] for i in labels]]})
    if z.shape[1]>1:
        result['hv'] = hypervolume(z)
        if len(z)>1:
            result['mean_spacing'] = cKDTree(z).query(z,k=2)[0][:,1].mean()
    return result


def fronts(cache):
    result = {e:measure(cache,e) for e in AXES}
    for e in ('R8','R9'):
        for level in LEVELS:
            for method in ('p','lo'):
                result[f'{e}_{level}_{method}'] = measure(cache,e,level,method)
    return result


def retain(cache,sources,f):
    anchors = {role:k for k,v in sources.items() for role,h in v['roles'] if len(role)==1}
    dominated = [k for k,v in sources.items() if any(a.startswith('challengers/') and int(a.split('/')[1])>=5 for a,_ in v['roles'])]
    keep = set(anchors.values())|set(dominated[:8])
    for k,v in sources.items():
        if any(a in ('E4','E5','E6','E7') for a,_ in v['roles']):
            keep.add(k)
    for v in f.values():
        if v['size']:
            keys = sorted(v['ids'],key=lambda k:cache[k]['s']['profit'])
            keep.update(keys[i] for i in np.linspace(0,len(keys)-1,16,dtype=int))
            keep.update(v['extremes'].values())
            keep.add(v['compromise'])
    gold = [k for k,v in cache.items() if v['t']=='GOLD']
    for level in LEVELS:
        keep.update(sorted(gold,key=lambda k:abs(cache[k]['s']['chance']['lo']-level))[:12])
    return anchors,dominated,sorted(keep)


def refine(out,r,b,cache,ids,anchors):
    high,profits,diagnostics = {},{},{}
    old = panel(r)
    for j in range(0,len(ids),8):
        part = ids[j:j+8]
        file = out/'refinement'/f'{j:04}.json'
        key = fingerprint([digest(out/'plan.json'),digest(Path(__file__)),part,25000])
        if file.exists():
            state = checkpoint(file,key)
            require(digest(file.with_suffix('.npz'))==state['hash'],'Refined data mismatch')
        else:
            cs = [candidate(r,cache[k]['t'],cache[k]['x']) for k in part]
            block,values,checks = {},{},{}
            for c,s,d in evaluate(r,b,cs,25000,True):
                k = c.label
                p = d['operating_profit']
                require(abs(p[:10000].mean()-cache[k]['s']['profit'])<1e-10,'Prefix')
                err = {name:float(abs(d[name]).max()) for name in
                       ['feed_error','metal_error','gross_error','payable_error','profit_error']}
                err['tail'] = max(abs(cvar(p,a)-cvar(p,a,True)) for a in (.01,.05,.1))
                err['scalar'] = max(abs(float(v)-float(d[m][i])) for i in (0,9999,24999)
                    for m,v in scalar(r,c,b.raw[i],dict(r.p._k),0).items() if m in d)
                require(max(err.values())<1e-10,'Audit failure')
                checks[k] = err
                s['historical_roles'] = {label:chance(_constraints(old[label],dict(d)),old[label].problem.active)
                    for label,h in anchors.items() if h==k}
                block[k] = dict(t=c.problem.spec.target,x=c.controls,s=s,deterministic=c.record())
                values[k] = p.copy()
            file.parent.mkdir(exist_ok=True)
            temp = file.with_suffix('.partial.npz')
            np.savez_compressed(temp,**values)
            temp.replace(file.with_suffix('.npz'))
            state = dict(high=block,checks=checks,hash=digest(file.with_suffix('.npz')))
            checkpoint(file,key,state)
        high.update(state['high'])
        diagnostics.update(state['checks'])
        with np.load(file.with_suffix('.npz'),allow_pickle=False) as z:
            profits.update({k:z[k] for k in part})
        print('2/5 refinement',j+len(part),'/',len(ids),'scenarios',(j+len(part))*25000,memory(),file.name,flush=True)
    return high,profits,{m:max(v[m] for v in diagnostics.values()) for m in next(iter(diagnostics.values()))}


def select(high,f,anchors):
    roles = defaultdict(list)
    for a in 'ABCDIEFGHKLJ':
        roles[anchors[a]].append(a)
    for e in AXES:
        v = f[e]
        if v['size']:
            roles[v['compromise']].append(e+' compromise')
            for axis,k in v['extremes'].items():
                roles[k].append(e+' '+axis)
    gold = [k for k,v in high.items() if v['t']=='GOLD']
    roles[max(gold,key=lambda k:high[k]['s']['chance']['lo'])].append('highest GOLD lower bound')
    for level in LEVELS:
        v = f[f'R8_{level}_lo']
        if v['size']:
            roles[v['compromise']].append(f'eligible {level}')
        if v['ambiguous']:
            roles[v['ambiguous'][0]].append(f'ambiguous {level}')
    return roles


def bootstrap(plan,profits,roles):
    ids = list(dict.fromkeys(k for k,v in roles.items() if any(a in v for a in
               ['A','C','D','I','R1 profit','R3 tail','highest GOLD lower bound'])))
    rng = np.random.default_rng(plan['bootstrap_seed'])
    vals = []
    for j in range(plan['bootstrap']):
        ix = rng.integers(25000,size=25000)
        vals.append([cvar(profits[k][ix]) for k in ids])
    a = np.array(vals)
    def stats(x):
        return dict(se=x.std(ddof=1),interval=np.percentile(x,[2.5,97.5]))
    return {k:dict(tail=stats(a[:,i]),paired_vs_A=stats(a[:,i]-a[:,0])) for i,k in enumerate(ids)}

def sensitivity(r,b,plan,cache,roles):
    cs = [candidate(r,cache[k]['t'],cache[k]['x']) for k in roles]
    original = {k:cache[k] for k in roles}
    def member(data):
        return {e:set(measure(data,e)['ids']) for e in AXES}
    first = member(original)
    result = {}
    for profile,w in [(p,0) for p in plan['profiles']]+[('nominal',w) for w in plan['weights'][1:]]:
        if profile=='nominal' and not w:
            data = original
        else:
            data = {c.label:dict(t=c.problem.spec.target,s=s) for c,s,d in evaluate(r,b,cs,10000,False,profile,w)}
        after = member(data)
        def reversals(metric):
            a,b = [floats([v['s'] for v in x.values()],metric) for x in (original,data)]
            return int(np.sum(np.triu(np.subtract.outer(a,a)*np.subtract.outer(b,b)<0)))
        changes = {str(t):[k for k in roles if data[k]['t']=='GOLD' and
            (original[k]['s']['chance']['lo']>=t)!=(data[k]['s']['chance']['lo']>=t)] for t in LEVELS}
        result[f'{profile}/{w}'] = dict(profit=reversals('profit'),tail=reversals('tail'),changes=changes,
            membership={e:sorted(first[e]^after[e]) for e in AXES},values={k:v['s'] for k,v in data.items()})
        print('4/5 sensitivity',profile,w,len(roles),'decisions',flush=True)
    return result


def analyze(args,r,b):
    out = args.output.resolve()
    require(not (out/'artifact_fingerprints.json').exists(),'Sealed')
    start = clock()
    plan,sources,cache,runs,origins = restore(out,r,b)
    initial = fronts(cache)
    anchors,dominated,ids = retain(cache,sources,initial)
    seed = {name:measure({k:cache[k] for k in state['archive']},state['experiment']) for name,state in runs.items()}
    baseline_fronts = fronts({k:cache[k] for k in sources})
    save(out/'screening.json',dict(initial=initial,historical_and_fresh_pool=baseline_fronts,seeds=seed,
         dominated=dominated,dominated_survivors={e:sorted(set(v['ids'])&set(dominated)) for e,v in initial.items()},
         dominated_gold_eligible=[k for k in dominated if cache[k]['t']=='GOLD' and cache[k]['s']['chance']['lo']>=.95],
         anchors=anchors,retained=ids))
    high,profits,checks = refine(out,r,b,cache,ids,anchors)
    f = fronts(high)
    roles = select(high,f,anchors)
    print('3/5 paired bootstrap',len(roles),'finalists',flush=True)
    boot = bootstrap(plan,profits,roles)
    sens = sensitivity(r,b,plan,cache,roles)
    save(out/'sensitivity.json',sens)
    stability = {}
    for k in ids:
        a,h = cache[k]['s'],high[k]['s']
        stability[k] = dict(mean=abs(h['profit']/a['profit']-1),tail=abs(h['tail']/a['tail']-1),
                            frequency=abs(h['chance']['p']-a['chance']['p']))
    finalists = {k:dict(roles=v,target=high[k]['t'],controls=high[k]['x'],origins=origins[k],
        historical=sources.get(k,{}).get('roles',[]),record=high[k]['deterministic']['id']) for k,v in roles.items()}
    save(out/'finalists.json',finalists)
    save(out/'analysis.json',dict(fronts=f,matched10=fronts({k:cache[k] for k in ids}),bootstrap=boot,
        stability=stability,residuals=checks,refined=len(ids),sensitivity_evaluations=(len(sens)-1)*len(roles)*10000,
        seconds=clock()-start,memory=memory()))
    with (out/'comparison.csv').open('w',newline='',encoding='utf8') as stream:
        for i,k in enumerate(ids):
            s = high[k]['s']
            v = s['summary']['metrics']['operating_profit']
            row = dict(id=k,roles=' / '.join(roles.get(k,[])),target=high[k]['t'],
                       point=high[k]['deterministic']['metrics']['operating_profit'],
                       **{m:x for m,x in s.items() if not isinstance(x,dict)},**{'P'+j:y for j,y in s['percentiles'].items()},
                       median=v['median'],mcse=v['mcse'],relative=s['gain']/high[anchors['A']]['s']['profit'],
                       scope='E10' if high[k]['t']=='GOLD' else 'vacuous',joint=s['chance']['p'],lower=s['chance']['lo'])
            if not i:
                writer = csv.DictWriter(stream,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    print('5/5 Analysis passed',len(ids),len(roles),checks,flush=True)


if __name__=='__main__':
    analyze(*context())

