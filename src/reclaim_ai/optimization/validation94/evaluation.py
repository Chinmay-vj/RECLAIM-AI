"""Atomic prefix evaluation, authentication and physical cross-checks."""
from time import perf_counter as clock
from .statistics import *
from ..uncertainty94.diagnostics import scalar
from ..uncertainty94.simulation import batches, Bank, memory
from ..robust94.core import checkpoint

HERE = Path(__file__).parent
SAVE = ['operating_profit','expenditure','Cu','Au','balanced_recovery','feasible']
METRICS = 'feed gross payable expenditure operating_profit profit_per_kg margin_percent Cu Au Ag balanced_recovery tracked loss primary secondary uncharacterized resource_burden'.split()
CP = OUT/'checkpoints'


def sign(*extra):
    src = [HERE/(k+'.py') for k in ('protocol','statistics','evaluation')]+[ROOT/'scripts/run_finalist_validation.py']
    return fingerprint([digest(PROTOCOL),*[digest(f) for f in src],*extra])


def pack(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(path)


def unpack(path,h):
    require(digest(path)==h,'Archive drift '+str(path))
    with np.load(path,allow_pickle=False) as z:
        data = {k:z[k] for k in z.files}
    require(all(v.dtype in (np.float64,np.bool_) and np.isfinite(v).all() for v in data.values()),'Archive dtype')
    return data


def progress(stage,name,i,total,start,units=1,extra=''):
    t = max(clock()-start,.000001)
    print(f'{stage}/6 {name} batch {i}/{total} rows {i*units}/{total*units} {i*units/t:,.0f}/s elapsed {t:.2f}s '
          f'ETA {t*(total-i)/max(i,1):.1f}s RSS MiB {memory()} {extra}',flush=True)


def audit(r,c,b,d):
    require(d['physical_valid'].all() and d['margin_defined'].all() and np.ptp(d['resource_burden'])==0,'Invalid')
    err = {k:float(np.abs(d[k]).max()) for k in ['feed_error','metal_error','gross_error','payable_error','profit_error']}
    for m in METALS:
        a,x,y,z,w = (d[m+'_'+k] for k in ('available','primary','secondary','recovered','unrecovered'))
        require(min(a.min(),x.min(),y.min(),w.min(),d[m].min())>=0 and d[m].max()<=1
                and (z<=a).all() and (y<=a-x).all(),'Physical boundary')
        err[m] = max(np.abs(x+y-z).max(),np.abs(a-z-w).max(),np.abs(a*d[m]-z).max())
    err['scalar'] = max(abs(float(d[k][j])-float(v)) for j in np.linspace(0,b.n-1,11,dtype=int)
        for k,v in scalar(r,c,b.raw[j],dict(r.p._k),0).items() if k in d)
    err['burden'] = abs(c.record()['metrics']['resource_burden']-d['resource_burden'][0])
    err['kg'] = abs(d['profit_per_kg']*d['feed']/1000-d['operating_profit']).max()
    err['balance'] = abs(np.cbrt(d['Cu']*d['Au']*d['Ag'])-d['balanced_recovery']).max()
    require(max(err.values())<=1e-10,'Numerical validation '+str(err))
    return err


def block(r,c,b,p):
    _,d = next(batches(r,b,[c],cb=1,sb=4096))
    err = audit(r,c,b,d)
    for k in ('primary','secondary'):
        d[k] = sum(d[m+'_'+k] for m in METALS)
    return d,err


def metrics(d,n,p,family,gold):
    x = d['operating_profit'][:n]
    result = dict(n=n,gold=gold,metrics={k:describe(d[k][:n]) for k in METRICS},
        ratio=1000*x.sum()/d['feed'][:n].sum(),negative=probability(x<0),risk={str(a):tail(x,a) for a in p['tails']},
        baseline_burden_slack=100-d['resource_burden'][0])
    if gold:
        result.update(joint=probability(d['feasible'][:n],family),
            marginals={v['id']:probability(d['pass_'+v['id']][:n]) for v in p['rules']},
            resource_slack=120-d['resource_burden'][0])
    return result


def bank(r,p,extend=False):
    n = p['primary']
    path = CP/('extension.npz' if extend else 'primary.npz')
    key = sign(path.stem)
    receipt = path.with_suffix('.json')
    if receipt.exists():
        obj = checkpoint(receipt,key)
        raw = unpack(path,obj['hash'])['draws']
        b = Bank(r,n,p['seed'],_saved=raw)
        require(b.meta==obj['meta'],'Bank ID')
        return b
    b = Bank(r,n*(2 if extend else 1),p['seed'])
    if extend:
        first = bank(r,p)
        require(np.array_equal(b.raw[:n],first.raw),'Non-nested stream')
        b = Bank(r,n,p['seed'],_saved=b.raw[n:])
    with np.load(B/'optimization.npz',allow_pickle=False) as z:
        require(not np.array_equal(b.raw[:25000],z['draws']) and b.meta['id']!=p['upstream']['id'],'Bank reuse')
    pack(path,dict(draws=b.raw))
    checkpoint(receipt,key,dict(meta=b.meta,offset=n if extend else 0,hash=digest(path),
        prefixes={str(j):sha256(b.raw[:j].tobytes()).hexdigest() for j in p['checkpoints']}))
    return b


def evaluate_block(r,p,cs,b,extend=False):
    results = {}
    start = clock()
    gold = sum(c.problem.spec.target=='GOLD' for c in cs.values())
    passed = 0
    for i,(a,c) in enumerate(cs.items(),1):
        name = ('extra_' if extend else 'main_')+a
        path = CP/(name+'.json')
        key = sign(name,c.label,b.meta['id'])
        if not path.exists():
            t = clock()
            d,err = block(r,c,b,p)
            isgold = c.problem.spec.target=='GOLD'
            if not extend:
                rows = [metrics(d,n,p,gold,isgold) for n in p['checkpoints']]
                failure = decompose(d,p) if isgold else None
                data = {k:d[k] for k in SAVE}
                pack(path.with_suffix('.npz'),data)
                result = dict(rows=rows,failure=failure,hash=digest(path.with_suffix('.npz')))
                del data
            else:
                old = load(CP/('main_'+a+'.json'))['state']
                prev = unpack(CP/('main_'+a+'.npz'),old['hash'])
                x = np.r_[prev['operating_profit'],d['operating_profit']]
                row = dict(n=len(x),gold=isgold,metrics={'operating_profit':describe(x)},risk={'0.05':tail(x,.05)})
                if isgold:
                    row['joint'] = probability(np.r_[prev['feasible'],d['feasible']],gold)
                if a=='I':
                    row['marginals'] = dict(max_expenditure_eur=probability(np.r_[prev['expenditure']-25<=1e-10,d['pass_max_expenditure_eur']]))
                result = dict(rows=old['rows']+[row])
            del d
            result.update(id=c.label,errors=err,seconds=clock()-t,precision=monitor(a,result['rows'],p))
            checkpoint(path,key,result)
        result = checkpoint(path,key)
        results[a] = result
        passed += sum(v['passed'] for v in result['precision'].values())
        progress(3 if extend else 2,name+' '+c.label[:10],i,len(cs),start,b.n,f'passes {passed} checkpoint {path.name}')
    return results

