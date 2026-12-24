"""Protocol-defined studies, each with a restart boundary."""
from .sensitivity import *
from .topsis import prepared
from scipy.stats import rankdata
import jsonschema


def compact(z):
    return {k:z[k] for k in ('ids','preferred','groups','scores','status')}


def study(engine,mode,ack):
    p = engine.p
    results,comparison,checks,correlation = {},{},{},{}
    nominal = {}
    start = clock()
    for scope,ids in p['scopes'].items():
        x = matrix(p,scope)
        correlation[scope] = correlations([engine.rows[k] for k in ids],p) if ids else None
        def add(name,profile='BALANCED',**kwargs):
            key = scope+'/'+name
            req = Request(mode,ack,scope,profile,limit=19,**kwargs)
            response = engine.decide(req)
            z = response.mathematics
            results[key] = asdict(response)
            if response.status=='RANKED':
                ref = matrix(p,'unrestricted',req.recovery) if req.normalization=='reference' else None
                check = scalar(z['original'],z['weights'],SIGN,req.normalization,ref)
                error = np.max(abs(z['scores']-check))
                require(error<=p['scalar_tolerance'] and set(z['ids'])==set(ids),'Scalar mismatch')
                checks[key]=dict(error=error,dominance=dominance(z['original'],SIGN,z['scores']))
            return z
        base = add('BALANCED')
        if not ids:
            continue
        nominal[scope]=base
        if scope!='unrestricted':
            comparison[scope+'/scope'] = compare(nominal['unrestricted'],base)
        for profile in p['profiles']:
            pref = base if profile=='BALANCED' else add(profile,profile)
            for kind in ('minmax','reference'):
                if kind=='reference' and scope=='unrestricted':
                    continue
                other = add(profile+'_'+kind,profile,normalization=kind)
                comparison[scope+'/'+profile+'_'+kind] = compare(pref,other) | dict(score_changes=other['scores']-pref['scores'])
        for metal in p['targets']:
            add(metal,p['target_profile'].split(',')[0],recovery=metal)
        for name,w in p['reductions'].items():
            comparison[scope+'/'+name] = compare(base,add(name,'CUSTOM',custom=tuple(w)))
        for method in ('entropy','critic'):
            z = add(method,method=method)
            comparison[scope+'/'+method] = compare(base,z)
            if scope!='unrestricted':
                frozen = results['unrestricted/'+method]['mathematics']['weights']
                comparison[scope+'/'+method+'_frozen'] = compare(z,add(method+'_frozen','CUSTOM',custom=tuple(frozen)))
            for alpha in p['alpha'][1:-1]:
                h = add(method+'_'+str(alpha),method='hybrid_'+method,alpha=alpha)
                comparison[scope+'/'+method+'_'+str(alpha)] = compare(base,h)
        progress(1,'E1–19 '+scope,len(results),154,start,'protocol')
    return dict(rankings=results,correlation=correlation,comparison=comparison,checks=checks,cache=prepared.cache_info()._asdict())


def scenario_study(p):
    ids = p['scopes']['unrestricted']
    x = matrix(p,'unrestricted')
    models = historical('sensitivity.json')
    ext = historical('convergence_analysis.json')['extension']
    alternative = np.array([[ext[k][m]['steps'][-1]['value'] for m in ['profit','tail']] for k in ids])
    out = {}
    for name,spec in models.items():
        rows = spec['rows']
        y = np.array([[rows[k][m] for m in ['profit','balanced','burden','tail']] for k in ids])
        eligible = [k for k in ids if rows[k].get('chance',{}).get('lo',0)>=.9]
        z = solve(y[[ids.index(k) for k in eligible]],eligible,[1]*4)
        out[name] = dict(exploratory_point90=compact(z),profiles={})
        for profile,w in p['profiles'].items():
            score = solve(y,ids,w)
            out[name]['profiles'][profile] = compact(score) | dict(change=compare(solve(x,ids,w),score))
    two = solve(alternative,ids,[1,1],(1,1))
    return dict(models=out,extension=compact(two),extension_change=compare(solve(x[:,[0,3]],ids,[1,1],(1,1)),two))


def paired_study(p):
    start = clock()
    ids = p['scopes']['unrestricted']
    main = matrix(p,'unrestricted')
    arrays = []
    for a in ids:
        file = PRIOR/'checkpoints'/('main_'+a+'.npz')
        require(digest(file)==historical('checkpoints/main_'+a+'.json')['state']['hash'],'Paired archive')
        with np.load(file,allow_pickle=False) as z:
            arrays.append((z['operating_profit'],z['balanced_recovery']))
    rng = seed(p,6)
    res = {s:{label:[] for label in p['profiles']} for s,v in p['scopes'].items() if v}
    for j in range(p['bootstrap']):
        ix = rng.integers(200000,size=200000)
        y = main.copy()
        for i,(profit,recovery) in enumerate(arrays):
            v = profit[ix]
            y[i,0] = v.mean()
            y[i,1] = recovery[ix].mean()
            y[i,3] = np.partition(v,9999)[:10000].mean()
        for scope,profiles in res.items():
            sub = y[[ids.index(k) for k in p['scopes'][scope]]]
            s = scores(sub,list(p['profiles'].values()))
            for key,v in zip(profiles,s):
                profiles[key].append(v)
        if (j+1)%20==0:
            progress(6,'E23 paired row resampling all profiles',j+1,p['bootstrap'],start,'models')
    for scope,profiles in res.items():
        for key,v in profiles.items():
            r,n = rank_rows(np.array(v))
            profiles[key] = dict(ids=p['scopes'][scope],win=((r==1)/n).mean(0),mean_rank=r.mean(0),
                                 score_interval=np.percentile(v,[2.5,97.5],axis=0))
    return res


def stage_key(name):
    paths = sorted(HERE.glob('*.py'))+[ROOT/'scripts/run_decision_sensitivity.py']
    return dict(name=name,protocol=digest(PROTO),prior=PIN,config=digest(CFG),
                seed=load(PROTO)['seed'],sources={v.name:digest(v) for v in paths})


def stage(folder,name,job=None):
    key = stage_key(name)
    path = folder/(name+'.json')
    receipt = folder/'checkpoints'/(name+'.json')
    if receipt.exists():
        obj = load(receipt)
        require(obj['key']==key and obj['digest']==digest(path) and
                obj['checksum']==identity([key,obj['digest'],obj['seconds'],obj['memory']]),'Stale checkpoint '+name)
        return load(path)
    require(job is not None,'Missing stage '+name)
    t = clock()
    value = job()
    save(path,value)
    h,seconds,mem = digest(path),clock()-t,memory()
    save(receipt,dict(key=key,digest=h,seconds=seconds,memory=mem,checksum=identity([key,h,seconds,mem])))
    print('Completed checkpoint',name,round(seconds,3),'seconds',mem,flush=True)
    return value


STAGES = ['ranking_results','global_weights','local_weights','rank_reversal','model_form','paired_stability']


def campaign(mode,ack):
    start = clock()
    engine = Engine(mode,ack)
    p = engine.p
    require(not MAN.exists(),'Sealed')
    init = clock()-start
    require(solve([[1,1],[0,2]],['a','b'],[1,1],(1,-1))['preferred']==['a'],'Smoke')
    progress(1,'Synthetic smoke PASS',1,1,start,'protocol')
    jobs = [lambda:study(engine,mode,ack),lambda:weight_study(p,False),lambda:weight_study(p,True),
            lambda:population(p),lambda:scenario_study(p),lambda:paired_study(p)]
    for i,(name,job) in enumerate(zip(STAGES,jobs),1):
        print(i,'/6 starting',name,'elapsed',clock()-start,flush=True)
        stage(OUT,name,job)
    if not (OUT/'performance.json').exists():
        save(OUT/'performance.json',dict(initialization=init,wall=clock()-start,memory=memory(),physical_simulations=0,
            stages={name:load(OUT/'checkpoints'/(name+'.json'))['seconds'] for name in STAGES}))
    print('6/6 campaign complete',load(OUT/'performance.json'),flush=True)

