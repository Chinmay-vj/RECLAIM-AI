"""Isolated local refinement, analytical fixtures and release checks."""
from reclaim_ai.optimization.evolution93.campaign import *
from reclaim_ai.optimization.search93.space import Spec, identity
from reclaim_ai.optimization.evolution93.operators import rank, crowd
import jsonschema
import subprocess


def preflight(ctx,groups,info,out,manifest,old):
    entries = read(manifest)
    files = {Path(row['File']):row for row in entries}
    require(len(files)==len(entries)==622,'Manifest cardinality')
    selected = [OLD/name for name in ('artifact_fingerprints.json','search_fronts.npz',
        'phase_9_3b_handoff.json','phase_9_3b_interface_schema.json','phase_9_3b_developer_contract.md',
        'readiness.json','optimization_results.json','optimization_result_schema.json')]
    checked = {}
    for f in selected:
        key = f.relative_to(ROOT)
        h = files[key]['SHA256'].lower()
        require(digest(f)==digest(manifest.parent/key)==h,'Backup mismatch '+str(key))
        checked[key.as_posix()] = h
    for data,schema in [('phase_9_3b_handoff','phase_9_3b_interface_schema'),
                        ('optimization_results','optimization_result_schema')]:
        jsonschema.validate(read(OLD/(data+'.json')),read(OLD/(schema+'.json')))
    git = lambda *args: subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
    info.update(branch=git('branch','--show-current'),head=git('rev-parse','HEAD'),schemas_verified=2)
    require(info['branch']=='main' and info['head']=='14abd532606e6e06a5f03e9b1d2002e688a0786a','Git drift')
    t = clock()
    ref = groups['BALANCED']['E1'].reference()
    require(json.loads(json.dumps(ref))==read(OLD/'baseline_reproduction.json')['reference'],'Reference mismatch')
    write(out/'baseline_reproduction.json',dict(reference=ref,seconds=clock()-t))
    modes = {}
    for e,mode in zip(['E1','E8','E5','E7','E10'],['MAX_PROFIT','RESOURCE_EFFICIENT_PROFIT',
                                'TARGET_METAL_RECOVERY','BALANCED_RECOVERY','CUSTOM']):
        row = old[e][0]
        target = TARGETS[int(row[0])]
        p = groups[target][e]
        q = ctx.problem(Spec(**(p.spec.model_dump()|dict(mode=mode))))
        s = q.evaluate_candidate(active(row[None],target)[0])
        require(s['feasibility']['feasible'] and np.allclose(s['original'],values(p,row[None])[0],
                atol=1e-10,rtol=0),'Mode mismatch')
        modes[mode] = s['original']
    write(out/'backup_verification.json',dict(manifest_sha256=digest(manifest),entries=len(files),
            original_and_backup=checked,prior_full_check='User reported 622 matches'))
    write(out/'historical_dependency_audit.json',dict(info,modes=modes))
    return modes


def stable(changes):
    return len(changes)>=2 and all(abs(v)<=.0001 for v in changes[-2:])


def copper(p,old,out):
    t = clock()
    starts = old[0,1:4]+np.array([[0,0,0],[-.025,.04,.025],[.025,-.04,-.025],[-.01,-.02,.01]])
    centers = starts.copy()
    best = old[0]
    blocks,levels = [old],[]
    for g,step in enumerate([.005,.0025,.00125,.000625],1):
        mesh = (np.indices((13,13,13)).reshape(3,-1).T-6)*step
        previous = best
        winners = []
        for j,center in enumerate(centers):
            x = center+mesh
            x = x[((x>=0)&(x<=1)).all(1)]
            b = evaluate(p,x,g,defaultdict(float))
            blocks.append(b['rows'])
            valid = b['rows'][b['feasible']]
            winner = valid[valid[:,4].argmax()]
            winners.append(winner.tolist())
            centers[j] = winner[1:4]
            if winner[4]>best[4]:
                best = winner
        levels.append(dict(step=step,winners=winners,best=best.tolist(),delta=best[4]-previous[4]))
        print('Copper',step,best[4],flush=True)
    rows = np.vstack(blocks)
    pack(out/'fronts/refined_E5.npz',dict(rows=best[None],all_rows=rows))
    delta = best-old[0]
    return dict(levels=levels,starts=starts.tolist(),previous=old[0].tolist(),best=best.tolist(),
        fraction=delta[4],percentage_points=100*delta[4],slack=23-best[15],gold=delta[5],silver=delta[6],
        profit=delta[16],burden=best[17],additional=len(rows)-len(old),seconds=clock()-t,
        stable=stable([v['delta'] for v in levels]),stop='Four fixed levels')


def local_points(p,rows,rng,scale):
    x = active(rows,p.spec.target)
    z = normalize(p,rows)
    gaps = cKDTree(z).query(z,k=2)[0][:,1]
    proxy = gaps**2*np.prod(1.1-z,axis=1)
    ids = np.r_[z.argmin(0),z.argmax(0),gaps.argsort()[-64:],proxy.argsort()[-64:],
                np.linspace(0,len(x)-1,128,dtype=int)]
    if p.active:
        ids = np.r_[ids,np.abs(p.evaluate_batch(x).G).argmin(0)]
    centers = x[rng.choice(ids,3584)]
    return rng.uniform(np.maximum(0,centers-scale),np.minimum(1,centers+scale))


def refine(groups,e,old,out):
    start = clock()
    ps = select(groups,e)
    p = ps[0]
    current = old
    original = quality(p,old)
    hv = original['hv']
    levels,added = [],[]
    for g,scale in enumerate([.02,.01,.005,.0025,None],1):
        blocks = []
        for q in ps:
            code = TARGETS.index(q.spec.target)
            rng = np.random.default_rng([9308,int(e[1:]),code,g])
            x = rng.random((512 if scale else 2048,len(q.axes)))
            if scale:
                x = np.vstack((local_points(q,current[current[:,0]==code],rng,scale),x))
            b = evaluate(q,x,g,defaultdict(float))
            blocks.append(b['rows'][b['feasible']])
        valid = np.vstack(blocks)
        if scale:
            added.append(valid)
        combined = archive(p,distinct(np.vstack((current,valid))))
        new = hypervolume(normalize(p,combined))
        levels.append(dict(scale=scale,hv=new,delta=new-hv,size=len(combined),feasible=len(valid)))
        print(e,g,levels[-1],flush=True)
        if scale:
            current,hv = combined,new
    keep = int(np.isin(keys(old[:,:4]),keys(current[:,:4])).sum())
    pack(out/'fronts'/f'refined_{e}.npz',dict(rows=current,additional_feasible=np.vstack(added),
         holdout=valid,normalized=normalize(p,current)))
    return dict(original=original,refined=quality(p,current),levels=levels,change=hv-original['hv'],
        relative=hv/original['hv']-1,new=len(current)-keep,displaced=len(old)-keep,
        additional=16384*len(ps),holdout=2048*len(ps),seconds=clock()-start,
        stable=stable([v['delta'] for v in levels[:-1]]) and abs(levels[-1]['delta'])<=.0001,
        stop='Four fixed rounds and independent holdout excluded from final archive')


def study(ctx,groups,info,a):
    out = a.output_dir
    alg = a.algorithm
    print('Study',alg,flush=True)
    with np.load(OLD/'search_fronts.npz',allow_pickle=False) as z:
        old = dict(z)
    if alg=='preflight':
        return preflight(ctx,groups,info,out,a.backup_manifest,old)
    if alg=='historical':
        return {k:quality(select(groups,k)[0],v) for k,v in old.items()}
    if alg=='refine':
        cu = copper(groups['COPPER']['E5'],old['E5'],out)
        write(out/'copper_refinement_results.json',cu)
        multi = {e:refine(groups,e,old[e],out) for e in ('E9','E10')}
        write(out/'pareto_refinement_results.json',multi)
        return {k:v['stable'] for k,v in dict(multi,E5=cu).items()}
    if alg=='benchmark':
        return benchmarks(out)
    if alg=='screen':
        return screening(groups,old,out)
    return validate(groups,old,out)

def benchmark(name,x):
    u = x[:,0]
    cv = np.zeros(len(x))
    if name=='DTLZ2':
        a,b = x[:,:2].T*np.pi/2
        radius = 1+np.sum((x[:,2:]-.5)**2,1)
        return radius[:,None]*np.column_stack([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)]),cv
    if name=='Band':
        return np.column_stack([u,1-u+x[:,1]**2]),np.maximum(0,abs(u-.5)-.25)
    g = 1+9*x[:,1:].mean(1)
    y = g*(1-((u/g)**2 if name=='ZDT2' else np.sqrt(u/g)))
    if name=='ZDT3':
        y -= u*np.sin(10*np.pi*u)
    return np.column_stack((u,y)),cv


def benchmarks(out):
    results = {}
    for name,d in [('ZDT1',30),('ZDT2',30),('ZDT3',30),('DTLZ2',12),('Band',2)]:
        print('Analytical',name,flush=True)
        result = []
        for seed in SEEDS:
            rng = np.random.default_rng([9309,seed])
            x = rng.random((64,d))
            times = defaultdict(float)
            for i in range(100):
                if i:
                    x = np.vstack([x,offspring(x,r,c,rng,times)])
                f,cv = benchmark(name,x)
                ids,r,c = survive(f,cv,64,rng,times)
                x = x[ids]
                if name=='DTLZ2':
                    error = np.linalg.norm(f[ids],axis=1)-1
                elif name=='Band':
                    error = x[:,1]**2+cv[ids]
                else:
                    error = 9*x[:,1:].mean(1)
                if i==0:
                    initial = float(error.mean())
            result.append(dict(seed=seed,initial=initial,final=float(error.mean()),
                feasible=int((cv[ids]==0).sum()),nd=int((r==0).sum()),span=np.ptp(f[ids],axis=0).tolist()))
        results[name] = result
    write(out/'analytical_benchmark_results.json',results)
    return {k:sum(r['final']<r['initial'] for r in v) for k,v in results.items()}


def load_arrays(file):
    with np.load(file,allow_pickle=False) as z:
        return dict(z)


def challengers(groups,old,out):
    p = groups['BALANCED']['E9']
    item = read(OLD/'simultaneous_improvement_analysis.json')['criteria']['E']['representatives']['profit']
    q = groups[item['target']]['E9']
    row = evaluate(q,np.array([item['x']]),0,defaultdict(float))['rows']
    require(improvements(p,row)['E'][0],'Criterion E')
    baseline = evaluate(p,np.array([p.center]),0,defaultdict(float))['rows']
    pool = load_arrays(out/'checkpoints/E9_64_42_BALANCED.npz')['rows']
    dominated = pool[np.setdiff1d(np.arange(len(pool)),front(values(p,pool)*p._sign))]
    distance = cKDTree(normalize(p,old['E9'])).query(normalize(p,dominated))[0]
    order = distance.argsort()
    return np.vstack([baseline,old['E1'][0],old['E2'][0],old['E3'][0],row,
                      dominated[order[:10]],dominated[order[-10:]]])


def screening(groups,old,out):
    start = clock()
    extra = challengers(groups,old,out)
    registry = {}
    for e in CASES:
        print('Screen',e,flush=True)
        p = select(groups,e)[0]
        rows = old[e] if e=='E8' else load_arrays(out/'fronts'/f'refined_{e}.npz')['rows']
        z = normalize(p,rows)
        hv = hypervolume(z)
        mandatory = list(z.argmin(0))+list(z.argmax(0))+list(np.unique(rows[:,0],return_index=True)[1])
        if p.active:
            mandatory += list(abs(p.evaluate_batch(active(rows,p.spec.target)).G).argmin(0))
        sample = np.unique(np.r_[mandatory,np.linspace(0,len(rows)-1,min(len(rows),14000),dtype=int)])
        features = np.column_stack((z,rows[:,1:4]*.025))[sample]
        chosen = list(dict.fromkeys(np.searchsorted(sample,mandatory).tolist()))
        dist = np.full(len(sample),np.inf)
        def update(i):
            diff = features-features[i]
            np.minimum(dist,np.einsum('ij,ij->i',diff,diff),out=dist)
            dist[i] = -1
        for i in chosen:
            update(i)
        for budget in [250,500,1000,2000]:
            while len(chosen)<min(budget,len(rows)):
                j = int(dist.argmax())
                chosen.append(j)
                update(j)
            idx = sample[chosen]
            subset = rows[idx]
            near = cKDTree(z[idx]).query(z)[0]
            key = f'{e}_{budget}'
            pack(out/'screening'/(key+'.npz'),dict(rows=subset,indices=idx))
            registry[key] = dict(count=len(idx),available=len(rows),retention=hypervolume(z[idx])/hv,
                ranges=(np.ptp(z[idx],axis=0)/np.ptp(z,axis=0)).tolist(),mandatory=bool(np.isin(mandatory,idx).all()),
                targets=np.bincount(subset[:,0].astype(int),minlength=4).tolist(),igd=float(near.mean()),
                worst=float(near.max()),decision_sd=subset[:,1:4].std(0).tolist(),
                elapsed_cumulative=clock()-start,peak_MiB=peak())
    pack(out/'screening/challengers.npz',dict(rows=extra))
    write(out/'candidate_screening_analysis.json',registry)
    write(out/'uncertainty_candidate_registry.json',dict(challengers=['baseline','E1','E2','E3','criterion E',
        '10 nearest within-run dominated','10 farthest within-run dominated'],
        ids=[identity(groups[TARGETS[int(r[0])]]['E9'],r) for r in extra],seconds=clock()-start))
    return len(registry)

def validate(groups,old,out):
    from audit_phase_9_3a import independent,audit
    start = clock()
    comparison = read(out/'matched_budget_comparison.json')
    fronts = {e:old[e] for e in old if e not in ('E9','E10')}
    extra,certificates,distances = [],{},{}
    for e in ('E9','E10'):
        data = load_arrays(out/'fronts'/f'refined_{e}.npz')
        fronts[e] = data['rows']
        p = select(groups,e)[0]
        union = distinct(np.vstack((old[e],data['additional_feasible'])))
        ids = independent(values(p,union)*p._sign)
        require(np.array_equal(np.sort(keys(union[ids,:4])),np.sort(keys(fronts[e][:,:4]))),'Refined oracle')
        certificates[e] = len(ids)
    cu = read(out/'copper_refinement_results.json')
    for level in cu['levels']:
        extra += [('E5',np.array(row),'local winner') for row in level['winners']]
    fronts['E5'] = np.array(cu['best'])[None]
    challengers_array = load_arrays(out/'screening/challengers.npz')['rows']
    extra += [('E9',r,'challenger') for r in challengers_array]
    cp_count = 0
    max_error = 0.
    total = 0
    for e in CASES:
        ps = select(groups,e)
        p = ps[0]
        refs = dict(original=normalize(p,old[e]),refined=normalize(p,fronts[e]))
        if e!='E8':
            refs['holdout'] = normalize(p,archive(p,load_arrays(out/'fronts'/f'refined_{e}.npz')['holdout']))
        selected = [key for key,r in comparison.items() if r['e']==e]
        pool = distinct(np.vstack([load_arrays(out/'fronts'/(key+'.npz'))['rows'] for key in selected]))
        pooled = archive(p,pool)
        refs['pooled'] = normalize(p,pooled)
        pack(out/'fronts'/f'pooled_{e}.npz',dict(rows=pooled,normalized=refs['pooled']))
        for key in selected:
            print('Independent validation',key,flush=True)
            record = comparison[key]
            file = out/'fronts'/(key+'.npz')
            require(digest(file)==record['sha256'],'Archive digest')
            a = load_arrays(file)
            rows = a['rows']
            if record['method']=='NSGA':
                blocks = []
                for q in ps:
                    n,seed = record['n'],record['seed']
                    path = out/'checkpoints'/f'{e}_{n}_{seed}_{q.spec.target}.npz'
                    rec,b = evolution(q,e,n,n,seed,path,replay=True)
                    batch = q.evaluate_batch(active(b['rows'],q.spec.target))
                    for field in ['original','F','normalized','G','CV']:
                        err = np.max(np.abs(getattr(batch,field)-b[field]),initial=0.)
                        max_error = max(max_error,float(err))
                        require(err<=1e-10,'Batch mismatch')
                    require(np.array_equal(batch.feasible,b['feasible']),'Feasibility mismatch')
                    valid = distinct(b['rows'][batch.feasible])
                    oracle = independent(values(q,valid)*q._sign)
                    require(np.array_equal(np.sort(keys(valid[oracle,:4])),np.sort(keys(b['external'][:,:4]))),'Local oracle')
                    blocks.append(valid)
                    cp_count += len(batch.X)
                union = distinct(np.vstack(blocks))
                idx = independent(values(p,union)*p._sign)
                require(np.array_equal(np.sort(keys(union[idx,:4])),np.sort(keys(a['generated'][:,:4]))),'Merged oracle')
            okanchors = []
            for q in ps:
                block = a['anchors'][a['anchors'][:,0]==TARGETS.index(q.spec.target)]
                okanchors.append(block[q.evaluate_batch(active(block,q.spec.target)).feasible])
            union = distinct(np.vstack([a['generated'],*okanchors]))
            idx = independent(values(p,union)*p._sign)
            require(np.array_equal(np.sort(keys(union[idx,:4])),np.sort(keys(rows[:,:4]))),'Anchor oracle')
            require(np.array_equal(np.lexsort(a['F'].T[::-1]),np.arange(len(rows))),'Order')
            require(np.array_equal(a['original'],values(p,rows)) and np.array_equal(a['F'],a['original']*p._sign)
                    and np.array_equal(a['normalized'],normalize(p,rows)),'Stored scores')
            for q in ps:
                block = rows[rows[:,0]==TARGETS.index(q.spec.target)]
                if len(block):
                    x = active(block,q.spec.target)
                    q._metrics(x,block[:,4:18])
                    batch = q.evaluate_batch(x)
                    require(batch.feasible.all() and np.allclose(batch.original,values(q,block),rtol=0,atol=1e-10),
                            'Comparison feasibility')
            total += len(rows)
            certificates[key] = len(rows)
            for sub,label in [(rows,'archive'),(a['final'],'final')]:
                if len(sub):
                    v = values(p,sub)
                    ids = np.unique(np.r_[v.argmin(0),v.argmax(0),len(sub)//2])
                    extra.extend((e,sub[i],key+' '+label) for i in ids)
            tree = cKDTree(a['normalized'])
            distances[key] = {k:float(tree.query(z)[0].mean()) for k,z in refs.items()}
    require(cp_count==921600 and len(comparison)==72,'Incomplete validation')
    result,_,tests = audit(groups,fronts,challengers_array[4:5],extra)
    result.update(certificates=certificates,comparison_rows=total,checkpoint_rows=cp_count,
        checkpoint_error=max_error,overall_seconds=clock()-start,peak_MiB=peak(),criterion_E=tests['E'])
    write(out/'independent_solution_validation.json',result)
    write(out/'reference_front_bias_analysis.json',distances)
    return {k:result[k] for k in ('vector_rows','scalar_count','errors','overall_seconds','peak_MiB')}

