"""Independent historical, scalar and partition checks."""
import math
from collections import defaultdict
import numpy as np
from extend_recovery import digest as historical_hash
from reclaim_ai.economics.simulation import compute
from reclaim_ai.estimation.diagnostics import summarize
from reclaim_ai.rag.common import key
from .registry import HIST, METALS, read, require, guard, profiles, Candidate, COLUMNS
from .simulation import Bank, batches, summary, TOL


def history(review,bank,baseline):
    guard(review)
    require(bank.meta['role']=='historical','Need historical bank')
    receipt = read(HIST/'joint_replay_validation.json')
    old = read(HIST/'extended_simulation_statistics.json')
    times = defaultdict(float)
    d = next(batches(review,bank,[baseline],sb=4096,times=times,progress=True))[1]
    inputs = dict(zip(COLUMNS,bank.raw.T))
    mass = inputs['mass']
    joint = dict(zip(METALS,bank.available.T))
    total = sum(joint.values())
    joint.update(basis_g=mass,characterized_g=total,uncharacterized_g=mass-total,
                 characterized_fraction=total/mass,residual_g=(total+(mass-total))-mass)
    recovery = {}
    for m in METALS:
        for suffix in ('contained','recovered','unrecovered','efficiency'):
            name = m+'_'+suffix
            recovery[name] = d[m] if suffix=='efficiency' else d[m+'_available' if suffix=='contained' else name]
    for suffix in ('contained','recovered','unrecovered'):
        recovery['tracked_'+suffix] = sum(recovery[m+'_'+suffix] for m in METALS)
    recovery['tracked_efficiency'] = recovery['tracked_recovered']/total
    src = review.p._model.source
    values,env = compute(inputs,{m:d[m+'_recovered'] for m in METALS},src.commercial,src.study_benchmarks,times)
    financial = values | env
    hashes = {name:{str(n):historical_hash(data,n) for n in (10000,100000,200000)}
              for name,data in [('contained',joint),('recovery',recovery)]}
    # Historical propagation adds this diagnostic after creating its statistical table.
    residual = np.maximum.reduce([abs(recovery[m+'_contained']-(recovery[m+'_recovered']+
        recovery[m+'_unrecovered'])) for m in (*METALS,'tracked')])
    hashes['recovery'] = {str(n):historical_hash(dict(recovery,max_residual_g=residual),n)
                          for n in (10000,100000,200000)}
    for k,v in hashes.items():
        require(v==receipt['hashes'][k],k+' digest mismatch '+str(v))
    require(key([src.estimate.result_fingerprint,hashes,receipt['configuration']])==receipt['sample_identity'],
            'Historical sample ID')
    require(historical_hash(financial,100000)==receipt['historical_economic_prefix'] and
            historical_hash(financial,200000)==receipt['economic_hash'],'Historical economics mismatch')
    errors = {k:float(abs(d[k]-values[v]).max()) for k,v in dict(gross='gross',payable='revenue',
        expenditure='cost',operating_profit='profit',margin_percent='margin_percent').items()}
    require(max(errors.values())<=TOL,'Economic compatibility')
    stats = {k:summarize(v,old[k]['unit']) for k,v in (recovery|financial).items()}
    require(stats==old,'Historical summary mismatch '+str([k for k in stats if stats[k]!=old[k]]))
    prefix = {str(n):{k:summarize(v[:n],old[k]['unit']) for k,v in (recovery|financial).items() if
              k in ('tracked_recovered','tracked_unrecovered','gross','revenue','cost','profit')}
              for n in (10000,100000,200000)}
    return dict(receipt=receipt,hashes=hashes,exact_statistics=len(stats),errors=errors,prefix=prefix,
         timings=dict(times),neutral=summary(d),rows=bank.n),{}


def scalar(review,c,row,k,w):
    guard(review)
    mass,*rest = map(float,row)
    i,t,r = map(float,c.controls)
    t -= .5
    metrics = {}
    available,recovered,loss,raw = [],[],[],[]
    for j,m in enumerate(METALS):
        b = rest[3+j]
        a = mass*rest[j]
        z = k['strength']*(i-.5)+t*k['tilt']*(1 if m==c.problem.target else -k['coupling'])
        q = b if b in (0.,1.) else 1/(1+math.exp(-math.log(b/(1-b))-z))
        primary = a*q
        left = (a-primary)*math.exp(-k['rate']*r)
        secondary = a-primary-left
        available.append(a)
        recovered.append(a-left)
        loss.append(left)
        raw.append(a*b)
        metrics.update({m:1-(1-q)*math.exp(-k['rate']*r),m+'_primary':primary,m+'_secondary':secondary,
                        m+'_available':a,m+'_recovered':a-left,m+'_unrecovered':left})
    def gross(x):
        return math.fsum(y*p for y,p in zip(x,review.p._prices))/1000
    pay = review.p._pay[0]*gross(recovered)
    delta = k['cost_i']*(i-.5)*(i+.5)+k['cost_p']*t*t+k['cost_r']*(r*r+w*r*(1-r))
    cost = math.fsum(v*(1+delta if name=='processing' else 1) for name,v in review.costs.items())*mass/1000
    profit = pay-cost
    ref = gross(raw)*review.p._pay[0]-mass/1000*sum(review.costs.values())
    burden = 100+100*(k['burden_i']*(i-.5)+k['burden_p']*abs(t)+k['burden_r']*r)
    metrics.update(feed=mass,uncharacterized=mass-sum(available),tracked=sum(recovered),loss=sum(loss),
        gross=gross(recovered),payable=pay,expenditure=cost,operating_profit=profit,resource_burden=burden,
        profit_per_kg=1000*profit/mass,expenditure_per_kg=1000*cost/mass,profit_gain=profit-ref,
        margin_percent=100*profit/pay,profit_gain_percent=100*(profit-ref)/ref,burden_reduction=100-burden,
        intensity=i,specialization=abs(t),effort=r,balanced_recovery=math.prod(metrics[m] for m in METALS)**(1/3))
    if c.problem.target:
        metrics['selected_metal_recovery'] = metrics[c.problem.target]
    groups = defaultdict(float)
    for rule in c.problem.active:
        g = (metrics[rule.metric]-rule.threshold)*(1 if rule.direction=='upper' else -1)
        metrics['G_'+rule.id] = g
        metrics['pass_'+rule.id] = g<=rule.tolerance
        groups[rule.group] = max(groups[rule.group],(g-rule.tolerance)/rule.scale)
    metrics.update(CV=sum(groups.values()),feasible=not any(groups.values()))
    return metrics


def validate(review,bank,cs):
    guard(review)
    options = profiles(review)
    errors,relative = defaultdict(float),defaultdict(float)
    count = rows = 0
    idx = np.unique(np.r_[bank.raw.argmin(0),bank.raw.argmax(0),np.linspace(0,bank.n-1,33,dtype=int)])
    neutral = [Candidate('neutral_'+t,g['E8'],(.5,.5,0.),'identity') for t,g in review.groups.items()]
    for profile,w in [('nominal',0.),('adverse',.5),('favourable',1.)]:
        for c,d in batches(review,bank,cs+neutral,profile=profile,weight=w):
            rows += bank.n
            require(np.ptp(d['resource_burden'])==0,'Burden variance')
            if c in neutral:
                require(np.array_equal(np.stack([d[m] for m in METALS],1),bank.raw[:,4:]) and
                        (d['profit_gain']==0).all(),'Neutral mismatch')
            for i in idx:
                ref = scalar(review,c,bank.raw[i],options[profile],w)
                for k,v in ref.items():
                    err = abs(float(d[k][i])-v)
                    require(err<=TOL,f'Scalar {c.label} row {i} {k} {err}')
                    errors[k] = max(errors[k],err)
                    if abs(v)>1e-8:
                        relative[k] = max(relative[k],err/abs(v))
                count += 1
    fixed = Bank(review,2,0,disabled=True,role='fixed')
    deterministic = {}
    for c,d in batches(review,fixed,cs):
        record = c.record()
        err = max(abs(float(d[k][0])-v) for k,v in record['metrics'].items() if k in d)
        require(err<=TOL and record['feasible']==d['feasible'][0],'Deterministic drift')
        deterministic[c.label] = err
    reference = {c.label:d for c,d in batches(review,bank,cs,cb=1,sb=256)}
    for c,d in batches(review,bank,cs[::-1],cb=5,sb=777):
        require(all(np.array_equal(v,reference[c.label][k]) for k,v in d.items()),'Batch partition')
    return dict(scalar_checks=count,vector_rows=rows,indices=idx.tolist(),max_absolute=dict(errors),
                max_relative=dict(relative),tolerance=TOL,physical_disagreements=0,constraint_disagreements=0,
                deterministic=deterministic,partitions=[[1,256],[5,777]],reversed_equal=True,
                neutral_targets=len(neutral),total_evaluations=rows+len(cs)*(2+2*bank.n)),{}

