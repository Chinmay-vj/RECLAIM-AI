"""Review-only joint simulation. Replay Phase 7.1 before consuming any supplied estimate."""
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import platform
from time import perf_counter
from typing import Literal

import numpy as np
import scipy
import pydantic
from reclaim_ai.rag.common import key
from reclaim_ai.rag.review import Mode, Strict
from .deterministic import Estimate, estimate_groups
from .uncertainty import Model, Settings
from .diagnostics import summarize, sensitivity, convergence

VERSION="7.2.0"
EPS=32*np.finfo(float).eps


class Output(Strict):
    schema_version: Literal["joint-contained-v1"]="joint-contained-v1"
    simulation_version: Literal["7.2.0"]=VERSION
    mode: Mode
    scenario_type: Literal["ILLUSTRATIVE_ONLY","DETERMINISTIC_ONLY","BLOCKED"]
    estimate: Estimate
    configuration: Settings
    assumptions: Model | None
    normalized_units: dict[str,str]
    environment: dict[str,str]
    config_hash: str
    statistics: dict[str,dict]
    sensitivity: dict[str,list[dict]]
    convergence: dict[str,dict]
    physical: dict
    joint_hash: str | None
    simulation_ready: bool
    review_downstream_eligible: bool
    scientific_approved: Literal[False]=False
    scientific_downstream_eligible: Literal[False]=False
    warnings: list[str]
    blocking_reasons: list[str]
    fingerprint: str


@dataclass
class Run:
    output: Output
    inputs: dict
    joint: dict
    timings: dict


def stream(seed,name):
    words=np.frombuffer(hashlib.sha256(name.encode()).digest(),dtype='<u4')
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,*map(int,words)])))


def bind(est,model):
    targets={}
    for g in est.groups:
        if not g.mass:
            raise ValueError("Missing group mass")
        targets[g.group_id,"mass",None]=g.mass.grams()/Decimal(g.mass.count or 1)
        if g.mass.count is not None:
            targets[g.group_id,"count",None]=Decimal(g.mass.count)
        for r in g.results:
            if r.eligible:
                targets[g.group_id,"fraction",r.material]=r.normalized_fraction
    vs={(v.group,v.quantity,v.material):v for v in model.variables}
    if ('*','shared_scale',None) in vs:
        targets['*','shared_scale',None]=Decimal(1)
    if set(vs)-set(targets):
        raise ValueError("Unknown or blocked target")
    if set(targets)-set(vs):
        return None
    for t,v in vs.items():
        if v.bounds()[1]!=targets[t]:
            raise ValueError("Distribution reference differs from verified estimate")
    maximum=Decimal(0)
    for g in est.groups:
        name=g.group_id
        m=vs[name,"mass",None].bounds()[2]
        count=vs.get((name,"count",None))
        maximum+=m*(count.bounds()[2] if count else 1)
        fs=[v for v in vs.values() if v.group==name and v.quantity=="fraction"]
        # For paired data use the maximum row sum per independent block.
        total=sum((v.bounds()[2] for v in fs if not v.joint),Decimal(0))
        for block in {v.joint for v in fs if v.joint}:
            items=[v for v in fs if v.joint==block]
            total+=max(sum(Decimal(str(x))*v.factor() for x,v in zip(row,items,strict=True))
                       for row in zip(*(v.observations for v in items),strict=True))
        if total>1:
            raise ValueError("Joint support exceeds one")
    scale=vs.get(('*','shared_scale',None))
    maximum*=scale.bounds()[2] if scale else 1
    if est.sample_total and maximum>est.sample_total.grams():
        raise ValueError("Groups can exceed declared sample ceiling")
    return vs


def generate(est,vs,cfg,progress=None):
    n=cfg.iterations
    names=est.balance.eligible_materials
    if n*(len(vs)+len(names)+8)>12000000:
        raise ValueError("Reduce sample count or variables to fit the matrix budget")
    streams={v.id:stream(cfg.seed,'variable/'+v.id) for v in vs.values()}
    blocks={v.joint:stream(cfg.seed,'block/'+v.joint) for v in vs.values() if v.joint}
    x={v.id:np.empty(n) for v in vs.values()}
    y={name:np.empty(n) for name in [*names,'basis_g','characterized_g','uncharacterized_g','characterized_fraction','residual_g']}
    start=perf_counter()
    last=start
    for i in range(0,n,cfg.chunk):
        stop=min(n,i+cfg.chunk)
        sl=slice(i,stop)
        size=stop-i
        indices={}
        draws={}
        for t,v in vs.items():
            if v.joint and v.joint not in indices:
                indices[v.joint]=blocks[v.joint].integers(v.sample_size,size=size)
            x[v.id][sl]=v.draw(streams[v.id],size,indices.get(v.joint))
            draws[t]=x[v.id][sl]
        allocated=np.zeros(size)
        for name in names:
            y[name][sl]=0
        for g in est.groups:
            gid=g.group_id
            w=draws[gid,'mass',None]*draws.get((gid,'count',None),1)*draws.get(('*','shared_scale',None),1)
            allocated+=w
            fsum=np.zeros(size)
            for r in g.results:
                if not r.eligible:
                    continue
                c=draws[gid,'fraction',r.material]
                if np.any((c<0)|(c>1)):
                    raise ValueError("Invalid fraction draw")
                fsum+=c
                y[r.material][sl]+=w*c
            if np.any((w<=0)|(fsum>1+EPS)):
                raise ValueError("Physical group violation")
        basis=np.full(size,float(est.sample_total.grams())) if est.sample_total else allocated
        total=sum(y[name][sl] for name in names)
        rest=basis-total
        residual=(total+rest)-basis
        for name,z in [('basis_g',basis),('characterized_g',total),('uncharacterized_g',rest),
                       ('characterized_fraction',total/basis),('residual_g',residual)]:
            y[name][sl]=z
        if (any(not np.isfinite(z[sl]).all() for z in y.values()) or np.any(allocated>basis*(1+EPS))
            or np.any((basis<=0)|(rest<0)|(total<0)|(total>allocated*(1+EPS))|(abs(residual)>EPS*basis))
            or any(np.any((y[m][sl]<0)|(y[m][sl]>basis)) for m in names)):
            raise ValueError("Invalid realization. Entire run rejected without resampling")
        now=perf_counter()
        if progress and (stop==n or now-last>=1):
            rate=stop/(now-start)
            progress(f"Sampling {stop}/{n} | {now-start:.3f}s | {rate:.0f}/s | ETA {(n-stop)/rate:.2f}s | invalid 0 | valid")
            last=now
    return x,y,dict(requested=n,generated=n,valid=n,invalid=0,nonfinite=0,composition_violations=0,
        mass_violations=0,conditional_rejections=0,tolerance_relative=float(EPS),
        max_absolute_residual_g=float(np.max(abs(y['residual_g']))),
        max_relative_residual=float(np.max(abs(y['residual_g']/y['basis_g']))))


def simulate(groups,model=None,*,operating_mode=Mode.SCIENTIFIC,acknowledge_illustrative=False,
             settings=None,estimation_package=None,progress=None,**estimation_options):
    start=perf_counter()
    mode=Mode(operating_mode)
    cfg=Settings.model_validate(settings.model_dump() if isinstance(settings,Settings) else ({} if settings is None else settings))
    if model is not None:
        model=Model.model_validate(model.model_dump() if isinstance(model,Model) else model)
    est=estimate_groups(groups,operating_mode=mode,acknowledge_illustrative=acknowledge_illustrative,**estimation_options)
    if estimation_package is not None:
        supplied=Estimate.model_validate_json(estimation_package.model_dump_json() if isinstance(estimation_package,Estimate) else estimation_package)
        if supplied!=est:
            raise ValueError("Estimate does not replay against trusted inputs")
    reasons=[]
    if mode!=Mode.REVIEW:
        reasons.append("SCIENTIFIC_GATES_UNSATISFIED")
    if est.status=="blocked":
        reasons.append("ESTIMATION_BLOCKED")
    if model is None:
        reasons.append("UNKNOWN_UNCERTAINTY")
    elif acknowledge_illustrative is not True:
        reasons.append("ILLUSTRATIVE_ACKNOWLEDGEMENT_REQUIRED")
    if not reasons:
        vs=bind(est,model)
        if vs is None:
            reasons.append("INCOMPLETE_UNCERTAINTY_MODEL")
    env=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pydantic=pydantic.__version__,
             platform=platform.system(),machine=platform.machine())
    config_hash=key([VERSION,env,est.result_fingerprint,cfg.model_dump(),model.model_dump() if model else None,mode.value])
    x,y,stats,ranks,conv,physical={},{},{},{},{},{}
    times={}
    joint_hash=None
    if not reasons:
        tick=perf_counter()
        x,y,physical=generate(est,vs,cfg,progress)
        times['generation']=perf_counter()-tick
        times['samples_per_second']=cfg.iterations/times['generation']
        tick=perf_counter()
        targets={k:v for k,v in y.items() if k not in ('basis_g','residual_g')}
        stats={k:summarize(v,'kg/kg' if k=='characterized_fraction' else 'g') for k,v in targets.items()}
        times['statistics']=perf_counter()-tick
        tick=perf_counter()
        ranks={k:sensitivity(x,y[k]) for k in est.balance.eligible_materials}
        times['sensitivity']=perf_counter()-tick
        tick=perf_counter()
        conv={k:convergence(v,cfg) for k,v in targets.items()}
        times['convergence']=perf_counter()-tick
        joint_hash=key({k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in y.items()})
    ready=not reasons
    unresolved=ready and any(v.distribution!='fixed' and np.ptp(x[v.id])==0 for v in vs.values())
    values=dict(mode=mode,estimate=est,configuration=cfg,environment=env,assumptions=model,
        normalized_units={v.id:v.normalized_unit for v in model.variables} if model else {},
        scenario_type="ILLUSTRATIVE_ONLY" if ready else "BLOCKED" if est.status=="blocked" else "DETERMINISTIC_ONLY",
        config_hash=config_hash,statistics=stats,sensitivity=ranks,convergence=conv,physical=physical,
        joint_hash=joint_hash,simulation_ready=ready,review_downstream_eligible=ready and not unresolved and
            all(d['status'] in ('CONVERGED','NOT_APPLICABLE') for d in conv.values()),
        warnings=["NO_SCIENTIFIC_APPROVAL","NOT_SAMPLE_MEASUREMENTS"]+
            (["NO_OBSERVED_VARIATION_IN_STOCHASTIC_INPUT"] if unresolved else [])+
            (["CONDITIONAL_ON_DECLARED_SAMPLE_CEILING"] if est.sample_total else [])+
            (["HYPOTHETICAL_DISTRIBUTIONS","MODEL_INTERVALS_ONLY","RANKS_ARE_ASSOCIATIONS"] if model else []),
        blocking_reasons=reasons)
    output=Output(**values,fingerprint=key([config_hash,joint_hash,stats,ranks,conv,physical,reasons]))
    times['total']=perf_counter()-start
    return Run(output,x,y,times)


def replay_joint(serialized,groups,*,operating_mode=Mode.SCIENTIFIC,acknowledge_illustrative=False,**options):
    """Recompute and compare the entire handoff before yielding aligned review draws."""
    receipt=Output.model_validate_json(serialized)
    run=simulate(groups,receipt.assumptions,settings=receipt.configuration,operating_mode=operating_mode,
                 acknowledge_illustrative=acknowledge_illustrative,estimation_package=receipt.estimate,**options)
    if run.output!=receipt or not run.output.review_downstream_eligible:
        raise ValueError("Unverified or ineligible joint output")
    return run.joint
