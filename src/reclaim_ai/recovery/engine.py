"""Verified Phase 7 replay, Decimal flows and vectorized joint propagation."""
from decimal import Decimal, localcontext
from hashlib import sha256
from time import perf_counter
import numpy as np
from reclaim_ai.estimation.monte_carlo import simulate, stream, Output, EPS
from reclaim_ai.estimation.uncertainty import Variable
from reclaim_ai.estimation.diagnostics import summarize, convergence
from reclaim_ai.rag.common import key
from reclaim_ai.rag.review import Mode
from .schemas import Route, Material, Flow, Boundary, Result
from .eligibility import literature_reason


def point(m, mass, route, reasons):
    if reasons:
        return Material(contained_g=mass,status='BLOCKED',reasons=reasons)
    if mass is None or not mass.is_finite() or mass<0:
        raise ValueError('INVALID_MASS')
    with localcontext() as ctx:
        ctx.prec = 640
        incoming, eta, losses = mass, Decimal(1), Decimal(0)
        flows = []
        for s in route.stages:
            rate = s.efficiencies[m].fraction
            selected = incoming*rate
            loss = incoming-selected
            residual = incoming-(selected+loss)
            if residual or not 0<=selected<=incoming:
                raise ValueError('STAGE_BALANCE')
            flows.append(Flow(stage=s.id,input_g=incoming,output_g=selected,loss_g=loss,
                              efficiency=rate,residual_g=residual))
            incoming = selected
            eta *= rate
            losses += loss
        if incoming!=mass*eta or incoming+losses!=mass:
            raise ValueError('ROUTE_BALANCE')
        return Material(contained_g=mass,status='ILLUSTRATIVE_ONLY',reasons=[],flows=flows,
                        recovered_g=incoming,unrecovered_g=losses,model_efficiency=eta,
                        empirical_efficiency=incoming/mass if mass else None,
                        residual_g=mass-(incoming+losses))


def validate(x, y, loss, eta):
    residual = abs(x-(y+loss))
    invalid = (~np.isfinite(x+y+loss+eta) | (x<0) | (y<0) | (y>x) | (loss<0)
               | (loss>x+EPS*x) | (eta<0) | (eta>1) | (residual>EPS*x)
               | (abs(x*eta-y)>EPS*x))
    if invalid.any():
        raise ValueError(f'PHYSICAL_VIOLATION invalid={invalid.sum()}/{len(x)}')
    return residual, np.divide(residual,x,out=np.zeros_like(x),where=x!=0)


def propagate(run, route, scope, timings):
    start = perf_counter()
    cfg = run.output.configuration
    n = cfg.iterations
    arrays, checks = {}, []
    for m in scope:
        x = run.joint[m]
        if x.shape!=(n,):
            raise ValueError('MISALIGNED_DRAWS')
        incoming, eta, losses = x, np.ones(n), np.zeros(n)
        for s in route.stages:
            spec = s.efficiencies[m]
            rate = float(spec.fraction)
            if spec.triangular_fraction:
                a,b,c = spec.triangular_fraction
                v = Variable(id=m,group=s.id,quantity='fraction',material=m,unit='kg/kg',
                             lower=a,point=b,upper=c,distribution='triangular',parameters={'mode':b},
                             provenance='Synthetic recovery',assumption='illustrative',
                             interpretation='hypothetical_variability')
                rate = v.draw(stream(cfg.seed,f'recovery/{route.id}/{s.id}/{m}'),n)
            selected = incoming*rate
            loss = incoming-selected
            checks.append(validate(incoming,selected,loss,rate))
            incoming = selected
            eta *= rate
            losses += loss
        checks.append(validate(x,incoming,losses,eta))
        arrays[m+'_contained'] = x
        arrays[m+'_recovered'] = incoming
        arrays[m+'_unrecovered'] = losses
        arrays[m+'_efficiency'] = eta
    for name in ('contained','recovered','unrecovered'):
        arrays['tracked_'+name] = sum(arrays[m+'_'+name] for m in scope)
    x,y,z = (arrays['tracked_'+k] for k in ('contained','recovered','unrecovered'))
    aggregate = np.divide(y,x,out=np.zeros_like(x),where=x!=0)
    checks.append(validate(x,y,z,aggregate))
    if np.all(x>0):
        arrays['tracked_efficiency'] = aggregate
    absolute, relative = (np.maximum.reduce(q) for q in zip(*checks))
    diagnostic = dict(requested=n,valid=n,invalid=0,physical_violations=0,stage_failures=0,
                      tolerance_relative=float(EPS),max_absolute_g=float(absolute.max()),
                      max_relative=float(relative.max()))
    timings['propagation'] = perf_counter()-start
    start = perf_counter()
    stats = {k:summarize(v,'fraction' if k.endswith('efficiency') else 'g') for k,v in arrays.items()}
    timings['statistics'] = perf_counter()-start
    start = perf_counter()
    conv = {k:convergence(v,cfg) for k,v in arrays.items()}
    timings['convergence'] = perf_counter()-start
    arrays['max_residual_g'] = absolute
    return arrays, stats, conv, diagnostic


def recover(groups, route, *, operating_mode='SCIENTIFIC', acknowledge_illustrative=False,
            model=None, settings=None, estimation_package=None, simulation_package=None):
    route = Route.model_validate_json(route.model_dump_json())
    mode = Mode(operating_mode)
    receipt = Output.model_validate_json(simulation_package) if simulation_package else None
    if receipt:
        if settings and settings!=receipt.configuration:
            raise ValueError('SETTINGS_MISMATCH')
        model, settings = receipt.assumptions, receipt.configuration
    run = simulate(groups,model,settings=settings,operating_mode=mode,
                   acknowledge_illustrative=acknowledge_illustrative,estimation_package=estimation_package)
    o = run.output
    if receipt and (receipt!=o or not o.review_downstream_eligible):
        raise ValueError('UNVERIFIED_SIMULATION')
    return _finish(run,route,acknowledge_illustrative)


def _finish(run, route, acknowledge_illustrative):
    """Internal batch path for routes sharing a verified in-memory Phase 7 run."""
    o = run.output
    mode = o.mode
    est = o.estimate
    start = perf_counter()
    blocks = []
    if mode!=Mode.REVIEW:
        blocks.append('SCIENTIFIC_GATES_UNSATISFIED')
    if any(s.efficiencies for s in route.stages) and acknowledge_illustrative is not True:
        blocks.append('ILLUSTRATIVE_ACKNOWLEDGEMENT_REQUIRED')
    if len(est.groups)!=1 or any((g.measurement_basis,g.population)!=(route.feedstock,route.population)
                                 for g in est.groups):
        blocks.append('INCOMPATIBLE_FEED')
    materials = {}
    for m in dict.fromkeys([*est.materials,*route.materials]):
        mass = est.contained_g.get(m)
        reasons = blocks.copy()
        if mass is None or m not in est.balance.eligible_materials or m in est.balance.incomplete_materials:
            reasons.append('CONTAINED_UNAVAILABLE')
        for s in route.stages:
            if m in s.evidence_ids:
                reasons.append(literature_reason(s.evidence_ids[m]))
            elif m not in s.efficiencies:
                reasons.append('MISSING_EFFICIENCY')
        materials[m] = point(m,mass,route,list(dict.fromkeys(reasons)))
    scope = [m for m,v in materials.items() if not v.reasons]
    complete = len(scope)==len(materials) and est.status=='complete'
    with localcontext() as ctx:
        ctx.prec = 650
        totals = {k:sum(getattr(materials[m],k) for m in scope)
                  for k in ('contained_g','recovered_g','unrecovered_g','residual_g')} if complete else None
    timings = dict(deterministic=perf_counter()-start,phase7=run.timings)
    arrays, stats, conv, diag = {}, {}, {}, {}
    if o.simulation_ready and scope:
        arrays,stats,conv,diag = propagate(run,route,scope,timings)
    diag['excluded'] = [m for m in materials if m not in scope]
    ready = complete and (not o.assumptions or (o.review_downstream_eligible and all(
        v['status'] in ('CONVERGED','NOT_APPLICABLE') for k,v in conv.items() if k.endswith('_recovered'))))
    values = dict(scenario_id=est.scenario_id,mode=mode,source=o,route=route,materials=materials,
                  scope=scope,complete_scope=complete,totals_g=totals,
                  boundary=Boundary(functional_unit_g=est.balance.basis_mass_g,
                                    physical_basis=est.groups[0].measurement_basis if est.groups else 'unknown',
                                    product_type=route.stages[-1].product),
                  statistics=stats,convergence=conv,diagnostics=diag,
                  joint_hash=key({k:sha256(v.tobytes()).hexdigest() for k,v in arrays.items()}) if arrays else None,
                  warnings=['TRACKED_METAL_ONLY','NO_SALEABILITY_CLAIM','UNKNOWN_PROCESS_UNCERTAINTY']+
                  ['WITHHOLD_'+k for k,v in conv.items() if v['status'] not in ('CONVERGED','NOT_APPLICABLE')]+
                  (['ILLUSTRATIVE_ONLY','INDEPENDENT_SYNTHETIC_RATES'] if scope else []),
                  blocking_reasons=list(dict.fromkeys(r for v in materials.values() for r in v.reasons)),
                  review_ready=ready)
    payload = Result.model_construct(**values).model_dump(mode='json')
    return Result(**values,calculation_id=key(payload)), arrays, timings


def replay(serialized, groups, *, operating_mode='SCIENTIFIC', acknowledge_illustrative=False):
    r = Result.model_validate_json(serialized)
    actual, arrays, _ = recover(groups,r.route,operating_mode=operating_mode,
        acknowledge_illustrative=acknowledge_illustrative,simulation_package=r.source.model_dump_json())
    if actual!=r or not r.review_ready:
        raise ValueError('UNVERIFIED_RECOVERY')
    return arrays


def compare(a,b):
    differences = [k for k in ('feedstock','population','materials','boundary','assumptions')
                   if getattr(a.route,k)!=getattr(b.route,k)]
    if a.boundary!=b.boundary:
        differences.append('functional_unit_or_product')
    if a.source.fingerprint!=b.source.fingerprint or a.scope!=b.scope or not (a.complete_scope and b.complete_scope):
        differences.append('input_or_scope')
    return dict(routes=[a.route.id,b.route.id],comparable=not differences,
                warnings=['NOT_COMPARABLE'] if differences else [],differences=differences)
