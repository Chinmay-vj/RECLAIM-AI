"""Composition of existing engines, restricted to authenticated reference scenarios."""
from dataclasses import replace
from decimal import Decimal as D
from time import perf_counter

from run_material_recovery import demo, reference
from reclaim_ai.rag.common import key, ROOT, file_sha
from reclaim_ai.rag.review import CORPUS
from reclaim_ai.recovery.coverage import require
from reclaim_ai.recovery.engine import recover
from reclaim_ai.economics.evidence import catalog, environmental, METALS
from reclaim_ai.economics.finance import valuation, financial, control
from .schemas import Request, Assessment
from .joint import extend, PIN
from .objectives import registry


def _seal(data):
    body = Assessment.model_construct(**data).model_dump(mode='json')
    return Assessment(**data,assessment_id=key(body))


def _run(request,diag,progress=None):
    q = Request.model_validate_json(request.model_dump_json()) if isinstance(request,Request) else Request.model_validate(request)
    times = diag.setdefault('timings',{})
    start = perf_counter()
    data = dict(request=q,scenario_id=key(q.model_dump(mode='json')),classification='BLOCKED',estimate=None,
        route=None,materials={},tracked_totals_g=None,valuation=None,commercial=None,finance=None,
        study_benchmarks=[],statistics={},convergence={},sensitivity={},risk=None,replay={},
        provenance=dict(nodes={},edges=[]),assumptions=[],objectives=[],blocks=[],
        limitations=['No scientific release','No validated decision model','No route-specific environmental impacts'])
    if q.operating_mode!='REVIEW':
        data['blocks'].append('SCIENTIFIC_GATES_UNSATISFIED')
        return _seal(data)
    for name,pin in [('phase_8_1_demo.json','92e88c8fd79334f4795c68ce2e5e1edfbc048979c42c1552dff0bc0358ff2b3e'),
                     ('phase_8_2_demo.json','bc95974b06c88bee6d59105460897c13d376786f494e43f6b7acce11a4802883')]:
        require(file_sha(ROOT/'configs'/name)==pin,'CONFIGURATION_DRIFT')
    group = reference(q.estimation_input)[0]
    if group.mass.grams()!=q.mass_g:
        group = replace(group,mass=group.mass.model_copy(update={'value':D(q.mass_g)}))
    route = demo('unknown' if q.route=='none' else q.route)
    result,_,_ = recover([group],route,operating_mode=q.operating_mode,
                         acknowledge_illustrative=q.acknowledge_illustrative)
    est = result.source.estimate
    require(est.balance.basis_mass_g==q.mass_g,'INPUT_MISMATCH')
    nodes = dict(corpus=CORPUS,package=est.groups[0].package_hash,estimate=est.result_fingerprint)
    edges = [['corpus','package'],['package','estimate']]
    data.update(estimate=est,provenance=dict(nodes=nodes,edges=edges),classification='CONDITIONAL')
    data['assumptions'].extend(est.groups[0].assumptions)
    if 'benchmark' in q.requested and q.benchmark!='none':
        data['study_benchmarks'] = [i for i in environmental()[1] if i.benchmark_eligible]
        nodes['separate_study'] = [i.evidence_id for i in data['study_benchmarks']]
        edges.append(['corpus','separate_study'])
        data['limitations'].append('Separate mechanical study per kg processed PCB, no route allocation')
    if q.route=='none':
        return _seal(data)
    if not q.acknowledge_illustrative:
        data['blocks'].append('ILLUSTRATIVE_ACKNOWLEDGEMENT_REQUIRED')
        data['classification'] = 'PARTIAL'
        return _seal(data)
    data.update(route=result.route,materials=result.materials,tracked_totals_g=result.totals_g,
                classification='ILLUSTRATIVE',blocks=list(result.blocking_reasons))
    data['assumptions'].append(route.assumptions)
    nodes['recovery'] = result.calculation_id
    edges.append(['estimate','recovery'])
    if not result.complete_scope:
        data['blocks'].append('INCOMPLETE_RECOVERY')
    if {'valuation','financial'} & set(q.requested):
        if q.price_set=='none':
            data['blocks'].append('NO_PRICE_SET')
        else:
            v = valuation({m:r.recovered_g for m,r in result.materials.items()},
                          scope=METALS[:2] if q.price_set=='partial' else METALS)
            data['valuation'] = v
            nodes['quotes'] = [x.quote.evidence_id for x in v.materials.values()]
            nodes['valuation'] = key(v.model_dump(mode='json'))
            edges.extend([['corpus','quotes'],['quotes','valuation'],['recovery','valuation']])
            if v.missing:
                data['blocks'].append('PARTIAL_VALUATION')
            if q.financial!='none' and 'financial' in q.requested:
                if q.route!='joint' or v.total is None:
                    data['blocks'].append('UNSUPPORTED_COMMERCIAL_BOUNDARY')
                else:
                    c = control(q.financial,v)
                    f = financial(v,c,D(q.mass_g)/1000)
                    data.update(commercial=c,finance=f)
                    data['assumptions'].append(c.boundary)
                    data['blocks'].extend(f.reasons)
                    nodes['finance'] = key([c.model_dump(mode='json'),f.model_dump(mode='json')])
                    edges.append(['valuation','finance'])
    times['deterministic'] = perf_counter()-start
    if q.iterations:
        require(data['finance'] and data['finance'].profit is not None and data['study_benchmarks'],
                'INCOMPLETE_REQUESTED_OUTPUTS')
        nodes['historical_economic_receipt'] = PIN
        data.update(extend(result,data['commercial'],data['study_benchmarks'],diag,progress))
        nodes['joint'] = data['replay']['sample_identity']
        edges.extend([[k,'joint'] for k in ('recovery','finance','separate_study','historical_economic_receipt')])
        data['blocks'].extend('WITHHOLD_'+k for k,v in data['convergence'].items() if v!='CONVERGED')
    elif 'uncertainty' in q.requested:
        data['blocks'].append('MISSING_UNCERTAINTY')
    if data['blocks']:
        data['classification'] = 'PARTIAL'
    tick = perf_counter()
    if 'objectives' in q.requested:
        data['objectives'] = registry(data)
    times['objectives'] = perf_counter()-tick
    return _seal(data)


def assess(request=None):
    return _run(Request() if request is None else request,{})


def evaluate(request,variables):
    """Fixed scenarios only. Reject any unmodelled optimization inputs."""
    require(variables=={} and isinstance(request,Request) and not request.iterations,'NO_DECISION_MODEL')
    return assess(request)


def replay(serialized,names,*,operating_mode='SCIENTIFIC',acknowledge_illustrative=False):
    require(operating_mode=='REVIEW' and acknowledge_illustrative is True,'EXPLICIT_REVIEW_REQUIRED')
    prior = Assessment.model_validate_json(serialized)
    names = tuple(names)
    require(names and set(names)<=set(prior.statistics) and prior.request.iterations==200000,'WITHHELD')
    diag = {}
    actual = _run(prior.request,diag)
    require(actual.assessment_id==prior.assessment_id,'UNTRUSTED_RECEIPT')
    return {name:diag['arrays'][name] for name in names}
