"""Availability and comparability only. There is no approved decision model."""
from reclaim_ai.rag.common import key
from .schemas import Objective, Contract

BLOCKS = ['NO_COMMON_PRODUCT_BOUNDARY','NO_APPROVED_DECISION_MODEL','NO_VALIDATED_TRADE_OFF']
DECISION = dict(problem='INSUFFICIENTLY_DEFINED',compatible_alternatives=False,
    common_feed_unit=True,common_product_boundary=False,meaningful_variables=False,
    feasible_bounds=False,common_objective_variation=False,trade_off_demonstrated=False,
    sufficient_route_evidence=False,decision_space_ready=False,multi_objective_feasible=False,
    illustrative_optimization_ready=False,scientific_optimization_ready=False,
    optimization_contract_ready=True,nsga_ii_justified=False,blocking_reasons=BLOCKS)
REDUNDANCY = dict(revenue_gross='Proportional only with identical fixed payability across metals',
    profit_cost='Opposite directions under fixed revenue',mass_fraction='Equivalent at fixed denominator',
    energy='MJ and kWh-equivalent represent one quantity. No automatic deletion.')


def registry(data):
    route = data['route']
    financial = data['finance']
    valuation = data['valuation']
    totals = data['tracked_totals_g']
    unit = f"{data['request'].mass_g} g {route.feedstock}"
    items = []

    def add(name,title,direction,definition,symbol,inputs,value,boundary,reason):
        status = data['convergence'].get(name,'UNAVAILABLE')
        available = value is not None
        ready = available and status=='CONVERGED' and name in data['statistics']
        items.append(Objective(id=name,display_name=title,direction=direction,definition=definition,
            unit=symbol,functional_basis=unit,required_inputs=inputs,boundary=boundary,
            scenario_ids=[data['scenario_id']],provenance=list(data['provenance']['nodes']),
            value=value,point_available=available,uncertainty_available=ready,
            monte_carlo_eligible=ready,convergence=status,illustrative_eligible=available,
            blocking_reasons=BLOCKS+([] if available else [reason])+(
                ['STATISTICS_WITHHELD'] if status=='NOT_CONVERGED' else [])))

    add('tracked_recovered','Selected tracked metal','MAXIMIZE','Sum of final selected Cu, Au and Ag','g',
        ['verified contained mass','incremental efficiencies'],totals['recovered_g'] if totals else None,
        route.boundary,'INCOMPLETE_RECOVERY')
    for m in data['request'].fractions:
        x = data['materials'].get(m)
        add(m+'_efficiency',m+' selected fraction','MAXIMIZE','Selected / incoming metal','fraction',
            [m+' contained',m+' recovered'],x.empirical_efficiency if x else None,route.boundary,'MISSING_METAL')
    add('gross','Historical theoretical metal value','MAXIMIZE','Sum of selected kg times historical EUR/kg',
        'EUR',['complete recovered scope','2023 quotations'],valuation.total if valuation else None,
        route.boundary,'MISSING_VALUATION')
    for name,title,direction,description,field in [
        ('profit','Operating profit','MAXIMIZE','Payable amount less expenses','profit'),
        ('cost','Operating expenditure','MINIMIZE','Sum of disjoint expenses','costs')]:
        add(name,title,direction,description,'EUR',['commercial boundary','complete costs'],
            getattr(financial,field) if financial else None,'Separate hypothetical refined product',
            'NO_COMPLETE_COMMERCIAL_BASIS')
    for name,title,symbol in [('energy','Cumulative energy demand','MJ'),('carbon','Climate impact','kg CO2e'),
                              ('water','Water consumption','L'),('waste','Waste generated','kg')]:
        add(name,title,'MINIMIZE',title+' within selected process',symbol,['matched route inventory','throughput'],
            None,route.boundary,'NO_ROUTE_SPECIFIC_FACTOR')
    return items


def compare(left,right):
    def describe(a):
        return dict(id=a.scenario_id,route=a.route.model_dump(mode='json'),
            feedstock=a.route.feedstock,mass_g=a.request.mass_g,material_scope=a.estimate.materials,
            quotation_set=a.request.price_set if a.valuation else None,
            commercial=a.commercial.model_dump(mode='json') if a.commercial else None,
            cost_coverage=bool(a.finance and a.finance.costs is not None),verified_environmental_coverage=False,
            missing=[o.id for o in a.objectives if not o.point_available],scientific=False,illustrative=True)
    a,b = describe(left),describe(right)
    matrix = {}
    for name in ('tracked_recovered','gross','revenue','profit','cost','processing_cost','energy','carbon','water','waste'):
        reasons = []
        for field in ('feedstock','mass_g','material_scope'):
            if a[field]!=b[field]:
                reasons.append('DIFFERENT_'+field.upper())
        if left.route.boundary!=right.route.boundary or left.route.stages[-1].product!=right.route.stages[-1].product:
            reasons.append('DIFFERENT_PRODUCT_OR_PROCESS_BOUNDARY')
        if name in ('gross','revenue','profit') and (not a['quotation_set'] or a['quotation_set']!=b['quotation_set']):
            reasons.append('PRICE_BASIS')
        if name in ('revenue','profit','cost','processing_cost') and (
                not a['commercial'] or not b['commercial'] or a['commercial']!=b['commercial']):
            reasons.append('NO_COMMON_COMMERCIAL_TERMS')
        if name in ('energy','carbon','water','waste'):
            reasons.append('NO_MATCHED_ROUTE_INVENTORY')
        if not left.tracked_totals_g or not right.tracked_totals_g:
            reasons.append('INCOMPLETE_SCOPE')
        matrix[name] = dict(comparable=not reasons,reasons=reasons)
    return dict(scenarios=[a,b],matrix=matrix)


def contract(a,matrix):
    if not a.route or not a.estimate or not a.objectives:
        raise ValueError('NO_ASSESSMENT')
    values = dict(assessment=a,route_id=a.route.id,material_scope=a.estimate.materials,
        functional_unit=f'{a.request.mass_g} g {a.route.feedstock}',
        constraints=['Preserve physical feed and sample indices','Incremental efficiencies in [0,1]',
                     'Conserve tracked mass','No overlapping costs','Match process and product boundaries',
                     'Unavailable objectives remain null','No free decision variables'],
        missing_objectives=[o.id for o in a.objectives if not o.point_available],
        comparability=matrix,decision_space=DECISION)
    return Contract(**values,contract_hash=key(Contract.model_construct(**values).model_dump(mode='json')))
