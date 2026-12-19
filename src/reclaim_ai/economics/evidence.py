"""Only the frozen corrected corpus can supply prices or environmental factors."""
from decimal import Decimal as D
from functools import lru_cache
from time import perf_counter
from typing import Literal
import json

from reclaim_ai.estimation.eligibility import UNITS, decimal
from reclaim_ai.rag.review import Strict, Metal
from reclaim_ai.recovery.coverage import inventory, require

METALS = ('Cu','Au','Ag')
PRIMARY = 'arduino-2023-EUR'
UNITS_PER_KG = {'EUR/kg':D(1),'USD/troy_oz':D('0.0311034768'),'US cents/lb':D('0.45359237')}


def kg(value,unit):
    require(unit in ('kg','g','mg') and decimal(value)>=0,'INVALID_MASS')
    return decimal(value)*D(UNITS[unit])/1000


class Quote(Strict):
    evidence_id: str
    source_id: str
    period: int
    currency: str
    product: Literal['quoted metal equivalent']='quoted metal equivalent'
    material: Metal
    per_kg: D
    original: str
    unit: str
    basis: str
    verification: str


def quote(r):
    unit = r['original_unit']
    require(r['metric'] in ('commodity_price','metal_market_quotation') and unit in UNITS_PER_KG,
            'UNSUPPORTED_PRICE_BASIS')
    value = D(r['measured_value'].replace(',',''))/(100 if unit=='US cents/lb' else 1)
    require(value==D(r['normalized_value']) and value>0 and
            r['currency']==('EUR' if unit=='EUR/kg' else 'USD'),'PRICE_NORMALIZATION')
    return Quote(evidence_id=r['evidence_id'],source_id=r['source_id'],period=r['reference_year'],
                 material=r['material'],currency=r['currency'],per_kg=value/UNITS_PER_KG[unit],
                 original=r['measured_value'],unit=unit,basis=r['price_basis'],verification=r['verification_status'])


def compatible(quotes):
    return bool(quotes) and len({(q.source_id,q.period,q.currency,q.product,q.basis) for q in quotes})==1 and (
        len({q.material for q in quotes})==len(quotes) and all(q.verification=='source_checked' for q in quotes))


@lru_cache(maxsize=1)
def _catalog():
    start = perf_counter()
    audit = inventory()
    loaded = perf_counter()
    records = audit['economic_evidence_inventory']
    groups = {}
    for r in records:
        q = quote(r)
        name = (PRIMARY if r['doi']=='10.3390/pr11071911' and q.period==2023 and q.currency=='EUR'
                else f'{q.material}-{q.period}-{q.currency}')
        groups.setdefault(name,[]).append(q)
        r.update(exact_date=None,product=q.product,classification='historical_commodity_quotation',
                 per_kg=str(q.per_kg),set_id=name,eligible=q.verification=='source_checked',
                 reasons=[] if q.verification=='source_checked' else ['SOURCE_LOCATED_ONLY','SEPARATE_SOURCE'])
    require(compatible(groups[PRIMARY]) and {q.material for q in groups[PRIMARY]}==set(METALS),
            'INCOMPATIBLE_PRICE_SET')
    sets = {name:dict(eligible=compatible(items),complete={q.material for q in items}==set(METALS),
                      quotes=[q.model_dump(mode='json') for q in items])
            for name,items in groups.items()}
    # Cache immutable serialization and immutable typed quotations only.
    return (json.dumps(dict(economic=records,sets=sets,environment=audit['environmental_evidence_inventory'],
                            verification=audit['complete_corpus_verification'])),
            tuple(groups[PRIMARY]),dict(trusted_inventory=loaded-start,economic_audit=perf_counter()-loaded))


def catalog():
    data,_,times = _catalog()
    return json.loads(data),times.copy()


def prices(name=PRIMARY,scope=METALS):
    require(name==PRIMARY,'NO_COMPATIBLE_HISTORICAL_SET')
    require(set(scope)<=set(METALS) and len(scope)==len(set(scope)),'INVALID_MATERIAL_SCOPE')
    return {q.material:q for q in _catalog()[1] if q.material in scope}


DIMENSIONS = {
    'electricity':('energy','MJ'), 'thermal_energy':('energy','MJ'),
    'cumulative_energy_demand':('energy','MJ'), 'primary_energy':('energy','MJ'),
    'global_warming_potential':('climate','kg CO2e'), 'greenhouse_gas':('climate','kg CO2e'),
    'water_input':('volume','L'), 'water_consumption':('volume','L'),
    'water_withdrawal':('volume','L'), 'waste_generated':('mass','kg')}
FACTORS = {'MJ':('energy','1'),'kWh':('energy','3.6'),'kg CO2e':('climate','1'),
           'g CO2e':('climate','0.001'),'L':('volume','1'),'m3':('volume','1000'),
           'kg':('mass','1'),'g':('mass','0.001')}


class Indicator(Strict):
    metric: str
    evidence_id: str
    value_per_kg: D
    unit: str
    basis: Literal['processed PCB','original PCB','intermediate','recovered metal']
    boundary: str
    benchmark_eligible: bool
    route_eligible: Literal[False]=False
    reasons: list[str]


def intensity(metric,value,unit,denominator_kg):
    require(metric in DIMENSIONS and unit in FACTORS and DIMENSIONS[metric][0]==FACTORS[unit][0],
            'DIMENSION_MISMATCH')
    require(decimal(denominator_kg)>0 and decimal(value)>=0,'INVALID_INTENSITY')
    return decimal(value)*D(FACTORS[unit][1])/decimal(denominator_kg)


def environmental():
    rows = catalog()[0]['environment']
    indicators = []
    for r in rows:
        metric = r['metric']
        tonne = r['functional_unit']=='ton of PCBs processed'
        require(tonne or r['functional_unit']=='1 kg waste PCB treated','UNSUPPORTED_FEED_BASIS')
        unit = r['original_unit'].removesuffix('/ton of PCBs processed')
        value = intensity(metric,r['measured_value'],unit,1000 if tonne else 1)
        eligible = tonne and r['verification_status']=='source_checked'
        reasons = ['NO_MATCH_TO_CUSTOM_RECOVERY_ROUTE']
        if not eligible:
            reasons.append('SOURCE_LOCATED_ONLY')
        if metric=='water_input':
            reasons.append('CONSUMPTION_OR_WITHDRAWAL_UNSPECIFIED')
        r.update(time_basis=None,uncertainty='unknown',upstream_inclusions=None,downstream_inclusions=None,
                 energy_source=r['experimental_conditions'].get('electricity_mix'),reasons=reasons)
        indicators.append(Indicator(metric=metric,evidence_id=r['evidence_id'],value_per_kg=value,
            unit=DIMENSIONS[metric][1],basis='processed PCB' if tonne else 'original PCB',
            boundary=r['boundary'],benchmark_eligible=eligible,reasons=reasons))
    return rows,indicators


def benchmark(indicator,throughput_kg,*,boundary,basis):
    require(indicator.benchmark_eligible and boundary==indicator.boundary and basis==indicator.basis,
            'INCOMPATIBLE_ENVIRONMENTAL_BOUNDARY')
    return kg(throughput_kg,'kg')*indicator.value_per_kg
