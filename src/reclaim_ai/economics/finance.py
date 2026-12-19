"""Point estimates for the pinned teaching scenario. No price input fields."""
from decimal import Decimal as D
from typing import Literal
from pydantic import Field, model_validator
from reclaim_ai.rag.review import Strict, Metal
from reclaim_ai.rag.common import ROOT
from reclaim_ai.recovery.coverage import require
from .evidence import METALS, PRIMARY, Quote, kg, prices

CONFIG = ROOT/'configs/phase_8_2_demo.json'
Category = Literal['collection','transportation','processing','electricity','labour','other',
                   'consumables','residual_handling']
REQUIRED = set(Category.__args__)


class Expense(Strict):
    category: Category
    amount: D | None = Field(ge=0)
    status: Literal['unknown','assumed','explicit_zero','not_applicable','included','measured']
    included_in: Category | None = None
    currency: Literal['EUR','USD']
    unit: Literal['per_kg_PCB','per_period']
    period: str | None = None
    scenario: str
    provenance: Literal['synthetic','independent_measurement','unknown']
    scope: str = Field(min_length=1)

    @model_validator(mode='after')
    def basis(self):
        require((self.unit=='per_period')==bool(self.period),'PERIOD_REQUIRED_FOR_FIXED_COST')
        require((self.status=='included')==(self.included_in is not None),'DUPLICATE_EXPENSE')
        require((self.status in ('assumed','explicit_zero','measured'))==(self.amount is not None),
                'MISSING_OR_DUPLICATED_AMOUNT')
        require(self.status!='explicit_zero' or self.amount==0,'ZERO_MISMATCH')
        require(self.status!='assumed' or self.amount>0,'DECLARE_ZERO_EXPLICITLY')
        require((self.status=='measured')==(self.provenance=='independent_measurement'),'SOURCE_MISMATCH')
        return self


class Commercial(Strict):
    scenario: str
    route: Literal['joint']
    saleable: bool
    boundary: str = Field(min_length=1)
    payable: dict[Metal,D]
    costs: list[Expense]
    period: str | None = None
    throughput_kg_per_period: D | None = Field(default=None,gt=0)

    @model_validator(mode='after')
    def compatible(self):
        require(all(0<=p<=1 for p in self.payable.values()),'INVALID_PAYABLE')
        items = {e.category:e for e in self.costs}
        require(len(items)==len(self.costs),'DUPLICATE_EXPENSE')
        for e in self.costs:
            require(e.scenario==self.scenario and e.currency=='EUR','CURRENCY_OR_SCENARIO_MISMATCH')
            require(e.unit!='per_period' or e.period==self.period,'INCOMPATIBLE_PERIOD')
            if e.included_in:
                parent = items.get(e.included_in)
                require(parent is not None and parent.amount is not None and e.unit==parent.unit,
                        'INVALID_AGGREGATE')
        return self


class Line(Strict):
    mass_g: D
    mass_kg: D
    quote: Quote
    gross: D
    percent_of_subtotal: D | None


class Valuation(Strict):
    classification: Literal['Historical theoretical metal value']='Historical theoretical metal value'
    currency: str
    period: int
    materials: dict[Metal,Line]
    missing: list[Metal]
    subtotal: D | None
    total: D | None


class Finance(Strict):
    status: Literal['ILLUSTRATIVE','UNAVAILABLE']
    reasons: list[str]
    payable_by_metal: dict[Metal,D] = {}
    revenue: D | None = None
    costs: D | None = None
    profit: D | None = None
    margin_percent: D | None = None
    break_even_expenditure: D | None = None
    break_even_processing: D | None = None
    break_even_kg_per_period: D | None = None
    period: str | None = None


def valuation(masses,unit='g',price_set=PRIMARY,scope=METALS):
    quotes = prices(price_set,scope)
    rows = {}
    for m in METALS:
        if m not in quotes or masses.get(m) is None:
            continue
        q = quotes[m]
        mass = kg(masses[m],unit)
        rows[m] = dict(mass_g=mass*1000,mass_kg=mass,quote=q,
                       gross=mass*q.per_kg)
    subtotal = sum(r['gross'] for r in rows.values()) if rows else None
    for r in rows.values():
        r['percent_of_subtotal'] = 100*r['gross']/subtotal if subtotal else None
    missing = [m for m in METALS if m not in rows]
    reference = prices(price_set)['Cu']
    return Valuation(currency=reference.currency,period=reference.period,materials=rows,missing=missing,
                     subtotal=subtotal,total=None if missing else subtotal)


def break_even_throughput(fixed,revenue_rate,variable_rate):
    require(fixed>=0 and variable_rate>=0 and revenue_rate>=0,'NEGATIVE_INPUT')
    return fixed/(revenue_rate-variable_rate) if revenue_rate>variable_rate else None


def financial(v,commercial,feed_kg=D(1)):
    if commercial is None or v.total is None:
        return Finance(status='UNAVAILABLE',reasons=['NO_COMMERCIAL_TERMS' if commercial is None else 'PARTIAL_VALUE'])
    c = Commercial.model_validate_json(commercial.model_dump_json())
    require(v.currency=='EUR' and feed_kg>0,'INCOMPATIBLE_BASIS')
    if not c.saleable or set(c.payable)!=set(METALS):
        return Finance(status='UNAVAILABLE',reasons=['SALEABLE_TERMS_REQUIRED'])
    expected = valuation({m:x.mass_g for m,x in v.materials.items()})
    require(expected==v,'UNTRUSTED_VALUATION')
    values = {m:v.materials[m].gross*c.payable[m] for m in METALS}
    revenue = sum(values.values())
    base = dict(payable_by_metal=values,revenue=revenue,break_even_expenditure=revenue,period=c.period)
    if REQUIRED!={e.category for e in c.costs} or any(e.status=='unknown' for e in c.costs):
        return Finance(**base,status='UNAVAILABLE',reasons=['INCOMPLETE_COSTS'])
    fixed = [e.amount for e in c.costs if e.amount is not None and e.unit=='per_period']
    variable = sum((e.amount for e in c.costs if e.amount is not None and e.unit=='per_kg_PCB'),D(0))
    if fixed:
        base['break_even_kg_per_period'] = break_even_throughput(sum(fixed),revenue/feed_kg,variable)
        if not c.throughput_kg_per_period:
            return Finance(**base,status='UNAVAILABLE',reasons=['MISSING_THROUGHPUT'])
    allocated = sum(fixed)*feed_kg/c.throughput_kg_per_period if fixed else D(0)
    total = variable*feed_kg+allocated
    profit = revenue-total
    processing = next(e for e in c.costs if e.category=='processing')
    ceiling = revenue-total+processing.amount*feed_kg if (
        processing.amount is not None and processing.unit=='per_kg_PCB') else None
    return Finance(**base,status='ILLUSTRATIVE',reasons=[],costs=total,profit=profit,
                   margin_percent=100*profit/revenue if revenue>0 else None,break_even_processing=ceiling)


def control(name,v):
    import json
    data = json.loads(CONFIG.read_bytes())
    items = data['costs']
    processing = next(x for x in items if x['category']=='processing')
    if name=='high':
        processing['amount'] = '60'
    elif name=='missing':
        processing.update(status='unknown',amount=None)
        for x in items:
            if x.get('included_in')=='processing':
                x.update(status='unknown',included_in=None)
    elif name=='currency':
        processing['currency'] = 'USD'
    elif name=='duplicate':
        items.append(items[0])
    elif name=='zero':
        data['payable'] = dict.fromkeys(METALS,'0')
    elif name=='break-even':
        processing['amount'] = str(financial(v,Commercial.model_validate_json(CONFIG.read_bytes())).break_even_processing)
    return Commercial.model_validate_json(json.dumps(data))
