"""Authoritative Decimal states and a separately checked float64 batch kernel."""
from decimal import Decimal as D, localcontext
from functools import lru_cache
from types import MappingProxyType
import numpy as np
from .baseline import authorize, registry, load_point, METALS, TARGETS, require
from .schemas import Decision, State, Change, Comparison

HALF = D('.5')
EPS = D('1e-12')


def decision(i=.5, p=.5, r=0, target='BALANCED', mass=1000):
    return Decision(processing_intensity=i,target_metal_priority=p,
                    reprocessing_effort=r,target_metal=target,mass_g=mass)


def shift(base, z):
    if base in (0,1):
        return base
    return base/(base+(1-base)*(-z).exp())


def change(old, new, points=False):
    delta = None if old is None or new is None else new-old
    return Change(absolute=delta, relative_percent=(
        100*delta/old if delta is not None and old>EPS else None),
        percentage_points=100*delta if points and delta is not None else None)


def differences(a,b):
    out = {}
    for key in State.model_fields:
        if key=='decision':
            continue
        x,y = getattr(a,key),getattr(b,key)
        if isinstance(x,dict):
            for m in x:
                out[key+'.'+m] = change(x[m],y[m],key in ('recovery','primary'))
        else:
            out[key] = change(x,y)
    return out


def validate(s,prices,pay):
    for m in METALS:
        c,y,u = s.contained_g[m],s.recovered_g[m],s.unrecovered_g[m]
        require(0<=s.primary[m]<=s.recovery[m]<=1 and 0<=y<=c and u>=0
                and abs(y+u-c)<=EPS and abs(y-c*s.recovery[m])<=EPS and
                0<=s.additional_g[m]<=c*(1-s.primary[m])+EPS and
                abs(y-c*s.primary[m]-s.additional_g[m])<=EPS,'Metal balance '+m)
    total = sum(s.contained_g.values())
    require(sum(s.recovered_g.values())==s.total_recovered_g and
            sum(s.unrecovered_g.values())==s.total_unrecovered_g and
            abs(s.total_recovered_g+s.total_unrecovered_g-total)<=EPS and
            s.uncharacterized_g>=0 and total+s.uncharacterized_g==D(str(s.decision.mass_g)),
            'Feed balance')
    gross = {m:s.recovered_g[m]/1000*prices[m] for m in METALS}
    require(min(s.costs_eur.values())>=0 and sum(s.costs_eur.values())==s.expenditure_eur
            and abs(sum(gross.values())-s.gross_eur)<=EPS
            and abs(sum(gross[m]*pay[m] for m in METALS)-s.payable_eur)<=EPS
            and s.profit_eur==s.payable_eur-s.expenditure_eur and s.resource_index>=0
            and s.margin_percent==(100*s.profit_eur/s.payable_eur if s.payable_eur else None),
            'Economic or resource identity')


def checked(x):
    return Decision.model_validate(x.model_dump() if isinstance(x,Decision) else x)


class Model:
    def __init__(self, operating_mode='SCIENTIFIC', acknowledge_illustrative=False):
        authorize(operating_mode,acknowledge_illustrative)
        self._registry = registry()
        a,digest,self.load_seconds = load_point()
        self.source = a
        self._base = {m:a.materials[m].model_efficiency for m in METALS}
        self._mass = {m:a.materials[m].contained_g for m in METALS}
        self._prices = {m:a.valuation.materials[m].quote.per_kg for m in METALS}
        self._pay = dict(a.commercial.payable)
        self._cost = {e.category:e.amount for e in a.commercial.costs if e.amount is not None}
        self._origin = dict(handoff_sha256=digest,point=a.assessment_id,
                            boundary=a.commercial.boundary,prices='2023 EUR/kg metal',
                            config='phase_9_1_demo.json 9.1.0',
                            **{m:a.valuation.materials[m].quote.evidence_id for m in METALS})
        self._k = MappingProxyType({n:D(str(c.value)) for n,c in self._registry.coefficients.items()})
        b = self.reference()
        require(b.recovery==self._base and b.resource_index==100 and
                b.gross_eur==a.valuation.total and b.payable_eur==a.finance.revenue and
                b.expenditure_eur==a.finance.costs and b.profit_eur==a.finance.profit and
                abs(b.margin_percent-a.finance.margin_percent)<=EPS and
                all(b.recovered_g[m]==a.materials[m].recovered_g and
                    b.unrecovered_g[m]==a.materials[m].unrecovered_g for m in METALS),
                'Reference drift')

    def _state(self,x,k):
        i,p,r,g = map(lambda v:D(str(v)),(x.processing_intensity,x.target_metal_priority,
                                         x.reprocessing_effort,x.mass_g))
        t = p-HALF
        kg = g/1000
        secondary = 1-(-k['rate']*r).exp()
        primary,eta,c,y,u,extra = {},{},{},{},{},{}
        for m in METALS:
            sign = 1 if m==TARGETS.get(x.target_metal) else -k['coupling']
            z = k['strength']*(i-HALF)+sign*k['tilt']*t
            primary[m] = shift(self._base[m],z)
            eta[m] = primary[m]+(1-primary[m])*secondary
            c[m] = self._mass[m]*kg
            extra[m] = c[m]*(1-primary[m])*secondary
            y[m] = c[m]*eta[m]
            u[m] = c[m]-y[m]
        costs = {n:v*kg for n,v in self._cost.items()}
        costs['processing'] *= 1+k['cost_i']*(i*i-HALF**2)+k['cost_p']*t*t+k['cost_r']*r*r
        gross = {m:y[m]*self._prices[m]/1000 for m in METALS}
        revenue = sum(gross[m]*self._pay[m] for m in METALS)
        profit = revenue-sum(costs.values())
        burden = 100*(1+k['burden_i']*(i-HALF)+k['burden_p']*abs(t)+k['burden_r']*r)
        s = State(decision=x,primary=primary,recovery=eta,contained_g=c,additional_g=extra,
                  recovered_g=y,unrecovered_g=u,total_recovered_g=sum(y.values()),
                  total_unrecovered_g=sum(u.values()),uncharacterized_g=g-sum(c.values()),
                  costs_eur=costs,gross_eur=sum(gross.values()),payable_eur=revenue,
                  expenditure_eur=sum(costs.values()),profit_eur=profit,
                  margin_percent=100*profit/revenue if revenue else None,resource_index=burden)
        validate(s,self._prices,self._pay)
        return s

    @lru_cache(maxsize=64)
    def _reference(self,mass,target):
        with localcontext() as ctx:
            ctx.prec = 40
            return self._state(decision(target=target,mass=mass),self._k)

    def reference(self,mass=1000,target='BALANCED'):
        x = decision(target=target,mass=mass)
        return self._reference(x.mass_g,target).model_copy(deep=True)

    def evaluate(self,x,*,group=None,factor=1):
        x = checked(x)
        k = dict(self._k)
        if group is not None or factor!=1:
            require(group in {c.group for c in self._registry.coefficients.values()} and
                    type(factor) in (float,int) and factor in (.8,.9,1,1.1,1.2),'Invalid perturbation')
            for n,c in self._registry.coefficients.items():
                if c.group==group:
                    k[n] *= D(str(factor))
                    require(D(str(c.range[0]))<=k[n]<=D(str(c.range[1])),'Outside range')
        with localcontext() as ctx:
            ctx.prec = 40
            a = self.reference(x.mass_g,x.target_metal)
            b = self._state(x,k)
            return Comparison(version='barmo-review-9.1',classification='ILLUSTRATIVE_SYNTHETIC_RESPONSE',
                scientific_eligible=False,physical_valid=True,mathematical_valid=True,
                reference=a,candidate=b,changes=differences(a,b),assumptions=k,provenance=self._origin)

    def batch(self,rows):
        """Full ordered comparisons. Cross-check the fast numerical columns before release."""
        rows = [checked(x) for x in rows]
        if not rows:
            return []
        results = [self.evaluate(x) for x in rows]
        np.testing.assert_allclose(self.numeric(rows),[columns(a.candidate) for a in results],
                                   rtol=0,atol=1e-10)
        return results

    def numeric(self,rows):
        """Nominal float64 diagnostics only. See COLUMNS for column order."""
        rows = [checked(x) for x in rows]
        if not rows:
            return np.empty((0,len(COLUMNS)))
        k = {n:float(v) for n,v in self._k.items()}
        i,p,r,g = np.array([[x.processing_intensity,x.target_metal_priority,
                             x.reprocessing_effort,x.mass_g] for x in rows]).T
        t = p-.5
        signs = np.array([[1 if TARGETS.get(x.target_metal)==m else -k['coupling']
                           for m in METALS] for x in rows])
        base,mass,price,pay = [np.array([float(d[m]) for m in METALS])
                               for d in (self._base,self._mass,self._prices,self._pay)]
        z = k['strength']*(i[:,None]-.5)+signs*k['tilt']*t[:,None]
        primary = base/(base+(1-base)*np.exp(-z))
        eta = primary+(1-primary)*(-np.expm1(-k['rate']*r[:,None]))
        contained = mass*g[:,None]/1000
        y = eta*contained
        value = y*price/1000
        expense = (float(sum(self._cost.values()))+float(self._cost['processing'])*(
            k['cost_i']*(i*i-.25)+k['cost_p']*t*t+k['cost_r']*r*r))*g/1000
        burden = 100*(1+k['burden_i']*(i-.5)+k['burden_p']*abs(t)+k['burden_r']*r)
        revenue = value@pay
        result = np.column_stack((eta,y,contained-y,value.sum(axis=1),revenue,expense,
                                  revenue-expense,burden))
        require(np.isfinite(result).all() and (result[:,:9]>=0).all() and (eta<=1).all()
                and (expense>=0).all() and (burden>=0).all(),'Invalid numeric batch')
        return result


FIELDS = ('gross_eur','payable_eur','expenditure_eur','profit_eur','resource_index')
COLUMNS = [f+'.'+m for f in ('recovery','recovered_g','unrecovered_g') for m in METALS]+list(FIELDS)


def columns(s):
    return [float(getattr(s,f)[m]) for f in ('recovery','recovered_g','unrecovered_g')
            for m in METALS]+[float(getattr(s,f)) for f in FIELDS]
