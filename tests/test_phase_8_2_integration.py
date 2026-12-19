"""Small offline Phase 8.2 tests. Full replay runs only during acceptance."""
from decimal import Decimal as D
from pathlib import Path
import sys
import json
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_economic_analysis import analyse, source, Handoff, REVIEW, Settings, replay_outputs
from reclaim_ai.economics.evidence import (
    catalog, prices, compatible, quote, intensity, kg, environmental, benchmark, METALS)
from reclaim_ai.economics.finance import (
    valuation, financial, control, Commercial, break_even_throughput, CONFIG)
from reclaim_ai.economics.simulation import compute, validate_moments, diagnose, risk, diagnostics

MASSES = dict(Cu='153.9',Au='.82195',Ag='.1296')


def test_inventory():
    data,_ = catalog()
    assert data['verification']['counts']['complete']['records']==168
    assert len(data['economic'])==9 and len(data['environment'])==8
    assert sum(x['eligible'] and x['complete'] for x in data['sets'].values())==1
    assert all(r['exact_date'] is None and r['source_locator']['page'] for r in data['economic'])


def test_immutable():
    with pytest.raises(ValueError):
        prices()['Cu'].per_kg = D(1)
    external = catalog()[0]
    external['economic'][-1]['per_kg'] = '0'
    assert prices()['Ag'].per_kg==D('712.51')


@pytest.mark.parametrize('field,value',[('currency','USD'),('period',2024),('source_id','new'),
                                        ('basis','different'),('verification','source_located')])
def test_no_mixing(field,value):
    q = prices()
    assert not compatible([q['Cu'],q['Au'].model_copy(update={field:value})])


def test_original_units():
    q = [quote(r) for r in catalog()[0]['economic']]
    assert any(x.per_kg==D('4.216')/D('.45359237') for x in q)
    assert any(x.per_kg==D('28.37')/D('.0311034768') for x in q)
    with pytest.raises(ValueError):
        prices('2024-USD')


@pytest.mark.parametrize('v,u',[(1000,'g'),(1000000,'mg'),(1,'kg')])
def test_kg(v,u):
    assert kg(v,u)==1


@pytest.mark.parametrize('v,u',[(-1,'g'),('NaN','kg'),(1,'kWh')])
def test_bad_mass(v,u):
    with pytest.raises(ValueError):
        kg(v,u)


def test_point():
    v = valuation(MASSES)
    assert [v.materials[m].gross for m in METALS]==list(map(D,['1.275831','47.8802067415','.092341296']))
    assert v.total==D('49.2483790375')
    assert v.materials['Au'].quote.material=='Au'
    assert financial(v,None).profit is None
    f = financial(v,control('profit',v))
    assert f.revenue==D('46.785960085625') and f.costs==23 and f.profit==D('23.785960085625')
    assert f.break_even_processing==D('35.785960085625') and f.break_even_expenditure==f.revenue
    assert f.margin_percent==100*f.profit/f.revenue


def test_partial():
    r = analyse('partial',**REVIEW)[0]
    assert r.valuation.total is None and r.valuation.missing==['Ag'] and r.financial.profit is None
    assert valuation({}).subtotal is None


@pytest.mark.parametrize('name,expected',[('high','-24.214039914375'),('zero','-23'),('break-even','0')])
def test_profit(name,expected):
    r = analyse(name,**REVIEW)[0]
    assert r.financial.profit==D(expected)
    if name=='zero':
        assert r.financial.margin_percent is None


def test_unknown():
    r = analyse('missing',**REVIEW)[0]
    assert r.financial.profit is None and r.financial.costs is None and r.financial.revenue>0


@pytest.mark.parametrize('name',['currency','duplicate'])
def test_conflicts(name):
    assert analyse(name,**REVIEW)[0]['status']=='BLOCKED'


def test_saleability():
    v = valuation(MASSES)
    c = control('profit',v).model_copy(update={'saleable':False})
    assert financial(v,c).revenue is None
    assert source()['deterministic']['boundary']['product_type']=='unknown'


@pytest.mark.parametrize('p',['-0.1','1.01','NaN'])
def test_payable(p):
    data = json.loads(CONFIG.read_bytes())
    data['payable']['Cu'] = p
    with pytest.raises(ValueError):
        Commercial.model_validate_json(json.dumps(data))


def test_throughput():
    assert break_even_throughput(D(100),D(15),D(10))==20
    assert break_even_throughput(D(100),D(10),D(10)) is None
    data = json.loads(CONFIG.read_bytes())
    data.update(period='month',throughput_kg_per_period='10')
    data['costs'][0].update(unit='per_period',period='year')
    with pytest.raises(ValueError):
        Commercial.model_validate_json(json.dumps(data))
    data['costs'][0]['period'] = 'month'
    f = financial(valuation(MASSES),Commercial.model_validate_json(json.dumps(data)))
    assert f.costs==D('21.65') and f.break_even_kg_per_period==D('1.50')/(f.revenue-D('21.50'))


@pytest.mark.parametrize('metric,value,unit,expected',[
    ('electricity',1,'kWh','3.6'),('greenhouse_gas',1000,'g CO2e','1'),
    ('water_consumption',1,'m3','1000'),('waste_generated',20,'g','.02')])
def test_dimensions(metric,value,unit,expected):
    assert intensity(metric,value,unit,1)==D(expected)


def test_environment():
    rows,indicators = environmental()
    active = [i for i in indicators if i.benchmark_eligible]
    assert len(active)==2 and not any(i.route_eligible for i in indicators)
    energy,carbon = active
    assert energy.value_per_kg==D('1.6587') and energy.value_per_kg/D('3.6')==D('.46075')
    assert carbon.value_per_kg==D('.0999')
    assert benchmark(carbon,2,boundary=carbon.boundary,basis=carbon.basis)==D('.1998')
    with pytest.raises(ValueError):
        benchmark(energy,1,boundary='custom',basis=energy.basis)
    assert any('CONSUMPTION_OR_WITHDRAWAL_UNSPECIFIED' in r['reasons'] for r in rows)
    assert sum(i.metric=='waste_generated' and not i.benchmark_eligible for i in indicators)==2


@pytest.mark.parametrize('metric,unit',[('greenhouse_gas','kg'),('electricity','L'),('waste_generated','kg CO2e')])
def test_bad_units(metric,unit):
    with pytest.raises(ValueError):
        intensity(metric,1,unit,1)


def test_guards():
    assert analyse('profit')[0]['status']=='BLOCKED'
    assert analyse('profit',operating_mode='REVIEW')[0]['status']=='BLOCKED'
    assert analyse('profit',historical_price_set='manual',**REVIEW)[0]['status']=='BLOCKED'
    assert analyse('joint',iterations=200000,**REVIEW)[0]['status']=='BLOCKED'


def test_tamper(tmp_path):
    forged = source()
    forged['scientific_approved'] = True
    p = tmp_path/'forged.json'
    p.write_text(json.dumps(forged))
    with pytest.raises(ValueError):
        source(p)
    r = analyse('profit',**REVIEW)[0]
    assert Handoff.model_validate_json(r.model_dump_json())==r
    with pytest.raises(ValueError):
        Handoff.model_validate_json(json.dumps(r.model_dump(mode='json') | dict(scientific_approved=True)))
    with pytest.raises(ValueError):
        replay_outputs(r.model_dump_json(),['Cu_unrecovered'],**REVIEW)


def test_joint_controls():
    n = 512
    x = {'mass':np.linspace(990,1010,n)}
    recovered = {m:x['mass']*float(v)/1000 for m,v in MASSES.items()}
    selected = [i for i in environmental()[1] if i.benchmark_eligible]
    c = control('profit',valuation(MASSES))
    values,env = compute(x,recovered,c,selected,{})
    np.testing.assert_allclose(values['cost'],23*x['mass']/1000)
    checks = validate_moments(x,recovered,values,env,selected)
    assert checks['revenue_cost_covariance']>0 and checks['profit']['passed']
    stats,decisions,ranks,_ = diagnostics(x,recovered,values,env,selected,Settings(iterations=n),{})
    assert decisions['gross']['status']=='INSUFFICIENT_SAMPLES'
    assert ranks['profit'][0]['rho']==pytest.approx(1)
    assert stats['gross']['n']==n
    with pytest.raises(ValueError):
        compute(x,recovered | {'Ag':np.zeros(n-1)},c,selected,{})


def test_risk():
    r = risk(np.array([-2.,0.,3.,-4.]))
    assert r['expected_loss']==1.5 and r['conditional_mean_loss']==3
    assert r['probabilities']['nonnegative']['probability']==.5
    r = risk(np.ones(100))
    assert r['conditional_mean_loss'] is None and r['probabilities']['negative']['upper95']>0


def test_crossing():
    x = np.linspace(-1,1,1000)
    assert diagnose(x,Settings(iterations=1000))['scale']>0
