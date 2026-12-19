"""Point fixtures and saved acceptance receipts only. Never regenerate 200k in pytest."""
from decimal import Decimal as D
from pathlib import Path
import json
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from reclaim_ai.assessment import Request, Assessment, Contract, assess, evaluate, replay
from reclaim_ai.assessment.joint import verify_rows
from reclaim_ai.assessment.objectives import compare, contract, DECISION, REDUNDANCY
from reclaim_ai.economics.finance import financial, Commercial, CONFIG, control
from reclaim_ai.economics.evidence import prices
from reclaim_ai.recovery.engine import point
from reclaim_ai.rag.common import read_json
from reclaim_ai.rag.common import key
from run_integrated_assessment import request
from validate_phase_8_3 import integrity, linear, controls

DOUT = ROOT/'reports/phase_8_3'


def example(name='point'):
    return assess(request(name,'REVIEW',True))


def test_secure_default():
    assert assess().classification=='BLOCKED'
    a = assess(request('complete','REVIEW'))
    assert not a.materials and a.finance is None and 'ILLUSTRATIVE_ACKNOWLEDGEMENT_REQUIRED' in a.blocks


@pytest.mark.parametrize('change',[dict(mass_g=-1),dict(mass_g=True),dict(seed=43),dict(iterations=125000),
    dict(mass_unit='kg'),dict(physical_id='capacitor'),dict(route='fake'),dict(price_set='manual'),
    dict(provenance='claimed'),dict(scientific_approved=True),dict(requested=['financial','financial']),
    dict(fractions=['Ag','Ag']),dict(scenario_id='forged')])
def test_invalid_request(change):
    with pytest.raises(ValueError):
        Request(**change)


def test_conditional():
    a = assess(request('benchmark','REVIEW'))
    assert a.classification=='CONDITIONAL' and not a.materials and len(a.study_benchmarks)==2
    assert a.route_impacts is None and not a.scientific_approved


def test_trace():
    a = example()
    assert a.estimate.balance.basis_mass_g==1000 and a.estimate.balance.uncharacterized_g==D('827.871')
    assert a.provenance['nodes']['estimate']==a.estimate.result_fingerprint
    assert a.classification=='ILLUSTRATIVE' and not a.scientific_approved
    assert controls(a)['passed']
    assert Assessment.model_validate_json(a.model_dump_json())==a


@pytest.mark.parametrize('field',['scenario_id','assessment_id','scientific_approved','provenance'])
def test_forgery(field):
    data = example().model_dump(mode='json')
    data[field] = True if field=='scientific_approved' else {} if field=='provenance' else 'fake'
    with pytest.raises(ValueError):
        Assessment.model_validate_json(json.dumps(data))


def test_missing_uncertainty():
    a = assess(Request(operating_mode='REVIEW',acknowledge_illustrative=True,requested=['uncertainty']))
    assert 'MISSING_UNCERTAINTY' in a.blocks and not a.statistics


def test_partial():
    a = example('partial')
    assert a.classification=='PARTIAL' and a.materials['Au'].contained_g is None
    assert a.materials['Cu'].recovered_g==D('.0261') and a.tracked_totals_g is None
    assert a.valuation.total is None
    assert example('unknown').valuation.subtotal is None
    assert example('missing-price').valuation.total is None
    assert example('missing-cost').finance.profit is None


def test_chain():
    a = example('multi')
    assert a.finance is None and a.commercial is None
    assert a.materials['Cu'].recovered_g==D('146.46492')
    for m in a.materials.values():
        assert len(m.flows)==3 and sum(f.loss_g for f in m.flows)+m.recovered_g==m.contained_g
        assert all(x.output_g==y.input_g for x,y in zip(m.flows,m.flows[1:]))


def test_scale():
    rows = linear()
    assert rows[2000]['cost']==2*rows[1000]['cost']==46
    assert rows[100]['margin']==rows[2000]['margin']


def test_fixed_period():
    data = json.loads(CONFIG.read_bytes())
    data.update(period='month',throughput_kg_per_period='1')
    data['costs'][0].update(unit='per_period',period='month')
    a = financial(example().valuation,Commercial.model_validate_json(json.dumps(data)))
    data['throughput_kg_per_period']='2'
    v = assess(request('point','REVIEW',True).model_copy(update={'mass_g':2000})).valuation
    b = financial(v,Commercial.model_validate_json(json.dumps(data)),D(2))
    assert b.costs==a.costs*2-D('1.50') and b.margin_percent!=a.margin_percent


def test_monotone():
    a = example()
    higher = a.route.model_copy(deep=True)
    old = higher.stages[0].efficiencies['Cu']
    higher.stages[0].efficiencies['Cu'] = old.model_copy(update={'value':D(95),'triangular_fraction':None})
    assert point('Cu',D(171),higher,[]).recovered_g>a.materials['Cu'].recovered_g
    assert example('point').finance.profit>financial(a.valuation,
        control('high',a.valuation)).profit
    c = a.commercial.model_copy(deep=True)
    c.payable['Au'] = D(1)
    assert financial(a.valuation,c).revenue>a.finance.revenue


def test_isolation():
    a,b = example(),example('historical')
    assert a.valuation==b.valuation and not b.study_benchmarks
    assert a.materials==example('missing-price').materials and a.valuation.total>a.finance.revenue
    fixture = prices()['Au'].model_copy(update={'per_kg':D(1)})
    assert fixture!=prices()['Au'] and a.materials['Cu']==b.materials['Cu']
    assert a.route.stages[-1].product=='unknown' and a.route_impacts is None


def test_aligned():
    x = dict(mass=np.ones(4),Cu=np.arange(4.))
    with pytest.raises(ValueError,match='SAMPLE_ALIGNMENT'):
        verify_rows(x,{'Cu':x['Cu'][::-1]}, {},{})


def test_registry():
    a = example()
    rows = {o.id:o for o in a.objectives}
    assert len(rows)==len(a.objectives)==11
    assert rows['gross'].direction=='MAXIMIZE' and rows['cost'].direction=='MINIMIZE'
    assert rows['energy'].value is None and not rows['energy'].point_available
    assert not any(o.optimization_eligible for o in a.objectives)
    assert 'energy' in REDUNDANCY and 'mass_fraction' in REDUNDANCY


def test_problem():
    a = example()
    m = compare(a,example('multi'))
    assert not any(v['comparable'] for v in m['matrix'].values())
    c = contract(a,m)
    assert not c.variables and not DECISION['decision_space_ready'] and not DECISION['nsga_ii_justified']
    assert Contract.model_validate_json(c.model_dump_json())==c
    with pytest.raises(ValueError):
        evaluate(a.request,{'Cu_efficiency':1})
    assert evaluate(a.request,{})==a


def test_preserved():
    assert integrity()['phase82_matched']==87


def test_saved_prefixes():
    new = read_json(DOUT/'joint_replay_validation.json')
    old = read_json(ROOT/'reports/phase_8_1_1/joint_replay_verification.json')
    for name in ('contained','recovery'):
        assert new['hashes'][name]['10000']==old['hashes'][name]['prior']
        assert new['hashes'][name]['100000']==old['hashes'][name]['extended']
    assert new['historical_economic_prefix']==read_json(ROOT/'reports/phase_8_2/phase_8_3_handoff.json')['replay']['output_hash']
    assert new['configuration']['iterations']==200000


@pytest.mark.parametrize('field',['physical','scenario','sample','length'])
def test_changed_identity_even_with_new_digest(field):
    data = read_json(DOUT/'integrated_assessment_results.json')
    if field=='physical':
        data['request']['physical_id'] = 'capacitor'
    elif field=='scenario':
        data['scenario_id'] = 'unrelated'
    elif field=='sample':
        data['replay']['sample_identity'] = 'other'
    else:
        data['statistics']['profit']['n'] = 100000
    data.pop('assessment_id')
    data['assessment_id'] = key(data)
    with pytest.raises(ValueError):
        Assessment.model_validate_json(json.dumps(data))


def test_final_contract():
    c = Contract.model_validate_json((DOUT/'phase_9_handoff.json').read_bytes())
    a = c.assessment
    assert all(v['n']==200000 for v in a.statistics.values())
    assert a.risk['n']==200000 and a.statistics['cost']['mean']==pytest.approx(23,rel=.001)
    assert all(a.convergence[k]=='CONVERGED' for k in a.statistics)
    with pytest.raises(ValueError):
        replay(a.model_dump_json(),['profit'])
    history = read_json(DOUT/'extended_convergence_analysis.json')['recovery']
    assert list(history)==['10000','25000','50000','100000','200000']
    for k in ('Cu_unrecovered','tracked_unrecovered'):
        assert history['100000'][k]['status']=='NOT_CONVERGED'
        final = history['200000'][k]
        assert [p['n'] for p in final['last_two']]==[100000,200000]
        assert (k in a.statistics)==all(all(p['checks'].values()) for p in final['last_two'])
