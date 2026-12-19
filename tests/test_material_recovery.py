"""Phase 8.1 focused offline controls."""
from decimal import Decimal as D
from pathlib import Path
import json
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_material_recovery import demo, execute, reference, Settings, ROOT, Route
from reclaim_ai.recovery.engine import point, compare, replay, validate, recover
from reclaim_ai.recovery.schemas import Efficiency, Result
from reclaim_ai.recovery.eligibility import audit, classify, literature_reason
from reclaim_ai.estimation import Mass

REVIEW = dict(operating_mode='REVIEW',acknowledge_illustrative=True)


def run(name,**kwargs):
    return execute(name,settings=Settings(iterations=256),**REVIEW,**kwargs)[0]


def test_snapshot():
    a = audit()
    assert (a['screened'],a['recovery'],a['studies'],a['conditional'])==(80,4,1,0)
    rows = a['records']
    assert {r['measured_value'] for r in rows if r['category']=='E'}=={'56.1','64.5','75.3','80.5'}
    assert [sum(r['category']==c for r in rows) for c in 'HI']==[5,39]
    assert any(r['category']=='H' and r['measured_value']=='26.124' for r in rows)
    assert sum(r['reason']=='NONQUANTIFIED' for r in rows)==9


@pytest.mark.parametrize('metric,category',[('mass_yield','F'),('concentrate_grade','E'),
    ('separation_efficiency','D'),('extraction_efficiency','C'),('stage_recovery','B'),('final_recovery','A')])
def test_quantity(metric,category):
    assert classify(audit()['records'][0] | dict(metric=metric))[0]==category


def test_superseded():
    changes = json.loads((ROOT/'reports/phase_6_4_1/evidence_change_log.json').read_bytes())['records']
    for c in changes:
        if c['old_id']!=c['new_id']:
            assert 'SUPERSEDED' in literature_reason(c['old_id'])


@pytest.mark.parametrize('name,code',[('grade','GRADE_NOT_RECOVERY'),('unknown','MISSING_EFFICIENCY'),
                                     ('literature','NO_APPLICABLE_RECOVERY_EVIDENCE')])
def test_exclusion(name,code):
    r = run(name)
    assert code in r.blocking_reasons and not r.scope and r.materials['Cu'].contained_g==171


def test_single():
    r = run('single')
    assert [r.materials[m].recovered_g for m in ('Cu','Au','Ag')]==list(map(D,['153.9','.82195','.1296']))
    assert r.totals_g['recovered_g']==D('154.85155')
    assert r.totals_g['unrecovered_g']==D('17.27745')
    assert r.source.estimate.balance.uncharacterized_g==D('827.871')


def test_chain():
    r = run('multi')
    assert r.boundary.product_type=='refined_material' and r.boundary.purity is None
    for m,v in zip(('Cu','Au','Ag'),('146.46492','.81042336','.127277568')):
        x = r.materials[m]
        assert x.recovered_g==D(v) and sum(f.loss_g for f in x.flows)+D(v)==x.contained_g
        assert all(f.output_g==g.input_g for f,g in zip(x.flows,x.flows[1:]))
    assert not compare(r,run('single'))['comparable']


@pytest.mark.parametrize('name,rate',[('complete',1),('zero',0)])
def test_extreme(name,rate):
    for x in run(name).materials.values():
        assert x.recovered_g==rate*x.contained_g and x.unrecovered_g==(1-rate)*x.contained_g


def test_zero_input():
    assert point('Cu',D(0),demo('single'),[]).empirical_efficiency is None
    with pytest.raises(ValueError):
        point('Cu',D(-1),demo('single'),[])


def test_partial():
    r = run('partial')
    assert r.scope==['Cu'] and r.materials['Au'].contained_g is None and r.totals_g is None
    assert r.materials['Cu'].recovered_g==D('.0261')


def test_missing_one():
    route = demo('single')
    del route.stages[0].efficiencies['Ag']
    r = run('single',route=route)
    assert set(r.scope)=={'Cu','Au'} and r.totals_g is None


@pytest.mark.parametrize('value,unit',[(1,'kg'),(1000,'g'),(1000000,'mg')])
def test_mass(value,unit):
    mass = Mass(value=value,unit=unit,basis='whole_board',source='test',provenance='hypothetical')
    assert mass.grams()==1000


@pytest.mark.parametrize('value,unit',[(90,'fraction'),(-1,'percent'),(101,'percent'),('NaN','fraction'),
                                       ('Infinity','percent'),(.9,''),(True,'percent')])
def test_bad_rate(value,unit):
    with pytest.raises(ValueError):
        Efficiency(value=value,unit=unit,basis='incoming_stage_metal',provenance='synthetic')


def test_units():
    e = demo('single').stages[0].efficiencies['Cu']
    assert e.fraction==Efficiency(**(e.model_dump() | dict(unit='fraction',value='.9'))).fraction


@pytest.mark.parametrize('field,value',[('id','mechanical'),('incoming','feed'),('selected','feed'),
                                       ('selected','concentrate'),('product','residual_material')])
def test_chain_errors(field,value):
    data = demo('multi').model_dump()
    data['stages'][1][field] = value
    with pytest.raises(ValueError):
        Route(**data)


def test_order():
    data = demo('multi').model_dump()
    data['stages'].reverse()
    with pytest.raises(ValueError):
        Route(**data)


@pytest.mark.parametrize('field,value',[('basis','cumulative'),('provenance','approved'),('evidence_id','fake')])
def test_trust(field,value):
    data = demo('single').model_dump()
    data['stages'][0]['efficiencies']['Cu'][field] = value
    with pytest.raises(ValueError):
        Route(**data)


def test_modes():
    assert not execute('single')[0].scope
    assert not execute('joint',operating_mode='REVIEW')[0].scope
    assert not recover(reference(),demo('partial'),**REVIEW)[0].scope


def test_roundtrip():
    r = run('joint')
    assert Result.model_validate_json(r.model_dump_json())==r
    for k,v in [('scientific_approved',True),('scope',[]),('scenario_id','forged')]:
        with pytest.raises(ValueError):
            Result.model_validate_json(json.dumps(r.model_dump(mode='json') | {k:v}))
    with pytest.raises(ValueError):
        replay(r.model_dump_json(),reference())


def test_alignment():
    from reclaim_ai.recovery.engine import propagate
    from types import SimpleNamespace
    fake = SimpleNamespace(output=SimpleNamespace(configuration=Settings(iterations=4)),joint={'Cu':np.ones(3)})
    with pytest.raises(ValueError,match='MISALIGNED'):
        propagate(fake,demo('single'),['Cu'],{})


@pytest.mark.parametrize('x',[-1,np.nan,np.inf])
def test_physics(x):
    with pytest.raises(ValueError):
        validate(np.ones(2),np.array([x,1]),np.zeros(2),1.)


def test_fixed():
    r,a,_ = execute('fixed',settings=Settings(iterations=256),**REVIEW)
    for m in r.scope:
        np.testing.assert_array_equal(a[m+'_recovered'],a[m+'_contained']*float(r.materials[m].model_efficiency))
    assert r.convergence['Cu_recovered']['status']=='INSUFFICIENT_SAMPLES' and not r.review_ready


def test_sampling():
    r,a,_ = execute('joint',settings=Settings(iterations=512),**REVIEW)
    assert r.joint_hash==execute('joint',settings=Settings(iterations=512),**REVIEW)[0].joint_hash
    assert r.source.joint_hash==execute('fixed',settings=Settings(iterations=512),**REVIEW)[0].source.joint_hash
    np.testing.assert_allclose(a['tracked_recovered'],sum(a[m+'_recovered'] for m in r.scope))
    assert abs(a['Cu_recovered'].mean()-153.9)<5*r.statistics['Cu_recovered']['mean_mcse']
    assert not np.array_equal(a['Cu_efficiency']-.9,a['Au_efficiency']-.85)
    assert run('efficiency').statistics['Au_contained']['sd']==0


def test_shared_physical_draw():
    from reclaim_ai.estimation.monte_carlo import simulate
    from run_material_recovery import demo_model
    settings = Settings(iterations=256)
    source = simulate(reference(),demo_model(),settings=settings,**REVIEW)
    r,a,_ = execute('joint',settings=settings,**REVIEW)
    for m in r.scope:
        np.testing.assert_array_equal(a[m+'_contained'],source.inputs['mass']*source.inputs[m])
    assert r.source.fingerprint==source.output.fingerprint


def test_uncertain_moments():
    from validate_phase_8_1 import analytical
    runs = {n:execute(n,settings=Settings(iterations=1000),**REVIEW)
            for n in ('fixed','multi','joint','efficiency')}
    assert analytical(runs)['joint']['Au']['sample_variance']['passed']


def test_source_tamper():
    source = run('joint').source.model_dump(mode='json')
    source['estimate']['groups'][0]['package_hash'] = 'forged'
    with pytest.raises(ValueError):
        execute('joint',simulation_package=json.dumps(source),**REVIEW)


def test_route_approval():
    with pytest.raises(ValueError):
        Route(**(demo('single').model_dump() | {'scientific_approved':True}))


def test_different_seeds():
    def sample(seed):
        return execute('joint',settings=Settings(iterations=250,seed=seed),**REVIEW)[1]
    assert not np.array_equal(sample(42)['Cu_efficiency'],sample(43)['Cu_efficiency'])
