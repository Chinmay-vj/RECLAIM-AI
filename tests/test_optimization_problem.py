"""Independent objective, limit, isolation and adapter checks."""
from pathlib import Path
import itertools
import json
import sys
import subprocess
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'),str(ROOT/'src')]
from run_optimization_objectives import DEMOS, LIMITS, demo
from reclaim_ai.optimization.objectives import (Spec, Limit, PROFIT, BURDEN, SELECTED,
                                                BALANCE, _normalize)
from reclaim_ai.optimization.problem import Context, PhysicalError, verify_checkpoint
from reclaim_ai.optimization import decision


@pytest.fixture(scope='module')
def ctx():
    return Context('REVIEW',True)


def problem(ctx,target='BALANCED',mass=1000,**limits):
    return ctx.problem(Spec(mode='RESOURCE_EFFICIENT_PROFIT',target=target,mass_g=mass,
        limits=tuple(Limit(id=k,threshold=v) for k,v in limits.items())))


def test_identity(ctx):
    p = problem(ctx)
    a = p.reference()
    s = a['metrics']
    gross = (153.9*8.29+.82195*58251.97+.1296*712.51)/1000
    assert s['gross']==pytest.approx(gross)
    assert s['payable']==pytest.approx(gross*.95)
    assert s[PROFIT]==pytest.approx(gross*.95-23)
    assert s[BURDEN]==100 and s['expenditure']==23
    assert a['comparison']['provenance']['prices']=='2023 EUR/kg metal'
    assert a['F']==[-s[PROFIT],100] and a['changes'][BURDEN]==0
    assert a['normalized']==pytest.approx([(33.1695380295-s[PROFIT])/67.2695380295,.25])


@pytest.mark.parametrize('mass',[100,500,1000,2000])
def test_scaling(ctx,mass):
    p = problem(ctx,mass=mass)
    s = p.baseline
    assert s['profit_per_kg']==pytest.approx(23.785960085625)
    assert s[PROFIT]==pytest.approx(23.785960085625*mass/1000)
    assert s['expenditure_per_kg']==pytest.approx(23)
    assert p.reference()['normalized']==pytest.approx(problem(ctx).reference()['normalized'])


@pytest.mark.parametrize('values',[(0,0,0),(1,1,1),(.5,.5,.5),(1,0,.2),(.001,1,.5),(.9,.85,.8)])
def test_means(ctx,values):
    p = problem(ctx)
    for triple in itertools.permutations(values):
        gm,mean,worst = p.recovery_means(triple)
        assert gm==pytest.approx(np.prod(values)**(1/3))
        assert mean==pytest.approx(sum(values)/3)
        assert worst==min(values) and mean+1e-15>=gm>=worst-1e-15


@pytest.mark.parametrize('values',[(0,0),(-1,1,1),(1,None,1),(1,True,1),(1,np.nan,1),(1,np.inf,1)])
def test_bad_means(ctx,values):
    with pytest.raises(ValueError):
        problem(ctx).recovery_means(values)


@pytest.mark.parametrize('key',LIMITS)
def test_limits(ctx,key):
    p = problem(ctx,'GOLD')
    rule = next(r for r in p.rules if r.id==key)
    value = p.baseline[rule.metric]
    q = problem(ctx,'GOLD',**{key:value})
    assert q.reference()['feasibility']['feasible']
    assert q.evaluate_batch([q.center]).CV[0]==0
    row = [.7,.8,.2]
    result = q.evaluate_candidate(row)
    detail = result['feasibility']['constraints'][key]
    expected = (result['metrics'][rule.metric]-value)*(1 if key.startswith('max') else -1)
    assert detail['signed']==pytest.approx(expected)
    assert detail['raw']==max(0,expected)
    assert detail['normalized']==pytest.approx(max(0,expected-rule.tolerance)/rule.scale)
    batch = q.evaluate_batch([row])
    assert batch.G[0,0]==pytest.approx(expected,abs=1e-10)
    assert batch.CV[0]==pytest.approx(detail['normalized'],abs=1e-10)
    assert batch.feasible[0]==detail['feasible']


def test_status(ctx):
    assert problem(ctx,max_processing_intensity=0,max_reprocessing_effort=0,min_au_recovery=.85).proofs
    assert problem(ctx).evaluate_batch([[0,0]]).G.shape==(1,0)
    q = problem(ctx,max_expenditure_eur=0)
    assert q.assess_sample([[0,0]])['status']=='PROVEN_INFEASIBLE'
    q = problem(ctx,min_profit_eur=24)
    assert not q.reference()['feasibility']['feasible']
    assert q.assess_sample([[.5,0]])['status']=='NO_FEASIBLE_IN_SAMPLE'
    assert q.assess_sample([[.7,.2]])['status']=='KNOWN_FEASIBLE'
    assert problem(ctx,min_profit_eur=0).reference()['feasibility']['active']==1


def test_tolerance(ctx):
    a = problem(ctx,max_expenditure_eur=23-5e-11).reference()['feasibility']
    assert a['constraints']['max_expenditure_eur']['raw']>0 and a['aggregate']==0
    assert not problem(ctx,max_expenditure_eur=23-2e-10).reference()['feasibility']['feasible']


def test_alias(ctx):
    a = problem(ctx,'GOLD',500,max_expenditure_eur=10,min_au_recovery=.95,max_resource_burden=90)
    b = problem(ctx,'GOLD',500,max_expenditure_eur=10,max_expenditure_per_kg=21,
                min_au_recovery=.95,min_selected_recovery=.95,max_resource_burden=90,min_burden_reduction=10)
    s = b.reference()['feasibility']
    assert s['violated']==6 and not any(s[n] for n in ('economic','resource','recovery'))
    assert s['aggregate']==a.reference()['feasibility']['aggregate']


@pytest.mark.parametrize('key,value',[('min_cu_recovery',1),('min_profit_eur',100),('max_resource_burden',-1),
                                      ('min_tracked_g',172.129),('max_loss_g',0)])
def test_proof(ctx,key,value):
    assert problem(ctx,**{key:value}).proofs


@pytest.mark.parametrize('kw',[dict(min_cu_recovery=1.1),dict(max_co2=3),dict(min_selected_recovery=.2),
                               dict(min_profit_eur=True),dict(min_profit_eur=np.inf)])
def test_limits_rejected(ctx,kw):
    with pytest.raises(ValueError):
        problem(ctx,**kw)


@pytest.mark.parametrize('demo_name',DEMOS)
def test_demo(ctx,demo_name):
    row = demo(ctx,demo_name)
    assert row['feasibility']['physical_valid'] and row['metadata']['scientific_eligible'] is False
    assert json.loads(json.dumps(row,allow_nan=False))['F']==row['F']
    if demo_name in ('gold','copper','silver'):
        assert row['original']==[row['metrics'][row['metadata']['selected_metal']]]
    if demo_name=='balanced':
        assert row['original']==[row['metrics'][BALANCE]]


@pytest.mark.parametrize('kw',[dict(mode='CUSTOM'),dict(mode='CUSTOM',objectives=()),
    dict(mode='CUSTOM',objectives=(PROFIT,PROFIT)),dict(mode='CUSTOM',objectives=('route_carbon',)),
    dict(mode='CUSTOM',objectives=('expected_operating_profit',)),dict(mode='CUSTOM',objectives=('gross',)),
    dict(mode='TARGET_METAL_RECOVERY'),dict(mode='BALANCED_RECOVERY',target='GOLD'),
    dict(mode='MAX_PROFIT',target='IRON'),dict(mode='CUSTOM',objectives=(SELECTED,))])
def test_invalid_spec(kw):
    with pytest.raises(ValueError):
        Spec(**kw)


def test_batch(ctx):
    p = ctx.problem(Spec(mode='CUSTOM',target='SILVER',objectives=(BURDEN,SELECTED,BALANCE,PROFIT),
                         limits=(Limit(id='min_profit_eur',threshold=24),)))
    x = [[0,0,0],[1,1,1],[.5,.5,0],[.6,.2,.5]]
    a,b = p.evaluate_batch(x),p.evaluate_batch(x[::-1],chunk=1)
    for k in ('original','F','normalized','CV','G','feasible'):
        np.testing.assert_allclose(getattr(a,k),getattr(b,k)[::-1],atol=1e-10,rtol=0)
    assert a.F.shape==(4,4) and a.G.shape==(4,1)
    assert p.evaluate_batch(np.empty((0,3))).F.shape==(0,4)
    for j,row in enumerate(x):
        s = p.evaluate_candidate(row)
        for k in ('original','F','normalized'):
            np.testing.assert_allclose(getattr(a,k)[j],s[k],atol=1e-10,rtol=0)
    assert p.id==ctx.problem(Spec.model_validate_json(p.spec.model_dump_json())).id
    assert a.F[0,0]==a.original[0,0] and np.array_equal(a.F[:,1:],-a.original[:,1:])


@pytest.mark.parametrize('x',[[1,0],[[1,1,1]],[[True,0]],[[np.nan,0]],[[1,np.inf]],[[1.2,.2]],[[None,0]],[]])
def test_matrix(ctx,x):
    with pytest.raises(ValueError):
        problem(ctx).evaluate_batch(x)


def test_integrity(ctx,monkeypatch,tmp_path):
    assert verify_checkpoint()==67
    p = problem(ctx)
    for bad in (decision(mass=500),decision(target='GOLD')):
        with pytest.raises(ValueError):
            p.evaluate_candidate(bad)
    with pytest.raises(AttributeError):
        p.spec = None
    from reclaim_ai.optimization import problem as module
    bad = tmp_path/'manifest'
    bad.write_text('{}')
    monkeypatch.setattr(module,'MANIFEST',bad)
    with pytest.raises(ValueError,match='drift'):
        Context('REVIEW',True)
    monkeypatch.setattr(p._model,'numeric',lambda rows:np.zeros((1,14)))
    with pytest.raises(PhysicalError):
        p.evaluate_batch([[.5,0]])
    monkeypatch.setattr(p._model,'numeric',lambda rows:np.full((1,14),np.nan))
    with pytest.raises(ArithmeticError):
        p.evaluate_batch([[.5,0]])


@pytest.mark.parametrize('args',[(),('SCIENTIFIC',True),('REVIEW',),('REVIEW',1)])
def test_guard(args):
    with pytest.raises(PermissionError):
        Context(*args).problem(Spec(mode='MAX_PROFIT')).evaluate_batch([[0,0]])


def test_normalization():
    a = np.array([-4.,0,0,3])
    np.testing.assert_allclose(_normalize(a,-2,2,True),[1.5,.5,.5,-.25])
    assert (_normalize(np.zeros(3),0,0,False)==0).all()
    with pytest.raises(ValueError):
        _normalize(a,0,0,True)


def test_cli(monkeypatch):
    monkeypatch.delenv('RECLAIM_EVIDENCE_DB',raising=False)
    args = [sys.executable,str(ROOT/'scripts/run_optimization_objectives.py')]
    assert subprocess.run(args+['--help'],capture_output=True).returncode==0
    result = subprocess.run(args+['--operating-mode','REVIEW','--acknowledge-illustrative'],capture_output=True)
    assert result.returncode!=0 and b'RECLAIM_EVIDENCE_DB' in result.stderr
