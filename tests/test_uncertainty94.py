"""Independent review, physical, financial and numerical safeguards."""
from pathlib import Path
import sys
from collections import defaultdict
import subprocess
import pytest
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k) for k in ('scripts','src')]
from run_uncertainty_simulation import Review, Bank, Store, Candidate, batches, panel, registry, profiles, ROOT, summary
from reclaim_ai.optimization.uncertainty94.registry import check_registry, HIST, read, METALS
from reclaim_ai.optimization.uncertainty94.simulation import _primary, _ratio, _blend, stats, frequency, estimated_mib
from reclaim_ai.optimization.uncertainty94.diagnostics import scalar
from reclaim_ai.optimization.search93.space import problems
from reclaim_ai.optimization.objectives import Limit, Spec
from extend_recovery import bind, generate, demo_model, Settings, digest


@pytest.fixture(scope='module')
def rev():
    return Review('REVIEW',True)


@pytest.fixture(scope='module')
def cs(rev):
    return panel(rev)


@pytest.fixture(scope='module')
def bank(rev):
    return Bank(rev,1024,123)


def result(r,b,c,**kw):
    return next(batches(r,b,[c],**kw))[1]


def test_registry(rev):
    entries = registry(rev)
    check_registry(rev,entries)
    assert sum(v['probabilistic'] for v in entries.values())==7
    for key,patch in [('mass',dict(unit='kg')),('Au',dict(distribution='normal')),
        ('rate',dict(probabilistic=True)),('Cu',dict(provenance='')),('tilt',dict(bounds=[1,0])),
        ('price_Cu',dict(nominal=20))]:
        with pytest.raises(ValueError):
            check_registry(rev,entries|{key:entries[key]|patch})
    with pytest.raises(ValueError):
        check_registry(rev,entries|{'carbon':{}})


def test_historical_prefix(rev):
    b = Bank(rev,10000,801)
    est = rev.p._model.source.estimate
    x,y,_ = generate(est,bind(est,demo_model()),Settings(iterations=10000,seed=801))
    np.testing.assert_array_equal(b.raw[:,:4],np.column_stack([x[k] for k in ('mass',*METALS)]))
    np.testing.assert_array_equal(b.available,np.column_stack([y[m] for m in METALS]))
    assert np.allclose(b.available.sum(1)+b.other,b.raw[:,0])
    assert np.all(b.raw[:,1:4].sum(1)<1)


def test_streams(rev,bank):
    np.testing.assert_array_equal(bank.raw[:128],Bank(rev,128,123).raw)
    assert not np.array_equal(bank.raw,Bank(rev,1024,124).raw)
    with pytest.raises(ValueError):
        Bank(rev,1000,42)
    with pytest.raises(ValueError):
        Bank(rev,1000,123,role='panel')
    with pytest.raises(ValueError):
        bank.raw[0,1] = 2
    bad = bank.raw.copy()
    bad[2,2] = 1
    with pytest.raises(ValueError):
        Bank(rev,1024,123,_saved=bad)


@pytest.mark.parametrize('mass',[100,500,1000,2000])
def test_scaling(rev,mass):
    p = problems(rev.ctx,mass=mass,experiments=['E1'],target='BALANCED')['BALANCED']['E1']
    c = Candidate('test',p,(.5,.5,0.),'fixture')
    b = Bank(rev,200,18,mass)
    d = result(rev,b,c)
    np.testing.assert_allclose(d['expenditure'],b.raw[:,0]*23/1000,rtol=1e-14)
    np.testing.assert_allclose(d['profit_per_kg'],1000*d['operating_profit']/b.raw[:,0])
    assert (b.raw[:,0]>=mass*.99).all() and (b.raw[:,0]<=mass*1.01).all()
    np.testing.assert_allclose(d['tracked']+d['loss']+d['uncharacterized'],b.raw[:,0],rtol=0,atol=1e-10)
    np.testing.assert_array_equal(d['profit_gain'],0)


def test_neutral_targets(rev,bank):
    for t,g in rev.groups.items():
        c = Candidate(t,g['E8'],(.5,.5,0.),'fixture')
        d = result(rev,bank,c)
        for j,m in enumerate(METALS):
            np.testing.assert_array_equal(d[m],bank.raw[:,4+j])
            np.testing.assert_array_equal(d[m+'_secondary'],0)
    with pytest.raises(ValueError):
        Candidate('bad',rev.p,(.5,.6,0.),'invalid')
    np.testing.assert_array_equal(_primary(np.array([0.,1.]),np.array([2.,-2.])),[0.,1.])


def test_deterministic_and_boundaries(rev,cs):
    b = Bank(rev,10,125,disabled=True)
    for c,d in batches(rev,b,list(cs.values())):
        point = c.record()
        for key,value in point['metrics'].items():
            np.testing.assert_allclose(d[key],value,rtol=0,atol=1e-10)
        assert (d['feasible']==point['feasible']).all()
        for m in METALS:
            assert (d[m+'_secondary']<=d[m+'_available']-d[m+'_primary']).all()
    assert not cs['L'].record()['feasible']


def test_finance(rev,bank,cs):
    d = result(rev,bank,cs['I'])
    assert rev.p._prices==(8.29,58251.97,712.51)
    gross = sum(d[m+'_recovered']*price/1000 for m,price in zip(METALS,rev.p._prices))
    np.testing.assert_allclose(gross,d['gross'])
    np.testing.assert_allclose(d['payable'],gross*.95)
    np.testing.assert_allclose(d['operating_profit'],gross*.95-d['expenditure'])
    np.testing.assert_allclose(d['margin_percent'],100*d['operating_profit']/d['payable'])
    assert summary(d)['normalization_gap']!=0
    assert _ratio(np.array([1.]),np.array([0.]))[0]==0
    assert np.ptp(d['resource_burden'])==0
    np.testing.assert_allclose(d['balanced_recovery'],(d['Cu']*d['Au']*d['Ag'])**(1/3))


def test_cost_calculus(rev,bank,cs):
    x = np.linspace(0,1,101)
    for k in [rev.costs['processing']*v['cost_r'] for v in profiles(rev).values()]:
        for w in rev.config['weights']:
            difference = k*(_blend(x,w)-x*x)
            np.testing.assert_allclose(difference,k*w*x*(1-x),atol=2e-15)
            assert difference[0]==difference[-1]==0 and difference.min()>=-1e-15
            assert difference.max()==pytest.approx(k*w/4)
            assert k*_blend(1e-8,w)/1e-8==pytest.approx(k*w,abs=1e-7)
    for w in rev.config['weights']:
        np.testing.assert_array_equal(result(rev,bank,cs['A'],weight=w)['profit_gain'],0)
    for w in (-.1,1.1,np.nan):
        with pytest.raises(ValueError):
            _blend(x,w)


def test_profile_direction(rev,bank,cs):
    c = cs['I']
    a,b = [result(rev,bank,c,profile=name) for name in ['nominal','rate_1.2']]
    for m in METALS:
        assert (a[m]<b[m]).all()
    np.testing.assert_array_equal(a['feed'],b['feed'])
    assert profiles(rev)['nominal']==dict(rev.p._k)
    with pytest.raises(ValueError):
        result(rev,bank,c,profile='rate_-1')


def test_constraints(rev,bank,cs):
    d = result(rev,bank,cs['I'])
    masks = [v for k,v in d.items() if k.startswith('pass_')]
    assert len(masks)==4
    np.testing.assert_array_equal(d['feasible'],np.logical_and.reduce(masks))
    np.testing.assert_array_equal(d['feasible'],d['CV']==0)
    assert d['physical_valid'].all() and not d['feasible'].all()
    p = rev.ctx.problem(Spec(mode='MAX_PROFIT',limits=tuple(Limit(id=k,threshold=23)
              for k in ['max_expenditure_eur','max_expenditure_per_kg'])))
    a = result(rev,bank,Candidate('mixed',p,(.5,.5,0.),'fixture'))
    assert a['pass_max_expenditure_per_kg'].all() and not a['pass_max_expenditure_eur'].all()
    np.testing.assert_allclose(a['CV'],np.maximum(0,a['expenditure']-23-1e-10)/23)


def test_scalar(rev,bank,cs):
    for label in 'AGHIL':
        c = cs[label]
        d = result(rev,bank,c,weight=.75,profile='adverse')
        for j in (0,177,1023):
            expected = scalar(rev,c,bank.raw[j],profiles(rev)['adverse'],.75)
            assert max(abs(float(d[k][j])-v) for k,v in expected.items())<=1e-10


def test_partition_and_identity(rev,bank,cs):
    group = [cs[k] for k in 'ACDFI']
    def run(items,cb,sb):
        return {c.label:d for c,d in batches(rev,bank,items,cb=cb,sb=sb)}
    a,b = run(group,1,119),run(group[::-1],3,256)
    for key in a:
        for metric,v in a[key].items():
            np.testing.assert_array_equal(v,b[key][metric])
    np.testing.assert_array_equal(a['D']['operating_profit'],a['F']['operating_profit'])
    assert estimated_mib(64,8192,200000)>1024


def test_statistics():
    x = stats([0.,1.,2.,3.,4.])
    assert (x['mean'],x['variance'],x['p10'],x['p97.5'])==pytest.approx((2,2.5,.4,3.9))
    assert stats(np.ones(10))['mcse']==0
    assert frequency(np.zeros(100,bool))['upper95']==pytest.approx(1-.05**.01)
    with pytest.raises(ValueError):
        stats([np.nan,1])


def test_resume(rev,cs,tmp_path):
    store = Store(rev,tmp_path)
    b = store.bank('demo',300,171,'demo')
    def calc(c,b):
        return summary(result(rev,b,c)),{}
    x = store.stage('first',b.meta,lambda:calc(cs['C'],b))
    resumed = Store(rev,tmp_path,resume=True)
    loaded = resumed.bank('demo',300,171,'demo')
    assert resumed.stage('first',loaded.meta,lambda:pytest.fail('repeated work'))==x
    y = resumed.stage('second',loaded.meta,lambda:calc(cs['I'],loaded))
    assert y==calc(cs['I'],b)[0] and x==calc(cs['C'],b)[0]
    replay = Store(rev,tmp_path,replay=True)
    assert replay.stage('second',loaded.meta,None)==y
    with pytest.raises(ValueError):
        replay.stage('missing',loaded.meta,None)
    with pytest.raises(ValueError):
        resumed.bank('demo',300,172,'demo')
    with pytest.raises(ValueError):
        resumed.stage('second',dict(b.meta,n=10),None)
    (tmp_path/'scenarios/demo.npz').write_bytes(b'bad')
    with pytest.raises(ValueError):
        replay.bank('demo',300,171,'demo')


def test_authorization(tmp_path):
    for mode,ack in [('SCIENTIFIC',True),('REVIEW',False)]:
        with pytest.raises(ValueError):
            Review(mode,ack)
    with pytest.raises(ValueError):
        Store(None,tmp_path,replay=True)
    with pytest.raises(ValueError):
        Bank(None,10,5)
    cli = [sys.executable,'-u',str(ROOT/'scripts/run_uncertainty_simulation.py'),'--output-dir',str(tmp_path),
           '--candidate','D','--iterations','60','--json']
    assert subprocess.run(cli+['--replay'],cwd=tmp_path,capture_output=True).returncode!=0
    data = subprocess.check_output(cli+['--operating-mode','REVIEW','--acknowledge-illustrative'],cwd=tmp_path)
    assert b'"scientific_eligible": false' in data

