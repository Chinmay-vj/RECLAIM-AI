from pathlib import Path
import sys
from types import SimpleNamespace
from itertools import product
import pytest
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k) for k in ('scripts','src')]
from run_robust_optimization import *
from reclaim_ai.optimization.robust94 import core,release
from reclaim_ai.optimization.uncertainty94.simulation import batches


@pytest.fixture(scope='module')
def r():
    return Review('REVIEW',True)


@pytest.fixture(scope='module')
def b(r):
    return Bank(r,1000,946001)


def test_gate():
    for mode,ack in [('SCIENTIFIC',True),('REVIEW',False)]:
        with pytest.raises((ValueError,PermissionError)):
            Review(mode,ack)


def test_prior(monkeypatch):
    monkeypatch.setattr(core,'PIN','0'*64)
    with pytest.raises(ValueError):
        prior()


@pytest.mark.parametrize('x,a,value',[([-5,-2,7],.5,-4),([3],.01,3),([2,2],1,2),([1,2,3,4],.5,1.5)])
def test_tail(x,a,value):
    assert cvar(x,a)==value
    rng = np.random.default_rng(5)
    for n in (1,17,1000):
        y = rng.normal(size=n)
        assert cvar(y,a)==pytest.approx(cvar(y,a,True),abs=1e-12)


def test_invalid():
    for x,a in [([],1),([np.inf],1),([1],0),([np.nan],.1),([1],1.01)]:
        with pytest.raises(ValueError):
            cvar(x,a)


def test_bounds():
    for n in (1,5,10000):
        assert interval(n,n)==pytest.approx((.05**(1/n),1))
        assert interval(0,n)==pytest.approx((0,1-.05**(1/n)))
    assert interval(1,2)[0]==pytest.approx(1-np.sqrt(.95))


def test_joint():
    rules = [SimpleNamespace(id=k,tolerance=1e-10) for k in 'ab']
    d = dict(G_a=np.array([1e-10,1]),G_b=np.array([1,0]),pass_a=np.array([True,False]),
             pass_b=np.array([False,True]),CV=np.ones(2),feasible=np.zeros(2,bool))
    z = chance(d,rules)
    assert z['p']==0 and z['marginal']['a']['p']==.5
    d['G_a'][1] = np.nan
    with pytest.raises(ValueError):
        chance(d,rules)
    assert chance(dict(CV=np.zeros(2),feasible=np.ones(2,bool)),[])['vacuous']


def test_aggregation(r,b):
    cs = [candidate(r,t,(.5,.5,.1)) for t in TARGETS]
    for (c,s,d),(other,a) in zip(evaluate(r,b,cs,1000),batches(r,b,cs,cb=1,sb=333)):
        assert c==other and np.array_equal(d['feed'],b.raw[:,0])
        assert all(np.array_equal(d[k],a[k]) for k in d)
        assert s['balanced']==pytest.approx(np.cbrt(d['Cu']*d['Ag']*d['Au']).mean())
        assert s['profit_per_kg']==pytest.approx((1000*d['operating_profit']/d['feed']).mean())
        assert s['profit']==pytest.approx(d['operating_profit'].mean())
        assert abs(scalar(r,c,b.raw[37],dict(r.p._k),0)['operating_profit']-d['operating_profit'][37])<1e-10


def test_physical(r,b):
    cache = Cache(r,b,1000)
    ids = cache.add([[0,.5,.5,0]]*2)
    assert ids[0]==ids[1] and len(cache.cache)==1
    assert pid('GOLD',[.5,.5,0])!=pid('GOLD',[.5,.5,1e-16])
    with pytest.raises(ValueError):
        candidate(r,'BALANCED',(.5,.6,0))
    assert signature(r,b)!=signature(r,Bank(r,1000,946009))


def test_selection():
    rows = [dict(profit=p,Au=.9,burden=90,chance=dict(vacuous=False,lo=l,mean=m))
            for p,l,m in [(20,.96,.1),(22,.94,.1),(24,.94,.2),(25,.91,0)]]
    f,cv = fitness(rows,'R8')
    assert np.array_equal(efficient(f,cv),[0]) and np.all(np.diff(cv)>0)
    assert np.array_equal(efficient(*fitness(rows,'R1')),[3])


@pytest.mark.parametrize('dim',[2,3])
def test_oracle(dim):
    f = np.random.default_rng(22).integers(0,4,size=(21,dim))/4
    expected = [i for i,x in enumerate(f) if not any((y<=x).all() and (y<x).any() for y in f)]
    assert set(front(f))==set(expected)
    count = sum(any((x<=np.array(cell)/4).all() for x in f) for cell in product(range(4),repeat=dim))
    assert hypervolume(f,1)==pytest.approx(count/4**dim)


def test_resume(r,b,tmp_path):
    def go(name,stop=None):
        return evolve('R6',19,8,6,Cache(r,b,1000),tmp_path/name,'fixed',stop)
    go('resume',3)
    go('resume')
    go('full')
    assert load(tmp_path/'resume')==load(tmp_path/'full')
    with pytest.raises(ValueError):
        checkpoint(tmp_path/'resume','wrong')
    obj = load(tmp_path/'resume')
    obj['state']['pop'][0][1] += .01
    save(tmp_path/'resume',obj)
    with pytest.raises(ValueError):
        go('resume')


def test_consumer(r):
    c = candidate(r,'GOLD',(.5,.5,.1))
    v = dict(target='GOLD',controls=c.controls,roles=['R8'],record=c.record()['id'])
    h = dict(prior=PIN,candidates={c.label:v})
    assert release.consume(r,h,{'type':'object'})==1
    v['roles'] = []
    with pytest.raises(ValueError):
        release.consume(r,h,{})


def test_readonly(tmp_path,monkeypatch):
    path = tmp_path/'artifact_fingerprints.json'
    save(path,{'a':'abc'})
    before = path.stat().st_mtime_ns
    monkeypatch.setattr(release,'inventory',lambda out:{'a':'abc'})
    release.verify(tmp_path,digest(path))
    assert path.stat().st_mtime_ns==before
    with pytest.raises(ValueError):
        release.verify(tmp_path,'wrong')

