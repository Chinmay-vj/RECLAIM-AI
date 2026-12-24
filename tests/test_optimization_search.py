"""Independent small oracles and Phase 9.3A integration tests. No full campaigns."""
import itertools
from pathlib import Path
import sys
import subprocess
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'),str(ROOT/'src')]
from run_deterministic_optimization import run
from reclaim_ai.optimization.search93.space import (authenticate,problems,grid,sobol,anchors,
    full,distinct,compatible,identity,Spec,Limit,PROFIT,SELECTED,keys,active,PLAN)
from reclaim_ai.optimization.search93.engine import search,improvements,values,archive
from reclaim_ai.optimization.search93.campaign import plans,changes
from reclaim_ai.optimization.search93.pareto import front,hypervolume


@pytest.fixture(scope='module')
def ctx():
    return authenticate('REVIEW',True)[0]


def brute(a):
    return {j for j,x in enumerate(a) if not np.any((a<=x).all(1)&(a<x).any(1))}


@pytest.mark.parametrize('d',[2,3,4])
@pytest.mark.parametrize('seed',[7,19,42,73,101])
def test_front(d,seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(-3,5,(83,d)).astype(float)
    a[:,0] *= -1
    a = np.vstack([a,a[:10]])
    for data in (a,a[::-1],a*([1]*(d-1)+[0]),a/10+.5):
        ref = brute(data)
        assert set(front(data))==ref
        ids = np.concatenate([ix[front(data[ix])] for ix in np.array_split(np.arange(len(data)),7)])
        assert set(ids[front(data[ids])])==ref
        for i in set(range(len(data)))-ref:
            q = data[list(ref)]
            assert ((q<=data[i]).all(1)&(q<data[i]).any(1)).any()


@pytest.mark.parametrize('a,expected',[
    ([[1,2],[1,2],[1,3],[2,1]],{0,1,3}),([[1,1],[1,np.nextafter(1.,2.)]],{0}),
    ([[1,-4]],{0}),([[0,0,0],[0,0,1]],{0}),([[1],[0],[0]],{1,2}),
    (np.empty((0,4)),set()),([[1,1,1,1],[1,1,1,1]],{0,1})])
def test_analytical(a,expected):
    assert set(front(a))==expected


@pytest.mark.parametrize('a',[np.ones((2,5)),np.ones(2),[[np.inf]],[[np.nan]]])
def test_invalid_front(a):
    with pytest.raises(ValueError):
        front(a)


@pytest.mark.parametrize('d',[2,3])
def test_volume(d):
    assert hypervolume(np.empty((0,d)))==0
    assert hypervolume(np.array([[.5]*d]),1)==pytest.approx(.5**d)
    a = np.random.default_rng(91).integers(0,9,(8,d))/10
    total = sum((-1)**(n+1)*np.prod(1.1-np.max(subset,0)) for n in range(1,len(a)+1)
                for subset in itertools.combinations(a,n))
    assert hypervolume(a)==pytest.approx(total,abs=1e-13)
    with pytest.raises(ValueError):
        hypervolume(a,a.max())


@pytest.mark.parametrize('n,expected',[(11,4114),(21,28224),(51,400554),(101,3101104)])
def test_counts(n,expected):
    assert n**2+3*n**3==expected
    x = np.vstack(list(grid(2,n,13)))
    assert len(x)==n*n and np.array_equal(x[[0,-1]],[[0,0],[1,1]])
    assert np.array_equal(x,np.vstack(list(grid(2,n,1024))))
    assert (full(x,'BALANCED')[:,1]==.5).all()
    assert np.isin(keys(anchors(2)),keys(x)).all()


@pytest.mark.parametrize('d',[2,3])
def test_scramble(d):
    a = sobol(d,10,42)
    assert a.shape==(1024,d) and ((0<=a)&(a<=1)).all() and len(np.unique(keys(a)))==1024
    assert np.array_equal(a,sobol(d,12,42)[:1024])
    assert not np.array_equal(a,sobol(d,10,7))
    assert len(anchors(d))==(5 if d==2 else 13)
    for pair in PLAN['matched']:
        budget = pair[str(d)]**d
        assert len(sobol(d,int(np.log2(budget)),137))==budget


@pytest.mark.parametrize('fn',[lambda:list(grid(1,3,32)),lambda:list(grid(2,1,32)),
    lambda:list(grid(3,5,0)),lambda:sobol(4,4,42),lambda:sobol(3,0,1),
    lambda:sobol(2,3,-1),lambda:full(np.zeros((2,2)),'GOLD'),
    lambda:full(np.array([[1,2]]),'BALANCED'),lambda:full(np.array([[1,np.nan]]),'BALANCED'),
    lambda:full(np.zeros((1,3)),'IRON'),lambda:Spec(mode='CUSTOM',objectives=('route_carbon',))])
def test_rejection(fn):
    with pytest.raises(ValueError):
        fn()


@pytest.mark.parametrize('args',[(),('REVIEW',False),('SCIENTIFIC',True)])
def test_auth(args):
    with pytest.raises(PermissionError):
        authenticate(*args)


def test_neutral(ctx):
    g = problems(ctx)
    p = g['GOLD']['E1']
    assert compatible(p,g['BALANCED']['E1'])
    assert not compatible(g['GOLD']['E4'],g['COPPER']['E5'])
    assert not compatible(p,problems(ctx,500.)['GOLD']['E1'])
    with pytest.raises(ValueError):
        problems(ctx,experiments=['E4'],target='SILVER')
    a = np.zeros((4,21))
    a[:,0] = [0,1,2,3]
    a[:,2] = .5
    assert np.array_equal(distinct(a),a[:1])
    a[3,2] = np.nextafter(.5,1.)
    assert len(distinct(a))==2 and identity(p,a[2])!=identity(p,a[3])
    a[1,4] = .1
    with pytest.raises(ValueError):
        distinct(a)


@pytest.mark.parametrize('level',[3,4,7])
def test_against_batch(ctx,level):
    for target,g in problems(ctx).items():
        p = next(iter(g.values()))
        x = np.unique(np.vstack([*grid(len(p.axes),level,57),anchors(len(p.axes))]),axis=0)
        _,b,fs = next(search(g,'grid',[level],None,17,0))
        assert b['valid']==len(x) and b['evaluated']==len(x)
        for e,q in g.items():
            batch = q.evaluate_batch(x)
            allowed = batch.feasible
            assert allowed.sum()==b['experiments'][e]['feasible']
            idx = sorted(brute(batch.F[allowed]))
            assert set(keys(active(fs[e],target)).tolist())==set(keys(x[allowed][idx]).tolist())
            assert set(front(batch.F[allowed]))==set(front(batch.normalized[allowed]))


@pytest.mark.parametrize('limits,status',[
    ({'min_profit_eur':50},'PROVEN_INFEASIBLE'),({'max_expenditure_eur':0},'PROVEN_INFEASIBLE'),
    ({'min_profit_eur':27},'NO_FEASIBLE_IN_SAMPLE'),({'min_au_recovery':.85},'KNOWN_FEASIBLE'),
    ({'max_resource_burden':100,'min_cu_recovery':.9,'min_profit_eur':23},'KNOWN_FEASIBLE'),
    ({'min_profit_eur':23,'min_profit_per_kg':23},'KNOWN_FEASIBLE')])
def test_limits(ctx,limits,status):
    p = ctx.problem(Spec(mode='MAX_PROFIT',limits=tuple(Limit(id=k,threshold=v) for k,v in limits.items())))
    _,b,a = next(search({'case':p},'grid',[3],None,10,0))
    assert b['experiments']['case']['status']==status
    assert bool(len(a['case']))==(status=='KNOWN_FEASIBLE')
    if not len(a['case']):
        assert b['experiments']['case']['min_cv']>0 and not p.reference()['feasibility']['feasible']


def test_improvement(ctx):
    p = problems(ctx)['BALANCED']['E1']
    a = np.zeros((4,21))
    a[:,[16,17,18,4,5,6]] = [p.baseline[n] for n in (PROFIT,'resource_burden','balanced_recovery','Cu','Au','Ag')]
    a[1:,16] += 1
    a[2:,17] -= 1
    a[3,4] -= .001
    masks = improvements(p,a)
    assert masks['A'].tolist()==[False,True,True,True]
    assert masks['C'].tolist()==[False,False,True,True]
    assert masks['E'].tolist()==[False,True,True,False]


def test_resume(ctx,tmp_path):
    g = problems(ctx,experiments=['E8'],target='GOLD')
    jobs = [('sobol',[6,8],42,'native')]
    r = run(g,jobs,tmp_path,47)
    assert r['solutions']==run(g,jobs,tmp_path,47,replay=True)['solutions']
    assert r['solutions']==run(g,jobs,tmp_path,47,resume=True)['solutions']
    with pytest.raises(ValueError):
        run(g,jobs,tmp_path,48,resume=True)
    f = next((tmp_path/'checkpoints').glob('*.npz'))
    f.write_bytes(b'corrupted fixture')
    with pytest.raises(ValueError):
        run(g,jobs,tmp_path,47,resume=True)


def test_prefix_resume(ctx):
    g = problems(ctx)['GOLD']
    one,two = list(search(g,'sobol',[6,9],42,40,1))
    other = next(search(g,'sobol',[9],42,40,1,prior=one[1:]))
    for e in g:
        assert np.array_equal(two[2][e],other[2][e])
    assert two[1]['experiments']==other[1]['experiments']


def test_cli():
    cmd = [sys.executable,'-u',str(ROOT/'scripts/run_deterministic_optimization.py')]
    assert subprocess.run(cmd+['--help'],capture_output=True).returncode==0
    assert subprocess.run(cmd,capture_output=True).returncode!=0


@pytest.mark.parametrize('center',[0.,.5,1.])
def test_grid_optimum(center):
    x = np.vstack(list(grid(2,11,9)))
    cost = (x[:,0]-center)**2
    winners = front(cost[:,None])
    assert len(winners)==11 and (x[winners,0]==center).all()
    assert not np.isin(keys(np.array([[.05,.05]])),keys(np.vstack(list(grid(2,51,40))))).any()


def test_budget_and_stability():
    assert [j[-1] for j in plans()].count('matched')==4
    before = {'E1':{'best':23.},'E9':{'best':None,'hv':1.}}
    after = {'E1':{'best':23.005},'E9':{'best':None,'hv':1.001}}
    delta = changes(before,after)
    assert delta['E1']['stable'] and not delta['E9']['stable']


def test_baseline_arithmetic(ctx):
    p = problems(ctx)['GOLD']['E4']
    s = p.evaluate_candidate([.33,.65,.30])
    m,b = s['metrics'],p.baseline
    assert m['profit_gain_percent']==pytest.approx(100*(m[PROFIT]-b[PROFIT])/abs(b[PROFIT]))
    assert 100*s['changes']['Au']==pytest.approx(100*m['Au']-85)
    assert m['burden_reduction']==pytest.approx(100-m['resource_burden'])
    assert s['changes']['tracked']==pytest.approx(-s['changes']['loss'])


def test_unknown_context_and_physics(ctx,monkeypatch):
    with pytest.raises(ValueError):
        problems(object())
    g = problems(ctx)['GOLD']
    monkeypatch.setattr(g['E1']._model,'numeric',lambda xs:np.zeros((len(xs),14)))
    with pytest.raises(ValueError):
        next(search(g,'grid',[3],None,30,0))


def test_cache_and_alias(ctx):
    g = problems(ctx)
    cache = []
    next(search(g['BALANCED'],'grid',[5],None,8,0,cache))
    _,b,rows = next(search(g['GOLD'],'grid',[5],None,8,0,cache))
    assert b['cache_hits']==25 and b['evaluated']==100 and b['duplicate_decisions']==13
    with pytest.raises(ValueError):
        next(search(problems(ctx,500.)['GOLD'],'grid',[5],None,8,0,cache))
    _,_,fresh = next(search(g['GOLD'],'grid',[5],None,60,0))
    for e in g['GOLD']:
        assert set(keys(rows[e][:,:4]).tolist())==set(keys(fresh[e][:,:4]).tolist())
