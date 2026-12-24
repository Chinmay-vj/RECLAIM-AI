"""Small independent oracles, analytical definitions and interruption fixtures."""
import sys
from pathlib import Path
import subprocess
import pytest
sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('scripts','src')]
from study93b import benchmark, stable, copper, local_points
from reclaim_ai.optimization.evolution93.campaign import *
from reclaim_ai.optimization.evolution93.operators import rank,crowd,tournament,sbx,mutate,bounded
from reclaim_ai.optimization.search93.space import full,Spec


@pytest.fixture(scope='module')
def groups():
    return setup('REVIEW',True)[1]


def oracle(f,cv):
    def beats(i,j):
        if cv[i] or cv[j]:
            return cv[i]<cv[j]
        return all(f[i]<=f[j]) and any(f[i]<f[j])
    remaining = list(range(len(f)))
    result = np.zeros(len(f),int)
    distance = np.zeros(len(f))
    level = 0
    while remaining:
        layer = [i for i in remaining if not any(beats(j,i) for j in remaining)]
        for i in layer:
            remaining.remove(i)
            result[i] = level
        if cv[layer[0]]==0:
            if len(layer)<=2:
                distance[layer] = np.inf
            for col in f.T:
                order = sorted(layer,key=col.__getitem__)
                span = col[order[-1]]-col[order[0]]
                if span>0:
                    distance[order[0]] = distance[order[-1]] = np.inf
                    for a,b,c in zip(order,order[1:],order[2:]):
                        distance[b] += (col[c]-col[a])/span
        level += 1
    return result,distance


@pytest.mark.parametrize('m,kind',[(2,'ties'),(3,'mixed'),(2,'none'),(3,'continuous')])
def test_oracle_survival(m,kind):
    rng = np.random.default_rng(11)
    f = rng.random((36,m))
    if kind=='ties':
        f = np.round(f,1)
        f[2:6] = f[0]
    cv = rng.choice([0.,0.,1.,2.],36) if kind=='mixed' else np.full(36,float(kind=='none'))
    r,c = oracle(f,cv)
    assert np.array_equal(rank(f,cv),r)
    coin = np.random.default_rng(73).random(36)
    expected = sorted(range(36),key=lambda i:(r[i],-c[i],coin[i]))[:18]
    ids,levels,dist = survive(f,cv,18,np.random.default_rng(73),defaultdict(float))
    assert ids.tolist()==expected
    np.testing.assert_array_equal(levels,r[ids])
    np.testing.assert_allclose(dist,c[ids])


def test_crowding_degeneracy():
    assert not len(crowd(np.empty((0,2)),np.array([],int)))
    f = np.column_stack([np.ones(7),[2,1,1,1,2,3,5]])
    np.testing.assert_allclose(crowd(f,np.array([0,1,1,2,2,2,2])),[np.inf]*4+[.5,.75,np.inf])
    assert not crowd(np.ones((8,2)),np.zeros(8,int)).any()


def test_tournament():
    a = np.array([0,1,2,2,3])
    b = np.array([1,0,3,3,1])
    r,c = np.array([0,1,1,1]),np.array([0,99,2,2])
    coin = np.array([False,True,True,False,True])
    expected = [min([i,j] if k else [j,i],key=lambda u:(r[u],-c[u])) for i,j,k in zip(a,b,coin)]
    assert tournament(r,c,a,b,coin).tolist()==expected


def test_variation():
    rng = np.random.default_rng(42)
    x = np.tile([0.,.5,1.,1e-15],(500,1))
    assert np.array_equal(sbx(x,x,rng,1,15),np.vstack([x,x]))
    assert np.array_equal(sbx(x,1-x,rng,0,15),np.vstack([x,1-x]))
    y = sbx(x,1-x,rng,1,15)
    assert np.all((0<=y)&(y<=1)) and np.any((y[:,0]>0)&(y[:,0]<1))
    assert np.array_equal(mutate(y,rng,0,20),y)
    z = mutate(y,rng,1,20)
    assert np.all((0<=z)&(z<=1)) and (z!=y).any()
    with pytest.raises(ValueError):
        bounded(np.array([1.0001]))


class Fixed:
    def __init__(self,*draws):
        self.draws = iter(draws)

    def random(self,shape):
        return np.full(shape,next(self.draws))


def test_scalar_operator_formula():
    a,b = np.array([[.25]]),np.array([[.75]])
    q = (.25*(2-2**-16))**(1/16)
    np.testing.assert_allclose(sbx(a,b,Fixed(.1,.1,.25,.9),.9,15).ravel(),[.5+.25*q,.5-.25*q])
    np.testing.assert_allclose(mutate(a,Fixed(.25,.1),1,20),a-1+(.5+.5*.75**21)**(1/21))


def test_guards(groups,tmp_path):
    for mode,ack in [('SCIENTIFIC',True),('REVIEW',False)]:
        with pytest.raises(PermissionError):
            setup(mode,ack)
    for p,n,g,opts in [(None,8,1,{}),(groups['GOLD']['E10'],3,1,{}),
        (groups['GOLD']['E10'],8,0,{}),(groups['GOLD']['E10'],8,1,dict(pc=1.1)),
        (groups['GOLD']['E10'],8,1,dict(pm=-.1))]:
        with pytest.raises(ValueError):
            evolution(p,'E10',n,g,7,tmp_path/'bad.npz',**opts)
    for x,target in [(np.ones((1,3)),'BALANCED'),(np.array([[0,2]]),'BALANCED'),(np.zeros((1,3)),'X')]:
        with pytest.raises(ValueError):
            full(x,target)
    with pytest.raises(ValueError):
        Spec(mode='CUSTOM',objectives=['carbon'])
    with pytest.raises(ValueError):
        rank(np.array([[np.nan]]),np.zeros(1))
    assert not compatible(groups['GOLD']['E4'],groups['COPPER']['E5'])
    with pytest.raises(ValueError):
        select(groups,'E10','SILVER')


def test_resume(groups,tmp_path):
    p = groups['GOLD']['E10']
    path = tmp_path/'part.npz'
    def run(file,seed=7,**kw):
        return evolution(p,'E10',32,8,seed,file,interval=4,**kw)
    a,x = run(tmp_path/'full.npz')
    run(path,stop=4)
    with pytest.raises(ValueError):
        run(path,replay=True)
    with pytest.raises(ValueError):
        run(path,seed=19,resume=True)
    b,y = run(path,resume=True)
    assert a['rng']==b['rng']
    for left,right in zip(a['history'],b['history']):
        for k in left.keys()-{'elapsed','eta','per_second'}:
            assert left[k]==right[k]
    for k in x:
        np.testing.assert_array_equal(x[k],y[k])
    assert len(y['ids'])==32 and len(y['rows'])==256 and b['history'][-1]['generated']==256
    assert b['history'][-1]['external_hv']>=b['history'][-1]['population_hv']-1e-10
    assert run(path,replay=True)[0]==b
    path.write_bytes(b'broken')
    with pytest.raises(ValueError):
        run(path,resume=True)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        run(path,resume=True)


def test_stream_and_balanced(groups,tmp_path):
    p = groups['BALANCED']['E8']
    a,b = [evolution(p,'E8',16,2,i,tmp_path/f'{i}.npz')[1] for i in [7,19]]
    assert np.all(a['rows'][:,2]==.5) and not np.array_equal(a['rows'],b['rows'])
    assert a['rows'][:16,16].max()<=a['external'][:,16].max()


def test_metrics_and_design():
    assert hypervolume([[.1,.1],[.1,.1]])==pytest.approx(1)
    assert hypervolume([[.1,.1,.1]])==pytest.approx(1)
    assert len(design(3,128,'Grid',0,'E8',1)[0])==16384
    assert len(design(3,128,'Grid25',0,'E8',1)[0])==15625
    assert len(design(3,128,'Grid26',0,'E8',1)[0])==17576
    assert cKDTree([[0,0],[0,1]]).query([[0,0],[1,1]])[0].mean()==.5


def test_refinement(groups,tmp_path):
    assert not stable([.00001]) and not stable([.00011,0]) and stable([.0001,0])
    with np.load(OLD/'search_fronts.npz',allow_pickle=False) as z:
        old = z['E5']
        x = local_points(groups['GOLD']['E10'],z['E10'][:100],np.random.default_rng(1),.1)
    assert np.all((x>=0)&(x<=1))
    result = copper(groups['COPPER']['E5'],old,tmp_path)
    assert result['slack']>=-1e-10 and result['fraction']>=0
    with np.load(tmp_path/'fronts/refined_E5.npz',allow_pickle=False) as z:
        assert len(z['all_rows'])==result['additional']+1 and np.array_equal(z['all_rows'][0],old[0])


def test_benchmarks():
    x = np.zeros((1001,30))
    u = x[:,0] = np.linspace(0,1,len(x))
    np.testing.assert_allclose(benchmark('ZDT1',x)[0][:,1],1-np.sqrt(u))
    np.testing.assert_allclose(benchmark('ZDT2',x)[0][:,1],1-u**2)
    f,_ = benchmark('ZDT3',x)
    assert (np.diff(front(f))>1).sum()==4
    sphere = benchmark('DTLZ2',np.full((4,12),.5))[0]
    np.testing.assert_allclose(np.linalg.norm(sphere,axis=1),1)
    f,cv = benchmark('Band',x[::250,:2])
    assert rank(f,cv).tolist()==[1,0,0,0,1]


def test_portable_cli(tmp_path):
    command = [sys.executable,str(ROOT/'scripts/run_evolutionary_optimization.py'),'--output-dir',str(tmp_path),
        '--json','--population-size','8','--generations','2','--target-metal','GOLD','--experiment','E10']
    assert subprocess.run(command,cwd=tmp_path,capture_output=True).returncode!=0
    data = subprocess.check_output(command+['--operating-mode','REVIEW','--acknowledge-illustrative'],cwd=tmp_path)
    assert json.loads(data)['E10_8_42_GOLD']['summary']['generated']==16


def test_equivalent_constraints(groups):
    from reclaim_ai.optimization.constraints import _residuals
    p = groups['GOLD']['E10']
    a = next(r for r in p.active if r.direction=='upper')
    zero = a.model_copy(update=dict(threshold=0.))
    metric = {a.metric:np.array([0,1e-10,2e-10,1])}
    g,cv = _residuals(metric,[zero,zero],4)
    np.testing.assert_allclose(cv,[0,0,1e-10/a.scale,(1-1e-10)/a.scale],atol=0)
    assert g.shape==(4,2)


def test_source_and_receipt_drift(groups,tmp_path,monkeypatch):
    from reclaim_ai.optimization.evolution93 import engine
    p = groups['BALANCED']['E9']
    path = tmp_path/'check.npz'
    args = (p,'E9',8,2,42,path)
    evolution(*args)
    with monkeypatch.context() as m:
        m.setattr(engine,'PIN','changed')
        with pytest.raises(ValueError):
            evolution(*args,replay=True)
    receipt = path.with_suffix('.json')
    write(receipt,dict(read(receipt),generation=1))
    with pytest.raises(ValueError):
        evolution(*args,resume=True)


def test_physical_failure(groups):
    p = groups['GOLD']['E10']
    with pytest.raises(ArithmeticError):
        p._metrics(np.ones((1,3)),np.full((1,14),np.nan))
    with pytest.raises(ValueError):
        evaluate(None,np.ones((1,3)),0,defaultdict(float))
