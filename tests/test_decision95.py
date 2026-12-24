import sys
import math
from pathlib import Path
from dataclasses import replace
import pytest
sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k) for k in ('scripts','src')]
from validate_phase_9_5 import *
from reclaim_ai.optimization.decision95 import evidence
from reclaim_ai.optimization.decision95.topsis import normalize
from reclaim_ai.optimization.decision95.sensitivity import rank_rows


@pytest.fixture(scope='module')
def engine():
    return Engine('REVIEW',True)


Q = Request('REVIEW',True)


def test_authorization(engine):
    with pytest.raises(ValueError):
        Engine()
    with pytest.raises(ValueError):
        engine.decide(Request())
    with pytest.raises(ValueError):
        Engine('REVIEW',False)


def test_dependency_pin(monkeypatch):
    monkeypatch.setattr(evidence,'PIN','0'*64)
    with pytest.raises(ValueError):
        Engine('REVIEW',True)


def test_eligibility(engine):
    assert len({v['id'] for v in engine.rows.values()})==19
    for s,ids in engine.p['scopes'].items():
        z = engine.decide(replace(Q,scope=s))
        if ids:
            assert set(ids)==set(z.mathematics['ids'])
        else:
            assert z.status=='NO_ELIGIBLE_ALTERNATIVE' and not z.preferred and not z.alternatives
    assert engine.p['scopes']['family_0.9']==['B','R1','HR','P90']
    assert engine.decide(replace(Q,scope='unknown')).status=='INSUFFICIENT_EVIDENCE'


def test_reference():
    x = [[3,4],[4,3]]
    z = solve(x,['a','b'],[1,1],(1,-1))
    assert np.allclose(z['normalized'],[[.6,.8],[.8,.6]])
    assert np.allclose(z['scores'],[0,1])
    assert np.allclose(z['positive'],[.4,.3])
    assert np.allclose(z['positive_components'].sum(1),z['d_positive']**2)
    assert dominance(x,(1,-1),z['scores'])==1


def test_negative_and_minmax():
    x = [[-4,6],[-2,4],[0,2]]
    for kind in ('minmax','vector'):
        z = solve(x,list('abc'),[2,1],(1,-1),kind)
        assert np.allclose(z['scores'],[0,.5,1])
        assert np.allclose(z['scores'],scalar(x,[2,1],(1,-1),kind))
    assert np.allclose(normalize(x,(1,-1),'minmax')[0],[[0,0],[.5,.5],[1,1]])


def test_permutations(engine):
    x = matrix(engine.p,'unrestricted')
    ids = engine.p['scopes']['unrestricted']
    w = np.array([2,7,1,3])
    z = solve(x,ids,w)
    assert np.allclose(solve(x[::-1],ids[::-1],w)['scores'][::-1],z['scores'])
    assert np.allclose(solve(x[:,::-1],ids,w[::-1],SIGN[::-1])['scores'],z['scores'])
    assert np.allclose(solve(x*[1e-200,3,7,1e150],ids,w*9)['scores'],z['scores'])


def test_ties():
    z = solve([[0,0],[1,1],[1,1]],list('abc'),[1,1],(1,1))
    assert z['preferred']==['b','c'] and z['groups'][1]['rank']==3
    r,n = rank_rows(np.array([[.7,.7+1e-14,.6]]))
    assert list(r[0])==[1,1,3] and list(n[0])==[2,2,1]


def test_no_information():
    assert solve([],[],[1],(1,))['status']=='NO_ELIGIBLE_ALTERNATIVE'
    z = solve([[1]],['a'],[1],(1,))
    assert z['status']=='SINGLE_ELIGIBLE_ALTERNATIVE' and z['scores'] is None
    for x in [[[0,1],[0,1]],[[0,1],[0,2]]]:
        assert solve(x,['a','b'],[1,0],(1,1))['status']=='NO_DISCRIMINATING_CRITERIA'
    z = solve([[1,0],[2,0]],list('ab'),[2,3],(1,1))
    assert list(z['weights'])==[1,0]
    for method in ('entropy','critic'):
        assert data_weights([[1,1],[1,1]],(1,1),method)['weights'] is None


def test_missing_duplicate():
    for val in [None,np.inf,np.nan]:
        assert solve([[val],[1]],list('ab'),[1],(1,))['status']=='INSUFFICIENT_EVIDENCE'
    assert solve([[1],[2]],['a','a'],[1],(1,))['status']=='INSUFFICIENT_EVIDENCE'


def test_weights(engine):
    for raw in [(-1,1,1,1),(0,0,0,0),(1,2),(1,None,3,4),(1,np.inf,3,4)]:
        v = engine.decide(replace(Q,profile='CUSTOM',custom=raw))
        assert v.status=='INVALID_PREFERENCE_CONFIGURATION'
        json.loads(v.json())
    w = tuple(engine.p['reductions']['grouped'])
    v = engine.decide(replace(Q,profile='CUSTOM',custom=w))
    assert np.allclose(v.mathematics['weights'],[1/6,1/3,1/3,1/6])


def test_entropy():
    v = data_weights([[-1,2],[0,2],[1,1]],(1,-1),'entropy')
    expected = 1+(math.log(1/3)/3+2*math.log(2/3)/3)/math.log(3)
    assert np.allclose(v['weights'],[expected/(expected+1),1/(expected+1)])


def test_critic():
    from statistics import stdev,correlation
    cols = [[0,.25,1,1],[1,.2,.9,0],[1,.75,0,0]]
    info = [stdev(a)*sum(1-correlation(a,b) for b in cols) for a in cols]
    v = data_weights(np.array(cols).T,[1]*3,'critic')
    assert np.allclose(v['weights'],np.array(info)/sum(info))
    for x in ([[1,1],[2,2]],[[1,1],[1,3]]):
        assert data_weights(x,[1,1],'critic')['weights'] is None


def test_hybrid():
    for a,expected in [(0,[0,1]),(1,[1,0]),(.25,[.25,.75])]:
        assert np.allclose(hybrid([1,0],[0,1],a),expected)


def test_targets_and_explanations(engine):
    for metal in ('Au','Cu','Ag'):
        v = engine.decide(replace(Q,profile='RECOVERY_ORIENTED',recovery=metal))
        assert v.status=='RANKED' and np.array_equal(v.mathematics['original'][:,1],[x[metal] for x in engine.rows.values()])
        assert metal in v.explanation and 'Illustrative' in v.explanation
        assert json.loads(v.json())['preferred']==v.preferred


def test_distribution(engine):
    p = engine.p
    w = seed(p,0).dirichlet(np.ones(4),100)
    assert np.array_equal(w,seed(p,0).dirichlet(np.ones(4),100))
    x = np.array([[1,1,3,1],[1,1,3,1],[0,0,5,0],[0,0,5,0]])
    z = distribution(x,list('abcd'),w,23,'fixture',1)
    assert np.allclose(z['win'],[.5,.5,0,0]) and np.allclose(z['top3'],[1,1,.5,.5])
    assert np.allclose(z['pairwise']+z['pairwise'].T,1)


def test_population_and_correlation(engine):
    a = solve([[1],[2],[3]],list('abc'),[1],(1,))
    b = solve([[2],[1]],list('ab'),[1],(1,))
    v = compare(a,b)
    assert v['winner_removed'] and v['reversals']==1 and v['tau_b']==-1
    d = correlations(engine.p['population'],engine.p)
    assert d['pairs']['operating_profit/joint']['n']==13
    assert d['dispersion']['negative']['constant']


def test_checkpoint(tmp_path):
    stage(tmp_path,'demo',lambda:{'x':1})
    assert stage(tmp_path,'demo',lambda:1/0)=={'x':1}
    save(tmp_path/'demo.json',{'x':2})
    with pytest.raises(ValueError):
        stage(tmp_path,'demo')


def test_interface_consumer(engine):
    h = dict(protocol=digest(PROTO),prior=PIN,population=engine.p['population'],scopes=engine.p['scopes'],
             examples=[dict(request=asdict(Q),status='RANKED',preferred=engine.decide(Q).preferred)])
    assert consumer(engine,h,{})==1
    h['protocol']='tampered'
    with pytest.raises(ValueError):
        consumer(engine,h,{})


def test_verify(tmp_path,monkeypatch):
    import validate_phase_9_5 as v
    m = tmp_path/'test.json'
    save(m,{'a':'b'})
    before = m.stat().st_mtime_ns
    monkeypatch.setattr(v,'MAN',m)
    monkeypatch.setattr(v,'inventory',lambda:{'a':'b'})
    verify(digest(m))
    assert before==m.stat().st_mtime_ns
    with pytest.raises(ValueError):
        verify('incorrect')

