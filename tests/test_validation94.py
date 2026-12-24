import sys
from pathlib import Path
import pytest
sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k) for k in ('scripts','src')]
from freeze_phase_9_4c import *
from reclaim_ai.optimization.validation94.release import *
from reclaim_ai.optimization.validation94 import release, protocol
from reclaim_ai.optimization.validation94.evaluation import audit as audit_candidate
from reclaim_ai.optimization.uncertainty94.simulation import batches
from scipy.stats import binomtest


@pytest.fixture(scope='module')
def r():
    return Review('REVIEW',True)


@pytest.fixture(scope='module')
def p(r):
    return authenticate(r)


def test_authorization():
    with pytest.raises((PermissionError,ValueError)):
        Review()
    with pytest.raises((PermissionError,ValueError)):
        Review('REVIEW',False)


def test_prior_drift(r,monkeypatch):
    monkeypatch.setattr(protocol,'PIN_B','invalid')
    with pytest.raises(ValueError):
        authenticate(r)


def test_freeze(r,p):
    assert len(candidates(r,p))==19
    assert digest(PROTOCOL)==LOCK.read_text().strip()
    assert set(p['ids'].values())==set(load(B/'finalists.json'))


def test_streams(r,p):
    assert len(set([p['seed'],p['bootstrap_seed'],p['diagnostic_seed'],p['upstream']['seed']]))==4
    a,b = [Bank(r,n,p['diagnostic_seed']) for n in (31,101)]
    assert np.array_equal(a.raw,b.raw[:31]) and a.meta['content']!=b.meta['content']
    assert a.meta==Bank(r,31,p['diagnostic_seed']).meta


def test_numerics(r,p):
    b = Bank(r,257,p['diagnostic_seed'])
    cs = list(candidates(r,p).values())[:3]
    for (c,x),(_,y) in zip(batches(r,b,cs,cb=1,sb=32),batches(r,b,cs,cb=3,sb=57)):
        assert max(audit_candidate(r,c,b,x).values())<1e-10
        assert all(np.array_equal(v,y[k]) for k,v in x.items())


@pytest.mark.parametrize('k,n',[(0,5),(5,5),(1,2),(33,100),(100130,200000)])
def test_exact_limits(k,n):
    expected = binomtest(k,n).proportion_ci(.95)
    assert bounds(k,n,.025)==pytest.approx(expected,abs=1e-10)
    lo,hi = bounds(k,n)
    assert lo<=k/n<=hi
    if k==n:
        assert 1-lo==pytest.approx(1-.05**(1/n))


def test_tails():
    assert cvar([-4,-1,0],.5)==-3
    assert cvar([7,7,7],.01)==7
    assert cvar([1],1)==1
    x = np.arange(1.,301.)
    assert cvar(x,.05)==pytest.approx(influence(x,.05).mean())
    assert tail(x,.037)['reference_error']<1e-10


def test_pairing():
    x = np.arange(100.)
    assert paired(x+5,x,'profit',6,.01)['se']==0
    assert independent(7,4,3,4)['se']==5
    assert np.allclose(holm([.03,.001,.04]),[.06,.003,.06])
    assert status([.89,.91],.9)=='ambiguous'


def test_patterns(p):
    d = dict(feasible=np.arange(16)==0)
    for j,v in enumerate(p['rules']):
        g = np.where(np.arange(16)&(1<<j),.1,-.1)
        d['G_'+v['id']] = g
        d[v['metric']] = v['threshold']+g*(1 if v['direction']=='upper' else -1)
    q = decompose(d,p)
    assert list(q['counts'])==[1]*16
    assert q['multiple']==11/16
    for v,r in zip(q['rules'].values(),p['rules']):
        assert v['exclusive']==1/16 and v['without']==2/16
        assert np.all(np.diff(v['curve'])*(1 if r['direction']=='upper' else -1)>=0)
        assert v['required_observed_cutoff']['0.95'] is None


def test_precision(p):
    rows = get('checkpoints/main_I')['state']['rows']
    z = monitor('I',rows,p)
    assert len(z['I_cost']['steps'])==4
    assert not monitor('I',rows[:2],p)['joint']['passed']
    rows[-1]['joint']['ci'] = [0,1]
    assert 'I/joint' in triggers({'I':rows},{'I':monitor('I',rows,p)})


def test_resume_bootstrap(tmp_path,p):
    x = {k:{'operating_profit':np.arange(27.)+j} for j,k in enumerate(p['bootstrap'])}
    a,b = tmp_path/'a.json',tmp_path/'b.json'
    bootstrap(x,p|dict(replicates=25),a)
    one = bootstrap(x,p|dict(replicates=50),a)
    two = bootstrap(x,p|dict(replicates=50),b)
    assert one['values']==two['values'] and one['rng']==two['rng']
    obj = load(a)
    obj['state']['values'][0][0]+=1
    save(a,obj)
    with pytest.raises(ValueError):
        bootstrap(x,p,a)


def test_sensitivity(r,p):
    b = Bank(r,200,p['diagnostic_seed'])
    c = candidates(r,p)['I']
    d = next(batches(r,b,[c]))[1]
    for profile,w in [('higher_processing',0),('nominal',.75),('burden_i_1.2',0)]:
        z = transformed(d,c,b,p,p['profiles'][profile],w)
        ref = next(batches(r,b,[c],profile=profile,weight=w))[1]
        for k in ['operating_profit','resource_burden','expenditure','Au']:
            assert np.allclose(z[k],ref[k],rtol=0,atol=1e-10)


def test_empty_masks():
    vals = get('validation_results')
    assert all(not eligibility(v)['family_0.95'] for v in vals.values())
    assert eligibility(vals['A'])['empirical_0.95'] is None


def test_interface(r,p):
    h = dict(protocol=digest(PROTOCOL),matrix=digest(OUT/'decision_evidence_matrix.csv'),
             evidence=get('evidence'),masks=get('candidate_eligibility'))
    assert consumer(r,p,h,{})==19
    h['evidence'][0]['controls'][0] = .123
    with pytest.raises(ValueError):
        consumer(r,p,h,{})


def test_readonly(tmp_path,monkeypatch):
    m = tmp_path/'m.json'
    save(m,{'x':'h'})
    monkeypatch.setattr(release,'MAN',m)
    monkeypatch.setattr(release,'inventory',lambda:{'x':'h'})
    before = m.stat().st_mtime_ns
    verify(digest(m))
    assert before==m.stat().st_mtime_ns
    with pytest.raises(ValueError):
        verify('wrong')

