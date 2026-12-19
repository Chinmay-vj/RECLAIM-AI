"""Offline corpus and nested-prefix regression, without another 100k benchmark."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import extend_recovery as ext
from reclaim_ai.recovery.coverage import inventory, index, CORPUS
from reclaim_ai.estimation.diagnostics import convergence
from reclaim_ai.estimation.monte_carlo import stream

D = ext.ROOT/'reports/phase_8_1_1'


def saved(name):
    return ext.read_json(D/(name+'.json'))


@pytest.fixture(scope='module')
def audit():
    return inventory()


def test_corrected_identity(audit):
    proof = audit['complete_corpus_verification']
    assert proof['logical_fingerprint']==CORPUS
    assert [proof['counts'][k]['records'] for k in ('baseline','corrected_additions','complete')]==[88,80,168]
    assert proof['superseded_excluded']==50 and proof['database_changes']==0


def test_duplicate_rejected():
    row = dict(evidence_id='ev-abc',evidence_fingerprint='abc')
    with pytest.raises(ValueError):
        index([row,row])


def test_stage_scope(audit):
    rows = audit['complete_recovery_audit']
    assert len({r['evidence_id'] for r in rows})==19
    assert Counter(r['measurement'] for r in rows)=={'extraction_efficiency':15,'concentrate_grade':4}
    assert all(r['eligibility']=='BLOCKED' for r in rows)
    baseline = [r for r in rows if r['cohort']=='baseline']
    assert Counter(r['verification_status'] for r in baseline)=={'source_located':13,'unresolved':2}
    assert all(r['stage']=='extraction' and 'NO_FINAL_PRODUCT' in r['reasons'] for r in baseline)
    assert all('residue' in r['input_stream'] for r in baseline if r['material']!='Cu')


def test_financial_basis(audit):
    rows = audit['economic_evidence_inventory']
    assert len(rows)==9 and all(not r['processing_cost'] and not r['current_price'] for r in rows)
    assert {r['reference_year'] for r in rows}=={2023,2024,2025}


def test_boundaries(audit):
    rows = audit['environmental_evidence_inventory']
    assert len(rows)==8 and len({r['boundary'] for r in rows})==4
    assert len({r['functional_unit'] for r in rows})==2
    assert Counter(r['classification'] for r in rows)==dict(energy=3,water=1,waste=2,carbon=2)


def test_joint_prefix():
    data = saved('joint_replay_verification')
    assert data['shared_mass_verified'] and data['historical_statistics_exact']
    prior = ext.read_json(ext.PRIOR/'phase_8_2_handoff.json')
    for k,expected in [('contained',prior['source']['joint_hash']),('recovery',prior['joint_hash'])]:
        assert data['hashes'][k]['prefix']==expected
    x = stream(42,'recovery/joint/selection/Cu').triangular(.85,.9,.95,512)
    y = stream(42,'recovery/joint/selection/Cu').triangular(.85,.9,.95,256)
    np.testing.assert_array_equal(x[:256],y)


def test_loss_moments_and_covariance():
    targets = ext.moments()
    variances = []
    for m,c,loss in zip(ext.METALS,(.171,.000967,.000162),(.1,.15,.2)):
        mean = 1000*c
        vm = (100/6)*(c*c+(.1*c)**2/6)+1e6*(.1*c)**2/6
        expected = vm*(.05**2/6+loss**2)+mean**2*.05**2/6
        _,u,m2,*_ = targets[m+'_unrecovered']
        assert u==pytest.approx(mean*loss)
        assert m2-u*u==pytest.approx(expected)
        variances.append(expected)
    _,u,m2,*_ = targets['tracked_unrecovered']
    assert m2-u*u>sum(variances)


def test_nested_checkpoint():
    cfg = ext.Settings()
    a = np.random.default_rng(42).normal(100,1,10000)
    prefix = ext.checkpoint(convergence(a,cfg),5000,cfg)
    assert prefix['criteria']==convergence(a[:5000],cfg)['criteria']


def test_two_checkpoint_hold():
    c = saved('convergence_checkpoint_analysis')
    assert [sum(v['status']=='CONVERGED' for v in row.values()) for row in c.values()]==[4,4,6,6]
    for k in ('Cu_unrecovered','tracked_unrecovered'):
        item = c['100000'][k]
        assert [p['checks']['low'] for p in item['last_two']]==[False,True]
        assert item['status']=='NOT_CONVERGED' and not item['criteria']['low']


def test_handoff(monkeypatch):
    h = saved('phase_8_2_updated_handoff')
    assert set(h['withheld'])=={'Cu_unrecovered','tracked_unrecovered'}
    assert not set(h['withheld']).intersection(h['statistics'])
    assert h['single_stage_loss_eligible']==dict(Cu=False,Au=True,Ag=True)
    with pytest.raises(ValueError):
        ext.replay_allowed(h,['Cu_recovered'])
    with pytest.raises(ValueError):
        ext.replay_allowed(h,['Cu_unrecovered'],operating_mode='REVIEW',acknowledge_illustrative=True)
    monkeypatch.setattr(ext,'extend',lambda **kw:({'phase_8_2_updated_handoff':h},{'Au_recovered':[1]},{}))
    forged = h | {'eligible':dict.fromkeys(ext.OUTPUTS,True)}
    with pytest.raises(ValueError):
        ext.replay_allowed(forged,['Cu_unrecovered'])
    assert ext.replay_allowed(h,['Au_recovered'],operating_mode='REVIEW',
                              acknowledge_illustrative=True)=={'Au_recovered':[1]}


def test_preservation():
    assert all(ext.file_sha(ext.ROOT/k)==v for k,v in ext.pinned().items())
    old = ext.read_json(ext.PRIOR/'convergence_analysis.json')['joint']
    assert sum(x['status']=='NOT_CONVERGED' for x in old.values())==4
