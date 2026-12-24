from decimal import Decimal as D
from pathlib import Path
import sys
import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'),str(ROOT/'scripts')]
from run_optimization_baseline import DEMOS
from reclaim_ai.optimization import Decision, Comparison, Model, decision
from reclaim_ai.optimization.baseline import METALS, TARGETS, pinned
from reclaim_ai.optimization.response_model import shift, change, validate


@pytest.fixture(scope='module')
def model():
    return Model('REVIEW',True)


def test_reference(model):
    b = model.reference()
    assert b.recovered_g==dict(Cu=D('153.9'),Au=D('.82195'),Ag=D('.1296'))
    assert b.total_recovered_g==D('154.85155') and b.total_unrecovered_g==D('17.27745')
    assert b.uncharacterized_g==D('827.871') and b.resource_index==100
    assert b.gross_eur==model.source.valuation.total
    assert b.payable_eur==D('46.785960085625') and b.expenditure_eur==23
    assert b.profit_eur==model.source.finance.profit and b.margin_percent.quantize(D('.01'))==D('50.84')
    assert model.source.valuation.currency=='EUR' and model.source.valuation.period==2023


@pytest.mark.parametrize('field',list(Decision.model_fields))
def test_mandatory(field):
    row = decision().model_dump()
    del row[field]
    with pytest.raises(ValueError):
        Decision(**row)


@pytest.mark.parametrize('v',[-.01,1.01,True,False,'0.5',None,np.nan,np.inf,-np.inf])
def test_invalid(v):
    for name in ('processing_intensity','target_metal_priority','reprocessing_effort'):
        with pytest.raises(ValueError):
            Decision(**(decision(target='GOLD').model_dump()|{name:v}))


@pytest.mark.parametrize('args',[(),('REVIEW',),('SCIENTIFIC',True),('REVIEW',1),('OTHER',True)])
def test_refusal(args):
    with pytest.raises(ValueError,match='REVIEW'):
        Model(*args)


def test_scope():
    for kw in [dict(target='IRON'),dict(p=.4),dict(mass=0),dict(mass=True),dict(mass=2001)]:
        with pytest.raises(ValueError):
            decision(**kw)
    with pytest.raises(ValueError):
        Decision(**decision().model_dump(),route='multi')


@pytest.mark.parametrize('target',TARGETS)
def test_selectivity(model,target):
    a,b = [model.evaluate(decision(.5,p,0,target)).candidate for p in (0,1)]
    for m in METALS:
        assert (a.recovery[m]<b.recovery[m])==(m==TARGETS[target])
    assert a.resource_index==b.resource_index and a.expenditure_eur==b.expenditure_eur


@pytest.mark.parametrize('name',DEMOS)
def test_conservation(model,name):
    result = model.evaluate(DEMOS[name])
    s = result.candidate
    assert result.physical_valid and not result.scientific_eligible
    assert abs(s.total_recovered_g+s.total_unrecovered_g+s.uncharacterized_g-1000)<D('1e-20')
    for m in METALS:
        assert 0<=s.primary[m]<=s.recovery[m]<=1
        assert abs(s.recovered_g[m]+s.unrecovered_g[m]-s.contained_g[m])<D('1e-20')
        assert 0<=s.additional_g[m]<=s.contained_g[m]*(1-s.primary[m])+D('1e-20')
        assert abs(result.changes['recovery.'+m].percentage_points-
                   100*(s.recovery[m]-result.reference.recovery[m]))<D('1e-20')
    assert s.uncharacterized_g==D('827.871') and min(s.costs_eur.values())>=0
    assert sum(s.costs_eur.values())==s.expenditure_eur
    assert all(v==result.reference.costs_eur[k] for k,v in s.costs_eur.items() if k!='processing')
    assert abs(s.gross_eur*D('.95')-s.payable_eur)<D('1e-20')
    assert abs(s.payable_eur-s.expenditure_eur-s.profit_eur)<D('1e-20')


@pytest.mark.parametrize('g',[100,500,1000,2000])
def test_mass(model,g):
    a,b = [model.evaluate(decision(.7,.8,.2,'GOLD',v)).candidate for v in (1000,g)]
    for k in ('total_recovered_g','total_unrecovered_g','uncharacterized_g','profit_eur','expenditure_eur'):
        assert abs(getattr(a,k)*g/1000-getattr(b,k))<D('1e-20')
    assert a.resource_index==b.resource_index and a.recovery==b.recovery


def test_batch(model):
    rows = list(DEMOS.values())
    assert model.batch(rows)==[model.evaluate(x) for x in rows]
    with pytest.raises(ValueError):
        model.numeric([decision().model_copy(update={'processing_intensity':True})])
    for x in (D(0),D(1)):
        assert shift(x,D('-1'))==shift(x,D(1))==x


def test_curvature(model):
    for axis in ('processing_intensity','reprocessing_effort'):
        a = model.numeric([decision().model_copy(update={axis:i/20}) for i in range(21)])
        assert (np.diff(a[:,:3],axis=0)>0).all()
        assert (np.diff(a[:,:3],n=2,axis=0)<0).all()


def test_proxy(model):
    a,b = model.batch([decision(.75),DEMOS['gold']])
    assert a.candidate.resource_index==b.candidate.resource_index
    assert a.candidate.expenditure_eur==b.candidate.expenditure_eur
    c,d = model.batch([decision(.65),decision(r=.2)])
    assert c.candidate.resource_index==d.candidate.resource_index
    assert c.candidate.expenditure_eur!=d.candidate.expenditure_eur
    assert a.classification=='ILLUSTRATIVE_SYNTHETIC_RESPONSE'


def test_percent():
    for v in ('0','-1','1e-14'):
        assert change(D(v),D(2)).relative_percent is None
    assert change(D('.5'),D('.6'),True).percentage_points==10
    assert change(D('.5'),D('.6'),True).relative_percent==20


def test_serialization(model):
    a = model.evaluate(DEMOS['gold'])
    assert a.provenance['Au'].startswith('ev-')
    assert Comparison.model_validate_json(a.model_dump_json())==a
    assert model.evaluate(DEMOS['gold']).model_dump_json()==a.model_dump_json()


def test_tamper(model,tmp_path,monkeypatch):
    path = tmp_path/'changed'
    path.write_text('{}')
    with pytest.raises(ValueError):
        pinned(path,'0'*64)
    with pytest.raises(ValueError):
        model.evaluate(decision(),group='cost',factor=5)
    monkeypatch.delenv('RECLAIM_EVIDENCE_DB',raising=False)
    from reclaim_ai.recovery.coverage import baseline_path
    with pytest.raises(FileNotFoundError):
        baseline_path()


@pytest.mark.parametrize('group',['intensity','selectivity','residual','cost','burden'])
def test_sensitivity(model,group):
    assert model.evaluate(decision(),group=group,factor=.8).candidate==model.reference()
    a,b = [model.evaluate(DEMOS['high'],group=group,factor=f) for f in (.8,1.2)]
    assert a.candidate!=b.candidate and a.provenance==b.provenance
