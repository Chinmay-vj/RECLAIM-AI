"""Phase 7.2 synthetic controls. No population accuracy assertions."""
from pathlib import Path
import sys
import json
import numpy as np
import pytest
from jsonschema import Draft202012Validator
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_material_simulation import demo_model,reference
from reclaim_ai.estimation import Group,Mass,check_freeze
from reclaim_ai.estimation.monte_carlo import simulate,replay_joint,Output,Settings,stream
from reclaim_ai.estimation.uncertainty import Model,Variable
from reclaim_ai.estimation.diagnostics import summarize,sensitivity,convergence
from reclaim_ai.rag.review import Request,select

def run(model=None,n=1000,seed=42,groups=None,**opts):
    return simulate(groups or reference(),model,operating_mode='REVIEW',acknowledge_illustrative=True,
                    settings=Settings(iterations=n,seed=seed),**opts)


def changed(v,**params):
    return Variable(**{**v.model_dump(),**params})


@pytest.mark.parametrize('kw',[{'lower':0.0},{'point':-1.},{'upper':float('inf')},{'point':float('nan')},
    {'parameters':{}},{'parameters':{'mode':989.}},{'scientific_eligible':True},{'assumption':'published'},
    {'unit':'lb'},{'distribution':'uniform','lower':1010.,'parameters':{}},
    {'distribution':'beta','parameters':{'alpha':0.,'beta':1.}},
    {'distribution':'truncated_normal','parameters':{'location':1000.,'sd':-1.}},
    {'distribution':'truncated_normal','parameters':{'location':0.,'sd':.001}},
    {'interpretation':'standard_error'},{'observations':[1.,2.]},{'point':True}])
def test_invalid_specs(kw):
    with pytest.raises(ValueError):
        changed(demo_model().variables[0],**kw)


@pytest.mark.parametrize('unit,scale',[('kg/kg',1.),('wt%',.01),('g/kg',.001),('mg/kg',1e-6),('ppm by mass',1e-6)])
def test_units(unit,scale):
    v=changed(demo_model().variables[1],unit=unit)
    assert float(v.factor())==scale


@pytest.mark.parametrize('kw',[{'upper':1.2},{'lower':-1.},{'unit':'ppm'},{'unit':'%'}])
def test_fraction_limit(kw):
    with pytest.raises(ValueError):
        changed(demo_model().variables[1],**kw)


@pytest.mark.parametrize('family,params',[('uniform',{}),('triangular',{'mode':1000.}),
    ('beta',{'alpha':2.,'beta':2.}),('truncated_normal',{'location':1000.,'sd':5.})])
def test_laws(family,params):
    v=changed(demo_model().variables[0],distribution=family,parameters=params)
    x=v.draw(stream(42,'test'),5000)
    assert 990<x.min()<x.max()<1010 and abs(x.mean()-1000)<.4


def test_policy():
    assert not simulate(reference(),demo_model(),acknowledge_illustrative=True).output.simulation_ready
    r=simulate(reference(),demo_model(),operating_mode='REVIEW')
    assert not r.joint and r.output.estimate.contained_g['Cu']==171
    assert not r.output.statistics and not r.output.scientific_downstream_eligible
    assert run().output.scenario_type=='DETERMINISTIC_ONLY'
    assert run(demo_model().model_copy(update={'variables':demo_model().variables[:2]})).output.blocking_reasons==['INCOMPLETE_UNCERTAINTY_MODEL']


def test_partial():
    r=run(groups=reference('partial'))
    assert r.output.estimate.contained_g['Au'] is None
    assert r.output.estimate.groups[0].results[1].reasons[0]=='non_detect'


def test_shared_and_prefix():
    a=run(demo_model())
    b=run(demo_model(),1500)
    for m in ('Cu','Au','Ag'):
        np.testing.assert_array_equal(a.inputs['mass']*a.inputs[m],a.joint[m])
        np.testing.assert_array_equal(a.joint[m],b.joint[m][:1000])
    assert a.output.physical['invalid']==0


def test_reproducible():
    a=run(demo_model())
    assert a.output==run(demo_model()).output
    assert a.output.joint_hash!=run(demo_model(),seed=43).output.joint_hash
    assert a.output.convergence['Cu']['status']=='INSUFFICIENT_SAMPLES'


def test_fixed():
    a=run(demo_model('fixed'))
    for m,v in a.output.estimate.contained_g.items():
        assert a.output.statistics[m]['mean']==pytest.approx(float(v))
        assert a.output.statistics[m]['sd']==0
        assert a.output.convergence[m]['status']=='NOT_APPLICABLE'
        assert all(x['rho'] is None for x in a.output.sensitivity[m])


def test_empirical_block():
    data=demo_model().model_dump()
    data['dependency']='aligned_empirical_blocks'
    for v in data['variables'][:2]:
        v.update(distribution='empirical',parameters={},observations=[v['lower'],v['upper']],
                 sample_size=2,joint='paired',interpretation='illustrative_observations')
    r=run(data)
    assert np.all((r.inputs['mass']==990)==(r.inputs['Cu']==.1539))
    data['variables'][0]['observations'].append(1000.)
    data['variables'][0]['sample_size']=3
    with pytest.raises(ValueError):
        run(data)


def test_support_rejected():
    data=demo_model().model_dump()
    data['variables'][1]['upper']=1.
    with pytest.raises(ValueError,match='support'):
        run(data)


def test_malformed_dependencies():
    data=demo_model().model_dump()
    data['dependency']='implied'
    with pytest.raises(ValueError):
        run(data)
    data['dependency']='conditional_independence'
    data['variables'][0]['id']='Cu'
    with pytest.raises(ValueError):
        run(data)


def test_numerics():
    z=np.array([1.,2.,2.,4.])
    s=summarize(z)
    assert s['median']==2 and s['percentiles']['p25']==1.75
    assert s['sample_variance']==pytest.approx(np.var(z,ddof=1))
    assert summarize(np.zeros(10))['cv'] is None
    table=sensitivity({'negative':-z,'fixed':np.ones(4)},z)
    assert table[0]['rho']==pytest.approx(-1) and table[1]['rho'] is None


def test_nonconvergence():
    z=np.r_[np.ones(4000),np.full(1000,8.)]
    assert convergence(z,Settings(iterations=5000))['status']=='NOT_CONVERGED'


def test_moments_and_ranks():
    a=run(demo_model(),6000)
    for m,c in [('Cu',.171),('Au',.000967),('Ag',.000162)]:
        vw=100/6
        vc=(.1*c)**2/6
        s=a.output.statistics[m]
        assert abs(s['mean']-1000*c)<5*s['mean_mcse']
        assert s['sample_variance']==pytest.approx(vc*vw+vc*1e6+vw*c*c,rel=.09)
        assert a.output.sensitivity[m][0]['input']==m


def test_replay_and_tamper():
    r=run(demo_model('fixed'))
    raw=r.output.model_dump_json()
    assert Output.model_validate_json(raw)==r.output
    Draft202012Validator(Output.model_json_schema()).validate(json.loads(raw))
    y=replay_joint(raw,reference(),operating_mode='REVIEW',acknowledge_illustrative=True)
    np.testing.assert_array_equal(y['Cu'],r.joint['Cu'])
    with pytest.raises(ValueError):
        replay_joint(raw,reference())
    data=json.loads(raw)
    data['scientific_approved']=True
    with pytest.raises(ValueError):
        Output.model_validate_json(json.dumps(data))
    data=json.loads(raw)
    data['estimate']['groups'][0]['results'][0]['evidence_id']='forged'
    with pytest.raises(ValueError):
        replay_joint(json.dumps(data),reference(),operating_mode='REVIEW',acknowledge_illustrative=True)
    data=json.loads(raw)
    data['simulation_ready']=False
    with pytest.raises(ValueError):
        replay_joint(json.dumps(data),reference(),operating_mode='REVIEW',acknowledge_illustrative=True)


def disjoint():
    groups=[]
    vs=[]
    for i in range(2):
        name=f'lot{i}'
        q=Request(materials=['Cu'],measurement_basis='measured_named_component_fraction',population='synthetic',
            intent='illustrative',input_mass=2.,input_mass_unit='g',mass_basis='measured_named_component_fraction',
            input_mass_origin='hypothetical',illustrative_fractions={'Cu':.1},assumptions=['synthetic component'])
        m=Mass(value=1,unit='g',provenance='illustrative',basis=q.measurement_basis,population=q.population,source=name,
               count=2,count_origin='illustrative',count_reference='Synthetic count')
        groups.append(Group(name,(name+'A',name+'B'),select(q,[],mode='REVIEW'),m))
        for qty,pt,unit in [('mass',1.,'g'),('count',2.,'count'),('fraction',.1,'kg/kg')]:
            vs.append(Variable(id=name+qty,group=name,quantity=qty,point=pt,lower=pt,upper=pt,unit=unit,
                material='Cu' if qty=='fraction' else None,distribution='fixed',provenance='synthetic only',
                interpretation='conditional_constant',assumption='illustrative'))
    return groups,Model(label='ILLUSTRATIVE_ONLY',dependency='conditional_independence',justification='Fixed synthetic lots',variables=vs)


def test_disjoint_and_overlap():
    groups,model=disjoint()
    r=run(model,groups=groups,disjointness_reference='separate lots')
    assert np.allclose(r.joint['Cu'],.4)
    with pytest.raises(ValueError):
        run(model,groups=[groups[0],groups[0]],disjointness_reference='same lot')


def test_shared_effect():
    groups,model=disjoint()
    model.variables.append(Variable(id='scale',group='*',quantity='shared_scale',unit='ratio',point=1.,lower=.9,upper=1.1,
        distribution='uniform',interpretation='shared_calibration',assumption='illustrative',provenance='Synthetic scaling'))
    r=run(model,groups=groups,disjointness_reference='separate lots')
    np.testing.assert_allclose(r.joint['Cu'],.4*r.inputs['scale'])


def test_immutable_release():
    assert check_freeze()['matched']==48
