"""Acceptance references are independent arithmetic controls, not PCB population defaults."""
from decimal import Decimal as D
import json
from pathlib import Path
import sys

import pytest
from jsonschema import Draft202012Validator,ValidationError

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_material_estimation import example,demonstration,read_json,FIXTURE
from reclaim_ai.estimation import Mass,Group,Estimate,estimate,estimate_groups,check_freeze,fraction,trusted_package
from reclaim_ai.estimation.deterministic import display,check_balance
from reclaim_ai.estimation.eligibility import COMPONENT,WHOLE,SOURCE
from reclaim_ai.rag.review import Mode,Request,select,Package
from reclaim_ai.rag.common import key

INV=read_json(FIXTURE)
PKG=example('conditional')
ROWS=[json.loads(l) for l in SOURCE.read_bytes().splitlines()]


def mass(value='1000',unit='g',**changes):
    return Mass(**dict(dict(value=value,unit=unit,provenance='hypothetical',basis=WHOLE,source='test mass'),**changes))


def run(pkg=PKG,m=None,**kw):
    return estimate(pkg,m,inventory=INV,operating_mode='REVIEW',**kw)


@pytest.mark.parametrize('value,expected',[
    ('100',('17.1','.0967','.0162')),('500',('85.5','.4835','.081')),
    ('1000',('171','.967','.162')),('2000',('342','1.934','.324'))])
def test_jung_table2(value,expected):
    r=run(m=mass(value))
    assert list(r.contained_g.values())==list(map(D,expected))
    assert all(t.source_locator['table']=='Table 2' and t.source_locator['page']==2 for t in r.groups[0].results)
    assert r.balance.characterized_fraction==D('.172129')
    if value=='1000':
        assert (r.balance.characterized_g,r.balance.uncharacterized_g)==(D('172.129'),D('827.871'))


@pytest.mark.parametrize('n,u',[(1,'kg'),(1000,'g'),(1000000,'mg'),(1000000000,'µg'),(1000000000,'ug')])
def test_mass_equivalence(n,u):
    assert run(m=mass(n,u)).contained_g==run(m=mass()).contained_g


@pytest.mark.parametrize('u,v',[('mass fraction','1'),('wt%','.01'),('mass %','.01'),('mg/kg','.000001'),
                                ('g/kg','.001'),('ppm by mass','.000001'),('µg/g','.000001')])
def test_fraction(u,v):
    assert fraction(1,u,'known mass')==D(v)


@pytest.mark.parametrize('v,u',[(0,'g'),(-1,'g'),('NaN','g'),(float('inf'),'g'),(1,'lb'),(True,'g'),('1','')])
def test_invalid_mass(v,u):
    with pytest.raises(ValueError):
        mass(v,u)


@pytest.mark.parametrize('v,u,d',[(-1,'wt%','known'),(101,'wt%','known'),(1.1,'mass fraction','known'),
    (1,'ppm','known'),(1,'%','known'),(1,'g/kg',None),(1,'mg/L','known'),(True,'mass fraction','known'),
    ('NaN','wt%','known'),('Infinity','wt%','known'),(1,'mass fraction','unknown')])
def test_invalid_composition(v,u,d):
    with pytest.raises(ValueError):
        fraction(v,u,d)


def test_no_double_normalization():
    assert fraction('.171','kg/kg','mass')==D('.171')
    assert fraction(1,'ppm','known',mass_basis=True)==D('.000001')
    assert fraction(0,'wt%','known')==0


def test_precision_display():
    r=run(m=mass('0.000000001'))
    assert r.contained_g['Au']==D('0.000000000000967')
    assert display(r.contained_g['Au'])=='<0.000001'
    assert display(D('2.3456785'))=='2.345678'


def test_default_and_unsupported():
    assert estimate(PKG,mass(),inventory=INV).status=='blocked'
    assert run(example('sample'),mass()).status=='blocked'
    assert run().balance.characterized_g is None
    assert run(example('whole'),mass()).status=='blocked'
    with pytest.raises(ValueError):
        estimate(PKG,mass(),inventory=INV,operating_mode='invented')


def test_replay():
    p=trusted_package(PKG,INV)
    r=run(p,mass())
    assert r==run(PKG,mass())==Estimate.model_validate_json(r.model_dump_json())
    assert r.result_fingerprint==key(r.model_dump(mode='json',exclude={'result_fingerprint'}))
    Draft202012Validator(Estimate.model_json_schema()).validate(r.model_dump(mode='json'))
    assert all(not x.uncertainty.simulation_ready and x.uncertainty.source_value is None for x in r.groups[0].results)
    assert check_freeze()['matched']==48


@pytest.mark.parametrize('field,value',[('corpus_fingerprint','fake'),('policy_version','old'),('human_review_status','approved'),
    ('scientific_release_status','released'),('evidence_ids',[]),('scenario_id','stale'),('operating_mode','SCIENTIFIC')])
def test_tampered_identity(field,value):
    data=json.loads(PKG)
    data[field]=value
    with pytest.raises((ValueError,ValidationError)):
        run(data,mass())


@pytest.mark.parametrize('field,value',[('source_doi','fake'),('source_locator',{}),('denominator','unknown'),
                                       ('original_value','0.759'),('normalized_mass_fraction',1.01)])
def test_forged_evidence(field,value):
    data=json.loads(PKG)
    data['evidence_records'][0][field]=value
    with pytest.raises((ValueError,ValidationError)):
        run(data,mass())


def test_malformed_and_forged_permissions():
    with pytest.raises(ValueError):
        run('{',mass())
    data=json.loads(example('sample'))
    data['eligibility']['Cu']['scenario_eligibility']=True
    with pytest.raises((ValueError,ValidationError)):
        run(data,mass())
    with pytest.raises(ValueError):
        estimate(PKG,mass(),inventory={**INV,'inventory_id':'changed'},operating_mode='REVIEW')


def test_all_restrictions():
    held=refs=nulls=0
    for row in ROWS:
        if row['measured_value'] is None:
            assert row['normalized_value'] is None
            nulls+=1
            continue
        if not row['context_only_for_quantitative_inference']:
            continue
        if row['denominator']=='mass_subject_to_leaching':
            held+=1
        else:
            refs+=1
        loc=row['source_locator']
        q=Request(materials=[row['material']],measurement_basis=row['measurement_basis'],population=loc['row'],
                  doi=row['doi'],intent='conditional',mass_basis=row['measurement_basis'],input_mass=1.0,
                  input_mass_origin='hypothetical',input_mass_unit='g',assumptions=['negative control'])
        p=select(q,ROWS,INV,mode=Mode.REVIEW)
        assert p.evidence_ids==[row['evidence_id']]
        assert run(p,mass()).status=='blocked'
    assert (held,refs,nulls)==(39,5,9)
    p=run(example('mms'),mass())
    assert p.groups[0].results[0].original_value=='26.124' and p.contained_g['Cu'] is None
    changes=read_json(SOURCE.with_name('evidence_change_log.json'))
    assert not {c['old_id'] for c in changes['records'] if c['old_id']!=c['new_id']} & {r['evidence_id'] for r in ROWS}


def test_partial():
    pkg,m=demonstration('partial',INV)
    r=run(pkg,m,materials=['Cu','Au','Ag'])
    assert r.status=='partial' and r.contained_g=={'Cu':D('.029'),'Au':None,'Ag':None}
    assert 'non_detect' in r.groups[0].results[1].reasons
    assert run(pkg,mass()).status=='blocked'
    assert run(pkg,mass(basis=COMPONENT,population='IC')).status=='blocked'


def test_illustration():
    pkg,m=demonstration('illustrative',INV)
    assert run(pkg,m).status=='blocked'
    assert estimate(pkg,m,inventory=INV,acknowledge_illustrative=True).status=='blocked'
    r=run(pkg,m,acknowledge_illustrative=True,illustrative_uncertainty='teaching note only')
    assert r.contained_g=={'Cu':D('1')} and r.groups[0].basis_mass_g==10
    assert r.groups[0].results[0].evidence_id is None and not r.simulation_ready
    assert r.groups[0].results[0].uncertainty.information=='illustrative_assumption'


def test_verified_count_requires_provenance():
    pkg,m=demonstration('partial',INV)
    values=dict(basis=COMPONENT,population='Capacitor',count=3,provenance='user_supplied_unverified')
    with pytest.raises(ValueError):
        mass('2',**values)
    verified=mass('2',**values,count_origin='independently_verified',count_reference='external count sheet A')
    assert run(pkg,verified).contained_g['Cu']==D('.174')


@pytest.mark.parametrize('values',[['1.0000000001'],['.7','.3000000001'],['-.01']])
def test_no_clamping(values):
    with pytest.raises(ValueError):
        check_balance(D(1),list(map(D,values)))


def component(gid,member,source):
    return Group(gid,(member,),example('partial'),mass('2',basis=COMPONENT,population='Capacitor',source=source),INV)


def test_disjoint_groups():
    a,b=component('a','A1','scale 1'),component('b','B1','scale 2')
    opts=dict(operating_mode='REVIEW',disjointness_reference='separated lots',materials=['Cu'])
    r=estimate_groups([a,b],sample_total=mass(5),**opts)
    assert r.contained_g['Cu']==D('.116') and r.balance.uncharacterized_g==D('4.884')
    with pytest.raises(ValueError):
        estimate_groups([a,b],sample_total=mass(3),**opts)
    with pytest.raises(ValueError):
        estimate_groups([a,b],operating_mode='REVIEW')


@pytest.mark.parametrize('bad',[component('a','2','2'),component('b','A1','2'),component('b','2','scale 1'),
    Group('board',('board',),PKG,mass(),INV)])
def test_overlap(bad):
    with pytest.raises(ValueError):
        estimate_groups([component('a','A1','scale 1'),bad],operating_mode='REVIEW',disjointness_reference='claim')


def test_alternatives_and_group_mixing():
    assert run(example('unknown_uncertainty'),mass()).status=='blocked'
    p,m=demonstration('illustrative',INV)
    with pytest.raises(ValueError):
        estimate_groups([component('a','A1','scale 1'),Group('b',('1','2','3','4'),p,m,INV)],
                        operating_mode='REVIEW',disjointness_reference='separate',acknowledge_illustrative=True)

def test_handoff_integrity():
    from reclaim_ai.estimation import Handoff
    result=run(m=mass())
    handoff=Handoff.from_estimate(result)
    assert Handoff.model_validate_json(handoff.model_dump_json())==handoff
    assert all(u.correlation is None and u.distribution_provenance is None for u in handoff.uncertainty_by_group['input'])
    altered=result.model_dump(mode='json')
    altered['contained_g']['Cu']='999'
    with pytest.raises(ValueError):
        Estimate.model_validate_json(json.dumps(altered))


def test_physical_input_preserved():
    r=run(m=mass('1','kg',provenance='user_supplied_unverified',measurement_uncertainty='0.002'))
    assert r.groups[0].results[0].uncertainty.measurement_uncertainty==D('.002')
    assert r.scenario_type=='conditional_literature' and r.groups[0].original_request_mass==100
    assert not r.simulation_ready


def test_invalid_aggregate_fraction():
    q=dict(materials=['Cu','Au'],measurement_basis='whole_board',intent='illustrative')
    for cu,au in ((0.8,0.21),(-0.01,0.5),(1.01,0.0)):
        with pytest.raises(ValueError):
            Request(**q,illustrative_fractions={'Cu':cu,'Au':au})


def test_all_nine_nulls_blocked():
    checked=0
    for row in ROWS:
        if not row['censoring']:
            continue
        loc=row['source_locator']
        population=loc['column'] if loc['row']==row['material'] else loc['row']
        q=Request(intent='conditional',measurement_basis=row['measurement_basis'],mass_basis=row['measurement_basis'],
                  materials=[row['material']],population=population,doi=row['doi'],table=row['source_table'],
                  input_mass=1.0,input_mass_unit='g',input_mass_origin='hypothetical',assumptions=['negative control'])
        p=select(q,ROWS,INV,mode=Mode.REVIEW)
        assert p.evidence_ids==[row['evidence_id']]
        out=run(p,mass(1,basis=row['measurement_basis'],population=population))
        assert out.contained_g[row['material']] is None and out.groups[0].results[0].original_value is None
        checked+=1
    assert checked==9

