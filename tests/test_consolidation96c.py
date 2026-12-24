from scripts.consolidate_phase_9_6c import (D, O, P, approved, bank, check, classify, data, j, json, path, payload, pins, rc, read, rows, safe, sha, verify)
import pytest,jsonschema

def test_01_03_authentication():
    check(path('6b','artifact_fingerprints.json'),pins['6b'])
    check(P,'c8e370c4f94d97b44ddf0ed6746a89226d723b8105a2be94f2038f8172f176c7')
    sup=read('reports/phase_8_3_1/historical_fingerprint_supersession.json')['intentional']
    for x in data('historical_supersessions'):
        assert approved(x['id'],x['expected'],sha(x['id']),sup)
        assert not approved(x['id'],'0'*64,x['observed'],sup)

def test_04_09_design():
    ids=[x['experiment'] for x in data('experiment_registry')]
    assert len(ids)==len(set(ids)) and {'9.3A:E8','9.3B:E8'}<=set(ids)
    a=rows('6c','representative_registry')
    assert len({x['id'] for x in a})==19 and any(x['label']=='D' and 'F' in json.loads(x['roles']) for x in a)
    for x in rows('6c','evaluation_budget_reconciliation'):
        assert int(x['combined'])==int(x['n'])**2*(1 if x['e']=='E10' else 4)
    assert data('mathematical_consistency')['directions']==['max','max','min','max']
    assert {x['metric']:(x['direction'],x['threshold']) for x in j('4b','plan')['constraints']}=={'expenditure':('upper',25),'operating_profit':('lower',23),'Cu':('lower',.85),'resource_burden':('upper',120)}
    assert any(x['unit']=='EUR/batch' for x in rows('6c','notation_and_units'))

def test_10_14_units():
    a=data('material_economic_reconciliation')
    m,e=a['material'],a['economic']
    assert sum(map(D,m['contained_g'].values()))+D(m['remaining_g'])==1000
    assert all(0<=D(y)<=D(m['contained_g'][k]) for k,y in m['recovered_g'].items())
    assert D(e['profit_EUR'])==D('49.2483790375')*D('.95')-23
    assert e['expected_primary_EUR']==pytest.approx(23.79301949) and e['expected_primary_EUR']!=float(e['profit_EUR'])
    assert any(x['symbol']=='B' and x['unit']=='dimensionless' for x in rows('6c','notation_and_units'))

def test_15_17_comparison():
    cells=rows('6c','evaluation_budget_reconciliation')
    assert len(cells)==6 and all(x['hv_leader']=='NSGA' for x in cells)
    assert all(x['igd_leader']=='Grid' for x in cells if x['e']=='E9')
    a=[x for x in rows('6c','statistical_findings') if x['family'] in ['hv','igd']]
    assert len(a)==24 and all(x['result']=='inconclusive' and float(x['holm'])==.75 for x in a)

def test_18_23_masks():
    d=data('primary_diagnostic_separation')
    assert d['primary']['meta']['id']==bank and d['additional']['meta']['id']!=bank
    a=data('eligibility_registry')
    assert sum(x['family_0.9'] is not None for x in a['masks'].values())==13
    assert set(a['members']['family_0.9'])=={'B','R1','HR','P90'}
    for k in ['family','point','empirical']:
        for t in ['0.95','0.99']:
            assert not a['members'][k+'_'+t]
    assert all(x['recommendation']=='[]' for x in rows('6c','recommendation_matrix') if x['count']=='0')

def test_24_30_decision():
    assert data('mathematical_consistency')['directions'][2]=='min'
    for x in rows('6c','recommendation_matrix'):
        assert set(json.loads(x['alternatives']))==set(data('eligibility_registry')['members'][x['scope']])
    v=data('topsis_precision_summary')
    assert 1e-12<float(v['precision']['scores'])<v['tolerance']==1e-10 and v['pairwise']['crossings']==0
    assert {'normalization sensitivity','rank reversal'}<=set(data('phase_10_warning_requirements'))
    assert 'CRITIC' in (O/'decision_limitations.md').read_text(encoding='utf8') and v['weight_checks']==40

def test_31_36_publication():
    for x in data('publication_claims'):
        check(x['artifact'],x['sha256'])
        assert x['row'] in {y['id'] for y in read(x['artifact'])}
    assert any(x['claim']=='global optimality' and x['classification']=='PROHIBITED_OVERCLAIM' for x in data('prohibited_claims'))
    assert 'EUR/batch' in (O/'phase_9_research_report.md').read_text(encoding='utf8')
    for x in data('research_figure_inventory'):verify(x['files'])
    for x in data('research_table_inventory'):check(x['source'],x['sha256'])
    assert len(data('research_questions'))==22

def test_37_43_schema():
    s=jsonschema.Draft202012Validator(data('phase_10_interface_schema'))
    r=data('phase_10_request_examples')
    for x in r['valid']+data('phase_10_response_examples'):s.validate(x)
    for x in r['invalid']+[r['valid'][0]|{'private_path':'bad'}]:assert not s.is_valid(x)
    a,b,c=data('phase_10_response_examples')
    assert not s.is_valid(a|dict(recommendation='HR')) and not s.is_valid(b|dict(scope='family_0.99'))
    assert a['recommendation'] is None and c['error'] in data('phase_10_error_contract')['codes']

def test_44_50_safety(tmp_path):
    assert 'deferred' in j('6b','deferred_historical_requirements')['state'].lower()
    verify(read(rc(12))['outputs'])
    f=tmp_path/'sample'
    f.write_bytes(b'abc')
    m={'sample':sha(f)}
    b=dict(files=[dict(path='sample',bytes=3,sha256=m['sample'])],file_count=1,total_bytes=3)
    payload(tmp_path,b,m)
    for bad in [b|dict(total_bytes=4),b|dict(files=[]),b|dict(files=b['files']*2)]:
        with pytest.raises(ValueError):payload(tmp_path,bad,m)
    f.write_bytes(b'abd')
    with pytest.raises(ValueError):verify(m,tmp_path)
    with pytest.raises(ValueError):safe('../escape')
    assert classify('x.pt',1)=='EXCLUDE_DATABASE_OR_MODEL' and classify('.env',2)=='EXCLUDE_CREDENTIAL_OR_SECRET'
