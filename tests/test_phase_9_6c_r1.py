from scripts.overlay_phase_9_6c_r1 import isolated,approve,ROOT,tr,mapping
from hashlib import sha256
from pathlib import Path
import pytest,json

@pytest.fixture
def config():
    return tr.load_model_config(ROOT/'configs/yolo11s.yaml')

@pytest.mark.parametrize('status,expected',[(None,'PENDING'),('PENDING','PENDING'),('DENIED','DENIED'),('REVOKED','REVOKED')])
def test_closed_states(config,tmp_path,status,expected):
    d,p,r=isolated(tmp_path,config,status)
    s=tr.real_preflight(d,config)
    assert s['dataset_technical']==s['model_technical']=='READY'
    assert s['academic_use_policy']['status']==expected
    assert s['production_training']=='BLOCKED'
    with pytest.raises(PermissionError,match=expected):tr.require_real_preflight(s)

@pytest.mark.parametrize('defect',['malformed','unknown','scope','identity','missing','digest','operations','pending_with_approval'])
def test_invalid_decision(tmp_path,config,defect):
    d,p,r=isolated(tmp_path,config)
    approve(p,r)
    x=json.loads(p.read_text())
    if defect=='unknown':x['status']='OTHER'
    if defect=='scope':x['scope']='commercial'
    if defect=='identity':x['upstream_revision']='unbound'
    if defect=='missing':del x['approval']['research_purpose']
    if defect=='digest':x['approval']['evidence_sha256']='0'*64
    if defect=='operations':x['approval']['allowed_operations'].append('publish')
    if defect=='pending_with_approval':x['status']='PENDING'
    p.write_text('{' if defect=='malformed' else json.dumps(x))
    with pytest.raises(ValueError):tr.real_preflight(d,config)

def test_transitions(tmp_path,config):
    d,p,r=isolated(tmp_path,config)
    for approved in [False,True,False,True]:
        if approved:approve(p,r)
        else:p.write_text(json.dumps(r))
        state=tr.real_preflight(d,config)
        assert state['verified_copyright_authorization']=='UNVERIFIED'
        if approved:
            tr.require_real_preflight(state)
            assert state['production_training']=='READY'
            assert state['academic_use_policy']['dataset_redistribution']=='RESTRICTED'
        else:
            with pytest.raises(PermissionError,match='PENDING'):tr.require_real_preflight(state)
    cfg=config|{'production':config['production']|{'selected':config['production']['selected']|{'batch':-1}}}
    with pytest.raises(PermissionError,match='technical'):tr.require_real_preflight(tr.real_preflight(d,cfg))

def test_missing_readiness(tmp_path,config):
    d,p,r=isolated(tmp_path,config)
    approve(p,r)
    d.path('readiness_receipt').rename(tmp_path/'withheld.json')
    with pytest.raises(FileNotFoundError):tr.real_preflight(d,config)

def test_r1_evidence():
    out=ROOT/'reports/phase_9_6c_r1'
    files=json.loads((out/'original_test_preservation.json').read_text())['files']
    assert len(files)==len(mapping)==2
    for x in files:
        assert sha256(Path(x['backup']).read_bytes()).hexdigest()==sha256((ROOT/x['path']).read_bytes()).hexdigest()==x['sha256']
    assert sha256((ROOT/'reports/phase_9_6c/artifact_fingerprints.json').read_bytes()).hexdigest()=='4b71e9e186ff689f9bf4b9b8c8ba3afc999a913ad0a92d3365a45c7aa727e3ce'
