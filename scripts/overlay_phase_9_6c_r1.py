"""Opt-in R1 overlay. Only the two pinned pytest nodes are replaced."""
from dataclasses import replace
from types import SimpleNamespace
from hashlib import sha256
from pathlib import Path
import json,inspect,pytest
from reclaim_ai import detection_data as data, yolo11s_training as tr
from reclaim_ai.config import load_config
from reclaim_ai.academic_use import APPROVAL_RECORD

ROOT=Path(__file__).resolve().parents[1]
def isolated(tmp_path,config,status='PENDING'):
    d=data.load_config_file(ROOT/config['dataset_config'],load_config())
    base=tmp_path/'isolated'
    for k in [d.settings[k] for k in ('freeze_receipt','readiness_receipt','authorization_evidence','taxonomy')]+['configs/dataset_readiness_sources.yaml','reports/phase_4_1_technical/technical_readiness.json','reports/phase_4_3/technical_readiness.json','reports/phase_4_3/recommended_configuration.json']:
        f=base/k
        assert f.resolve().is_relative_to(base.resolve())
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_bytes((ROOT/k).read_bytes())
    d=replace(d,project_root=base,dataset_root=base/'no-images',label_root=base/'no-labels',workspace=base/'scratch')
    auth=d.path('authorization_evidence')
    a=data.read_json(auth)
    a['identity']['upstream_revision']='fixture-only-R1'
    auth.write_text(json.dumps(a))
    record=dict(schema_version=2,scope='internal_academic_detection',snapshot_id=d.settings['snapshot_id'],freeze_version=data.read_json(d.path('freeze_receipt'))['snapshot_version'],upstream_revision='fixture-only-R1',status=status,approval=None)
    path=base/APPROVAL_RECORD
    path.parent.mkdir(parents=True)
    if status is not None:path.write_text(json.dumps(record))
    return d,path,record

def approve(path,record):
    evidence=path.parent/'approval_evidence/test.txt'
    evidence.parent.mkdir(exist_ok=True)
    evidence.write_bytes(b'Synthetic fixture only. No real authorization.')
    a=dict(approver_name='TEST ONLY',approver_role='PROJECT_OWNER',institution='fixture',approved_on='2020-01-01',research_purpose='test parsing only',allowed_operations=['stage','train','evaluate'],acknowledges_unverified_rights=True,institutional_requirement='NOT_REQUIRED',institutional_approval=None,license_review='NO_KNOWN_PROHIBITION',evidence_path='reports/phase_4_4/approval_evidence/test.txt',evidence_sha256=sha256(evidence.read_bytes()).hexdigest())
    path.write_text(json.dumps(record|dict(status='APPROVED',approval=a)))

def guard(monkeypatch,d):
    def stop(*args,**kwargs):pytest.fail('Forbidden downstream call')
    from ultralytics.models.yolo import detect
    for module,fields in [(data,['source_file']),(tr,['urlopen','load_inventory','production_gpu_preflight','pretrained_receipt','training_options','stage_dataset','DetectionModel']),(detect,['DetectionTrainer']),(tr.torch,['load'])]:
        for name in fields:monkeypatch.setattr(module,name,stop)
    forbidden={(d.project_root/k).resolve() for k in d.settings['manifests'].values()}
    old=Path.open
    def restricted(p,*args,**kwargs):
        if p.resolve() in forbidden or p.suffix in ('.pt','.pth'):stop()
        return old(p,*args,**kwargs)
    monkeypatch.setattr(Path,'open',restricted)

def pending(tmp_path,monkeypatch):
    config=tr.load_model_config(ROOT/'configs/yolo11s.yaml')
    d,_,_=isolated(tmp_path,config)
    guard(monkeypatch,d)
    before=set(tmp_path.rglob('*'))
    state=tr.real_preflight(d,config)
    assert state['academic_use_policy']['status']=='PENDING'
    assert state['dataset_technical']==state['model_technical']=='READY'
    assert state['verified_copyright_authorization']=='UNVERIFIED'
    assert state['production_training']=='BLOCKED'
    with pytest.raises(PermissionError,match='authorization is PENDING'):data.load_inventory(d)
    with pytest.raises(PermissionError,match='authorization is PENDING'):tr.prepare_pretrained_weights(d,config,tmp_path/'yolo11s.pt')
    assert set(tmp_path.rglob('*'))==before

def blocked(config,tmp_path,monkeypatch):
    d,p,r=isolated(tmp_path,config)
    guard(monkeypatch,d)
    before=set(tmp_path.rglob('*'))
    state=tr.real_preflight(d)
    assert state['authorization']=='CONDITIONAL'
    assert state['academic_use_policy']['status']=='PENDING'
    assert state['dataset_technical']=='READY' and state['production_training']=='BLOCKED'
    with pytest.raises(PermissionError,match='authorization is PENDING'):
        tr.run_training(SimpleNamespace(checkpoints_dir=tmp_path),d,config,run_name='blocked',scope='production')
    assert set(tmp_path.rglob('*'))==before
    approve(p,r)
    tech=d.project_root/'reports/phase_4_1_technical/technical_readiness.json'
    tech.write_text(json.dumps(data.read_json(tech)|dict(dataset_technical='BLOCKED')))
    state=tr.real_preflight(d,config)
    assert state['academic_use_policy']['status']=='APPROVED'
    assert state['dataset_technical']==state['production_training']=='BLOCKED'
    with pytest.raises(PermissionError,match='technical'):tr.require_real_preflight(state)

mapping={'tests/test_yolo11s_production.py::test_pending_policy_precedes_manifest_and_weight_access':(pending,'e76a2ebf8c4c2765be4438ffbc20c003d5291dd2c63d78cce729675645a9bf76'),
         'tests/test_yolo11s_training.py::test_real_gate_stops_before_inventory_or_run_creation':(blocked,'f04cd2b2ddf4a5c1c380fabfcc219b1d87f2d4ceb762830c987bad5eab39dac4')}
def pytest_addoption(parser):
    parser.addoption("--phase9-checkout", action="store_true")

def pytest_collection_modifyitems(items):
    from scripts.phase9_identity import verify
    for item in items:
        if item.nodeid in mapping:
            fn,h=mapping[item.nodeid]
            try:
                verify(ROOT, item.nodeid.split("::")[0], item.path, h, item.config.getoption("--phase9-checkout"))
            except (OSError, ValueError, KeyError) as exc:
                raise pytest.UsageError("R1 protected source drift") from exc
            if inspect.signature(item.obj)!=inspect.signature(fn):
                raise pytest.UsageError('R1 source or fixture drift')
            item.obj=fn
            item.user_properties.append(('R1_overlay',fn.__name__))
