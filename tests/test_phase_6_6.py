"""Focused offline release controls using the existing versioned contract."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import verify_review_release as release


def control():
    return release.Package.model_validate_json((release.PRIOR/'example_packages/conditional.json').read_bytes())


def test_review_contract():
    assert release.Package.model_json_schema()==release.read_json(release.PRIOR/'phase_7_interface_schema.json')
    release.accept(control())


@pytest.mark.parametrize('field,value',[('original_value','0.759'),('normalized_mass_fraction',0.0),
                                         ('source_doi','unrelated'),('uncertainty_value','0')])
def test_control_drift(field,value):
    p=control()
    changed=p.evidence_records[0].model_copy(update={field:value})
    with pytest.raises(ValueError):
        release.accept(p.model_copy(update={'evidence_records':[changed,*p.evidence_records[1:]]}))


def test_preserved_observations():
    inv=release.fixture()
    package=control()
    assert release.observation(inv)==package.component_inventory
    assert release.key(inv)==package.inventory_fingerprint
    assert package.request.input_mass_origin=='hypothetical'
    assert release.examples()['missing_mass'].input_mass is None


def test_default_after_review():
    assert release.route('REVIEW')==(release.CORRECTED,release.CORRECTED)
    assert release.route()==('public',release.V1)
    with pytest.raises(ValueError):
        release.route('archived')


def test_freeze_rejects_changed_bytes(tmp_path,monkeypatch):
    monkeypatch.setattr(release,'ROOT',tmp_path)
    monkeypatch.setattr(release,'OUT',tmp_path)
    f=tmp_path/'fixture'
    f.write_bytes(b'initial')
    release.write_json(tmp_path/'release_manifest.json',dict(release_id=release.RELEASE,fingerprints={'fixture':release.file_sha(f)}))
    release.freeze_check()
    f.write_bytes(b'changed')
    with pytest.raises(ValueError):
        release.freeze_check()

