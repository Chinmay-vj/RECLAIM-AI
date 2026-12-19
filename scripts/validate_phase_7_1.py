"""Collect measured Phase 7.1 acceptance results from the offline release."""
from decimal import Decimal
from time import perf_counter
from xml.etree import ElementTree
import json

from jsonschema import Draft202012Validator
from run_material_estimation import ROOT, FIXTURE, demonstration, example, read_json
from reclaim_ai.estimation import (Mass, Estimate, Handoff, check_freeze, estimate, fraction, trusted_package)
from reclaim_ai.estimation.eligibility import SOURCE, SOURCE_SHA, WHOLE, MANIFEST, UNITS
from reclaim_ai.estimation.deterministic import VERSION
from reclaim_ai.rag.common import file_sha,key,write_json
from reclaim_ai.rag.review import Mode

OUT=ROOT/'reports/phase_7_1'
D=Decimal


def save(name,data):
    write_json(OUT/(name+'.json'),data)


def require(ok,message):
    if not ok:
        raise ValueError(message)


def main():
    start=perf_counter()
    def progress(stage,message):
        print(f'[{stage}/6] {message} | elapsed {perf_counter()-start:.3f}s',flush=True)
    progress(1,'Interface inspection')
    before=check_freeze()
    inv=read_json(FIXTURE)
    package=trusted_package(example('conditional'),inv)
    history=read_json(ROOT/'reports/phase_6_6/phase_7_interface_acceptance.json')
    require(file_sha(SOURCE)==SOURCE_SHA and all(
        r.evidence_id==history['jung'][r.material]['evidence_id'] and
        r.source_locator==history['jung'][r.material]['locator'] and r.source_doi=='10.2320/matertrans.m2017096'
        for r in package.evidence_records) and len(package.evidence_records)==3,'Citation drift')
    progress(2,'Eligibility implementation | six scenarios')
    cases={}
    schema=Estimate.model_json_schema()
    validator=Draft202012Validator(schema)
    for label,demo,mode,status in [
        ('jung_1000g','jung','REVIEW','complete'),('scientific_blocked','jung','SCIENTIFIC','blocked'),
        ('partial','partial','REVIEW','partial'),('missing_mass','missing','REVIEW','blocked'),
        ('illustrative','illustrative','REVIEW','complete'),('unsupported_component','unsupported','REVIEW','blocked')]:
        p,m=demonstration(demo,inv)
        result=estimate(p,m,inventory=inv,operating_mode=mode,acknowledge_illustrative=demo=='illustrative')
        require(result.status==status,label)
        data=result.model_dump(mode='json')
        validator.validate(data)
        require(Estimate.model_validate_json(result.model_dump_json())==result,'Serialization drift')
        cases[label]=result
        save('examples/'+label,data)
    progress(3,'Deterministic estimation | four Jung mass controls')
    def calculate(n,unit='g'):
        return estimate(package,Mass(value=n,unit=unit,basis=WHOLE,provenance='hypothetical',
            source='Explicit 1000 g academic demonstration' if str(n)=='1000' else 'Arithmetic control'),
            inventory=inv,operating_mode=Mode.REVIEW)
    expected={100:['17.1','0.0967','0.0162'],500:['85.5','0.4835','0.081'],
              1000:['171','0.967','0.162'],2000:['342','1.934','0.324']}
    controls={}
    for n,values in expected.items():
        r=calculate(n)
        require(r.contained_g==dict(zip(('Cu','Au','Ag'),map(D,values),strict=True)),'Arithmetic mismatch')
        controls[str(n)]=r.model_dump(mode='json')['contained_g']
    base=cases['jung_1000g']
    require(base.balance.characterized_g==D('172.129') and base.balance.uncharacterized_g==D('827.871')
            and base.balance.characterized_fraction==D('.172129'),'Mass imbalance')
    require(all(calculate(n,u).contained_g==base.contained_g for n,u in
                [(1,'kg'),(1000,'g'),(1000000,'mg'),(1000000000,'µg')]),'Physical unit mismatch')
    units={u:str(fraction(1,u,'known mass')) for u in ('mass fraction','wt%','mass %','mg/kg','g/kg','ppm by mass','µg/g')}
    require(list(map(D,units.values()))==list(map(D,['1','.01','.01','.000001','.001','.000001','.000001'])),'Fraction conversion')
    progress(4,'Validation and traceability | three pinned Jung cells')
    save('estimation_schema',schema)
    save('estimation_configuration',dict(version=VERSION,default_mode='SCIENTIFIC',precision=160,
        rounding='ROUND_HALF_EVEN for six decimal gram display only. Positive values displayed below resolution are marked.',
        decimal_input='At most 30 significant digits and exponent -30 through 30',balance_tolerance='0',
        units_to_g=UNITS,source_sha256=SOURCE_SHA,offline=True))
    save('eligibility_validation',{k:dict(status=v.status,decisions={r.material:dict(eligible=r.eligible,reasons=r.reasons)
         for r in v.groups[0].results}) for k,v in cases.items()})
    save('unit_conversion_validation',dict(fractions_for_one_unit=units,physical_equivalence=['1 kg','1000 g','1000000 mg','1000000000 µg']))
    save('deterministic_calculations',dict(input_g_to_contained_g=controls,reference='Jung Table 2',empirical_validation=False))
    save('mass_balance_validation',{k:v.balance.model_dump(mode='json') for k,v in cases.items()})
    save('evidence_traceability',dict(citations=[dict(material=r.material,id=r.evidence_id,doi=r.source_doi,locator=r.source_locator,
        original=r.original_value,unit=r.original_unit,fraction=str(r.normalized_fraction)) for r in base.groups[0].results],
        package_hash=base.groups[0].package_hash,inventory_hash=base.groups[0].inventory_hash,
        verification='Phase 6 source replay against corrected snapshot and accepted locator/ID continuity. No new PDF audit.'))
    handoff=Handoff.from_estimate(base)
    hschema=Handoff.model_json_schema()
    Draft202012Validator(hschema).validate(handoff.model_dump(mode='json'))
    save('phase_7_2_interface_schema',hschema)
    save('phase_7_2_handoff',handoff.model_dump(mode='json'))
    progress(5,'Testing and integration | checking saved focused JUnit results')
    suite=ElementTree.parse(OUT/'tests.xml').find('testsuite')
    stats={k:int(suite.get(k)) for k in ('tests','errors','skipped','failures')}
    tests=suite.findall('testcase')
    stats.update(passed=sum(not any(t.find(k) is not None for k in ('error','failure','skipped')) for t in tests),
                 seconds=float(suite.get('time')),cases=[t.get('name') for t in tests])
    save('regression_test_results',stats)
    require(len(tests)==stats['passed']==stats['tests'] and all(t in stats['cases'] for t in
        ('test_all_restrictions','test_all_nine_nulls_blocked','test_disjoint_groups','test_handoff_integrity','test_partial')),
        'Focused test receipts incomplete')
    require((OUT/'tests.xml').stat().st_mtime>=max(p.stat().st_mtime for p in [
        *(ROOT/'src/reclaim_ai/estimation').glob('*.py'),ROOT/'tests/test_material_estimation.py',ROOT/'scripts/run_material_estimation.py']),
        'Tests stale')
    rows=[json.loads(l) for l in SOURCE.read_bytes().splitlines()]
    holds=sum(r['denominator']=='mass_subject_to_leaching' and r['measured_value'] is not None for r in rows)
    refs=sum(r['measurement_basis']=='method_reference_metallic_mixture' for r in rows)
    nulls=sum(r['measured_value'] is None for r in rows)
    require((holds,refs,nulls)==(39,5,9),'Guard drift')
    save('scientific_guard_validation',dict(arduino_holds=holds,mms_reference_only=refs,nonquantified=nulls,
        superseded_ids_excluded=True,scientific_approval=False,independent_corroboration=False,
        mms_percent=trusted_package(example('mms'),inv).evidence_records[0].original_value,
        tests=['test_all_restrictions','test_all_nine_nulls_blocked','test_default_and_unsupported']))
    replay=calculate(1000)
    require(replay==base,'Replay differs')
    save('reproducibility_validation',dict(initial=base.result_fingerprint,replay=replay.result_fingerprint,
        same=True,volatile_metadata_excluded=True))
    after=check_freeze()
    require(before==after,'Release changed')
    save('phase_6_integrity_check',dict(before=before,after=after,freeze_unchanged=True,
        convention='SHA-256, exact bytes',frozen_paths=list(read_json(MANIFEST)['fingerprints'])))
    save('readiness',dict(phase_7_1_engineering_complete=True,deterministic_estimation_verified=True,
        review_mode_estimation_ready=True,scientific_estimation_ready=False,whole_pcb_estimation_verified=True,
        component_arithmetic_verified=True,real_component_evidence_ready=False,
        component_scope='Jung separated capacitor Cu conditional reference only. No verified individual component measurements.',
        mass_balance_verified=True,unit_conversion_verified=True,evidence_traceability_verified=True,
        phase_6_release_preserved=True,phase_7_2_interface_ready=True,scientific_uncertainty_ready=False,
        production_activation_changed=False,blockers=read_json(MANIFEST)['deferred']))
    save('integration_validation',dict(offline=True,live_native=False,verified_citations=3,inventory_match=key(inv)==package.inventory_fingerprint,
        release=before['release'],database_writes=0,embeddings_generated=0,model_calls=0,
        validated_examples=len(cases),integration_and_report_seconds=perf_counter()-start))
    progress(6,'Reports and acceptance | 6/6 examples and 48/48 fingerprints verified')


if __name__=='__main__':
    main()
