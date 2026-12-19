"""Compact native review release checks. No database initialization or model calls."""
from contextlib import ExitStack
from time import perf_counter
import argparse
from pathlib import Path
from jsonschema import Draft202012Validator

from review_phase_6_5 import (
    ROOT, OUT as PRIOR, PREV, FIXTURE, CORRECTED, V1, ARCHIVE, STATE, IDENTITY, Mode,
    Request, Package, route, native, examples, fixture, language, select, verify_package,
    read_json, write_json, config, key, file_sha, require, log, EvidenceStore, VectorStore,
    make_payload, objects, states, vector_consistency, point_id, JUNG)

OUT = ROOT/'reports/phase_6_6'
RELEASE = 'reclaim-scientific-rag-review-v1.0'


def save(name, data):
    write_json(OUT/(name+'.json'), data)


def freeze_check():
    manifest = read_json(OUT/'release_manifest.json')
    require(manifest['release_id']==RELEASE, 'Unknown release')
    for path,digest in manifest['fingerprints'].items():
        file = (ROOT/path).resolve()
        require(file.is_relative_to(ROOT) and file_sha(file)==digest, 'Release drift: '+path)


def snapshot(schema, collection, pin, signature):
    settings = dict(config('qdrant'),deployment='server',collection=collection)
    with ExitStack() as stack:
        db=stack.enter_context(EvidenceStore(postgres=True,initialize=False,
            postgres_schema=None if schema=='public' else schema,expected_postgres_identity=(*IDENTITY,schema)))
        db.execute('SET default_transaction_read_only = on')
        require(db.execute("SELECT current_setting('transaction_read_only'),inet_server_port()").fetchone()==('on',5432),'Unsafe SQL routing')
        meta=db.payload('index_versions','collection',collection)
        require(meta['embedding_signature']==signature and meta['collection']==collection,'Signature or collection drift')
        v=stack.enter_context(VectorStore(STATE/settings['directory'],settings,meta['dense_dimension'],create=False))
        rows={r['evidence_id']:r for r in db.scan_evidence()}
        payloads={str(p.id):p.payload for p in v.points()}
        stats=dict(records=len(rows),points=len(payloads),evidence_hash=key(rows),payload_hash=key(payloads))
        require(all(pin[k]==value for k,value in stats.items()),'Snapshot mismatch')
        chunks=objects(db,'document_chunks','chunk_id')
        sources=objects(db,'sources','source_id')
        expected={point_id(i):make_payload(c,sources,rows,signature) for i,c in chunks.items()}
        registered=states(db,collection)
        checks=vector_consistency(expected,payloads,registered,set(rows),{r[0] for r in db.execute('SELECT document_id FROM documents')})
        require(set(registered)==set(chunks) and checks['matching_vectors']==len(payloads)
                and not any(v for k,v in checks.items() if k!='matching_vectors'),'Index integrity failure')
        return dict(**stats,schema=schema,collection=collection,checks=checks,signature=signature,read_only=True)


def observation(inv):
    Draft202012Validator(read_json(FIXTURE.with_name('phase_6_interface.json'))).validate(inv)
    return [{k:c[k] for k in ('component_id','detected_component_class')} for c in inv['components']]


def accept(p):
    expected={'Cu':('17.1',0.171),'Au':('0.0967',0.000967),'Ag':('0.0162',0.000162)}
    require(p.coverage=='complete' and len(p.evidence_records)==3 and p.request.assumptions
            and p.scenario_type=='CONDITIONAL_LITERATURE_SCENARIO','Missing conditional study')
    for r in p.evidence_records:
        loc=r.source_locator
        require(r.source_doi==JUNG and loc==dict(table='Table 2',page=2,row='Contents (%)',column=r.material)
                and r.original_unit=='%' and r.normalized_unit=='kg/kg'
                and (r.original_value,r.normalized_mass_fraction)==expected[r.material]
                and r.uncertainty_value is None and r.uncertainty_origin=='unknown','Jung control failure')
        e=p.eligibility[r.material]
        require(e.scenario_eligibility and not e.sample_estimation_eligibility and not e.monte_carlo_eligibility,'Unsafe eligibility')


def check_package(q,inv,lookup,rows,raw,validator):
    p=select(q,rows,inv,mode=Mode.REVIEW)
    require(p.component_inventory==observation(inv) and p.inventory_fingerprint==key(inv),'Observation mismatch')
    validator.validate(p.model_dump(mode='json'))
    require(verify_package(p.model_dump_json(),rows,inv)==p,'Source replay mismatch')
    for r in p.evidence_records:
        require(lookup.evidence({'evidence_id':r.evidence_id})==[raw[r.evidence_id]],'Missing active evidence')
        ref=lookup.provenance(r.evidence_id)
        require(ref['source']['doi'].lower()==r.source_doi and ref['evidence']['source_locator']==r.source_locator
                and ref['source']['source_fingerprint']==r.source_fingerprint,'Unresolved citation')
    return p


def run(fresh):
    start=perf_counter()
    inv=fixture()
    schema=read_json(PRIOR/'phase_7_interface_schema.json')
    require(Package.model_json_schema()==schema,'Contract drift')
    validator=Draft202012Validator(schema)
    inventories={'fixture':inv}
    if fresh:
        fresh_inv,=read_json(fresh)
        require(fresh_inv['processing_status']=='complete','Partial fresh OCR')
        inventories['fresh']=fresh_inv
    pins=read_json(PREV/'database_isolation.json')
    signature=read_json(PREV/'embedding_reuse.json')['signature']
    stores=[('public',V1,pins['after']['public']),(ARCHIVE,ARCHIVE,pins['after'][ARCHIVE]),
            (CORRECTED,CORRECTED,pins['corrected'])]
    def scan(stage):
        result={}
        for i,(name,collection,pin) in enumerate(stores,1):
            result[name]=snapshot(name,collection,pin,signature)
            log(f'{stage}/5 | {i}/3 checked, {3-i} remaining | {name} payloads match')
        return result
    require(route()==('public',V1) and route(Mode.REVIEW)==(CORRECTED,CORRECTED),'Routing mismatch')
    log('1/5 | validated Phase 5 fixture and Phase 7 schema')
    before=scan(2)
    jobs=examples()
    with native(Mode.REVIEW) as (lookup,rows,raw):
        def evaluate(q,data=inv):
            return check_package(q,data,lookup,rows,raw,validator)
        integration={}
        for name,data in inventories.items():
            parsed=list(language('Report published copper, gold and silver concentrations for whole PCB.',data))
            require(len(parsed)==1 and parsed[0][0]['scope']=='study_specific'
                    and set(parsed[0][1].materials)=={'Cu','Au','Ag'},'Interpretation mismatch')
            q=Request(**{**jobs['conditional'].model_dump(),'materials':parsed[0][1].materials,
                         'measurement_basis':parsed[0][1].measurement_basis})
            p=evaluate(q,data)
            accept(p)
            require(p.evidence_ids==read_json(PRIOR/'example_packages/conditional.json')['evidence_ids'],'Evidence drift')
            sample=list(language('How many grams of copper are in my PCB?',data))[0][1]
            blocked=evaluate(sample,data)
            require(blocked.scenario_type=='INSUFFICIENT_EVIDENCE' and blocked.request.input_mass is None,'Sample leak')
            integration[name]=dict(inventory_hash=key(data),observations=len(p.component_inventory),
                observations_preserved=True,request_scope=parsed[0][0]['scope'],scenario_id=p.scenario_id,
                citation_count=len(p.evidence_ids),sample_blocked=True,count_to_mass=False)
            log(f'3/5 | {name} inventory and three citations verified')
        first=evaluate(jobs['conditional'])
        second=evaluate(jobs['conditional'])
        def stable(p):
            return key(p.model_dump(mode='json',exclude={'request_id'}))
        require(stable(first)==stable(second) and first.scenario_id==second.scenario_id,'Repeatability failure')
        require(first.model_dump(mode='json')==read_json(PRIOR/'example_packages/conditional.json'),'Phase 6.5 drift')
        controls={name:evaluate(jobs[name]) for name in ('partial','illustrative','missing_mass','incompatible','mms','arduino')}
        partial=controls['partial']
        require(partial.coverage=='partial' and partial.eligibility['Cu'].scenario_eligibility and
                not partial.eligibility['Au'].scenario_eligibility and
                any(r.material=='Au' and r.original_value is None and r.reported_symbol=='nd*' for r in partial.evidence_records),'Partial failure')
        require(controls['illustrative'].request.illustrative_fractions and not controls['illustrative'].evidence_ids
                and controls['missing_mass'].request.input_mass is None and
                all(controls[k].scenario_type=='INSUFFICIENT_EVIDENCE' for k in ('missing_mass','incompatible')),'Invalid inputs')
        supplied=evaluate(Request(**{**jobs['conditional'].model_dump(),'intent':'sample',
            'input_mass_origin':'user_supplied_unverified','assumptions':[]}))
        require(supplied.scenario_type=='INSUFFICIENT_EVIDENCE','Supplied field upgraded to verified')
        mms=controls['mms'].evidence_records[0]
        require(mms.original_value=='26.124' and mms.normalized_mass_fraction==0.26124 and mms.context_only,'MMS failure')
        restrictions=dict(arduino=sum(r['denominator']=='mass_subject_to_leaching' and r['measured_value'] is not None
            and r['experimental_conditions']['mass_inference_allowed'] is False for r in rows),
            mms=sum(r['measurement_basis']=='method_reference_metallic_mixture' and r['context_only_for_quantitative_inference'] for r in rows),
            nonquantified=sum(r['measured_value'] is None and r['normalized_value'] is None for r in rows))
        require(restrictions==dict(arduino=39,mms=5,nonquantified=9),'Restriction drift')
        try:
            select(jobs['conditional'],rows,inv)
        except ValueError as error:
            require('explicit REVIEW' in str(error),'Unexpected default rejection')
        else:
            raise ValueError('Review permission leaked')
    log('4/5 | repeat, interface and restrictions passed | no generation, no cache dependency')
    after=scan(5)
    require(before==after and route()==('public',V1),'Source drift')
    if not fresh and (OUT/'end_to_end_integration.json').exists():
        log('Fixture replay passed. Preserving the historical fresh-image release receipts.')
        return
    save('database_integrity',dict(before=before,after=after,unchanged=True,superseded_excluded=50,
         scope='Read-only counts, evidence and payload hashes and index checks. Existing native REVIEW gate also checks corrected weights. Prior v1/v2 weight comparisons reused from 6.4.1B.'))
    save('end_to_end_integration',dict(inventories=integration,scientific_default_blocked_review=True,production_activation_changed=False))
    save('reproducibility_validation',dict(first=stable(first),second=stable(second),identical=True,
         excluded=['request_id'],prior_package_equal=True,scenario_id=first.scenario_id,model_calls=0))
    save('phase_7_interface_acceptance',dict(accepted=True,schema=first.schema_version,
         schema_sha256=file_sha(PRIOR/'phase_7_interface_schema.json'),restrictions=restrictions,
         jung={r.material:dict(original=r.original_value,unit=r.original_unit,fraction=r.normalized_mass_fraction,
              locator=r.source_locator,evidence_id=r.evidence_id) for r in first.evidence_records},
         mms_cu_percent=mms.original_value,partial_cu_only=True,missing_mass_blocked=True,unknown_uncertainty_preserved=True,
         incompatible_basis_blocked=True,illustration_uncited=True,user_supplied_field='unverified regression input only',
         individual_estimation=False,monte_carlo=False))
    save('release_validation',dict(release=RELEASE,passed=True,native_seconds=perf_counter()-start,corpus_embeddings_generated=0))
    log('5/5 | release checks complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fresh-handoff',type=Path)
    parser.add_argument('--check-freeze',action='store_true')
    args=parser.parse_args()
    if args.check_freeze:
        freeze_check()
    run(args.fresh_handoff)
