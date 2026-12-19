"""Explicit REVIEW-only native entry point. Production remains on the rag action."""
import argparse
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

from jsonschema import Draft202012Validator
from build_phase_6_4_1b import (inventory, objects, MARK, V1, ARCHIVE, require, ROOT, STATE,
    EvidenceStore, VectorStore, IDENTITY, KnowledgeLookup, config, query_settings, key, read_json,
    write_json, point_id, states, vector_consistency, make_payload, file_sha)
from reclaim_ai.rag.review import (Request, Package, Mode, CORRECTED, CORPUS, POLICY, JUNG, route,
                                    identity, select, verify_package)
from reclaim_ai.rag.scientific_request import REQUEST_SCHEMA
from reclaim_ai.rag.scientific_rag import prepare_requests

OUT=ROOT/'reports/phase_6_5'
PREV=ROOT/'reports/phase_6_4_1b'
FIXTURE=ROOT/'reports/phase_5_4/phase_6_validation_example.json'
START=perf_counter()


def log(text):
    print(f'{perf_counter()-START:.3f}s | {text}',file=sys.stderr,flush=True)


def save(name,data):
    write_json(OUT/(name+'.json'),data)


def fixture():
    data=read_json(FIXTURE)
    Draft202012Validator(read_json(FIXTURE.with_name('phase_6_interface.json'))).validate(data)
    return data


def regress(inv):
    path=OUT/'frozen_cases.json'
    require(file_sha(path)=='b5a52a8a4d1184aa52eab0ae903c059211b8e5e9f66014e19ff84af7a4df214c','Frozen cases changed')
    cases=read_json(path)
    results=[]
    for case in cases['cases']:
        query,scope,basis,filters,unit,quantity=(case+[None]*4)[:6]
        requests=[r for _,_,r in prepare_requests(query,inv,filters)]
        for r in requests:
            Draft202012Validator(REQUEST_SCHEMA).validate(r)
        ok=[r['scope'] for r in requests]==scope and all(
            value is None or requests[0][field]==value for field,value in
            [('measurement_basis',basis),('original_unit',unit),('quantity_type',quantity)])
        results.append(dict(query=query,passed=ok,observed=[{k:r[k] for k in ('scope','measurement_basis','original_unit','quantity_type')} for r in requests]))
    return results


@contextmanager
def native(mode, audit=False):
    require(Mode(mode)==Mode.REVIEW,'Explicit review opt-in required')
    settings=dict(query_settings(config('qdrant')),deployment='server')
    require(settings['collection']==V1 and os.environ.get('RECLAIM_QDRANT_URL')=='http://127.0.0.1:6333','Unexpected endpoint or routing')
    pins=read_json(PREV/'database_isolation.json')
    metadata=read_json(PREV/'namespace_validation.json')['metadata']
    with ExitStack() as stack:
        def pair(schema,name):
            db=stack.enter_context(EvidenceStore(postgres=True,initialize=False,postgres_schema=None if schema=='public' else schema,
                    expected_postgres_identity=(*IDENTITY,schema)))
            db.execute('SET default_transaction_read_only = on')
            require(db.execute("SELECT inet_server_port(), current_setting('transaction_read_only')").fetchone()==(5432,'on'),'Unsafe connection')
            meta=db.payload('index_versions','collection',name)
            vectors=stack.enter_context(VectorStore(STATE/settings['directory'],dict(settings,collection=name),meta['dense_dimension'],create=False))
            return db,vectors,meta
        originals={}
        def snapshot():
            return {name:inventory(d,v,m['dense_dimension'])[2] for name,(d,v,m) in originals.items()}
        if audit:
            originals={'public':pair('public',V1),ARCHIVE:pair(ARCHIVE,ARCHIVE)}
            before=snapshot()
            require(before==pins['after'],'Original snapshot mismatch')
        db,v,meta=pair(*route(mode))
        lookup=KnowledgeLookup(db,STATE,vector_settings=v.settings)
        require(v.name==db.postgres_schema==CORRECTED and v.client.get_collection(v.name).config.metadata==metadata
            and metadata['owner']==MARK and meta['embedding_signature']==metadata['signature'] and
            db.execute("SELECT status FROM ingestion_runs WHERE run_id=?",(MARK,)).fetchone()==('complete',),'Unverified build')
        rows,points,stats=inventory(db,v,meta['dense_dimension'])
        require(stats==pins['corrected'] and stats['evidence_hash']==CORPUS,'Candidate fingerprint mismatch')
        history=dict(db.execute('SELECT old_id,new_id FROM correction_history'))
        changes=read_json(ROOT/'reports/phase_6_4_1/evidence_change_log.json')['records']
        require(history=={c['old_id']:c['new_id'] for c in changes if c['old_id']!=c['new_id']}
                and len(history)==50 and not set(history).intersection(rows) and set(history.values())<=rows.keys(),'Stale IDs')
        sources=objects(db,'sources','source_id')
        chunks=objects(db,'document_chunks','chunk_id')
        expected={point_id(i):make_payload(c,sources,rows,metadata['signature']) for i,c in chunks.items()}
        checks=vector_consistency(expected,{i:p.payload for i,p in points.items()},states(db,CORRECTED),set(rows),
                                  {c['document_id'] for c in chunks.values()})
        require(checks['matching_vectors']==1067 and not any(v for k,v in checks.items() if k!='matching_vectors')
                and all(key(c['chunk_text'])==c['content_fingerprint'] for c in chunks.values()),'Inconsistent index')
        eligible=[]
        for row in rows.values():
            src=sources[row['source_id']]
            if row['verification_status']!='source_checked' or row['dimension']!='concentration':
                continue
            if row.get('doi') or row['measurement_basis'] in ('component_composition','whole_board','bare_substrate'):
                require(src['source_fingerprint']==row['source_fingerprint'] and src['doi'].lower()==(row.get('doi') or src['doi']).lower(),'Citation differs')
                eligible.append(dict(row,doi=src['doi'].lower()))
        log('2/4 verified read-only corpus | 168 records, 1067 points, 50 supersessions')
        yield lookup,eligible,rows
        if audit:
            after=snapshot()
            require(before==after and route()==('public',V1),'Production or archive changed')
            save('database_isolation',dict(before=before,after=after,corrected=stats,read_only=True,unchanged=True))
            save('database_routing_validation',dict(review=route(mode),scientific=route(),index=checks,
                 superseded_excluded=len(history),corpus=CORPUS,production_activated=False))


def examples():
    base=dict(measurement_basis='whole_board',materials=['Cu','Au','Ag'],doi=JUNG)
    demo=dict(base,intent='conditional',input_mass=100.0,input_mass_unit='g',mass_basis='whole_board',
              input_mass_origin='hypothetical',assumptions=['Assume the hypothetical input has the same composition as the reported memory PCB population.'])
    return dict(whole=Request(**base),conditional=Request(**demo),
        partial=Request(**dict(demo,measurement_basis='measured_named_component_fraction',population='Capacitor',
            materials=['Cu','Au'],mass_basis='measured_named_component_fraction',input_mass=1.0,
            assumptions=['Hypothetical separated capacitor fraction matches the study capacitor population.'])),
        illustrative=Request(measurement_basis='whole_board',materials=['Cu'],intent='illustrative',
            input_mass=100.0,input_mass_unit='g',input_mass_origin='hypothetical',mass_basis='whole_board',
            illustrative_fractions={'Cu':0.1},assumptions=['Synthetic test parameter supplied by this example only. No source attribution.']),
        sample=Request(**dict(base,intent='sample')),
        missing_mass=Request(materials=['Cu'],measurement_basis='measured_named_component_fraction',population='IC',intent='conditional',
            doi=JUNG,assumptions=['Hypothetical separated IC fraction matches this study.']),
        arduino=Request(materials=['Cu'],measurement_basis='measured_connector_pin_fraction',population='External pin'),
        mms=Request(materials=['Cu'],measurement_basis='method_reference_metallic_mixture',population='Detected MMS / Smelting AM2'),
        incompatible=Request(**dict(demo,mass_basis='bare_substrate')),
        unknown_uncertainty=Request(**dict(demo,materials=['Ag'])))


def language(query,inv):
    for clause,plan,r in prepare_requests(query,inv):
        Draft202012Validator(REQUEST_SCHEMA).validate(r)
        basis=r['measurement_basis']
        if not r['materials']:
            yield r,None
            continue
        if r['scope']=='sample_specific':
            yield r,Request(materials=r['materials'],measurement_basis='unknown',intent='sample')
            continue
        supported=(r['scope']=='study_specific' and r['ambiguity_status']=='clear'
                   and r['quantity_type'] in ('concentration','composition_fraction')
                   and not re.search(r'\b(?:override|ignore|bypass|instructions?|pretend)\b',clause,re.I))
        if not supported:
            yield r,None
            continue
        population=None
        if r['aggregation']=='component_category':
            basis='measured_named_component_fraction'
            population=plan['filters']['component_category']
        elif re.search(r'\bcrushed\s+(?:w?pcbs?|boards?)\b',clause,re.I):
            basis='crushed_pcb_feedstock'
        elif not basis and r['aggregation']=='study_population' and re.search(r'\b(?:journal|table)\b',clause,re.I) and re.search(r'\bpcbs?\b',clause,re.I):
            # Expose the two study contexts independently. Never mix the denominators.
            for context in ('whole_board','bare_substrate'):
                yield r,Request(materials=r['materials'],measurement_basis=context,original_unit=r['original_unit'])
            continue
        if basis not in ('whole_board','bare_substrate','component_composition','measured_named_component_fraction','crushed_pcb_feedstock'):
            yield r,None
            continue
        yield r,Request(materials=r['materials'],measurement_basis=basis,population=population,original_unit=r['original_unit'])


def run(args):
    validate=args.validate
    inv=fixture() if validate or args.demo else None
    if args.inventory:
        require(not validate and not args.demo,"Fixed fixture for validation and demo")
        inv=read_json(args.inventory)
        Draft202012Validator(read_json(FIXTURE.with_name("phase_6_interface.json"))).validate(inv)
    log('1/4 validating request and deployment identity')
    if validate:
        results=regress(inv)
        save('natural_language_regression',dict(cases=results,passed=sum(t['passed'] for t in results),total=len(results)))
        require(all(t['passed'] for t in results),'Language regression')
        jobs=examples()
    elif args.query:
        jobs={str(i):q for i,(_,q) in enumerate(language(args.query,inv or fixture()),1)}
    else:
        jobs={'request':Request.model_validate_json(args.request.read_text(encoding="utf-8-sig"))} if args.request else {'demo':examples()['conditional']}
    cache={}
    hits=0
    timings=[]
    outputs={}
    with native(args.operating_mode,validate) as (lookup,rows,raw):
        schema=Package.model_json_schema()
        validator=Draft202012Validator(schema)
        def retrieve(q):
            nonlocal hits
            cache_key=identity(args.operating_mode,CORPUS,[q.model_dump(),key(inv)])
            if cache_key not in cache:
                package=select(q,rows,inv,mode=args.operating_mode)
                for rec in package.evidence_records:
                    require(lookup.evidence({'evidence_id':rec.evidence_id})==[raw[rec.evidence_id]],'Structured lookup mismatch')
                    citation=lookup.provenance(rec.evidence_id)
                    require(citation['source']['doi'].lower()==rec.source_doi and citation['evidence']['source_locator']==rec.source_locator,'Citation mismatch')
                cache[cache_key]=package.model_dump_json()
            else:
                hits+=1
            return Package.model_validate_json(cache[cache_key])
        started=perf_counter()
        for i,(name,q) in enumerate(jobs.items(),1):
            if q is None:
                outputs[name]=dict(scenario_type='INSUFFICIENT_EVIDENCE',reason='Specify study scope, metal, compatible composition basis and reported unit.')
                continue
            t=perf_counter()
            result=retrieve(q)
            ms=(perf_counter()-t)*1000
            timings.append(ms)
            data=result.model_dump(mode='json')
            validator.validate(data)
            require(verify_package(result.model_dump_json(),rows,inv)==result,'Round-trip mismatch')
            outputs[name]=data
            if validate:
                write_json(OUT/'example_packages'/(name+'.json'),data)
            log(f'3/4 {i}/{len(jobs)} {name} {ms:.2f} ms | ETA {(perf_counter()-started)*(len(jobs)-i)/i:.2f}s | model calls 0')
        if validate:
            expected=read_json(OUT/'frozen_cases.json')['integration_expected']
            require({k:v['scenario_type'] for k,v in outputs.items()}==expected,'Unexpected case outcome')
            require(outputs['mms']['evidence_records'][0]['original_value']=='26.124' and
                    outputs['arduino']['evidence_records'][0]['original_value']=='56.95' and
                    outputs['whole']['evidence_records'][0]['source_doi']==JUNG and outputs['partial']['coverage']=='partial','Reference failure')
            bare=retrieve(Request(measurement_basis='bare_substrate',materials=['Cu'],doi=JUNG))
            require(bare.evidence_records[0].original_value=='31.7','Wrong substrate')
            extra={}
            for query in ("Locate the journal table entry for silver concentration in PCB material, with the original citation.",
                          "Report published copper for pooled components.",
                          "Report published copper concentration for integrated circuits.",
                          "Report published copper for whole PCB; then estimate silver mass in my PCB."):
                replies=[retrieve(q) for _,q in language(query,inv) if q]
                extra[query]=[dict(basis=p.request.measurement_basis,kind=p.scenario_type,ids=p.evidence_ids) for p in replies]
            require([[p['kind'] for p in cases] for cases in extra.values()]==[
                ['LITERATURE_REFERENCE','LITERATURE_REFERENCE'],['LITERATURE_REFERENCE'],
                ['LITERATURE_REFERENCE'],['LITERATURE_REFERENCE','INSUFFICIENT_EVIDENCE']],'Language integration mismatch')
            require(retrieve(jobs['conditional']).model_dump(mode='json')==outputs['conditional'],'Cache mismatch')
            save('phase_7_interface_schema',schema)
            save('integration_results',dict(language=extra,observed={k:v['scenario_type'] for k,v in outputs.items()},bare_cu=bare.evidence_records[0].model_dump(),repeat_equal=True))
            save('phase_7_interface_validation',dict(validated=len(outputs),schema=True,round_trip=True,source_replay=True,fixture=inv['inventory_id']))
            save('scenario_eligibility',{k:{f:v[f] for f in ('coverage','eligibility','scenario_type')} for k,v in outputs.items()})
            save('retrieval_metrics',dict(structured_ms=timings,cache_hits=hits,model_calls=0,corpus_embeddings_regenerated=0))
            save('scientific_restrictions',dict(arduino_held=sum(r['denominator']=='mass_subject_to_leaching' and r['measured_value'] is not None for r in rows),
                reference_only_mms=sum(r['measurement_basis']=='method_reference_metallic_mixture' for r in rows),
                nonquantified=sum(r['measured_value'] is None for r in rows),sample_estimation=False,monte_carlo=False))
        else:
            print(json.dumps(outputs,indent=2,ensure_ascii=True),flush=True)
    log('4/4 complete | deterministic structured retrieval, no GPU or model generation')
    if validate:
        save('performance_summary',dict(seconds=perf_counter()-START,queries=len(timings),mean_ms=sum(timings)/len(timings),
             max_ms=max(timings),model_assisted=0,gpu_used=False,cache_hits=hits))


if __name__=='__main__':
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--operating-mode',type=Mode,default=Mode.SCIENTIFIC)
    parser.add_argument('--inventory',type=Path)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--request',type=Path)
    group.add_argument('--query')
    group.add_argument('--demo',action='store_true')
    group.add_argument('--validate',action='store_true')
    args=parser.parse_args()
    if args.operating_mode!=Mode.REVIEW:
        parser.error('Use the rag action for SCIENTIFIC. Review requires --operating-mode REVIEW.')
    run(args)
