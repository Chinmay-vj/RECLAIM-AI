"""Pinned, resumable, non-activating Phase 6.4.1B deployment."""
import argparse
from contextlib import ExitStack
import json
import os
from time import perf_counter
from types import SimpleNamespace

from expand_scientific_knowledge_base import (
    ROOT, STATE, IDENTITY, EvidenceStore, VectorStore, BGE, config, query_settings,
    make_payload, vector_consistency, states, point_id, canonical, key, read_json,
    write_json, file_sha, KnowledgeLookup, assert_same_point)
from reclaim_ai.rag.evidence_store import ARCHIVE, CORRECTED, candidate_pair
from reclaim_ai.rag.database_migration import point_content
from reclaim_ai.rag.documents import evidence_text
from reclaim_ai.rag.scientific_request import interpret_clause, scientific_decisions

BASE = ROOT / 'reports/phase_6_4_1'
OUT = ROOT / 'reports/phase_6_4_1b'
SHA = '41e999c8cc5da217e1e50d769372f39ece226c02d252d82ef932eaf609044b89'
MARK = 'reclaim-641-' + SHA
V1 = 'reclaim_scientific_evidence_v1'
START = perf_counter()


def log(message):
    print(f'{perf_counter()-START:.2f}s | {message}', flush=True)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(name, data):
    write_json(OUT / (name+'.json'), data)


def inputs():
    path = BASE/'corrected_evidence.jsonl'
    require(file_sha(path)==SHA, 'Unapproved evidence hash')
    rows = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
    additions = {r['evidence_id']:r for r in rows}
    receipt = read_json(BASE/'evidence_change_log.json')
    mapping = {r['old_id']:r['new_id'] for r in receipt['records']}
    require(len(rows)==len(additions)==len(mapping)==80 and set(mapping.values())==set(additions)
            and len(set(mapping)-set(additions))==50, 'Supersession mismatch')
    for change in receipt['records']:
        r = additions[change['new_id']]
        require(r['source_locator']==change['new_locator'] and r['doi']==change['doi']
                and r['measured_value']==change['new_value'], 'Invalid replacement')
    copper = additions[receipt['superseded_by']]
    require(copper['measurement_method']=='Smelting AM2' and copper['measured_value']=='26.124'
            and copper['normalized_value']=='261240' and copper['normalized_unit']=='mg/kg'
            and copper['source_locator']['parent']=='Detected content for MMS', 'Wrong Cu')
    held = [r for r in rows if r['denominator']=='mass_subject_to_leaching' and r['measured_value'] is not None]
    mms = [r for r in rows if r['measurement_basis']=='method_reference_metallic_mixture']
    require(len(held)==39 and all(r['experimental_conditions']['mass_inference_allowed'] is False for r in held)
            and len(mms)==5 and all(r['context_only_for_quantitative_inference'] for r in held+mms)
            and sum(r['measured_value'] is None for r in rows)==9
            and all(r['human_review_status']==r['corroboration_status']=='pending' for r in rows), 'Scope violation')
    return additions, mapping, copper


def inventory(db, vectors, dim):
    rows = {r['evidence_id']:r for r in db.scan_evidence()}
    points = {str(p.id):p for p in vectors.points(with_vectors=True)}
    weights = {i:key(point_content(vectors,p,dim)[1:]) for i,p in points.items()}
    return rows, points, dict(records=len(rows),points=len(points),evidence_hash=key(rows),
        payload_hash=key({i:p.payload for i,p in points.items()}),weights_hash=key(weights))


def objects(db, table, field):
    return {r[field]:r for (data,) in db.execute('SELECT data FROM '+table) for r in [json.loads(data)]}


def plan(db, old, points, rows, mapping, signature):
    sources = objects(db,'sources','source_id')
    chunks = objects(db,'document_chunks','chunk_id')
    cfg = dict(config('rag_knowledge_base')['chunking'],tokenizer_signature=signature)
    expected, dirty, payload_only, planned = {}, set(), set(), {}
    for c in chunks.values():
        i = point_id(c['chunk_id'])
        require(key(c['chunk_text'])==c['content_fingerprint'] and c['chunking_config_sha256']==key(cfg)
                and c['chunk_id']=='chunk-'+key([c['document_id'],c['source_page'],c['section_path'],
                                                c['content_fingerprint'],key(cfg)]), 'Chunk preprocessing differs')
        expected[i] = make_payload(c,sources,old,signature)
        refs = c['related_evidence_ids']
        new = [mapping.get(r,r) for r in refs]
        if refs!=new:
            require(len(new)==1 and c['kind']=='structured_evidence', 'Unexpected changed chunk')
            source = sources[c['source_id']]
            require(evidence_text(old[refs[0]],source)==c['chunk_text'] and
                    rows[new[0]]['source_fingerprint']==old[refs[0]]['source_fingerprint'], 'Unverified input')
            text = evidence_text(rows[new[0]],source)
            c = dict(c,related_evidence_ids=new)
            if text != c['chunk_text']:
                dirty.add(i)
                c.update(chunk_text=text,content_fingerprint=key(text),token_count=None,
                         chunk_id='chunk-'+key([c['document_id'],c['source_page'],c['section_path'],key(text),key(cfg)]))
            else:
                payload_only.add(i)
        planned[i] = c
    checks = vector_consistency(expected,{i:p.payload for i,p in points.items()},states(db,ARCHIVE),
                                set(old),{c['document_id'] for c in chunks.values()})
    require(checks['matching_vectors']==1067 and not any(v for k,v in checks.items() if k!='matching_vectors'),
            'Invalid archived index')
    prior = read_json(BASE/'index_consistency.json')
    require(len(dirty)==39 and len(payload_only)==4 and dirty==set(prior['text_invalidated'])
            and payload_only==set(prior['payload_only_candidates']) and len({c['chunk_id'] for c in planned.values()})==1067,
            'Unexpected regeneration scope')
    return sources, planned, dirty, payload_only


def main(preflight):
    additions,mapping,copper = inputs()
    OUT.mkdir(exist_ok=True)
    settings = dict(query_settings(config('qdrant')),deployment='server')
    require(settings['collection']==V1 and os.environ.get('RECLAIM_QDRANT_URL')=='http://127.0.0.1:6333',
            'Unexpected routing')
    with ExitStack() as stack:
        def connect(schema, initialize=False):
            return stack.enter_context(EvidenceStore(postgres=True,initialize=initialize,
                postgres_schema=None if schema=='public' else schema,expected_postgres_identity=(*IDENTITY,schema)))
        def vector(name):
            return stack.enter_context(VectorStore(STATE/settings['directory'],dict(settings,collection=name),dim,create=False))
        public, archive = connect('public'),connect(ARCHIVE)
        for db in (public,archive):
            db.execute('SET default_transaction_read_only = on')
        require(public.execute("SELECT inet_server_port(),has_database_privilege(current_database(),'CREATE'),rolsuper FROM pg_roles WHERE rolname=current_user").fetchone()==(5432,False,False),'Role or endpoint mismatch')
        require(public.execute('SELECT pg_try_advisory_lock(6411067)').fetchone()[0],'Another build is running')
        meta = archive.payload('index_versions','collection',ARCHIVE)
        dim, signature = meta['dense_dimension'],meta['embedding_signature']
        require(signature==read_json(ROOT/'reports/phase_6_4/indexing_validation.json')['embedding_signature']
                and dim==config('bge_m3')['dense_dimension'],'Pin mismatch')
        v1,v2 = vector(V1),vector(ARCHIVE)
        prior = read_json(BASE/'native_status.json')
        before = {}
        for name,db,v in [('public',public,v1),(ARCHIVE,archive,v2)]:
            log(f'Checking {name} evidence, payloads and both vector lanes')
            data,pts,before[name] = inventory(db,v,dim)
            require(all(before[name][k]==prior[name][k] for k in ('records','points','evidence_hash','payload_hash')),
                    'Existing snapshot mismatch')
            if name=='public':
                baseline = data
            log(f"{name} {len(data)} records, {len(pts)}/{prior[name]['points']} points")
        require(set(data)-set(mapping)==set(baseline) and all(data[k]==v for k,v in baseline.items()),'Baseline mismatch')
        for change in read_json(BASE/'evidence_change_log.json')['records']:
            old = data[change['old_id']]
            require(old['source_locator']==change['old_locator'] and old['measured_value']==change['old_value']
                    and old['source_id']==additions[change['new_id']]['source_id'],'Old locator mismatch')
        rows = {**baseline,**additions}
        sources,planned,dirty,only = plan(archive,data,pts,rows,mapping,signature)
        log('1067/1067 verified | 1028 reusable, 4 payload-only, 39 invalidated')
        owner = public.execute("SELECT pg_get_userbyid(nspowner),obj_description(oid,'pg_namespace') FROM pg_namespace WHERE nspname=?",(CORRECTED,)).fetchone()
        exists = v2.client.collection_exists(CORRECTED)
        require(owner in (None,('reclaim_rag',MARK)) and (not exists or owner is not None),'Foreign namespace')
        if preflight:
            save('preflight',dict(passed=True,sha256=SHA,before=before,existing_schema=bool(owner),existing_collection=exists))
            return
        require(owner==('reclaim_rag',MARK) and read_json(OUT/'preflight.json')['before']==before,'Provisioning or snapshot mismatch')
        deploy(connect,vector,public,archive,v1,v2,before,meta,rows,sources,planned,dirty,only,pts,mapping,copper,exists)

def encode_changed(planned, dirty, signature, dim):
    from reclaim_ai.rag.embeddings import EmbeddingCache
    kb = config('rag_knowledge_base')
    cache_dir = ROOT/'.phase_6_2_cache'
    cache_dir.mkdir(exist_ok=True)
    tokens_path = cache_dir/'tokens641.json'
    tokens = read_json(tokens_path) if tokens_path.exists() else {}
    encoded, pending = {}, []
    with EmbeddingCache(cache_dir/'embeddings641.sqlite3',kb['embedding_cache'],dim) as cache:
        for i in sorted(dirty):
            c = planned[i]
            fp = c['content_fingerprint']
            value = cache.get(fp,signature)
            if value and key([fp,signature]) in tokens:
                encoded[i] = value
                c['token_count'] = tokens[key([fp,signature])]
            else:
                pending.append(i)
        log(f'Changed input cache {len(encoded)}/39 | pending {len(pending)}')
        if pending:
            log('Loading offline BGE-M3 and checking pinned checkpoint')
            model = BGE(config('bge_m3'))
            require(model.signature==signature,'Model runtime mismatch')
            started = perf_counter()
            for n in range(0,len(pending),8):
                batch = pending[n:n+8]
                texts = [planned[i]['chunk_text'] for i in batch]
                for i,text in zip(batch,texts,strict=True):
                    length = model.token_count(text)
                    require(length<=kb['chunking']['max_tokens'],'Changed chunk exceeds token budget')
                    planned[i]['token_count'] = length
                    tokens[key([planned[i]['content_fingerprint'],signature])] = length
                values = model.encode(texts,8)
                encoded.update(zip(batch,values,strict=True))
                cache.put_batch([(planned[i]['content_fingerprint'],encoded[i]) for i in batch],signature)
                write_json(tokens_path,tokens)
                done = n+len(batch)
                eta = (perf_counter()-started)*(len(pending)-done)/done
                log(f"Encoded {done}/{len(pending)} | ETA {eta:.1f}s | GPU peak {model.memory()['peak_allocated_bytes']/1048576:.0f} MiB")
    return encoded,len(pending)


def stage(db, meta, rows, planned, expected, mapping, build):
    candidate_pair(db.postgres_schema,meta['collection'],corrected_write=True)
    run = db.payload('ingestion_runs','run_id',MARK)
    if run:
        require(run==build,'Different candidate build')
    else:
        require(not db.scan_evidence() and not db.execute('SELECT 1 FROM index_versions').fetchone(),
                'Unidentified target data')
        with db.transaction():
            for table in ('sources','independent_study_groups','documents','document_sources'):
                db.execute(f'INSERT INTO {table} SELECT * FROM {ARCHIVE}.{table}')
            for n,row in enumerate(rows.values(),1):
                db.put_evidence(row)
                if n%42==0:
                    log(f'Staged {n}/168 records')
            db.execute('CREATE TABLE correction_history (old_id TEXT PRIMARY KEY, new_id TEXT REFERENCES scientific_evidence(evidence_id), data TEXT NOT NULL)')
            for change in read_json(BASE/'evidence_change_log.json')['records']:
                if change['old_id']!=change['new_id']:
                    db.insert('correction_history',dict(old_id=change['old_id'],new_id=change['new_id'],data=canonical(change)))
            grouped = {}
            for c in planned.values():
                grouped.setdefault(c['document_id'],[]).append(c)
            for doc,group in grouped.items():
                sig,notes = db.execute(f'SELECT signature,data FROM {ARCHIVE}.chunk_generations WHERE document_id=?',(doc,)).fetchone()
                if any(set(c['related_evidence_ids']).intersection(set(mapping.values())-set(mapping)) for c in group):
                    sig = key([sig,MARK,sorted(c['chunk_id'] for c in group)])
                db.reconcile_chunks(doc,group,sig,json.loads(notes))
            db.insert('index_versions',dict(collection=CORRECTED,signature=meta['embedding_signature'],data=canonical(meta)))
            for p in expected.values():
                db.insert('indexed_chunks',dict(collection=CORRECTED,chunk_id=p['chunk_id'],
                                                fingerprint=p['payload_fingerprint'],status='pending'))
            db.insert('ingestion_runs',dict(run_id=MARK,status='pending',data=canonical(build)))
    require({r['evidence_id']:r for r in db.scan_evidence()}==rows and
            objects(db,'document_chunks','chunk_id')=={c['chunk_id']:c for c in planned.values()} and
            db.payload('index_versions','collection',CORRECTED)==meta,'Candidate SQL mismatch')
    require(dict(db.execute('SELECT old_id,new_id FROM correction_history'))=={a:b for a,b in mapping.items() if a!=b},
            'Missing supersession')
    links = {(c['chunk_id'],r) for c in planned.values() for r in c['related_evidence_ids']}
    require(set(db.execute('SELECT chunk_id,evidence_id FROM chunk_evidence'))==links,'Chunk link mismatch')


def vector_data(v,p):
    return dict(dense=p.vector[v.dense],sparse=p.vector[v.sparse].model_dump())


def deploy(connect,vector,public,archive,v1,v2,before,meta,rows,sources,planned,dirty,only,pts,mapping,copper,exists):
    candidate_pair(CORRECTED,CORRECTED,corrected_write=True)
    signature,dim = meta['embedding_signature'],meta['dense_dimension']
    meta = dict(meta,collection=CORRECTED)
    expected = {point_id(c['chunk_id']):make_payload(c,sources,rows,signature) for c in planned.values()}
    build = dict(owner=MARK,source=key(before),manifest=key(expected),signature=signature)
    client = v2.client
    require(not any(a.alias_name==CORRECTED for a in client.get_aliases().aliases),'Alias cannot be a build target')
    if exists:
        require(client.get_collection(CORRECTED).config.metadata==build,'Different Qdrant build')
    save('provisioning_validation',dict(schema=CORRECTED,owner='reclaim_rag',identity_verified=True,
         database_create=False,superuser=False,marker=MARK,preflight=read_json(OUT/'preflight.json')['passed']))
    encoded,live = encode_changed(planned,dirty,signature,dim)
    db = connect(CORRECTED,not exists)
    stage(db,meta,rows,planned,expected,mapping,build)
    log('PostgreSQL verified | 168/168 records and 1067/1067 chunks')
    if not exists:
        m = v2.models
        client.create_collection(CORRECTED,vectors_config={v2.dense:m.VectorParams(size=dim,distance=m.Distance.COSINE)},
                                 sparse_vectors_config={v2.sparse:m.SparseVectorParams()},metadata=build)
    target = vector(CORRECTED)
    candidate_pair(db.postgres_schema,target.name,corrected_write=True)
    info = client.get_collection(CORRECTED)
    require(info.config.metadata==build,'Wrong target metadata')
    for field in target.settings['payload_indexes']:
        if field not in info.payload_schema:
            kind = target.models.PayloadSchemaType
            client.create_payload_index(CORRECTED,field,kind.INTEGER if field=='publication_year' else kind.KEYWORD,wait=True)
    present = {str(p.id):p.payload for p in target.points()}
    require(all(expected.get(i)==p for i,p in present.items()),'Foreign or stale target points')
    missing = [i for i,c in planned.items() if point_id(c['chunk_id']) not in present]
    started = perf_counter()
    for n in range(0,len(missing),64):
        batch = missing[n:n+64]
        target.put([(expected[point_id(planned[i]['chunk_id'])],encoded[i] if i in dirty else vector_data(v2,pts[i]))
                    for i in batch])
        done = n+len(batch)
        eta = (perf_counter()-started)*(len(missing)-done)/done
        log(f'Indexed {done}/{len(missing)} | ETA {eta:.1f}s | reusable 1028, changed 39')
    log('Reading back both vector lanes for numerical comparison')
    actual_rows,found,after_target = inventory(db,target,dim)
    require(actual_rows==rows and found.keys()==expected.keys(),'Target membership mismatch')
    maxima = {}
    for i,c in planned.items():
        j = point_id(c['chunk_id'])
        p = found[j]
        require(p.payload==expected[j],'Incorrect target payload')
        if i in dirty:
            value = encoded[i]
            weights = {target.dense:value['dense'],target.sparse:target.models.SparseVector(**value['sparse'])}
        else:
            weights = pts[i].vector
        reference = SimpleNamespace(id=j,payload=expected[j],vector=weights)
        differences = assert_same_point(v2,target,reference,p,dim)
        if i not in dirty:
            for lane,diff in differences.items():
                maxima[lane] = max(maxima.get(lane,0),diff)
    log('Validated 1028/1028 reused and 39/39 replacement vectors')
    old_ids = set(mapping)-set(rows)
    claimed = {p['chunk_id']:p['payload_fingerprint'] for p in expected.values()}
    registered = states(db,CORRECTED)
    require({i:f for i,(f,status) in registered.items() if status in ('ready','pending')}==claimed,'SQL state mismatch')
    with db.transaction():
        db.execute("UPDATE indexed_chunks SET status='ready' WHERE collection=? AND status='pending'",(CORRECTED,))
        checks = vector_consistency(expected,{i:p.payload for i,p in found.items()},states(db,CORRECTED),
                                    set(rows),{c['document_id'] for c in planned.values()})
        require(not any(v for k,v in checks.items() if k!='matching_vectors'),'Index validation failed')
        lookup = KnowledgeLookup(db,STATE,vector_settings=target.settings)
        cid = copper['evidence_id']
        require(lookup.evidence({'evidence_id':cid})==[copper] and not old_ids.intersection(rows),'Wrong structured result')
        hit = next(p for p in found.values() if cid in p.payload['evidence_ids'])
        query = vector_data(target,hit)
        require(all(not lookup.evidence({'evidence_id':i}) for i in old_ids),'Superseded SQL result')
        for lane in ('dense','sparse'):
            require(target.search(lane,query,evidence_any=[cid]) and
                    not target.search(lane,query,evidence_any=sorted(old_ids)),'Retrieval mismatch')
        sample = 'How many grams of copper are in this connector?'
        request = interpret_clause(sample,sample,{},['Cu'],component=True)
        decisions = scientific_decisions(request,[rows[i] for i in mapping.values()])
        require(all(d['status']!='applicable' for d in decisions.values()),'Unsupported estimation')
        for quantity, metric in [('final_recovery_yield','concentrate_grade'),
                                 ('stage_extraction_yield','concentrate_grade'),
                                 ('economic_quantity','metal_market_quotation')]:
            subset = [rows[i] for i in mapping.values() if rows[i]['metric']==metric]
            require(len(subset)==(3 if quantity=='economic_quantity' else 4),'Missing domain evidence')
            for row in subset:
                req = interpret_clause(sample,sample,{},[row['material']])
                req.update(quantity_type=quantity,scope='study_specific',component_identity='verified')
                require(scientific_decisions(req,[row])[row['evidence_id']]['status']!='applicable','Unsafe domain transfer')
        db.execute("UPDATE ingestion_runs SET status='complete' WHERE run_id=? AND status='pending'",(MARK,))
    after = {}
    for name,store,v in [('public',public,v1),(ARCHIVE,archive,v2)]:
        _,_,after[name] = inventory(store,v,dim)
        require(after[name]==before[name],'Original changed')
        log(f'{name} evidence, payloads and vector values unchanged')
    save('database_isolation',dict(before=before,after=after,unchanged=before==after,corrected=after_target))
    save('namespace_validation',dict(schema=CORRECTED,collection=target.name,metadata=build,
        default_collection=query_settings(config('qdrant'))['collection'],candidate_activated=False))
    save('index_consistency',dict(**checks,records=len(rows),points=len(found)))
    save('retrieval_validation',dict(corrected_id=cid,measured_percent=copper['measured_value'],
         normalized_mg_kg=copper['normalized_value'],superseded_excluded=len(old_ids),structured=True,
         dense_and_sparse_filtered_self_lookup=True,unsupported_sample_estimates=0,
         superseded_sql_lookups=len(old_ids),grade_and_price_transfer_blocked=True))
    if missing or not (OUT/'embedding_reuse.json').exists():
        save('embedding_reuse',dict(reused=len(pts)-len(dirty),payload_only=len(only),regenerated=live,
            changed_cache_hits=len(dirty)-live,verified_replacements=len(dirty),max_reuse_differences=maxima,
            signature=signature,dimension=dim,inserted=len(missing),already_present=len(present)))
    save('scientific_readiness',dict(release_ready=False,arduino_quantitative_holds=39,mms_reference_only=5,
         nonquantified=9,human_review='pending',independent_corroboration='pending',smelting_am1_added=False))
    save('technical_readiness' if missing else 'repeat_validation',dict(deployed=True,activated=False,
         seconds=perf_counter()-START,inserted=len(missing),encoded=live))
    log(f'Deployment verified, inactive | {len(found)} points | {live} live encodings')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight',action='store_true')
    main(parser.parse_args().preflight)
