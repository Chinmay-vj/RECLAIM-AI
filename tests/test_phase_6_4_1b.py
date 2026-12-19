import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_phase_6_4_1b import inputs, BASE, ROOT, SHA, MARK, V1
from reclaim_ai.rag.evidence_store import ARCHIVE, CORRECTED, candidate_pair


@pytest.mark.parametrize('name',['public',V1,'../'+CORRECTED,CORRECTED+'; DROP TABLE sources',
                                 CORRECTED+' ',CORRECTED+'.public','',None])
def test_bad_namespace(name):
    with pytest.raises(ValueError):
        candidate_pair(name,name)


@pytest.mark.parametrize('schema,collection',[(ARCHIVE,CORRECTED),(CORRECTED,ARCHIVE),(ARCHIVE,ARCHIVE),(CORRECTED,V1)])
def test_write_pair(schema,collection):
    with pytest.raises(ValueError):
        candidate_pair(schema,collection,corrected_write=True)


def test_valid_pairs():
    assert candidate_pair(ARCHIVE,ARCHIVE)==ARCHIVE
    assert candidate_pair(CORRECTED,CORRECTED,corrected_write=True)==CORRECTED


def test_provision_scope():
    sql=(ROOT/'scripts/provision641.sql').read_text(encoding='utf-8-sig')
    assert sql.count('CREATE SCHEMA')==1 and 'CREATE SCHEMA '+CORRECTED+' AUTHORIZATION reclaim_rag;' in sql
    assert MARK in sql and 'nspowner' in sql and 'GRANT ' not in sql and 'DROP ' not in sql


def test_input_guards():
    if not (BASE/'corrected_evidence.jsonl').exists():
        pytest.skip('Requires offline correction package')
    additions,mapping,copper=inputs()
    assert len(set(mapping)-set(additions))==50 and copper['normalized_value']=='261240'


@pytest.mark.parametrize('schema,name',[(None,CORRECTED),(ARCHIVE,CORRECTED),(CORRECTED,V1),(CORRECTED,'public')])
def test_lookup_refuses_misrouting(schema,name):
    from types import SimpleNamespace
    from reclaim_ai.rag.retrieval import KnowledgeLookup
    with pytest.raises(ValueError):
        KnowledgeLookup(SimpleNamespace(postgres_schema=schema),ROOT,vector_settings={'collection':name})


def test_deployed_receipts():
    import json
    from build_phase_6_4_1b import OUT
    if not (OUT/'database_isolation.json').exists():
        pytest.skip('Requires native deployment receipts')
    def receipt(name):
        return json.loads((OUT/(name+'.json')).read_text(encoding='utf8'))
    isolation=receipt('database_isolation')
    assert isolation['before']==isolation['after']
    assert isolation['corrected']['records']==168
    checks=receipt('index_consistency')
    assert checks['matching_vectors']==checks['points']==1067
    assert all(not value for value in checks.values() if isinstance(value,list))
    reuse=receipt('embedding_reuse')
    assert (reuse['reused'],reuse['payload_only'],reuse['verified_replacements'])==(1028,4,39)
    assert max(reuse['max_reuse_differences'].values())<=2e-6
    assert receipt('retrieval_validation')['superseded_excluded']==50
    assert not receipt('technical_readiness')['activated']
