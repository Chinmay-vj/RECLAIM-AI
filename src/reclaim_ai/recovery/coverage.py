"""Audit-only reconstruction of the 6.4.1B build. No expansion of estimation trust."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import json
import os
import sqlite3

from reclaim_ai.estimation.eligibility import MANIFEST, SOURCE, SOURCE_SHA, _trusted
from reclaim_ai.rag.common import ROOT, key, read_json
from reclaim_ai.rag.review import CORPUS, CORRECTED
from .eligibility import classify


def baseline_path():
    value = os.environ.get('RECLAIM_EVIDENCE_DB')
    if not value:
        raise FileNotFoundError('Set RECLAIM_EVIDENCE_DB to the authorized Phase 6.1 SQLite baseline')
    path = (ROOT / Path(value).expanduser()).resolve()
    if not path.is_file():
        raise FileNotFoundError('RECLAIM_EVIDENCE_DB must identify the existing Phase 6.1 SQLite baseline')
    return path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def index(rows):
    result = {}
    for r in rows:
        i = r['evidence_id']
        require(i not in result and i == 'ev-'+r['evidence_fingerprint'], 'Duplicate or mismatched ID')
        result[i] = r
    return result


def load():
    additions = index(_trusted()[0])
    manifest = read_json(MANIFEST)
    build = read_json(ROOT/'reports/phase_6_4_1b/namespace_validation.json')
    pin = read_json(ROOT/'reports/phase_6_6/database_integrity.json')['after']['public']
    meta = build['metadata']
    require(all(build[k]==manifest[k]==CORRECTED for k in ('schema','collection'))
            and meta['owner']=='reclaim-641-'+SOURCE_SHA and meta['manifest']==manifest['payload_hash']
            and meta['signature']==manifest['embedding']['signature'], 'Build identity changed')
    with closing(sqlite3.connect(baseline_path().as_uri()+'?mode=ro',uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        data = [(i,json.loads(d)) for i,d in db.execute(
            'SELECT evidence_id,data FROM scientific_evidence ORDER BY evidence_id')]
        require(all(i==r['evidence_id'] for i,r in data) and db.total_changes==0, 'Baseline identity')
        baseline = index(r for _,r in data)
    require(key(baseline)==pin['evidence_hash'] and len(baseline)==pin['records'], 'Baseline drift')
    require(baseline.keys().isdisjoint(additions), 'Overlapping cohorts')
    rows = baseline | additions
    changes = read_json(SOURCE.with_name('evidence_change_log.json'))['records']
    old = {c['old_id'] for c in changes if c['old_id']!=c['new_id']}
    require(old.isdisjoint(rows) and len(changes)==len(additions), 'Superseded evidence')
    fingerprint = key(rows)
    require(fingerprint==manifest['corpus_fingerprint']==CORPUS and len(rows)==manifest['records'],
            'Corrected corpus mismatch')
    cohorts = dict(baseline=baseline,corrected_additions=additions,complete=rows)
    verification = dict(namespace=CORRECTED,logical_fingerprint=fingerprint,baseline_hash=key(baseline),
        additions_file_sha256=SOURCE_SHA,method='key({evidence_id: full_record})',build_metadata=meta,
        archived_vector_points=manifest['points'],vector_access=False,duplicate_ids=0,
        superseded_excluded=len(old),database_changes=0,access='SQLite mode=ro and corrected JSONL',
        counts={k:dict(records=len(v),categories=Counter(r['evidence_category'] for r in v.values()))
                for k,v in cohorts.items()})
    return rows, additions.keys(), verification


def inventory():
    rows, added, proof = load()
    recovery, economic, environmental = [], [], []
    restrictions = Counter()
    for i,r in rows.items():
        if i in added:
            restrictions[classify(r)[1]] += 1
        category = r['evidence_category']
        metric = r['metric']
        if category=='material_composition':
            require(metric not in ('leaching_efficiency','concentrate_grade'), 'Misplaced measurement')
            continue
        c = r['experimental_conditions']
        out = {k:r.get(k) for k in """evidence_id independent_study_group source_id source_fingerprint
            source_locator material metric measured_value original_unit normalized_value normalized_unit
            denominator measurement_basis verification_status human_review_status applicability_constraints
            experimental_conditions""".split()}
        out.update(cohort='corrected_additions' if i in added else 'baseline',
                   doi=r.get('doi') or r['original_record'].get('source_doi'),
                   feedstock=c.get('feedstock_description') or r.get('sample_population'),
                   boundary=c.get('system_boundary') or c.get('process_stage') or r['measurement_basis'],
                   region=c.get('region'),stage=c.get('stage') or c.get('process_stage'))
        if category=='recovery':
            require(metric in ('leaching_efficiency','concentrate_grade'), 'Review new metric')
            if metric=='leaching_efficiency':
                require(r['verification_status'] in ('source_located','unresolved'), 'Review changed source')
                out.update(measurement='extraction_efficiency',input_stream=out['feedstock'],
                           output_stream='dissolved fraction',numerator='target metal dissolved',
                           denominator='total target metal in stage sample',
                           reasons=['SOURCE_NOT_CHECKED' if r['verification_status']=='source_located'
                                    else 'UNRESOLVED_OPTIMUM','INCOMPATIBLE_JUNG_FEED','NO_FINAL_PRODUCT'])
            else:
                out.update(measurement='concentrate_grade',input_stream=None,
                           output_stream=out['feedstock'],numerator='Cu mass in concentrate',
                           reasons=[classify(r)[1],'MISSING_MATCHED_MASS_BALANCE'])
            out.update(eligibility='BLOCKED',applicability='study context only',scientific=False)
            recovery.append(out)
        elif category=='economic':
            require(metric in ('commodity_price','metal_market_quotation'),'Review quotation basis')
            out.update(classification='historical_commodity_quotation',currency=c['currency'],
                       reference_year=c['price_year'],functional_unit=r['denominator'],
                       price_basis=r['measurement_basis'],product_purity=None,processing_cost=False,
                       current_price=False,process_boundary=None)
            economic.append(out)
        elif category=='environmental':
            kind = dict(electricity='energy',cumulative_energy_demand='energy',
                        waste_generated='waste',water_input='water',greenhouse_gas='carbon',
                        global_warming_potential='carbon')[metric]
            out.update(classification=kind,functional_unit=r['denominator'],
                       scope=c.get('process',r['measurement_basis']),
                       quality='Model-specific inventory or impact. No cross-boundary aggregation.')
            out['feedstock'] = out['feedstock'] or r['denominator']
            out['stage'] = out['stage'] or r['measurement_basis']
            environmental.append(out)
        else:
            raise ValueError('Unreviewed category')
    require([restrictions[k] for k in ('ARDUINO_DENOMINATOR_HOLD','MMS_REFERENCE_ONLY','NONQUANTIFIED')]
            ==[39,5,9] and any(r.get('measurement_method')=='Smelting AM2' and
            r['material']=='Cu' and r['measured_value']=='26.124' for r in rows.values()),'Historical holds')
    summary = dict(records=len(recovery),by_cohort=Counter(r['cohort'] for r in recovery),
                   measurements=Counter(r['measurement'] for r in recovery),
                   verification=Counter(r['verification_status'] for r in recovery),
                   independent_study_groups=len({r['independent_study_group'] for r in recovery}),
                   groups_by_cohort={k:len({r['independent_study_group'] for r in recovery if r['cohort']==k})
                                     for k in ('baseline','corrected_additions')},
                   final_eligible=0,stage_eligible=0,conditional_eligible=0,scientifically_approved=0,
                   blocked=len(recovery),corrected_restrictions=restrictions)
    return dict(complete_corpus_verification=proof,complete_recovery_audit=recovery,
                recovery_eligibility_summary=summary,economic_evidence_inventory=economic,
                environmental_evidence_inventory=environmental)
