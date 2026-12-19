"""Closed-world audit of the pinned corrected cohort. Never accept client approval."""
from functools import lru_cache
from reclaim_ai.estimation.eligibility import _trusted, SOURCE_SHA

CATEGORIES = dict(final_recovery="A", stage_recovery="B", extraction_efficiency="C",
                  separation_efficiency="D", concentrate_grade="E", mass_yield="F",
                  metal_content="G")


def classify(row):
    if row['measurement_basis'] == 'method_reference_metallic_mixture':
        return 'H', 'MMS_REFERENCE_ONLY'
    if row['measured_value'] is None:
        return 'J', 'NONQUANTIFIED'
    if row['doi'] == '10.3390/pr11071911' and row['metric'] == 'metal_content':
        return 'I', 'ARDUINO_DENOMINATOR_HOLD'
    if row['denominator'] in (None, '', 'unknown', 'unresolved'):
        return 'I', 'UNRESOLVED_DENOMINATOR'
    category = CATEGORIES.get(row['metric'], 'J')
    return category, {'E':'GRADE_NOT_RECOVERY', 'F':'YIELD_NOT_RECOVERY',
                      'G':'COMPOSITION_ONLY', 'C':'EXTRACTION_BOUNDARY',
                      'D':'SEPARATION_BOUNDARY'}.get(category, 'NO_VERIFIED_RECOVERY_BASIS')


@lru_cache(maxsize=1)
def audit():
    records = []
    for row in _trusted()[0]:
        category, reason = classify(row)
        grade = category == 'E'
        fields = """evidence_id doi source_fingerprint source_locator independent_study_group
            sample_population material experimental_conditions measurement_basis metric measured_value
            original_unit normalized_value normalized_unit denominator uncertainty_type uncertainty_value
            verification_status human_review_status applicability_constraints corroboration_status
            censoring measurement_method evidence_category""".split()
        records.append({k:row[k] for k in fields} | dict(
            category=category, reason=reason, eligibility='BLOCKED', applicability='INAPPLICABLE',
            family='MECHANICAL' if grade else None, feedstock='Obsolete PCB' if grade else row['sample_population'],
            input_basis=None, output_basis=row['measurement_basis'] if grade else None,
            numerator=row['material']+' mass' if category in 'EGH' and row['material'] else None,
            boundary='size-specific selected product' if grade else row['measurement_basis'],
            uncertainty=row['uncertainty_type'] or 'unknown'))
    related = [r for r in records if r['evidence_category']=='recovery' or r['category'] in 'ABCDEF']
    assert all(r['category']=='E' for r in related)
    return dict(snapshot=SOURCE_SHA, screened=len(records), recovery=len(related),
                studies=len({r['independent_study_group'] for r in related}),
                final=0, stage=0, conditional=0, blocked=len(related), records=records)


def literature_reason(evidence_id):
    return next((r['reason'] for r in audit()['records'] if r['evidence_id']==evidence_id),
                'UNKNOWN_OR_SUPERSEDED_EVIDENCE' if evidence_id else 'NO_APPLICABLE_RECOVERY_EVIDENCE')
