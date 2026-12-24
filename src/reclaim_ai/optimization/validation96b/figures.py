from reclaim_ai import phase9_paths as portable
from .core import *
extras=[Path('scripts/plot_phase_9_6b.py')]
def run():
    subprocess.run([portable.interpreter(),'-B','-u',str(extras[0]),'REVIEW','--acknowledge-illustrative'],check=True)
    for p in [O/'figure_inventory.json',*(O/'figures').glob('*')]:outputs[p.as_posix()]=sha(p)
    q=[
    ('Evaluation equivalence','T03–05','66 matched runs','Exact attempts and valid proposals across methods. Four targets multiply generated counts by four.','Different unique counts and costs.'),
    ('Method cost','T06–08','historical run windows','Extended E9 mean search seconds were 0.5751 Grid, 0.6033 Sobol and 3.2692 NSGA-II.','Partial comparability only.'),
    ('Quality versus work','T09','within objective and size','NSGA-II leads mean HV in six cells, Grid leads E9 original IGD at both sizes. E10 adaptive feasible fractions exceed 0.91.','No universal superiority.'),
    ('Resource demands','T08–10','historical stage','Robust workload 151.695 s, NSGA serialization 19.834 s, paired stability 12.205 s.','Nested windows cannot be added.'),
    ('E9 discrepancy','T02','five archive volumes','Independent mean 1.0999167764327757 supports both accepted reports. Earlier 1.099716 has no authenticated derivation.','Value verified, origin unresolved.'),
    ('Numerical accuracy','T11','148 ranked configurations','64-digit maximum score error 2.8052e-12 or less. All intermediate errors below 1e-10.','Conditional on serialized inputs.'),
    ('Tie and order stability','T12','6119 within-set pairs','Zero crossings, inversions or winner changes. Minimum gap 5.47307e-8.','No guarantee for new inputs.'),
    ('Decision sensitivity','T13–17','scope and profile','Minmax changes 15/25 leaders and reference changes 10/20. Removing K changes unrestricted balanced R5 to D.','Policy dependent, not stakeholder validation.'),
    ('Interface consistency','T18–19','pinned handoffs and point','Tracked 172.129 g, recovered 154.85155 g, profit 23.785960085625 EUR per batch.','Static early boundaries, illustrative assumptions.'),
    ('Traceability','T20–22','historical primary decisions','Eight scored traces and two empty responses. Family 90% balanced gives HR.','Historical optimization, no live image chain.'),
    ('Failure handling','T21','negative and abstention cases','Six historical empty scopes and 16 negative cases including retrieval outage.','Synthetic guards do not establish deployed handling.'),
    ('Next-phase limits','T23','proposed interface domains','15 proposed domains. Require mask-first scoring, source identity, warnings and whole ties.','Defer full regression, live adapters, licensing and empirical validation.')]
    put('research_questions.json',[dict(id=f'RQ-B{i}',question=a,evidence=b,unit=c,finding=d,limitation=e,method='see source table and frozen protocol',status='contained limitation' if i in [5,12] else 'verified within stated scope',strength='conditional' if i in [1,6,7,9,10] else 'descriptive') for i,(a,b,c,d,e) in enumerate(q,1)])
    names='evidence_registry.json sobol_e9_lineage evaluation_budget_matrix combined_budget budget_fairness runtime_comparability throughput_results memory_results quality_cost_analysis computational_bottlenecks topsis_precision_validation.json pairwise_tie_analysis profile_consistency normalization_sensitivity criterion_redundancy rank_reversal_validation decision_robustness interface_compatibility unit_consistency.json integration_reference_cases failure_handling decision_traceability.json phase_10_interface_gaps research_questions.json'.split()
    inv=[]
    for i,n in enumerate(names,1):
        file=n if '.' in n else n+'.csv'
        inv.append(dict(id=f'T{i:02}',file=file,sha256=sha(O/file)))
    put('research_table_inventory.json',inv)
    table('tables/paper_findings',read(O/'research_questions.json'))
    table('tables/paper_cost',[{k:x[k] for k in ['e','method','n','attempts','search_s','throughput','hv','igd','feasible_rate']} for x in rows('quality_cost_analysis')])
