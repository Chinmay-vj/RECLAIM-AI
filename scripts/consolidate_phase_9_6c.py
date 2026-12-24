from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from reclaim_ai import phase9_paths as portable
"""Retrospective REVIEW consolidation. --resume N validates the chain through CN."""
import sys,shutil,inspect,re,threading,traceback,collections,platform
from reclaim_ai.optimization.validation96b.core import read,sha,check,atomic,now,require,approved,encode,authorize
from pathlib import Path
from datetime import datetime
import json,os,subprocess,time,csv,io,hashlib
from decimal import Decimal as D
from functools import lru_cache
O=Path('reports/phase_9_6c')
def configure_workspace():
    global W,X,B
    W=portable.workspace()
    X=W/'phase_9_6c'
    B=W/'checkpoint_backups'
F=Path('scripts/consolidate_phase_9_6c.py')
T=Path('tests/test_consolidation96c.py')
P=O/'consolidation_protocol.json'
M=O/'artifact_fingerprints.json'
phases='1 2 3a 3b 4a 4b 4c 5 6a 6b'.split()
names='inventory authentication protocol experiments mathematics algorithms uncertainty decisions integration claims publication documentation interfaces regression audit backup closure'.split()
head='14abd532606e6e06a5f03e9b1d2002e688a0786a'
bank='ce7659a6122207fdbde4e06107e83e390b62ddfb6fce03d48891d9d3e9664f5e'
pins={'6b':'4f8c8d7d51f1e5b2917d9c019ad35230e48f0c4433deb5090ea3ba4f3ae472ef','6a':'b31147827f43b88dac9254445ce2f62f8cb7442ad7b006af77371e930bef41f4','5':'deee549b61561268b8330b4c0c2a5405d4573236cafa0c5d42613f88681fb3b3','4a':'db38852913492f88219274d0552dcd51afce8320a6ef4a930689fa114e53647b','4b':'3e0861953c7eb637cb35b414f8dcc55f26c411c22d7f6735df23fdb302fac7bd','4c':'24f762af3593c987025640878693261fcdf35a9e8a850cbf96d38b765d5815f5'}
def path(p,n):return Path('reports/phase_9_'+p)/n
@lru_cache(None)
def j(p,n):return read(path(p,n+'.json'))
def data(n):return read(O/(n+'.json'))
def rows(p,n):
    with path(p,n+'.csv').open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def git(*args):return subprocess.check_output(['git','--no-optional-locks',*args],text=True).strip()
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def rc(i):return O/f'receipts/C{i:02}.json'
def safe(k):
    q=Path(k)
    require(not q.drive and not q.root and '..' not in q.parts and ':' not in k and k==q.as_posix(),k)
    return q
def verify(m,root=Path('.')):
    require(bool(m),'empty')
    for k,h in m.items():
        f=root/safe(k)
        require(f.resolve().is_relative_to(root.resolve()),k)
        check(f,h)
    return len(m)
out={}
def put(n,x):
    f=O/n
    atomic(f,x if isinstance(x,str) else json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2,default=str))
    out[f.as_posix()]=sha(f)
def tab(n,a):
    a=list(a)
    require(bool(a),n)
    b=io.StringIO()
    w=csv.DictWriter(b,list(dict.fromkeys(k for x in a for k in x)))
    w.writeheader()
    for x in a:w.writerow({k:encode(y) if isinstance(y,(list,dict)) else y for k,y in x.items()})
    put(n+'.csv',b.getvalue().replace('\r\n','\n'))
def main():
    authorize('REVIEW',True)
    require(sys.argv[1]=='--resume' and git('rev-parse','HEAD')==head,'usage or HEAD')
    for i in range(int(sys.argv[2])+1):
        fn=globals()[f'c{i}']
        f=rc(i)
        key=dict(code=digest(inspect.getsource(fn)),previous=sha(rc(i-1)) if i else head,protocol=sha(P) if i>2 else None)
        if i==13:key['tests']=sha(T)
        if f.exists():
            r=read(f)
            require(r['inputs']==key and r['validation'] is True and r['status']=='complete',f'Invalidate from C{i:02} in a separate revision')
            verify(r['outputs'])
            if i==2:check(P,'c8e370c4f94d97b44ddf0ed6746a89226d723b8105a2be94f2038f8172f176c7')
            if i==1:
                for x in data('historical_integrity').values():
                    check(x['path'],x['sha256'])
                    verify(read(x['path']))
            if i==15:
                cp=data('candidate_checkpoint')
                d=Path(cp['backup'])
                check(d/'backup_manifest.json',cp['manifest'])
                verify(read(M))
                payload(d,read(d/'backup_manifest.json'),read(M)|{M.as_posix():sha(M)})
                if not (d/'checkpoint_status.json').exists():detach(i)
                check(d/'checkpoint_status.json',sha(f))
            if i==16:
                final=O/'final_checkpoint_status.json'
                if not final.exists() or not (d/'detached'/final.name).exists():detach(i)
                check(d/'detached'/final.name,sha(final))
                payload(d/'detached',read(final),{x['path']:x['sha256'] for x in read(final)['files']})
            print(f'C{i:02} verified hit',flush=True)
            continue
        out.clear()
        t=time.monotonic()
        r=dict(stage=f'C{i:02}',status='running',start=now(),inputs=key,implementation=sha(F),validation=False,error=None,cache='miss',recovery='resume after verified prefix')
        status=O/'attempts'/f'C{i:02}_{time.time_ns()}.json'
        atomic(status,encode(r))
        print(r['stage'],i+1,'/17',names[i],'validating',flush=True)
        done=threading.Event()
        def beat():
            while not done.wait(8):print(r['stage'],i+1,'/17',names[i],round(time.monotonic()-t,1),'s fresh, checks pending',flush=True)
        threading.Thread(target=beat,daemon=True).start()
        try:
            fn()
            verify(out)
            r.update(status='complete',validation=True,outputs=out,protocol=sha(P) if i>=2 else None)
            if i>=13:r.update(acceptance=False,disposition='BLOCKING_REGRESSION_FAILURE')
            if i>=15:r.update(checkpoint=data('candidate_checkpoint'))
        except Exception as exc:
            r.update(status='failed',error=str(exc))
            raise
        finally:
            done.set()
            r.update(end=now(),seconds=time.monotonic()-t)
            atomic(status,encode(r))
        atomic(f,encode(r))
        print(r['stage'],'PASS',len(out),round(r['seconds'],3),'s',flush=True)
        if i>=15:detach(i)
def c0():
    put('workspace_inventory.json',dict(head=head,branch=git('branch','--show-current'),index=digest(git('ls-files','-s')),status=git('status','--porcelain','-uall').splitlines(),free={d:shutil.disk_usage(d).free for d in [str(portable.ROOT),str(W)]},new_runner=F.as_posix()))
    put('environment_inventory.json',dict(system=platform.platform(),python=sys.executable,versions={v:subprocess.check_output([portable.interpreter(v),'-B','-u','-V'],text=True).strip() for v in ['.venv','.venv-rag','.venv-ocr']},runner=sha('scripts/regression_phase_9_5.py'),pytest_config=[str(k) for k in map(Path,['pytest.ini','pyproject.toml','setup.cfg','tox.ini']) if k.exists()],mode='REVIEW illustrative acknowledged'))
    put('execution_plan.json',dict(enumerate(names)))
def c1():
    idx={}
    check(path('6b','artifact_fingerprints.json'),pins['6b'])
    verify(j('6b','artifact_fingerprints'))
    chain=j('6b','phase_9_6c_handoff')['upstream']|pins
    for p in reversed(phases):
        f=path(p,'artifact_fingerprints.json')
        h=check(f,chain[p])
        m=read(f)
        idx[p]=dict(path=f.as_posix(),sha256=h,count=verify(m),dependencies={k:v for k,v in m.items() if k.endswith('artifact_fingerprints.json')})
        print(p,len(m),'authenticated',flush=True)
    for p,n,h in [('5','decision','68fb98293015358657c35c998e945b75e23460d72fd2ac192639099da866c132'),('6a','comparison','b6e17c587b18e9f3697979b5933373cd17d43a464b035f7f741b3cd8e070c6d9'),('6b','validation','c2a78cabefe7d6f725fd360e9462190e6faa6e14f522410a9c2edbd30d79b8e0')]:
        check(path(p,n+'_protocol.json'),h)
    for p,stamp,a,b,id in [('6a','20261223_075929_571099','60f0d875375c729b575069831274ca8366657b304242927cc4fef5a68ddfd86e','0549b03119054b101bc5153e18ce31f988f734e569b8f0d81fc3ad6d45ef73a1','A12'),('6b','20261223_085410_586621','650eb0ade56b85cec332c0064b7773bdb6df2034d43ad8f734ccc31290679e36','f8e63a262fe1688439544faf7b61fd3cea51bc995440e6cabdf003acf953ce11','B14')]:
        d=B/f'phase_9_{p}_{stamp}'
        check(d/'backup_manifest.json',a)
        check(d/'checkpoint_status.json',b)
        check(path(p,'receipts/'+id+'.json'),b)
        bm=read(d/'backup_manifest.json')
        m=j(p,'artifact_fingerprints')|{idx[p]['path']:pins[p]}
        require(len(m)==len(bm['files'])==bm['file_count'] and m=={x['path']:x['sha256'] for x in bm['files']} and sum(x['bytes'] for x in bm['files'])==bm['total_bytes'] and all((d/x['path']).stat().st_size==x['bytes'] for x in bm['files']),'backup')
        verify(m,d)
        idx[p].update(checkpoint=b,backup=a,bytes=bm['total_bytes'])
    reg=j('6b','evidence_registry')+j('6b','interface_source_audit')
    sup=read('reports/phase_8_3_1/historical_fingerprint_supersession.json')['intentional']
    changes=[]
    for x in reg:
        k=x['id']
        check(k,x['observed'])
        if x['expected'] and x['expected']!=x['observed']:
            require(approved(k,x['expected'],x['observed'],sup),k)
            changes.append(x)
    require(len(changes)==2 and j('6b','readiness')['phase_9_6c_ready'] is True,'handoff')
    put('historical_integrity.json',idx)
    put('dependency_graph.json',dict(manifests=idx,trust='Owner pins through B14 and its signed-off upstream map. See per-release manifests for members.'))
    put('historical_supersessions.json',changes)
    put('evidence_registry.json',dict(sources=reg,release_members={p:j(p,'artifact_fingerprints') for p in phases},results='Join claim_evidence_matrix.csv by artifact. REVIEW only.'))
    put('evidence_limitations.json',dict(context=[x['id'] for x in reg if not x['expected']],indirect='Early handoffs via schemas',unverified='E9 quotation',missing='Isolated costs and empirical calibration',conflict='Quotation excluded',approved='Two portability changes only'))
def c2():
    a=dict(block=['BLOCKING_'+x for x in ['CORRECTNESS_DEFECT','INTEGRITY_FAILURE','REGRESSION_FAILURE','MISSING_REQUIRED_EVIDENCE']],retain=['CONTAINED_RESEARCH_LIMITATION','DEFERRED_HISTORICAL_REQUIREMENT'],release='All required assertions, regression, independent hash and copy checks must pass. Effective only with C15 and C16.',development='Validated proposed contracts and academic release only. No automatic execution.')
    put('acceptance_contract.json',a)
    put(P.name,dict(type='Retrospective, no historical preregistration',phases=phases,inputs=sha(O/'historical_integrity.json'),priority='Pinned primary records then verified summaries. Reject unsupported quotations. Preserve earlier protocols.',identity='Phase-qualified, physical IDs collapse aliases',accuracy=1e-10,tie=1e-12,statistics='Within matched experiment, budget, reference and mask. Preserve paired sign tests, multiplicity and frozen practical margins. Grid deterministic. No new inference.',display='Original precision in evidence, round only narrative',selection='Use authenticated tables and figures by reference, name diagnostics separately',claims='Historical, illustrative, software, limited, exploratory, unresolved or prohibited. No empirical or industrial inference.',regression='All safe discovered tests once. Isolated ephemeral fixtures only. Missing required tests and errors block.',acceptance=a))
    put('protocol_fingerprint.json',dict(protocol=sha(P),contract=sha(O/'acceptance_contract.json')))
def c3():
    reg=[]
    def add(p,id,algo,src,objective,result,seed='deterministic',budget='fixed historical records',scope='point',limits='see objective specification'):
        f=path(p,src)
        reg.append(dict(phase='9.'+p.upper(),local=id,experiment='9.'+p.upper()+':'+id,purpose=algo,inputs='1 kg illustrative PCB unless specified in source',algorithm=algo,seed=seed,scenario=scope,objectives=objective,constraints=limits,variables='i,p,r,target or fixed archived policies',budget=budget,source=f.as_posix(),sha256=sha(f),lineage='historical_integrity.json / '+p,primary=result,secondary=src+' remaining fields',uncertainty='Conditional on accepted model',status='verified archive',limitations='Finite REVIEW demonstration'))
    add('1','response','Anchored process response','response_analysis.json','metal recovery, profit, burden',j('1','response_analysis')['diagnostics'])
    add('2','objectives','Batch feasibility','feasibility_analysis.json','objective_registry.json',j('2','feasibility_analysis')['feasible'],budget=j('2','feasibility_analysis')['samples'])
    for id,spec in j('3a','experiment_registry').items():
        add('3a',id,'Grid and Sobol','experiment_registry.json',spec,'principal_results.csv experiment='+id,'search_budget_registry.json','search_budget_registry.json')
    for id in sorted(set(k for d in j('3b','experiment_registry').values() for k in d)):
        spec={t:s[id]['spec'] for t,s in j('3b','experiment_registry').items() if id in s}
        add('3b',id,'Evolution or screening per registered problem','experiment_registry.json',spec,'evolutionary_search_results.json / '+id,'seed_registry.json','algorithm_configuration.json')
    add('4a','MC','Common random numbers','convergence_diagnostics.json','profit, feasibility, recovery',j('4a','convergence_diagnostics')['unresolved'],'sampling_protocol.json','nested checkpoints','input uncertainty')
    plan=j('4b','plan')
    for id,obj in plan['axes'].items():
        add('4b',id,'Robust search','plan.json',obj,'analysis.json fronts / '+id,[s for k,s in plan['jobs'] if k==id],'32 x 32 each','shared prefixes',plan['constraints'])
    add('4b','R10','Comparison','analysis.json',plan['R10'],'matched10',scope='archived pool')
    for role in ['primary','extension']:
        meta=j('4c','scenario_manifest')[role]['meta']
        add('4c',role,'Independent evaluation','scenario_manifest.json','profit, CVaR, joint reliability',meta['id'],meta['seed'],meta['n'],role,'GOLD only for joint')
    for k,v in j('5','ranking_results')['rankings'].items():
        add('5',k,'TOPSIS','ranking_results.json',j('5','decision_protocol')['criteria'],v['preferred'],budget=v['eligible'],scope=k.split('/')[0],limits='primary mask first')
    for id in j('5','decision_protocol')['experiments']:
        add('5','design/'+id,'Decision sensitivity','decision_protocol.json',id,'ranking_results.json and sensitivity files per design',j('5','decision_protocol')['seed'],'decision_protocol.json','historical matrices')
    for p in ['6a','6b']:
        for x in j(p,'research_questions'):
            add(p,x['id'],x['question'],'research_questions.json',x.get('design',x.get('unit')),x.get('result',x.get('finding')),scope='retrospective')
    require(len({x['experiment'] for x in reg})==len(reg),'duplicate')
    put('experiment_registry.json',reg)
    tab('experiment_summary',reg)
    rep=rows('6a','representative_policy_matrix')
    require(len(rep)==len({x['id'] for x in rep})==19 and all(x['bank']==bank for x in rep) and any(x['label']=='D' and 'F' in json.loads(x['roles']) for x in rep),'alias')
    tab('representative_registry',rep)
    e=j('6b','sobol_e9_reconciliation')
    observed=next(x['mean'] for x in rows('6a','algorithm_summary') if (x['e'],x['n'],x['method'],x['metric'])==('E9','128','Sobol','hv'))
    require(abs(float(observed)-e['reconstructed'])<1e-10 and e['classification']=='UNRESOLVED','E9')
    tab('numerical_reconciliation',[dict(metric='E9 extended Sobol HV',original=observed,**e)])
    put('discrepancy_register.json',dict(e9=e,prior=j('6b','discrepancy_register')))
    put('display_rounding_policy.json',dict(rule='Retain source precision for arithmetic, rank and threshold tests. Display approximate values only in prose.'))
mathdoc="""# Mathematical formulation for illustrative REVIEW

## Material and recovery
For batch mass g in [100,2000] grams and whole-board fractions f_m ≥ 0 with sum ≤ 1, contained grams c_m=g f_m. Uncharacterized grams equal g−Σc. Counts alone cannot set f. The 1 kg example uses Cu, Au and Ag fractions 0.171, 0.000967 and 0.000162. Baseline recovery b=(0.90,0.85,0.80). Yield y_m=c_m η_m leaves c_m−y_m ≥ 0. Untracked material stays outside the revenue estimate.

## Process
Intensity i, priority p and reprocessing r lie in [0,1]. BALANCED fixes p=0.5. COPPER, GOLD and SILVER select a metal. Write t=p−0.5 and s_m=1 for the target and −coupling otherwise. For the accepted coefficients in [the registry](../phase_9_1/response_coefficient_registry.json), z_m=strength(i−0.5)+s_m tilt t. Primary recovery a_m=b_m/[b_m+(1−b_m)exp(−z_m)]. Secondary fraction q=1−exp(−rate r). Total η_m=a_m+(1−a_m)q. This bounds recovery in [0,1] and reproduces b at (0.5,0.5,0). Additional treatment acts only on residual mass.

## Economics and burden
With 2023 prices P in EUR/kg, gross G=ΣP_m y_m/1000. Payable revenue=0.95G. Baseline cost components scale by g/1000. Multiply the processing component by 1+cost_i(i²−0.25)+cost_p t²+cost_r r². Profit π=0.95G−Σcosts in EUR/batch. Burden B=100[1+burden_i(i−0.5)+burden_p |t|+burden_r r], a dimensionless resource proxy. Expected profit is Σπ_s/N. Mean row profit/kg averages 1000π_s/g_s and can differ from 1000 Eπ/Eg.

## Optimization
Maximize profit and selected recovery, minimize burden as specified per experiment. Balanced recovery H=(η_Cu η_Au η_Ag)^(1/3). Average H across rows, since nonlinear aggregation and expectation need not commute. Convert maximands to negative objectives for minimization. E8 uses π,B. E9 adds H. E10 uses π, gold recovery and B with GOLD only. For E10 residuals (cost−25,23−π,0.85−η_Cu,B−120) require each ≤1e−10. Positive excess identifies violation. The distinct baseline resource ceiling is 100. A feasible vector dominates another if no component is worse and one is strictly better. Retain nondominated feasible points, coalescing duplicates for volume.

## Risk
Estimate joint reliability by the fraction satisfying all four conditions together. Restrict chance decisions to applicable policies whose selected estimate or lower bound meets the requested threshold. No eligible policy implies abstention within this set. Sort profits ascending. For u=0.05N and k=floor(u), lower CVaR equals (sum of first k + (u−k) times next)/u. Omit the next term at integer u. Common scenario rows allow paired differences, with separate validation after selection.

## Indicators
Use fixed cell bounds L,U from [comparison eligibility](../phase_9_6a/comparison_eligibility.csv). Scale minimands by (v−L)/(U−L), maximands by (U−v)/(U−L). HV is the volume of the union of boxes from normalized nondominated vectors to (1.1,…,1.1). IGD is the mean over reference points of the minimum Euclidean distance to the archive, undefined for an empty archive. Keep original, refined, pooled and holdout estimates separate. Leave-one-method-out removes both budgets of a method before deduplication and dominance filtering. Empirical references favor some contributors.

## TOPSIS
Mask first. Order columns by expected profit (+), expected H (+), burden (−), lower profit CVaR (+). Divide varying columns by Euclidean length. Remove constant influence and renormalize active nonnegative weights. Form v_ij=w_j x_ij/||x_j||. Choose best and worst extrema by orientation. D± are Euclidean distances from those ideals. Score D−/(D++D−) descending. Empty sets abstain, singleton comparisons have no score and zero spread supplies no winner. Chain adjacent gaps ≤1e−12, preserve entire groups and display by physical ID. The descriptive 0.01 score window is separate. For oriented nonnegative proportions p, entropy information is 1+Σp log(p)/log(n) with zero terms omitted. CRITIC uses sample SD times Σ(1−correlation). Normalize information across active columns. Hybrid weights are α preference+(1−α) data. These choices depend on the eligible set.

## Inference
For k successes in n trials use exact binomial inversion. Lower bound is Beta quantile q with shapes k,n−k+1 and upper quantile 1−q with shapes k+1,n−k. Use 0 or 1 at endpoints. Point lower q=.05. Family q=.05/(2×13). Ambiguity excludes confirmation. Two-sided sign tests compare five stochastic results against fixed Grid within a cell. Holm compares ordered p values to α/(m−rank+1) sequentially. Separate 12-test HV and IGD families from six paired Wald contrasts. Paired bootstrap resamples common rows together. Exploratory percentile intervals do not create independent replicates. Simultaneous intervals wholly inside ±0.01 EUR/batch or ±0.002 joint probability support illustrative proximity. No calibrated HV or IGD margin exists.
"""
def c4():
    put('mathematical_formulation.md',mathdoc)
    tab('notation_and_units',[dict(symbol=k,meaning=v,unit=u) for k,v,u in [('g,c,y','feed, contained, recovered','g'),('i,p,r','controls','[0,1]'),('f,b,a,q,η,H','material and recovery fractions','[0,1]'),('P','metal price','EUR/kg'),('G,π,CVaR','gross, profit and lower tail','EUR/batch'),('B','burden','dimensionless'),('HV,IGD','normalized volume and distance','cell specific'),('w,score','weight and closeness','[0,1]')]])
    maps=[]
    for title,p,part in [('Material and recovery','1','response_model.py'),('Process','1','response_model.py'),('Economics and burden','1','response_model.py'),('Optimization','2','constraints.py'),('Risk','4c','evaluation.py'),('Indicators','6b','reconciliation.py'),('TOPSIS','6b','precision.py'),('Inference','6a','statistics.py')]:
        k=next(k for k in j(p,'artifact_fingerprints') if k.endswith('/'+part))
        maps.append(dict(section=title,implementation=k,sha256=sha(k)))
    tab('equation_implementation_mapping',maps)
    put('algorithm_pseudocode.md',"""# Reproduction logic
1. Validate evidence, units and REVIEW consent. Bind coefficients and physical IDs.
2. For each target and budget form Grid or scrambled Sobol designs. Evaluate anchors separately. For NSGA-II initialize n, then repeat selection, variation, constrained sorting and crowding survival for n−1 offspring generations. Merge target archives by compatible objectives.
3. Filter feasible points and compare fixed-bound HV and reference-specific IGD within each cell.
4. Evaluate archived robust policies on common scenarios. Aggregate row means, sorted fractional tails and joint indicators. Apply independent primary bounds to determine eligibility.
5. If empty return abstention. Otherwise normalize eligible columns, weight, compute ideal distances, rank whole ties and attach warnings. Never choose from diagnostics.
""")
    require(j('1','decision_variable_registry')['bounds']==[0,1] and j('6b','validation_results')['accuracy'] is True,'bounds')
    put('mathematical_consistency.json',dict(domain=j('1','decision_variable_registry'),units=j('6b','unit_consistency'),checks='Independent conservation and economics in C08, masks C06 and ranks C07',directions=['max','max','min','max']))
def transfer(p,mapping):
    for n,src in mapping.items():tab(n,rows(p,src))
def c5():
    transfer('6a',dict(algorithm_comparison='matched_algorithm_results',statistical_findings='statistical_results',effect_sizes='effect_sizes',convergence_summary='convergence_analysis',reference_set_sensitivity='reference_summary'))
    runs=rows('6a','matched_algorithm_results')
    b=rows('6b','budget_fairness')
    for x in b:
        cell=[y for y in runs if (y['e'],y['n'])==(x['e'],x['n'])]
        require(len(cell)==11 and all(y['valid']==y['nominal']==x['combined'] and y['attempted_with_anchors']==x['actual_per_run'] for y in cell),'attempts')
        groups={m:[z for z in cell if z['method']==m] for m in ('Grid','NSGA','Sobol')}
        require([len(z) for z in groups.values()]==[1,5,5],'design')
        for metric in ['hv','igd']:
            means={m:sum(D(z[metric]) for z in g)/len(g) for m,g in groups.items()}
            x[metric+'_means']=means
            x[metric+'_leader']=(max if metric=='hv' else min)(means,key=means.get)
        require(x['hv_leader']=='NSGA' and (x['e']!='E9' or x['igd_leader']=='Grid'),'quality')
    tab('evaluation_budget_reconciliation',b)
    signs=[x for x in rows('6a','statistical_results') if x['family'] in ('hv','igd')]
    require(len(signs)==24 and all(float(x['holm'])==.75 for x in signs),'Holm')
    put('algorithm_limitations.md','\n\n'.join(x['result']+' '+x['confidence_limit'] for x in j('6a','research_questions') if x['id'] in ['RQ1','RQ2','RQ3','RQ10']))
def c6():
    s=j('4c','scenario_manifest')
    require(s['primary']['meta']['id']==bank and s['primary']['meta']['n']==s['extension']['meta']['n']==200000,'bank')
    put('primary_diagnostic_separation.json',dict(primary=s['primary'],additional=s['extension'],diagnostic_total=400000,selection='primary only'))
    mask=j('4c','candidate_eligibility')
    eligible={k:[l for l,x in mask.items() if x[k] is True] for k in mask['A']}
    require(eligible==j('6b','reliability_integration')['scopes'] and set(eligible['family_0.9'])=={'B','R1','HR','P90'},'eligibility')
    put('eligibility_registry.json',dict(masks=mask,members=eligible))
    tab('uncertainty_summary',j('4a','convergence_diagnostics')['checkpoints'])
    tab('uncertainty_inputs',[dict(variable=k,definition=v) for k,v in j('4a','uncertainty_registry').items()])
    transfer('4b',dict(robust_optimization_summary='comparison'))
    transfer('4c',dict(reliability_summary='decision_evidence_matrix',constraint_failure_analysis='constraint_failure_patterns'))
    transfer('6a',dict(coefficient_sensitivity='coefficient_sensitivity',cost_sensitivity='cost_model_sensitivity'))
    put('uncertainty_limitations.md','Independent input streams are reused across decisions. Nested prefixes are dependent. Two unresolved 9.4A series concern candidate I expenditure and feasibility. Only 13 GOLD policies have applicable joint reliability. Empty 95% and 99% scopes do not prove global infeasibility. Diagnostic threshold changes confer no permission to relax operational criteria.\n\n'+'\n\n'.join(x['result'] for x in j('6a','research_questions')[3:8]))
def c7():
    a=j('5','ranking_results')['rankings']
    ranked=collections.defaultdict(list)
    for x in rows('5','rankings'):ranked[x['experiment']].append(x)
    masks=data('eligibility_registry')['members']
    result=[]
    for k,x in a.items():
        scope,profile=k.split('/',1)
        g=sorted(ranked[k],key=lambda y:int(y['rank']))
        require(len(g)==x['eligible'] and {y['label'] for y in g}==set(masks[scope]) and [y['label'] for y in g if int(y['rank'])==1]==x['preferred'],k)
        result.append(dict(case=k,scope=scope,profile=profile,count=len(g),recommendation=x['preferred'],physical_id=g[0]['id'] if g else None,runner=g[1]['label'] if len(g)>1 else None,gap=D(g[0]['score'])-D(g[1]['score']) if len(g)>1 else None,alternatives=x['alternatives'],warning='Weights, normalization, redundancy and removals can change winners',source='9.5 rankings.csv / '+k,abstention=x['status'] if not g else ''))
    tab('recommendation_matrix',result)
    tab('profiles',[dict(profile=k,weights=v) for k,v in j('5','decision_protocol')['profiles'].items()])
    transfer('6b',dict(decision_summary='decision_robustness',normalization_sensitivity='normalization_sensitivity',criterion_redundancy='criterion_redundancy',rank_reversal_summary='rank_reversal_validation',preference_robustness='preference_sensitivity'))
    p=j('6b','topsis_precision_validation')
    v=j('6b','validation_results')
    require(len(a)==p['records'] and len(rows('5','rankings'))==1200 and v['weight_checks']==40 and sum(x['changed']=='True' for x in rows('6b','normalization_sensitivity'))==25,'sensitivity')
    put('topsis_precision_summary.json',v|{k:z for k,z in p.items() if k!='cases'})
    put('decision_limitations.md','Numerical order survived every recorded pair. The 1e−12 tie boundary remains binding. Minmax changed 15/25 leaders and reference normalization 10/20. Entropy and CRITIC describe matrix information, not stakeholder preferences. Mean and tail correlation 0.999421 creates overlapping influence. Grouping changes R5 to E. Removing K changes R5 to D. R5 retained 34.52% of local wins and 200/200 paired resamples, while 9/50 model choices changed the leader. These are different sources of uncertainty. Eligibility changes the comparison population.')
def c8():
    transfer('6b',dict(computational_efficiency_summary='runtime_results',integration_coverage='integration_reference_cases'))
    put('runtime_comparability.json',dict(windows=rows('6b','runtime_comparability'),memory=rows('6b','memory_results'),micro=j('6b','microbenchmark_results'),speedups_supported=False))
    put('resource_limitations.md','Search windows include anchors. Evolution adds selection, archive and checkpoint overhead. Setup, thread settings, isolated constraints, GPU and method peaks are incomplete. Warm microbenchmarks exclude imports. Nested windows cannot be summed. Attempts match but feasible counts, unique counts and costs differ.')
    traces=j('6b','decision_traceability')
    tab('decision_trace_summary',[dict(id=k,**{f:v[f] for f in ['scope','members','winner','status','explanation','request_id']}) for k,v in traces.items()])
    m=j('6b','material_mass_validation')
    e=j('6b','economic_consistency')
    gross=sum(D(y)*D(e['prices_EUR_kg'][k])/1000 for k,y in m['recovered_g'].items())
    require(gross==D(e['gross_EUR']) and gross*D('.95')-D(e['cost_EUR'])==D(e['profit_EUR']) and sum(map(D,m['contained_g'].values()))+D(m['remaining_g'])==1000,'units')
    put('material_economic_reconciliation.json',dict(material=m,economic=e))
    cases=rows('6b','integration_reference_cases')
    require(collections.Counter(x['level'] for x in cases)=={'2':6,'3':19,'4':8} and all(x['expected']==x['actual'] for x in cases),'levels')
    put('integration_limitations.md','33 cases cover six historical replays, 19 bounded checks including 16 guards and two abstentions, and eight joined decisions. The ten traces overlap these cases. Static contracts do not verify live image inference. The hypothetical 1 kg board differs from the archived 100 g request.')
def c9():
    claims=[]
    for p in ('6a','6b'):
        src=path(p,'research_questions.json')
        for x in j(p,'research_questions'):
            text=x.get('finding',x.get('result')).replace('Redundancy and preference sensitivity require 9.6B review.','See the subsequent 9.6B sensitivity checks.')
            limit=x.get('limitation',x.get('confidence_limit'))
            claims.append(dict(id='9.'+p.upper()+':'+x['id'],phase='9.'+p.upper(),experiment='9.'+p.upper()+':'+x['id'],claim=text,interpretation=x['question'],artifact=src.as_posix(),sha256=sha(src),row=x['id'],evidence=x.get('source',x.get('evidence')).replace('�','–'),scope='Academic REVIEW',statistical=x.get('design',x.get('unit')),practical='Only the frozen margins apply. No operational guarantee.',limitations=limit,permitted='In this illustrative evaluation, '+text[0].lower()+text[1:]+' '+limit+'.',unsupported='This holds for all boards, methods and future preferences.',status='verified against pinned findings',classification='SUPPORTED_SOFTWARE_VALIDATION' if x['id'] in ['RQ-B6','RQ-B7','RQ-B10','RQ-B11'] else 'SUPPORTED_WITH_LIMITATIONS' if p=='6b' else 'SUPPORTED_HISTORICAL_OBSERVATION'))
    tab('claim_evidence_matrix',claims)
    put('publication_claims.json',claims)
    put('prohibited_claims.json',[dict(claim=k,classification='PROHIBITED_OVERCLAIM',reason='Outside finite illustrative and software evidence') for k in 'global optimality|universal NSGA-II superiority|guaranteed 95% reliability|guaranteed 99% reliability|industrial extraction efficiency|guaranteed profitability|measured PCB composition|empirical response calibration|live integration|independent scientific validation|universal TOPSIS stability|real stakeholder preferences|established novelty|complete historical remediation'.split('|')]+[dict(claim='Attribution of 1.099716',classification='UNRESOLVED'),dict(claim='Extra paired contrasts as confirmatory',classification='EXPLORATORY')])
    risks=dict(internal='Contributor bias in empirical IGD. Report leave-out rankings.',external='One hypothetical board basis. Obtain independent batches and measurements.',construct='Burden is a proxy. Measure physical inputs and emissions separately.',statistical='Five runs limit exact signs. Plan more independent streams before new comparisons.',provenance='Three contextual snapshots lack direct pins. Seek original authenticated sources.',search='Finite grids and archives. No certificate of global optimality.',measurement='Historical windows overlap. Instrument comparable costs prospectively.',preference='Illustrative weights. Elicit external priorities before operational use.',independence='Dataset independence is unresolved. Audit duplicate boards and splits.',licensing='Confirm reuse rights before distribution.',integration='Fixtures cover bounded calls. Require live adapter acceptance and human evaluation.')
    tab('remaining_research_gaps',[dict(domain=k,issue_and_action=v) for k,v in risks.items()])
    put('threats_to_validity.md','# Threats to validity\n\n'+'\n\n'.join('## '+k.title()+'\n\n'+v for k,v in risks.items()))
def c10():
    titles=["T01 — Experiment registry.","T02 — Mathematical notation and units.","T03 — Decision variables and bounds.","T04 — Optimization objectives.","T05 — Constraints and tolerances.","T06 — Algorithm configurations.","T07 — Search budgets.","T08 — Grid and Sobol findings.","T09 — NSGA-II findings.","T10 — Hypervolume comparisons.","T11 — IGD comparisons.","T12 — Convergence findings.","T13 — Statistical comparisons.","T14 — Uncertainty input assumptions.","T15 — Robust optimization objectives.","T16 — Physical representative registry.","T17 — Expected economic results.","T18 — Recovery comparisons.","T19 — Risk and CVaR.","T20 — Joint reliability.","T21 — Eligibility masks.","T22 — TOPSIS preference profiles.","T23 — Recommendation results.","T24 — Numerical verification.","T25 — Normalization sensitivity.","T26 — Weighting sensitivity.","T27 — Criterion redundancy.","T28 — Rank reversal.","T29 — Computational limitations.","T30 — Integration coverage.","T31 — Scientific limitations.","T32 — Research claims and supporting evidence."]
    files='experiment_summary.csv notation_and_units.csv 1/decision_variable_registry.json 2/objective_registry.json 2/constraint_registry.json 3b/algorithm_configuration.json evaluation_budget_reconciliation.csv 3a/principal_results.csv 3b/principal_results.csv algorithm_comparison.csv reference_set_sensitivity.csv convergence_summary.csv statistical_findings.csv uncertainty_inputs.csv 4b/plan.json representative_registry.csv reliability_summary.csv reliability_summary.csv reliability_summary.csv reliability_summary.csv eligibility_registry.json profiles.csv recommendation_matrix.csv topsis_precision_summary.json normalization_sensitivity.csv preference_robustness.csv criterion_redundancy.csv rank_reversal_summary.csv runtime_comparability.json integration_coverage.csv remaining_research_gaps.csv claim_evidence_matrix.csv'.split()
    tables=[]
    for i,(title,f) in enumerate(zip(titles,files,strict=True),1):
        src=path(*f.split('/')) if '/' in f else O/f
        tables.append(dict(id=title[:3],caption=title+' REVIEW demonstration. Preserve original units and nulls.',source=src.as_posix(),sha256=sha(src),placement='main results' if i in (7,10,11,13,19,20,23,25) else 'supplement',status='verified'))
    for p in ['6a','6b']:
        for x in j(p,'research_table_inventory'):
            src=path(p,x.get('path',x.get('file')))
            check(src,x['sha256'])
            tables.append(dict(id=p+'-'+x['id'],caption=src.stem.replace('_',' ')+' in the original Phase 9.'+p.upper()+' scope.',source=src.as_posix(),sha256=x['sha256'],placement='historical supplement',status='verified'))
    figures=[]
    def include(p,id,title,caption,files,source,placement):
        verify(files)
        png=next(k for k in files if k.endswith('.png'))
        with open(png,'rb') as f:h=f.read(24)
        require(h[:8]==b'\x89PNG\r\n\x1a\n',png)
        figures.append(dict(id=p+'-'+id,purpose=title,experiment='9.'+p.upper()+' / '+source,source=source,source_index=path(p,'artifact_fingerprints.json').as_posix(),source_sha256=sha(path(p,'artifact_fingerprints.json')),files=files,caption=caption,limitations='Finite illustrative study. Keep the original scale and eligibility definition.',placement=placement,resolution=' x '.join(str(int.from_bytes(h[k:k+4],'big')) for k in [16,20]),format=sorted({Path(k).suffix for k in files}),status='hash and PNG header verified'))
    for p in ['6a','6b']:
        for x in j(p,'figure_inventory'):
            id=x['id']
            include(p,id,x['title'],x['caption'],x.get('files',x.get('paths_sha256')),x['source'].replace('�','–'),'primary' if (p,id) in [('6a','F01'),('6a','F02'),('6a','F07'),('6a','F10'),('6b','F11')] else 'diagnostic' if id in ['F08','F09','F12'] else 'supplementary')
    for spec in '3b/01_workflow 1/01_recovery 2/06_limits 3a/01_grid 3a/02_sobol 3b/05_E9 4a/01_architecture 4b/04_recovery 4c/06_pairs 5/02_matrix 5/03_policy'.split():
        p,id=spec.split('/')
        m={k:v for k,v in j(p,'artifact_fingerprints').items() if Path(k).stem==id and Path(k).suffix in ['.png','.svg'] and k.startswith('reports/phase_9_'+p+'/')}
        include(p,id,id[3:],'Phase 9.'+p.upper()+' '+id[3:]+' within its original experimental design. See the accompanying phase report.',m,'report.md','secondary')
    cover=["F01 — Optimization architecture.","F02 — Process response.","F03 — Objective and constraint framework.","F04 — Grid and Sobol search.","F05 — Pareto front comparisons.","F06 — Hypervolume.","F07 — IGD.","F08 — Budget and convergence.","F09 — Statistical effect interpretation.","F10 — Uncertainty propagation.","F11 — Scenario convergence.","F12 — Expected profit and risk.","F13 — Recovery versus burden.","F14 — Joint reliability.","F15 — Constraint failure contributions.","F16 — Eligibility filtering.","F17 — TOPSIS methodology.","F18 — Preference profile recommendations.","F19 — Weight sensitivity.","F20 — Normalization sensitivity.","F21 — Rank reversal.","F22 — Criterion correlation.","F23 — Computational trade-offs.","F24 — End-to-end recommendation traceability."]
    ids='3b-01_workflow 1-01_recovery 2-06_limits 3a-01_grid+3a-02_sobol 3b-05_E9 6a-F01 6a-F02 6a-F05 4c-06_pairs 4a-01_architecture 6a-F12 6a-F07 4b-04_recovery 6a-F10 6a-F11 6b-F17 5-02_matrix 5-03_policy 6b-F10 6b-F11 6b-F13 6b-F12 6b-F05 6b-F15'.split()
    put('visual_quality_audit.json',dict(coverage=dict(zip(cover,ids,strict=True)),reused=len(figures),new=0,qa='Verified historical inventories and dimensions. No rerender or new visual inspection. Use recovery and burden with T18, T17 and the common physical ID.',excluded='Composite previews, unsupported speedup and live performance plots'))
    for kind,items in [('figure',figures),('table',tables)]:
        put('research_'+kind+'_inventory.json',items)
        tab('publication_'+kind+'_selection',items)
        put(kind+'_captions.md','\n\n'.join('**'+x['id']+'** '+x['caption'] for x in items))
def c11():
    q=data('publication_claims')
    questions=[dict(**x,original=y,overlap='Shared budget and cost evidence' if x['row'] in ['RQ1','RQ2','RQ-B1','RQ-B2','RQ-B3'] else 'Shared decision and sensitivity evidence' if x['row'] in ['RQ7','RQ9','RQ-B8'] else 'Distinct endpoint') for x,y in zip(q,j('6a','research_questions')+j('6b','research_questions'),strict=True)]
    put('research_questions.json',questions)
    tab('research_question_evidence',questions)
    answers='\n\n'.join('### '+x['id']+' · '+x['interpretation']+'\n\n'+x['claim']+' '+x['limitations']+'. Evidence in '+x['phase']+' '+x['evidence']+'.' for x in q)
    put('research_findings.md',answers)
    def md(n):return (O/(n+'.md')).read_text(encoding='utf8')
    figures=data('research_figure_inventory')
    gallery='\n\n'.join('['+x['purpose']+'](../../'+next(k for k in x['files'] if k.endswith('.png'))+') — '+x['caption'] for x in figures if x['placement']=='primary')
    summary='Across six matched design cells, NSGA-II led mean anchored hypervolume. Grid led original E9 distance at both sizes. None of 24 optimizer sign comparisons survived adjustment. Of 19 physical representatives, four met the conservative 90% GOLD criterion and none met 95% or 99%. Arithmetic preserved every historical winner, yet 25 of 45 alternative normalizations changed the leader. These results support conditional software decisions only.'
    reproduce='From the project root use the recorded .venv-rag Python 3.11 interpreter with -B -u scripts/consolidate_phase_9_6c.py --resume 14 to validate a completed prefix. Preserve the original manifests, environment versions, read-only evidence baseline and both prior backups. Review the detached verifier before consumption. Do not rerun archived campaigns. For a new revision retain the prior receipts and invalidate from the first changed dependency. See regression_environment.json for suite partitioning.'
    guide='Start with experiment_summary.csv. Resolve phase-qualified IDs through the historical index. Join policies by physical ID, retaining F as an alias of D. Use matched_algorithm_results by cell and seed. Join eligibility_registry.json to recommendation_matrix.csv by scope. A change of mask requires a separate normalization. Consult the claim matrix before quoting estimates.'
    append='[Table selections](publication_table_selection.csv) · [Figure selections](publication_figure_selection.csv) · [Equation map](equation_implementation_mapping.csv) · [Threats](threats_to_validity.md) · [Claims](claim_evidence_matrix.csv)'
    table='|Cell|Size|Generated|With anchors|HV leader|IGD leader|\n|---|---:|---:|---:|---|---|\n'+'\n'.join('|'+ '|'.join(x[k] for k in ['e','n','combined','actual_per_run','hv_leader','igd_leader'])+'|' for x in rows('6c','evaluation_budget_reconciliation'))
    risk='The primary bank uses 200,000 validation rows. The extra 200,000 rows diagnose sensitivity. U90 crosses the empirical 90% boundary in the diagnostic total. Keep its primary classification. The 52 monitored primary series meeting their criteria cannot settle all convergence questions.'
    limits=md('threats_to_validity')+'\n\n'+md('decision_limitations')+'\n\n'+md('uncertainty_limitations')
    for n,v in dict(methodology=mathdoc,results_and_discussion=table+'\n\n'+answers,research_summary=summary,limitations=limits,reproducibility=reproduce,experiment_guide=guide,appendix=append).items():put('phase_9_'+n+'.md',v)
    headings=["1. Executive summary.","2. Research motivation.","3. Research objectives.","4. Research questions.","5. Position within RECLAIM-AI.","6. Assumptions and scope.","7. Mathematical process formulation.","8. Recovery modelling.","9. Economic objective formulation.","10. Burden formulation.","11. Multi-objective optimization.","12. Constraint handling.","13. Grid and Sobol methodology.","14. NSGA-II methodology.","15. Experimental design.","16. Evaluation-budget fairness.","17. Hypervolume and IGD methodology.","18. Statistical evaluation.","19. Uncertainty modelling.","20. Robust optimization.","21. Reliability validation.","22. TOPSIS methodology.","23. Preference sensitivity.","24. Decision robustness.","25. Numerical consistency.","26. Computational efficiency.","27. Integration validation.","28. Results and discussion.","29. Practical interpretation.","30. Comparison limitations.","31. Threats to validity.","32. Reproducibility.","33. Scientific and industrial limitations.","34. Future research.","35. Conclusions.","36. Evidence and artifact references.","37. Supplementary material inventory."]
    sections=[summary,'Higher metal yield can require extra processing and cost. A policy ranking is meaningful only after specifying the acceptable resource and reliability constraints.','Compare search quality at matched attempts, quantify model risk, and test whether numerical and methodological choices change the decision.',answers,'The optimization layer consumes evidence-based material assumptions and returns conditional recommendations. A detector count supplies no batch mass.','Illustrative REVIEW with a hypothetical whole board and historical prices. The 100 g archived request is distinct from the 1 kg demonstration.',mathdoc.replace('\n## ','\n### '),'At the reference controls the Cu, Au and Ag yields are 153.9, 0.82195 and 0.1296 g. The 827.871 g uncharacterized fraction remains outside the revenue model.','2023 price inputs of 8.29, 58251.97 and 712.51 EUR/kg give gross 49.2483790375 EUR. A 95% payable fraction and 23 EUR cost leave 23.785960085625 EUR. Scenario expectation is 23.79301949495349 EUR.','The index equals 100 at baseline. J reaches 160, illustrating why a recovery leader can fail a resource ceiling. No carbon conversion is available.','Study E8, E9 and E10 separately. Adding an objective changes volume dimension and prevents interpreting raw volume differences as marginal benefit.','Check all four E10 inequalities jointly. Joint probability is unavailable outside GOLD. Report overlap of failure modes separately.','Grid covers a fixed mesh. Sobol uses low-discrepancy proposals. The matched study uses one Grid and five Sobol runs per cell. Original 9.3A meshes remain separate.',md('algorithm_pseudocode'),'The two sizes couple population and generations. Four target designs enter E8 and E9. Only GOLD enters E10. Target archives are merged before quality measurement.',table,md('algorithm_limitations'),'The six paired policy contrasts form a separate family. Five passed Holm and four exceeded illustrative margins. A small detectable tail difference does not justify a practical preference.',md('uncertainty_limitations'),'R1–R9 explore mean, downside, burden and metal trade-offs. R10 compares existing results. Shared optimization prefixes do not replace independent evaluation.',risk,'[Preference profiles](profiles.csv) order weights by mean, recovery, burden and lower tail. The family 90% balanced leader is HR. Empty higher scopes abstain.',md('decision_limitations'),'A user who changes the normalization or removes K can change the preferred eligible alternative. Disclose the eligible set and rerank only on explicit request.','At 64 digits the maximum score discrepancy was about 2.8051e−12. Across 6,119 pairs the smallest gap exceeded 5.47e−8. A 1e−12 tie tolerance still requires explicit boundary checks.',md('resource_limitations'),md('integration_limitations'),gallery,'The unrestricted balanced choice R5 and family 90% choice HR answer different questions. Their scores cannot be compared across sets.','The E9 quotation 1.099716 remains unattributed. Use 1.0999167764327757 for reconstructed extended Sobol HV. Neither common seeds nor matched proposal counts imply equal execution cost.',md('threats_to_validity'),reproduce,'Synthetic response parameters lack empirical calibration. Licensing, dataset independence and human evaluation remain outstanding. No industrial guarantee follows.','Prioritize independent batch measurements, prospective cost instrumentation, stakeholder preference studies and live adapter tests under separate approval.',summary,'[Source registry](evidence_registry.json) and [economic quote IDs](material_economic_reconciliation.json) preserve provenance. Full bibliographic details are not established here. Verify them before submission.',append]
    put('phase_9_research_report.md','# Phase 9 · Optimization research technical report\n\nRetrospective academic source document for REVIEW. No peer review claimed.\n\n'+'\n\n'.join('## '+h+'\n\n'+s for h,s in zip(headings,sections,strict=True)))
def c12():
    stages='image and batch|input validation|classification|component detection|inventory|scientific retrieval|material|recovery|economics|environmental evidence|uncertainty|optimization|eligibility|TOPSIS|explanation|report'.split('|')
    warnings='synthetic response|historical prices|normalization sensitivity|weight sensitivity|rank reversal|criterion redundancy|reliability uncertainty|unsupported high reliability|missing evidence|insufficient image evidence|unverified real-world applicability'.split('|')
    errors='INVALID_INPUT SCIENTIFIC_BLOCKED MISSING_EVIDENCE NO_CONTRAST UNAVAILABLE'.split()
    def obj(d,required=None):return dict(type='object',properties=d,required=list(d) if required is None else required,additionalProperties=False)
    key=dict(type='string',pattern='^[A-Za-z0-9_-]{1,80}$')
    positive=dict(type='number',exclusiveMinimum=0)
    prob=dict(type='number',minimum=0,maximum=1)
    gram=dict(type='number',minimum=0)
    real=dict(type='number')
    def array(x):return dict(type='array',items=x)
    def nullable(x):return dict(anyOf=[x,dict(type='null')])
    scope=dict(enum=list(data('eligibility_registry')['members']))
    common=dict(fixture={'const':True},request_id=key,batch_id=key)
    request=obj(dict(**common,mode={'const':'REVIEW'},acknowledged={'const':True},mass_g=dict(type='number',minimum=100,maximum=2000),scope=scope,profile=dict(enum=list(j('5','decision_protocol')['profiles'])),image=nullable(obj(dict(id=key,width_px=dict(type='integer',minimum=1),height_px=dict(type='integer',minimum=1)))),components=array(obj(dict(category=key,count=dict(type='integer',minimum=0),dimensions_mm=nullable(dict(**array(positive),minItems=3,maxItems=3))))),evidence=array(obj(dict(source_id=key,locator=key,metal=dict(enum=['Cu','Au','Ag']),fraction=prob,basis={'const':'illustrative'})))))
    alt=obj(dict(id=key,profit_eur_batch=real,recovery=prob,burden=gram,cvar05_eur_batch=real,joint=nullable(prob)))
    rank=obj(dict(id=key,score=prob,group=dict(type='integer',minimum=1)))
    response=obj(dict(**common,status=dict(enum=['RANKED','ABSTAIN','ERROR']),scope=scope,warnings=dict(**array(dict(enum=warnings)),minItems=len(warnings),uniqueItems=True),error=nullable(dict(enum=errors)),reason=nullable(dict(enum=['NO_ELIGIBLE_ALTERNATIVE'])),recommendation=nullable(key),ranking=array(rank),alternatives=array(alt),estimates=nullable(array(obj(dict(metal=dict(enum=['Cu','Au','Ag']),contained_g=gram,recovered_g=gram,source_id=key)))),environmental_evidence=nullable(key),uncertainty=nullable(obj(dict(primary_rows={'const':200000},bank={'const':bank}))),release=key))
    def variant(status,props):return dict(properties=dict(status={'const':status},**props))
    nil=dict(type='null')
    response['oneOf']=[variant('RANKED',dict(recommendation=key,ranking=dict(minItems=2),alternatives=dict(minItems=2),scope=dict(enum=[k for k,v in data('eligibility_registry')['members'].items() if v]),error=nil,reason=nil,uncertainty=dict(type='object'))),variant('ABSTAIN',dict(recommendation=nil,ranking=dict(maxItems=0),reason=dict(type='string'),error=nil)),variant('ERROR',dict(recommendation=nil,ranking=dict(maxItems=0),error=dict(type='string'),reason=nil))]
    schema={'$schema':'https://json-schema.org/draft/2020-12/schema','oneOf':[request,response]}
    put('phase_10_interface_schema.json',schema)
    req=dict(fixture=True,request_id='fixture1',batch_id='demo',mode='REVIEW',acknowledged=True,mass_g=1000,scope='family_0.9',profile='BALANCED',image=None,components=[],evidence=[dict(source_id='study',locator='table1',metal=k,fraction=float(v),basis='illustrative') for k,v in j('6b','material_mass_validation')['fractions'].items()])
    put('phase_10_request_examples.json',dict(valid=[req,req|dict(scope='family_0.95')],invalid=[req|dict(mode='SCIENTIFIC'),req|dict(acknowledged=False),req|dict(mass_g=-1)]))
    mat={x['label']:x for x in rows('4c','decision_evidence_matrix')}
    ranked=[dict(id=x['label'],score=float(x['score']),group=int(x['rank'])) for x in rows('5','rankings') if x['experiment']=='family_0.9/BALANCED']
    alts=[]
    for y in ranked:
        x=mat[y['id']]
        alts.append(dict(id=y['id'],profit_eur_batch=float(x['operating_profit']),recovery=float(x['balanced_recovery']),burden=float(x['resource_burden']),cvar05_eur_batch=float(x['cvar05']),joint=float(x['joint'])))
    abst=dict(fixture=True,request_id='fixture1',batch_id='demo',status='ABSTAIN',scope='family_0.95',warnings=warnings,error=None,reason='NO_ELIGIBLE_ALTERNATIVE',recommendation=None,ranking=[],alternatives=[],estimates=None,environmental_evidence=None,uncertainty=dict(primary_rows=200000,bank=bank),release='proposal1')
    examples=[abst,abst|dict(status='RANKED',scope='family_0.9',reason=None,recommendation='HR',ranking=ranked,alternatives=alts),abst|dict(status='ERROR',reason=None,error='SCIENTIFIC_BLOCKED',uncertainty=None)]
    import jsonschema
    jsonschema.Draft202012Validator.check_schema(schema)
    for x in examples+[req]:jsonschema.validate(x,schema)
    put('phase_10_response_examples.json',examples)
    put('phase_10_error_contract.json',dict(codes=errors,behavior='Fail closed, clear ranking and recommendation. Never return path, credential or exception text.'))
    put('phase_10_warning_requirements.json',warnings)
    transfer('6b',dict(phase_10_integration_gaps='phase_10_interface_gaps'))
    criteria=['Require REVIEW and explicit acknowledgement. Deny scientific mode.','Validate the closed schema. Every key is required, unavailable values use explicit nullable fields. Reject nonfinite numbers.','Treat image metadata and counts as context only. Require applicable whole-batch evidence and verified units before material estimation. Missing evidence must stop the estimate.','Reject inconsistent fractions, mass sums above feed and recovery above containment. Never present assumed composition as measured.','Keep null reliability unavailable. Filter by requested primary mask before normalization. Never relax scope or use diagnostic rows.','Abstain on empty sets. Require unique physical IDs, complete eligible membership, whole ties and a winner in the first group. Verify response scope and IDs against request.','Expose opaque IDs only. Suppress protected locations, credentials and unverified fallback values. Attach every warning.','Verify reproducibility against immutable versions, audit provenance and independently test every adapter before integration.']
    put('phase_10_acceptance_criteria.json',criteria)
    put('phase_10_handoff.json',dict(status='proposed fixtures only',implementation_started=False,stages=stages,criteria=criteria,protocol=sha(P),required='Use detached release identity and developer contract before development.'))
    put('phase_10_system_architecture.md','# Proposed data flow\n\n'+' → '.join(stages)+'\n\nKeep image observations separate from batch measurements. Resolve evidence by opaque identifiers behind the trust boundary. Preserve immutable source, scenario and decision versions. Environmental measurements require independent provenance. Keep the burden proxy separate. On adapter failure return a typed error before downstream calculation.')
    put('phase_10_developer_contract.md','# Proposed adapter acceptance\n\nStatic examples only. The schema checks structure. Cross-record and physical invariants below require independent adapter tests. Currency is historical EUR per batch. Fractions use [0,1]. Controls and normalization are frozen by the selected release. The first ranked group is authoritative for ties. The single recommendation field is a display label only.\n\n'+'\n\n'.join(criteria)+'\n\nMandatory warnings include '+', '.join(warnings)+'.')
def payload(d,bm,m):
    a=bm['files']
    require(len(a)==bm['file_count']==len(m) and {x['path']:x['sha256'] for x in a}==m,'membership')
    verify(m,d)
    require(all((d/x['path']).stat().st_size==x['bytes'] for x in a) and sum(x['bytes'] for x in a)==bm['total_bytes'],'bytes')
def classify(k,size):
    s=k.lower()
    if re.search(r'(^|/)(\.env|credentials|secrets?)|\.pem$|\.key$',s):return 'EXCLUDE_CREDENTIAL_OR_SECRET'
    if s.endswith(('.onnx','.pt','.pth','.db','.sqlite3','.safetensors')):return 'EXCLUDE_DATABASE_OR_MODEL'
    if size>10*1024**2:return 'EXCLUDE_LARGE_GENERATED_ARTIFACT'
    if s.startswith(('datasets/','models/')):return 'EXCLUDE_RESTRICTED_EVIDENCE'
    if '/attempts/' in s or s.endswith(('.log','.tmp','.pyc')):return 'EXCLUDE_LOCAL_ONLY'
    if s.startswith('reports/phase_9_'):return 'REQUIRES_MANUAL_REVIEW'
    if k in [F.as_posix(),T.as_posix(),'scripts/regression_phase_9_6c.py'] or any(k in j(p,'artifact_fingerprints') for p in phases) and s.startswith(('src/','tests/','scripts/','configs/')):return 'RECOMMENDED_FOR_COMMIT'
    return 'UNRELATED_PREEXISTING_CHANGE'
R=Path('scripts/regression_phase_9_6c.py')
def partition():
    modules=sorted(k.as_posix() for k in Path('tests').glob('test*.py'))
    historical=[k for k in j('5','regression')['sources'] if k.startswith('tests/')]
    rag=historical+['tests/test_comparison96.py','tests/test_validation96b.py',T.as_posix()]
    rag+= [k for k in modules if re.search('test_(agentic|rag_|scientific_|phase_6_|recovery_data)',k)]
    require(set(modules)==set(j('6b','phase_9_6c_handoff')['tests']['candidate_modules'])|{T.as_posix()} and set(rag)<=set(modules),'module drift')
    return {'numerical':rag,'main':[k for k in modules if k not in rag]}
def conduct():
    require(git('rev-parse','HEAD')==head,'HEAD')
    for i in range(13):verify(read(rc(i))['outputs'])
    for name,files in partition().items():
        d=X/name
        key={k:sha(k) for k in files+[R.as_posix()]}
        if (d/'result.json').exists():
            require(read(d/'inputs.json')==key,'changed suite')
            print('reuse',name)
            continue
        require(not d.exists(),'inspect partial run')
        execute(d,name,files,key)
def execute(d,name,files,key):
    raise RuntimeError('C13 generation requires the archived runner. Use regression_phase_9_6c.py for portable subsets.')
def retry():
    for name,env in [('numerical','numerical'),('main','main')]:
        targets=[k for g in ['numerical','main'] for k,v in read(X/g/'result.json')['tests'].items() if v['status']=='failed' and 'yolo11s' not in k and ('consolidation96c' in k)==(env=='numerical')]
        d=X/('retry_'+name)
        if not d.exists():execute(d,env,targets,{k:sha(k.split('::')[0]) for k in targets})
def c13():
    groups=partition()
    inventory={}
    results={}
    attempts=[]
    env={}
    exclusions=[]
    for g in ['numerical','main','retry_numerical','retry_main']:
        d=X/g
        v=read(d/'result.json')
        raw=read(d/'inputs.json')
        for k,h in raw.items():
            if k!=T.as_posix():check(k.split('::')[0],h)
        require(v['stats']['completed']==v['stats']['collected']==len(v['tests']) and not v['stats']['errors'],g)
        env[g]=dict(python=v['python'],pytest=v['pytest'],seconds=v['seconds'],exit=v['exit'],stats=v['stats'],inputs=raw,logs={n:sha(d/n) for n in ['pytest.log','result.json','events.jsonl']})
        exclusions+=v['excluded']
        for k,x in v['tests'].items():
            if g.startswith('retry'):require(results[k]['status']=='failed',k)
            else:require(k not in results,k)
            if x['status']!='passed':attempts.append(dict(node=k,group=g,detail=x.get('detail','')))
            results[k]=dict(group=g,status=x['status'],seconds=x['seconds'])
    helper='tests/test_comparison96.py::tests'
    for k in exclusions:require('two_epoch_training' in k or 'real_training_pipeline' in k,k)
    for g,files in groups.items():
        for k in files:
            tests=[name for name in results if name.split('::')[0]==k]
            require(tests,k)
            phase='9.5' if k in j('5','regression')['sources'] else '9.6A' if 'comparison96' in k else '9.6B' if 'validation96b' in k else '9.6C' if k==T.as_posix() else 'additional'
            inventory[k]=dict(module=k,phase=phase,environment=g,sha256=sha(k),collected=len(tests),parameterized=sum('[' in t for t in tests),failed=sum(results[t]['status']=='failed' for t in tests),overlap=int(helper in tests),excluded=[x for x in exclusions if x.startswith(k+'::')])
    totals=collections.Counter(x['status'] for x in results.values())
    failures=[k for k,x in results.items() if x['status']!='passed']
    require(all('yolo11s' in k for k in failures),'unexpected failure')
    put('regression_environment.json',dict(partitions=env,workspace='phase_9_6c',isolation='TEMP TMP MPLCONFIGDIR YOLO_CONFIG_DIR XDG_CACHE_HOME TORCH_HOME partitioned. Offline fixtures, temporary databases, local inference smoke checks. No production training.'))
    put('test_inventory.json',dict(modules=inventory,excluded_training=exclusions,missing=[],renamed=[],duplicates=[helper],baseline='562 pinned cases plus 32 and 24. Imported helper reentered 32 unittest cases and is not an independent requirement.',collection_errors=0))
    tab('test_inventory_reconciliation',inventory.values())
    new=[k for k in results if k.startswith(T.as_posix())]
    coverage=[]
    for line in ["01 Historical dependency authentication.","02 Protocol identity.","03 Approved supersession handling.","04 Experiment identifier isolation.","05 Alias and representative identity.","06 Experiment budget consistency.","07 Objective directions.","08 Constraint directions.","09 Unit compatibility.","10 Material mass conservation.","11 Recovery physical bounds.","12 Economic arithmetic.","13 Expected versus deterministic profit.","14 Burden interpretation.","15 Hypervolume comparison eligibility.","16 IGD comparison eligibility.","17 Statistical interpretation restrictions.","18 Primary versus diagnostic scenario separation.","19 Joint reliability applicability.","20 Familywise eligibility masks.","21 Empty 95% eligibility behavior.","22 Empty 99% eligibility behavior.","23 No silent scope relaxation.","24 TOPSIS matrix orientation.","25 Eligibility-before-normalization.","26 Numerical tolerance preservation.","27 Tie-sensitivity interpretation.","28 Normalization warning propagation.","29 Rank-reversal warning propagation.","30 Data-derived weighting limitations.","31 Claim-to-evidence consistency.","32 Unsupported claim rejection.","33 Publication unit consistency.","34 Figure source integrity.","35 Table source integrity.","36 Research-question coverage.","37 Interface schema validation.","38 Invalid input handling.","39 Scientific fail-closed behavior.","40 REVIEW acknowledgement.","41 Unsupported recommendation prevention.","42 Nullability preservation.","43 Error contract consistency.","44 Deferred historical status preservation.","45 Release inventory completeness.","46 Checkpoint integrity.","47 Backup completeness.","48 Invalid backup detection.","49 Recovery invalidation behavior.","50 Git safety and release exclusion rules."]:
        i=int(line[:2])
        k=next(k for k in new if int(k.split('_')[-3])<=i<=int(k.split('_')[-2]))
        coverage.append(dict(requirement=line,test=k,status=results[k]['status']))
    tab('validation_coverage_matrix',coverage)
    put('regression_results.json',dict(collected=len(results),executed=len(results),unique_checks=len(results)-1,excluded=len(exclusions),tests=results,**{k:totals[k] for k in 'passed failed errors skipped xfailed xpassed'.split()},unresolved=failures,initial_failures=len(attempts),targeted_retries=sum(x['group'].startswith('retry') for x in results.values())))
    put('regression_failures.json',dict(initial=attempts,remaining=failures,classification='BLOCKING_REGRESSION_FAILURE' if failures else 'clear',policy=sha('reports/phase_4_4/academic_use_approval.json'),diagnosis='Legacy pending and blocked assertions conflict with the current approved academic policy. Keep the historical tests and policy unchanged. Future authorization needed for separate fixture isolation and current-state coverage.',repairs='Matched constraints by metric. PDF fixture used main interpreter. Two invalid image cases passed in isolation without the Ultralytics Pillow patch. Full mixed-process compatibility remains unproven.'))
    put('regression_summary.md',"""# Regression disposition

One full pass in two partitions collected 1,084 pytest items after two training exclusions. Of these, 562 belong to the Phase 9.5 runner, 32 to 9.6A, 24 to 9.6B, nine to 9.6C and 456 to other suites. One additional imported helper duplicated 32 unittest checks. The 28 pytest subtests are not added to the item count. Six items failed initially. Four passed targeted retries. Two historical YOLO policy assertions remain blocking. No historical test or approval record was edited.

The imported tests helper wrote 9.6A validation_results.json with identical content and changed validation/tests.txt from 0.023s to 0.022s. With owner approval the latter was restored byte-for-byte from the protected backup. Both current hashes match the accepted release. The changed log is preserved as incident evidence. Future collection must exclude the imported helper. No change of file time is evidence of scientific work.
""")
    put('regression_incident.json',dict(helper=helper,original=sha(path('6a','validation/tests.txt')),observed=sha(O/'attempts/pytest_imported_helper.txt'),changed_log=(O/'attempts/pytest_imported_helper.txt').read_text(),resolution='Owner-authorized restoration from protected 9.6A backup, byte verified'))
    put('performance.json',dict(stages={i:read(rc(i))['seconds'] for i in range(13)},pytest_seconds={g:x['seconds'] for g,x in env.items()},scope='Stage timers exclude authoring and approval waits. C13 receipt measures reconciliation only. Final receipts cover later stages. No research campaigns repeated.'))
def upstream():
    idx=data('historical_integrity')
    seen={}
    for p,x in idx.items():
        check(x['path'],x['sha256'])
        for k,h in read(x['path']).items():
            require(seen.setdefault(k,h)==h,k)
    verify(seen)
    for x in data('evidence_registry')['sources']:check(x['id'],x['observed'])
    verify(j('6b','startup_external')['external'],Path(j('6b','deferred_historical_requirements')['source']))
    return len(seen)
def c14():
    import jsonschema
    n=upstream()
    check(P,data('protocol_fingerprint')['protocol'])
    check(O/'acceptance_contract.json',data('protocol_fingerprint')['contract'])
    for a in data('experiment_registry'):check(a['source'],a['sha256'])
    for x in data('research_table_inventory'):check(x['source'],x['sha256'])
    for x in data('research_figure_inventory'):verify(x['files'])
    for x in data('publication_claims'):check(x['artifact'],x['sha256'])
    for x in rows('6c','equation_implementation_mapping'):check(x['implementation'],x['sha256'])
    report=(O/'phase_9_research_report.md').read_text(encoding='utf8')
    require([int(k) for k in re.findall(r'^## (\d+)\.',report,re.M)]==list(range(1,38)),'headings')
    require(all((O/k).is_file() for k in re.findall(r'\]\(([^)]+)\)',report)),'links')
    require(len(data('research_questions'))==22 and len(rows('6c','validation_coverage_matrix'))==50,'coverage')
    refs=rows('6c','reference_set_sensitivity')
    for size in ['64','128']:
        cell=[x for x in refs if x['e']=='E9' and x['n']==size]
        require([min(cell,key=lambda x:float(x[k]))['method'] for k in ['original','without_Grid','without_Sobol','without_NSGA']]==['Grid','NSGA','NSGA','Grid'],'IGD')
    paired=[x for x in rows('6c','statistical_findings') if x['family']=='9.4C paired']
    require(len(paired)==6 and sum(x['result']=='supported' for x in paired)==5 and sum(x['practical']=='supported and notable' for x in paired)==4,'paired')
    require(any(x['case']=='unrestricted/BALANCED' and x['removed']=='K' and json.loads(x['updated'])==['D'] for x in rows('6c','rank_reversal_summary')),'K')
    z=rows('6c','decision_summary')[0]
    require(z['local_win']=='0.3452' and float(z['paired_win'])==1 and int(z['model_changes'])==9,'sensitivity')
    require(len([x for x in rows('6c','reliability_summary') if x['joint']!='null'])==13,'GOLD')
    s=jsonschema.Draft202012Validator(data('phase_10_interface_schema'))
    for x in data('phase_10_response_examples'):s.validate(x)
    for x in data('phase_10_request_examples')['invalid']:require(not s.is_valid(x),'negative')
    results=data('regression_results')
    require(results['failed']==len(results['unresolved'])==2 and results['passed']+results['failed']==results['executed']==results['collected'],'review changed disposition')
    deferred=j('6b','deferred_historical_requirements')
    put('deferred_historical_requirements.json',deferred)
    tab('historical_requirement_mapping',deferred['trace']+deferred['batch'])
    put('remaining_issues.json',dict(blocking=results['unresolved'],limitations=rows('6c','remaining_research_gaps'),preserve=['Earlier E9 origin unresolved','Unequal cost windows','Normalization changes leaders','Illustrative weights and synthetic response','No global optimality','Dataset independence, licensing and human evaluation outstanding','No live integration or scientific validation']))
    audit=dict(status='BLOCKING_REGRESSION_FAILURE',historical_members=n,reviewed_entries=sum(x['count'] for x in data('historical_integrity').values()),experiments=len(data('experiment_registry')),approved_replacements=2,restored_log=sha(path('6a','validation/tests.txt')),verified='Hashes, masks, aliases, units, pair families, reference dependence, claims, rankings, inventories, schema, documentation links and 50 grouped checks',historical_content_matches=True,untouched_during_execution=False,release_accepted=False)
    put('final_consistency_audit.json',audit)
    put('validation_results.json',audit|dict(regression_passed=False,tests=results['executed'],failed=results['failed']))
    put('readiness.json',dict.fromkeys('consolidation_protocol_frozen historical_dependencies_authenticated experiment_registry_verified mathematical_consistency_verified numerical_results_reconciled research_claims_verified research_documentation_complete publication_materials_prepared regression_inventory_reconciled complete_authorized_regression_executed phase_10_contracts_prepared release_integrity_verified historical_remediation_deferred git_inventory_ready'.split(),True)|dict.fromkeys('phase_9_6c_execution_complete phase_9_6c_requirements_satisfied phase_9_6_complete phase_9_academic_implementation_complete phase_10_development_ready required_regression_tests_passed historical_requirements_closed scientific_validation industrial_readiness global_optimality_established live_production_integration_verified empirical_process_calibration_complete dataset_independence_fully_established new_optimization_campaign_executed new_physical_scenarios_generated new_model_training_executed phase_10_started phase_11_started git_staged git_committed git_pushed public_release_ready'.split(),False)|dict(scope='Blocked candidate only. Integrity and Git inventory flags effective only with verified C15 and detached C16.'))
    put('phase_9_completion_report.md',"""# Phase 9 academic acceptance withheld

The research report, 22 question records, decision evidence and proposed contracts are available for review. The candidate has two unresolved historical YOLO assertions concerning current versus pre-approval state. No accepted Phase 9 release or Phase 10 authorization follows from file integrity. See regression_summary.md, regression_failures.json and remaining_issues.json.

C00–C12 produced the retrospective research package. C13 records execution and four targeted recoveries. C14 holds academic acceptance. C15 authenticates the incremental candidate only. C16 supplies a detached Git review. Verify each stage receipt and the external checkpoint before reuse. Full standalone recovery requires the historical releases, local model and evidence resources and existing interpreters. No historical experiments were repeated. Bounded regression fixtures are distinct from research campaigns.
""")
def copyset(m,d):
    records=[]
    for k,h in sorted(m.items()):
        f=d/safe(k)
        f.parent.mkdir(parents=True,exist_ok=True)
        if not f.exists():
            tmp=f.with_suffix(f.suffix+'.tmp')
            shutil.copyfile(k,tmp)
            check(tmp,h)
            tmp.rename(f)
        check(f,h)
        records.append(dict(path=k,bytes=Path(k).stat().st_size,sha256=h))
    bm=dict(files=records,file_count=len(records),total_bytes=sum(x['bytes'] for x in records))
    payload(d,bm,m)
    return bm
def c15():
    require(not M.exists() and not list(B.glob('phase_9_6c_*')),'existing candidate, verify before resuming')
    put('phase_9_upstream_release_index.json',dict(phases=data('historical_integrity'),scope='Logical release on this installation, blocked pending regression. Not a standalone restoration. Preserve previous manifests and archives, protected registers, evidence DB, models and interpreter environments.',external=j('6b','startup_external')['external']))
    members={k:v for i in range(15) for k,v in read(rc(i))['outputs'].items()}
    members.update(out)
    members.update({k.as_posix():sha(k) for k in [F,T,R,*[rc(i) for i in range(15)]]})
    require(all(f.as_posix() in members for f in O.rglob('*') if f.is_file() and 'attempts' not in f.parts),'unlisted files')
    verify(members)
    put(M.name,members)
    verify(read(M))
    full=members|{M.as_posix():sha(M)}
    d=B/datetime.now().strftime('phase_9_6c_%Y%m%d_%H%M%S_%f')
    d.mkdir()
    bm=copyset(full,d)|dict(created=now(),destination=str(d),source=str(Path.cwd()),protocol=sha(P),release=sha(M),verified=True,accepted=False)
    f=d/'backup_manifest.json'
    atomic(f,encode(bm))
    payload(d,read(f),full)
    verify(full)
    put('candidate_checkpoint.json',dict(backup=str(d),manifest=sha(f),release=sha(M),protocol=sha(P),release_count=len(members),file_count=len(full),total_bytes=bm['total_bytes'],accepted=False,integrity=True))
    print('candidate',len(members),len(full),bm['total_bytes'],d,sha(M),sha(f))
def detach(i):
    d=Path(data('candidate_checkpoint')['backup'])
    if i==15:
        atomic(d/'checkpoint_status.json',rc(15).read_text(encoding='utf8'))
        check(d/'checkpoint_status.json',sha(rc(15)))
        print('checkpoint',sha(rc(15)))
    else:
        m=read(rc(16))['outputs']|{rc(k).as_posix():sha(rc(k)) for k in [15,16]}
        m.update(read(rc(15))['outputs'])
        m.pop(M.as_posix())
        dest=d/'detached'
        dest.mkdir(exist_ok=True)
        c=copyset(m,dest)|dict(checkpoint=sha(rc(15)),closure=sha(rc(16)),manifest=sha(d/'backup_manifest.json'),release=sha(M),protocol=sha(P),accepted=False,verified=True)
        f=O/'final_checkpoint_status.json'
        atomic(f,encode(c))
        atomic(dest/f.name,encode(c))
        check(dest/f.name,sha(f))
        payload(dest,read(f),m)
        print('closure',sha(f),sha(rc(16)),len(m))
def review():
    before=data('workspace_inventory')
    status=git('status','--porcelain','-uall').splitlines()
    require(set(status)==set(before['status'])|{'?? '+T.as_posix(),'?? '+R.as_posix()} and git('rev-parse','HEAD')==head and digest(git('ls-files','-s'))==before['index'],'working tree paths or index')
    keys={x[3:] for x in status}
    keys.update(k for p in phases for k in j(p,'artifact_fingerprints') if k.startswith('reports/phase_9_'))
    keys.update(k.as_posix() for k in O.rglob('*') if k.is_file())
    keys.update(x['path'] for x in data('historical_integrity').values())
    review=[]
    for k in sorted(keys):
        f=Path(k)
        size=f.stat().st_size
        category=classify(k,size)
        reason=category.replace('_',' ').lower()
        if category=='RECOMMENDED_FOR_COMMIT':
            content=f.read_text(encoding='utf-8-sig',errors='replace')
            if re.search(r'(?i)BEGIN [A-Z ]*PRIVATE KEY|(?:password|api_key|access_token)\s*[:=]\s*["\x27][^"\x27]{8,}',content):
                category='EXCLUDE_CREDENTIAL_OR_SECRET'
                reason='sensitive pattern, no content disclosed'
            elif re.search(r'(?i)[A-Z]:[\\/]+(?:users|reclaim-ai-workspace)',content):
                category='REQUIRES_MANUAL_REVIEW'
                reason='local workspace reference'
            else:reason='Phase 9 source, test or configuration, pending owner review'
        review.append(dict(path=k,bytes=size,classification=category,reason=reason,git='visible' if k in {x[3:] for x in status} else 'historical or ignored report'))
    return review
def c16():
    cp=data('candidate_checkpoint')
    d=Path(cp['backup'])
    check(d/'checkpoint_status.json',sha(rc(15)))
    check(d/'backup_manifest.json',cp['manifest'])
    check(M,cp['release'])
    verify(read(M))
    payload(d,read(d/'backup_manifest.json'),read(M)|{M.as_posix():sha(M)})
    review_rows=review()
    counts=collections.Counter(x['classification'] for x in review_rows)
    allow=[x['path'] for x in review_rows if x['classification']=='RECOMMENDED_FOR_COMMIT']
    tab('git_exclusions',[x for x in review_rows if x['path'] not in allow])
    put('proposed_git_allowlist.txt','\n'.join(allow)+'\n')
    put('git_review_inventory.json',dict(head=head,branch=git('branch','--show-current'),tracking=git('rev-parse','--abbrev-ref','@{u}'),index=data('workspace_inventory')['index'],index_unchanged=True,staged=git('diff','--cached','--name-only').splitlines(),tracked=git('diff','--name-only').splitlines(),counts=counts,ignored=git('check-ignore','-v',M.as_posix()),files=review_rows,visible_status=git('status','--porcelain','-uall').splitlines(),scope='Visible changes plus Phase 9 report members before closure. Unrelated status paths unchanged, no pre-run byte baseline for unrelated files. Excludes this detached inventory and its own receipt.'))
    put('git_release_review.md',"""# Owner review only

Do not stage this candidate. Resolve the two regression failures first. Review the explicit allowlist one path at a time for licensing, private paths, secrets and portability. Inspect each proposed diff and its staged counterpart only under fresh owner authorization. No bulk inclusion or force-adding ignored reports. Reports, large generated payloads, datasets, model weights, evidence databases, external environments and local logs require separate handling. The source allowlist alone cannot reproduce the logical release. Pattern scanning is not a security certification.
""")
    stats={f'C{i:02}':read(rc(i))['seconds'] for i in range(16)}
    put('closure_summary.json',dict(status='BLOCKING_REGRESSION_FAILURE',stages=stats,regression_seconds=sum(data('performance')['pytest_seconds'].values()),wall_start=read(rc(0))['start'],through=now(),candidate=cp,git=counts,inventory=sha(O/'git_review_inventory.json'),regression={k:v for k,v in data('regression_results').items() if k!='tests'},readiness=data('readiness')))
    print('Git',counts,sha(O/'git_review_inventory.json'))
if __name__=="__main__":
    portable.configure()
    configure_workspace()
    main()
