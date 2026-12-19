"""Generate local review evidence after the combined focused pytest run."""
from hashlib import sha256
from math import sqrt
from time import perf_counter
import json
import xml.etree.ElementTree as ET
import numpy as np
import psutil
from run_material_simulation import ROOT, reference, demo_model, simulate, Settings, Model, plots
from reclaim_ai.estimation import Mass, estimate, check_freeze
from reclaim_ai.estimation.monte_carlo import Output, EPS
from reclaim_ai.rag.review import Request, select

D=ROOT/'reports/phase_7_2'
METALS=('Cu','Au','Ag')
REVIEW=dict(operating_mode='REVIEW',acknowledge_illustrative=True)


def save(name,data):
    (D/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')


def control(run):
    results={}
    for m,c in zip(METALS,(.171,.000967,.000162)):
        w=1000.
        vx=100/6
        vy=(.1*c)**2/6
        var=c*c*vx+w*w*vy+vx*vy
        # Symmetric triangular central fourth moments and independent product expansion.
        x4,y4=2.4*vx**2,2.4*vy**2
        fourth=c**4*x4+w**4*y4+x4*y4+6*(c*c*w*w*vx*vy+c*c*x4*vy+w*w*vx*y4)
        s=run.output.statistics[m]
        n=s['n']
        result={}
        for k,target,se in [('mean',w*c,sqrt(var/n)),
                            ('sample_variance',var,sqrt((fourth-(n-3)/(n-1)*var**2)/n))]:
            error=abs(s[k]-target)
            result[k]=dict(expected=target,observed=s[k],absolute_error=error,limit=5*se,passed=error<=5*se)
            if error>5*se:
                raise ValueError(result)
        results[m]=result
    return results


def decimal_check(a):
    errors={}
    for i in (0,4999,9999):
        mass=float(a.inputs['mass'][i])
        q=Request(intent='illustrative',assumptions=['Synthetic draw'],mass_basis='whole_board',
            measurement_basis='whole_board',input_mass=mass,input_mass_unit='g',input_mass_origin='hypothetical',
            materials=list(METALS),illustrative_fractions={m:float(a.inputs[m][i]) for m in METALS})
        p=select(q,[],mode='REVIEW')
        r=estimate(p,Mass(value=str(mass),basis='whole_board',unit='g',source='Synthetic draw',
                          provenance='illustrative'),**REVIEW)
        errors[i]={m:abs(float(a.joint[m][i])/float(r.contained_g[m])-1) for m in METALS}
        if max(errors[i].values())>EPS:
            raise ValueError(errors)
    return errors


def main():
    start=perf_counter()
    (D/'examples').mkdir(exist_ok=True)
    groups=reference()
    model=demo_model()
    raw=(D.parent/'phase_7_1/examples/jung_1000g.json').read_bytes()
    a=simulate(groups,model,estimation_package=raw,progress=print,**REVIEW)
    o=a.output
    errors=decimal_check(a)
    fixed=simulate(groups,demo_model('fixed'),**REVIEW)
    cases=dict(primary=o,fixed=fixed.output,scientific=simulate(groups,model).output,
        unknown=simulate(groups,**REVIEW).output,partial=simulate(reference('partial'),**REVIEW).output,
        unacknowledged=simulate(groups,model,operating_mode='REVIEW').output)
    for name,out in cases.items():
        save('examples/'+name,out.model_dump(mode='json'))
    save('scientific_guard_validation',{k:dict(status=v.scenario_type,blocks=v.blocking_reasons,
        contained=v.estimate.model_dump(mode='json')['contained_g'],scientific=v.scientific_downstream_eligible)
        for k,v in cases.items()})
    repeat=simulate(groups,model,**REVIEW)
    other=simulate(groups,model,settings=Settings(seed=43),**REVIEW)
    checks=dict(same_seed=o==repeat.output,different_seed=o.joint_hash!=other.output.joint_hash,
        fixed=all(s['sd']==0 for s in fixed.output.statistics.values()),
        shared=all(np.array_equal(a.inputs['mass']*a.inputs[m],a.joint[m]) for m in METALS))
    analytical=dict(primary=control(a),alternate=control(other))
    for name,data in [('simulation_schema',Output.model_json_schema()),('phase_8_interface_schema',Output.model_json_schema()),
        ('uncertainty_schema',Model.model_json_schema()),('simulation_configuration',o.model_dump(mode='json',
        exclude={'estimate','statistics','sensitivity','convergence','physical'}) |
        dict(estimate_hash=o.estimate.result_fingerprint,source_packages=[g.package_hash for g in o.estimate.groups]) ),
        ('simulation_statistics',o.statistics),('sensitivity_analysis',o.sensitivity),('convergence_analysis',o.convergence),
        ('phase_8_handoff',o.model_dump(mode='json'))]:
        save(name,data)
    figure_dir=D/'figures'
    figure_dir.mkdir(exist_ok=True)
    tick=perf_counter()
    plots(a,figure_dir)
    visual=perf_counter()-tick
    print('Extended verification',flush=True)
    b=simulate(groups,model,settings=Settings(iterations=100000),progress=print,**REVIEW)
    save('examples/extended',b.output.model_dump(mode='json'))
    checks['prefix']=all(np.array_equal(v,b.joint[k][:len(v)]) for k,v in a.joint.items())
    save('physical_validation',dict(primary=o.physical,extended=b.output.physical))
    save('reproducibility_validation',dict(checks=checks,primary=o.joint_hash,repeat=repeat.output.joint_hash,
        alternate=other.output.joint_hash,extended=b.output.joint_hash))
    analytical['extended']=control(b)
    save('analytical_validation',analytical)
    baseline=json.loads((D/'before.json').read_text(encoding='utf-8-sig'))
    frozen=check_freeze()
    changed=[k for k,h in baseline['files'].items() if sha256((ROOT/k).read_bytes()).hexdigest()!=h]
    save('phase_6_integrity_check',dict(before=baseline['phase6'],after=frozen))
    save('phase_7_1_compatibility',dict(changed=changed,checked=len(baseline['files']),
        decimal_relative_errors=errors,tolerance=float(EPS),reference_replayed=True))
    tree=ET.parse(D/'tests.xml')
    tests=tree.findall('.//testcase')
    prior=sum(t.get('classname').endswith('test_material_estimation') for t in tests)
    failed=[t.get('name') for t in tests if len(t)]
    save('regression_test_results',dict(previous=prior,new=len(tests)-prior,total=len(tests),exceptions=failed,
         seconds=float(tree.find('.//testsuite').get('time')),cases=[t.get('name') for t in tests]))
    save('distribution_validation',dict(controls=[t.get('name') for t in tests if any(s in t.get('name')
         for s in ('laws','invalid_specs','empirical','support','units','fixed','fraction_limit'))],exceptions=failed))
    save('performance_metrics',dict(primary=a.timings,extended=b.timings,visualization_seconds=visual,
        validation_seconds=perf_counter()-start,peak_process_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None)))
    if (failed or prior!=68 or len(tests)<=prior or changed or frozen!=baseline['phase6'] or frozen['matched']!=48
        or not all(checks.values()) or not o.review_downstream_eligible or cases['partial'].estimate.contained_g['Au'] is not None
        or any(cases[k].simulation_ready for k in ('scientific','unknown','partial','unacknowledged'))):
        raise ValueError('Validation gate failed')
    print('Review checks passed',len(tests),flush=True)


if __name__=='__main__':
    main()
