"""Run --analyse once, then --accept after reviewing the generated diagnostics."""
import argparse
import json
import subprocess
from phase8_paths import plot_python
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from time import perf_counter
from extend_recovery import ROOT, PRIOR, OUTPUTS, SIZES, extend, pinned, file_sha, read_json, require
from reclaim_ai.recovery.coverage import inventory
from reclaim_ai.estimation.eligibility import check_freeze

D = ROOT/'reports/phase_8_1_1'
START = perf_counter()


def log(msg):
    print(f'{perf_counter()-START:.3f}s | {msg}',flush=True)


def save(name,data):
    with (D/(name+'.json')).open('x',encoding='utf8') as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write('\n')


def integrity():
    files = pinned()
    baseline = read_json(PRIOR/'baseline.json')
    require(len(baseline)==24 and all(file_sha(ROOT/r['path'])==r['sha256'].lower()
                                      for r in baseline),'Phase 7 drift')
    require(all(file_sha(ROOT/k)==v for k,v in files.items()),'Phase 8.1 drift')
    return dict(phase6=check_freeze(),phase7_matched=len(baseline),phase81_matched=len(files),
                phase81_manifest_unchanged=True,production_activation_changed=False,
                database_writes=0,embeddings_generated=0,access='Read-only SQLite plus local files')


def analyse():
    log('1/4 | Historical integrity')
    before = integrity()
    log('2/4 | Read-only corpus verification')
    t = perf_counter()
    audit = inventory()
    audit_time = perf_counter()-t
    log(f"3/4 | {audit['complete_corpus_verification']['counts']['complete']['records']} screened | 0/100000")
    t = perf_counter()
    reports,_,timings = extend(operating_mode='REVIEW',acknowledge_illustrative=True,progress=log)
    elapsed = perf_counter()-t
    D.mkdir(parents=True,exist_ok=True)
    for k,v in (audit | reports).items():
        save(k,v)
    save('analysis_receipt',dict(before=before,seconds=perf_counter()-START,audit_seconds=audit_time,
         simulation_and_checks_seconds=elapsed,kernel_timings=timings,
         hashes={k:file_sha(D/(k+'.json')) for k in audit | reports}))
    for n,items in reports['convergence_checkpoint_analysis'].items():
        print(n,{k:[f for f,ok in v['criteria'].items() if not ok] for k,v in items.items()},flush=True)
    log('4/4 | Analysis saved, historical prefixes verified')


def accept():
    session = read_json(D/'analysis_receipt.json')
    require(all(file_sha(D/(k+'.json'))==h for k,h in session['hashes'].items()),'Analysis changed')
    handoff = read_json(D/'phase_8_2_updated_handoff.json')
    log('1/3 | Plotting two convergence diagnostics')
    t = perf_counter()
    subprocess.run([plot_python(),
                    str(ROOT/'scripts/plot_phase_8_1_1.py')],check=True)
    plotting = perf_counter()-t
    log('2/3 | Focused regression')
    with tempfile.TemporaryDirectory() as folder:
        xml = Path(folder)/'results.xml'
        t = perf_counter()
        subprocess.run([sys.executable,'-m','pytest','-q','--tb=short','--junitxml',str(xml),
                        'tests/test_material_estimation.py','tests/test_material_simulation.py',
                        'tests/test_material_recovery.py','tests/test_recovery_extension.py'],cwd=ROOT,check=True)
        duration = perf_counter()-t
        cases = list(ET.parse(xml).iter('testcase'))
        require(not any(c.find('skipped') is not None for c in cases),'Skipped regression')
        new = sum('test_recovery_extension' in c.attrib['classname'] for c in cases)
        require(len(cases)-new==163 and new>0,'Unexpected suite')
        save('regression_test_results',dict(passed=len(cases),prior=len(cases)-new,new=new,
             seconds=duration,cases=[c.attrib['name'] for c in cases]))
    log('3/3 | Preservation and output-specific readiness')
    after = integrity()
    require(after==session['before'],'Historical integrity drift')
    save('historical_integrity',after)
    ok = handoff['eligible']
    recovered = all(ok[k] for k in OUTPUTS if k.endswith('_recovered'))
    losses = all(ok[k] for k in OUTPUTS if k.endswith('_unrecovered'))
    save('readiness',dict(complete_evidence_coverage_verified=True,baseline_evidence_audited=True,
         corrected_evidence_audited=True,recovery_eligibility_updated=True,
         economic_evidence_inventory_ready=True,environmental_evidence_inventory_ready=True,
         extended_simulation_verified=True,recovered_outputs_converged=recovered,
         unrecovered_outputs_converged=losses,joint_realization_replay_verified=True,
         historical_results_preserved=True,phase_8_2_review_entry_ready=recovered,
         scientific_recovery_ready=False,scientific_release_ready=False,production_activation_changed=False,
         conditional_literature_recovery_available=False,eligible=ok,withheld=handoff['withheld'],
         deterministic_review_ready=True,illustrative_only=True,stage_losses=handoff['single_stage_loss_eligible']))
    times = {k:v for k,v in session.items() if k not in ('before','hashes')}
    times.update(plot_seconds=plotting,regression_seconds=duration,acceptance_seconds=perf_counter()-START,
                 total_active_seconds=session['seconds']+perf_counter()-START,
                 timing_scope='Analysis and acceptance phases excluding imports and manual review',
                 seed=42,joint_draws=SIZES[-1])
    save('performance_metrics',times)
    log(f"Passed {len(cases)} | active seconds {times['total_active_seconds']:.3f}")


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument('--analyse',action='store_true')
    options.add_argument('--accept',action='store_true')
    args = parser.parse_args()
    analyse() if args.analyse else accept()
