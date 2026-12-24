"""One-time invalid upper-tail correction. Keep every original receipt in a compressed audit log."""
import gzip
from freeze_phase_9_4c import *
from reclaim_ai.optimization.validation94.diagnostics import *
from scipy.stats import beta

OLD_STATS = '374a3aa6e9e1a845b75428f317a1009b90a5f984c8dad56151ed710c224879b7'


def legacy(*extra):
    return fingerprint([digest(PROTOCOL),digest(HERE/'protocol.py'),OLD_STATS,digest(HERE/'evaluation.py'),
        digest(ROOT/'scripts/run_finalist_validation.py'),*extra])


def main():
    r = context(parser().parse_args())
    p = authenticate(r)
    require(not (OUT/'artifact_fingerprints.json').exists() and (OUT/'diagnostic_run.json').exists(),'Invalid stage')
    require(OLD_STATS!=digest(HERE/'statistics.py') and bounds(1,2)[1]>.95,'Correction missing')
    cs = candidates(r,p)
    m = sum(c.problem.spec.target=='GOLD' for c in cs.values())
    log = OUT/'superseded_receipts.json.gz'
    if not log.exists():
        original = {f.stem:load(f) for f in CP.glob('*.json')}
        original['run'] = load(OUT/'primary_run.json')
        tmp = log.with_suffix('.tmp')
        tmp.write_bytes(gzip.compress(json.dumps(original).encode()))
        tmp.replace(log)
    original = json.loads(gzip.decompress(log.read_bytes()))
    primary,extra = {},{}
    for name,obj in original.items():
        if name=='run':
            continue
        state = obj['state']
        if name in ('primary','extension'):
            args = [name]
        elif name.startswith(('main_','extra_')):
            a = name.split('_')[1]
            bankname = 'primary' if name.startswith('main_') else 'extension'
            args = [name,cs[a].label,original[bankname]['state']['meta']['id']]
        else:
            args = [digest(HERE/'diagnostics.py'),name.removeprefix('sensitivity_')]
        require(obj['key']==legacy(*args) and obj['hash']==fingerprint([obj['key'],state]),'Invalid old receipt '+name)
        if name.startswith(('main_','extra_')):
            for row in state['rows']:
                for label,event in [('negative',row.get('negative')),('joint',row.get('joint')),*row.get('marginals',{}).items()]:
                    if event is None:
                        continue
                    n,k = event['n'],event['k']
                    new = probability(np.arange(n)<k,m if label=='joint' else 1)
                    for key,alpha in [('one',.05),('ci',.025),('simultaneous',.025/(m if label=='joint' else 1))]:
                        lo,hi = new[key]
                        require(lo<=k/n<=hi and abs(hi-(beta.isf(alpha,k+1,n-k) if k<n else 1))<1e-10
                                and event[key][0]==lo,'Reference interval')
                    event.update(new)
            state['precision'] = monitor(a,state['rows'],p)
            (primary if name.startswith('main_') else extra)[a] = state
        checkpoint(CP/(name+'.json'),sign(*args),state)
    prec = {a:v['precision'] for a,v in primary.items()}
    reasons = triggers({a:v['rows'] for a,v in primary.items()},prec)
    require(reasons and len(extra)==len(primary)==19,'Expansion audit')
    run = original['run'] | dict(primary_failures=failures(prec),triggers=reasons,
        diagnostic_failures=failures({a:v['precision'] for a,v in extra.items()}),
        correction='Original upper CP used alpha instead of 1-alpha. Recomputed from k,n and checked against beta.isf. Original trigger R4 ambiguity remains valid. No protocol, outcomes, lower bounds or model changes.',
        superseded=digest(log),old_statistics=OLD_STATS)
    save(OUT/'primary_run.json',run)
    print('Corrected',len(original)-1,'receipts including unchanged states rebound after source correction',run,flush=True)


if __name__=='__main__':
    main()

