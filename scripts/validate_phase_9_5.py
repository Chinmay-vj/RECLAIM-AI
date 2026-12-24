"""Research result checks, derived tables and handoff consumer."""
from freeze_phase_9_5 import *
from reclaim_ai.optimization.decision95.campaign import *

HAND = OUT/'phase_9_6_handoff.json'
SCHEMA = OUT/'phase_9_6_interface_schema.json'


def inventory():
    files = [CFG,*HERE.glob('*.py'),ROOT/'tests/test_decision95.py',ROOT/'scripts/run_topsis_decision.py',
             ROOT/'scripts/run_decision_sensitivity.py',*(ROOT/'scripts').glob('*_phase_9_5.py')]
    files.extend(f for f in OUT.rglob('*') if f.is_file() and f!=MAN)
    require(not any('.tmp' in f.name for f in files),'Transient found')
    return {f.relative_to(ROOT).as_posix():digest(f) for f in sorted(files)}


def verify(expected):
    require(expected and digest(MAN)==expected.lower(),'Trusted SHA256 required')
    require(inventory()==load(MAN),'Release mismatch')


def read(name):
    return load(OUT/(name+'.json'))


def consumer(engine,h,spec):
    jsonschema.validate(h,spec)
    require(h['protocol']==digest(PROTO) and h['population']==engine.p['population'] and
            h['scopes']==engine.p['scopes'] and h['prior']==PIN,'Handoff drift')
    for v in h['examples']:
        got = engine.decide(Request(**v['request']))
        require(got.status==v['status'] and got.preferred==v['preferred'],'Consumer drift')
    return len(h['examples'])


def validate(engine):
    p = engine.p
    ranks,g,l,rev,models,paired = [stage(OUT,name) for name in STAGES]
    checks = ranks['checks']
    error = max(x['error'] for x in checks.values())
    require(len(checks)==148 and error<=p['scalar_tolerance'],'Missing rankings')
    for name,v in ranks['rankings'].items():
        request = Request(**v['evidence']['request'])
        fresh = json.loads(engine.decide(request).json())
        require(fresh==v,'Reconstruction mismatch '+name)
        require(v['status']==('RANKED' if p['scopes'][request.scope] else 'NO_ELIGIBLE_ALTERNATIVE'),'Invalid result')
    for scope,ids in p['scopes'].items():
        if not ids:
            continue
        for x in [g[scope],g[scope+'/lattice'],*[l[scope+'/'+label] for label in p['profiles']]]:
            require(x['ids']==ids and abs(sum(x['win'])-1)<1e-10 and abs(sum(x['top3'])-3)<1e-10 and
                    all(sum(row)==x['n'] for row in x['rank_counts']),'Weight accounting')
        require(g[scope]['sha256']==g['unrestricted']['sha256'],'Unpaired weights')
        for key in p['profiles']:
            require(len(rev[scope+'/'+key]['tests'])>=len(ids)+1 and
                    abs(sum(paired[scope][key]['win'])-1)<1e-10,'Stability')
    require(len(models['models'])==50,'Model inventory')
    return dict(reconstructed=len(ranks['rankings']),scalar_checks=len(checks),max_error=error,
                dominance_pairs=sum(x['dominance'] for x in checks.values()),empty=sum(not v for v in p['scopes'].values()))


def tables(engine):
    p = engine.p
    result = read('ranking_results')
    rankings = result['rankings']
    export('primary_decision_matrix',[{k:v[k] for k in ['label','id','target',*p['criteria']]} for v in p['population']])
    export('rankings',[dict(experiment=k,label=a,id=engine.rows[a]['id'],rank=g['rank'],score=z['mathematics']['scores'][z['mathematics']['ids'].index(a)])
        for k,z in rankings.items() for g in z['mathematics'].get('groups',[]) for a in g['ids']])
    export('correlations',[dict(scope=s,pair=k,**v) for s,stats in result['correlation'].items() if stats
                           for k,v in stats['pairs'].items()])
    for name in ['global','local']:
        d = read(name+'_weights')
        export(name+'_weight_statistics',[dict(study=k,label=a,**{f:v[f][i] for f in ['win','top3','mean','median','low','high','rank_sd']})
            for k,v in d.items() if isinstance(v,dict) for i,a in enumerate(v['ids'])])
    save(OUT/'mathematical_validation.json',validate(engine))


if __name__=='__main__':
    args = parser().parse_args()
    engine = Engine(args.operating_mode,args.acknowledge_illustrative)
    require(not MAN.exists(),'Sealed')
    tables(engine)
    print(read('mathematical_validation'))

