"""Seal a validated independent cohort or verify a pinned release without writing."""
from freeze_phase_9_4c import *
from reclaim_ai.optimization.validation94.release import *
from research_phase_9_4c import report


def metadata():
    fields = {}
    for names,unit,domain,direction in [
        ('operating_profit cvar01 cvar05 cvar10','EUR/batch','finite','benefit'),
        ('gross payable','EUR/batch','>=0','benefit'),
        ('expenditure','EUR/batch','>=0','cost'),
        ('profit_per_kg ratio','EUR/kg','finite','benefit'),
        ('margin_percent','percent','finite when defined','benefit'),
        ('Cu Au Ag balanced_recovery joint','fraction','[0,1]','benefit'),
        ('negative','fraction','[0,1]','cost'),
        ('tracked','g','[0,feed]','benefit'),
        ('loss','g','[0,feed]','cost'),
        ('primary secondary uncharacterized feed','g','[0,feed]','context'),
        ('resource_burden','index','>=0','cost'),
        ('profit_se tail_se','EUR/batch','>=0','uncertainty'),
        ('point_bounds simultaneous','fraction','[0,1]','uncertainty'),
        ('profit_ci','EUR/batch','finite','uncertainty')]:
        for k in names.split():
            fields[k] = dict(unit=unit,domain=domain,direction=direction)
    return dict(fields=fields,null_semantics='E10 not applicable outside GOLD. Never impute.',
                controls=['intensity','priority','effort'],types='float64 controls in [0,1], BALANCED priority 0.5',
                role='Historical affiliations preserved. No normalized score or weights.')


def seal(r,p):
    require(not MAN.exists(),'Sealed release')
    save(OUT/'decision_evidence_schema.json',metadata())
    h = dict(version='9.4C',prior=PIN_B,protocol=digest(PROTOCOL),matrix=digest(OUT/'decision_evidence_matrix.csv'),
             classification=p['classification'],required=['REVIEW','--acknowledge-illustrative'],
             evidence=get('evidence'),masks=get('candidate_eligibility'),definitions=metadata(),
             primary=p['primary'],rules=p['rules'],precision=p['precision'],family=p['families'],
             scenarios=get('scenario_manifest'),limits=(OUT/'phase_9_5_developer_contract.md').read_text(encoding='utf8'),
             unresolved={a:[t for t,c in v['joint']['classification'].items() if c['family']=='ambiguous']
                         for a,v in get('joint_reliability').items()})
    save(HAND,h)
    h = load(HAND)
    save(SCHEMA,{'$schema':'https://json-schema.org/draft/2020-12/schema','type':'object','required':list(h),
                 'additionalProperties':False,'properties':{k:{'const':v} for k,v in h.items()}})
    gates = audit(r,p)
    save(OUT/'readiness.json',gates)
    report(p,gates)
    save(MAN,inventory())
    print('4/4 Sealed',len(load(MAN)),digest(MAN),flush=True)


def demo(name,label):
    x = get('validation_results')[label]
    if name=='profit':
        return x['metrics']['operating_profit']
    if name=='cvar':
        return x['risk']
    if name=='thresholds':
        return {k:v['curve'] for k,v in get('constraint_bottlenecks')[label]['rules'].items()}
    if name=='bottlenecks':
        return get('constraint_bottlenecks')[label]
    if name=='sensitivity':
        return {k:dict(mean=v['profit_reversals'],tail=v['tail_reversals'],primary=v['changed']['0.95'])
                for k,v in get('sensitivity').items()}
    if name=='resume':
        return dict(synthetic=get('primary_run')['synthetic_resume'],bootstrap=get('bootstrap_analysis')['replicates'],
                    cases=[k for k in get('regression')['cases'] if 'resume' in k],receipts=len(list(CP.glob('*.json'))))
    if name=='finalists':
        return load(PROTOCOL)['candidates']
    if name=='convergence':
        return get('convergence_analysis')['primary'][label]
    return get(dict(readiness='readiness',scenario='scenario_manifest',I='candidate_i_analysis',
        reliability='joint_reliability',comparisons='paired_comparisons',evidence='evidence',performance='performance')[name])


if __name__=='__main__':
    cli = parser()
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--expected-sha256')
    cli.add_argument('--demo',choices='readiness scenario finalists convergence I profit cvar reliability bottlenecks thresholds comparisons sensitivity evidence performance resume'.split())
    cli.add_argument('--label',default='I')
    args = cli.parse_args()
    print('1/4 Authenticating independent validation release',flush=True)
    if args.verify or args.demo:
        verify(args.expected_sha256)
    r = context(args)
    p = authenticate(r)
    if args.verify or args.demo:
        require(audit(r,p)==get('readiness'),'Gate drift')
        if args.demo:
            print(json.dumps(demo(args.demo,args.label),indent=2))
        print('4/4 Verified',len(load(MAN)),'files, 0 failures',digest(MAN),flush=True)
    else:
        require(not args.expected_sha256,'Use --verify')
        seal(r,p)

