"""Read-only typed decision CLI. Full responses include mathematical intermediates."""
from freeze_phase_9_5 import *
from reclaim_ai.optimization.decision95.interface import *


if __name__=='__main__':
    cli = parser()
    cli.add_argument('--scope',default='unrestricted')
    cli.add_argument('--profile',default='BALANCED')
    cli.add_argument('--weights',nargs='+',type=float)
    cli.add_argument('--target',default='balanced_recovery')
    cli.add_argument('--method',default='preference')
    cli.add_argument('--normalization',default='vector')
    cli.add_argument('--alpha',type=float,default=.5)
    cli.add_argument('--limit',type=int,default=3)
    cli.add_argument('--detail',default='full',choices=['brief','full'])
    cli.add_argument('--demo',choices=['profiles','readiness','global','local','reversal','handoff','explanation'])
    cli.add_argument('--expected-sha256')
    a = cli.parse_args()
    authorize(a.operating_mode,a.acknowledge_illustrative)
    if MAN.exists():
        from validate_phase_9_5 import verify
        verify(a.expected_sha256)
    engine = Engine(a.operating_mode,a.acknowledge_illustrative)
    if a.demo=='profiles':
        print(encode(engine.p['profiles']))
    elif a.demo and a.demo!='explanation':
        data = load(OUT/({'global':'global_weights','local':'local_weights','reversal':'rank_reversal',
                         'handoff':'phase_9_6_handoff','readiness':'readiness'}[a.demo]+'.json'))
        if a.demo=='global':
            data = data[a.scope]
        elif a.demo in ['local','reversal']:
            data = data[a.scope+'/'+a.profile]
        print(json.dumps(data,indent=2,allow_nan=False))
    else:
        q = Request(a.operating_mode,a.acknowledge_illustrative,a.scope,a.profile,
                    tuple(a.weights) if a.weights else None,a.target,a.method,a.normalization,a.alpha,a.limit,a.detail)
        res = engine.decide(q)
        print(res.explanation if a.demo=='explanation' else res.json())

