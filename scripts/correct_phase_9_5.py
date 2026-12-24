"""One-time correction limited to parsing the frozen metal-profile description."""
from freeze_phase_9_5 import *
from reclaim_ai.optimization.decision95.campaign import *


def repair(args):
    engine = Engine(args.operating_mode,args.acknowledge_illustrative)
    require(not MAN.exists(),'Sealed')
    legacy = (HERE/'campaign.py').read_bytes().replace(b"p['target_profile'].split(',')[0]",b"p['target_profile']").replace(b'len(results),154',b'len(results),131')
    old = sha256(legacy).hexdigest()
    require(old=='6b49842856b7c63fca3991fcf667c2d30d2ef8682a372324125fc925cf656e86','Unexpected source change')
    log = dict(reason='Extract the profile identifier before its comma. Only 15 invalid requests recomputed. Updated progress total.',prior={},replaced=[])
    for name in STAGES:
        file = OUT/(name+'.json')
        receipt = OUT/'checkpoints'/(name+'.json')
        obj = load(receipt)
        prior = stage_key(name)
        prior['sources']['campaign.py'] = old
        require(obj['key']==prior and obj['digest']==digest(file) and
                obj['checksum']==identity([prior,obj['digest'],obj['seconds'],obj['memory']]),'Prior receipt')
        log['prior'][name] = obj.copy()
        if name=='ranking_results':
            t = clock()
            data = load(file)
            for k,v in data['rankings'].items():
                if v['status']!='INVALID_PREFERENCE_CONFIGURATION':
                    continue
                scope,metal = k.split('/')
                require(metal in engine.p['targets'],'Unexpected failure')
                req = Request(args.operating_mode,args.acknowledge_illustrative,scope,engine.p['target_profile'].split(',')[0],recovery=metal,limit=19)
                new = engine.decide(req)
                require(new.status=='RANKED','Target')
                z = new.mathematics
                err = np.max(abs(z['scores']-scalar(z['original'],z['weights'])))
                require(err<=1e-10,'Target scalar')
                data['checks'][k]=dict(error=err,dominance=dominance(z['original'],SIGN,z['scores']))
                data['rankings'][k]=asdict(new)
                log['replaced'].append(k)
            require(len(log['replaced'])==15,'Unexpected count')
            save(file,data)
            log['extra_seconds'] = clock()-t
            obj['seconds'] += log['extra_seconds']
        key = stage_key(name)
        obj.update(key=key,digest=digest(file))
        obj['checksum']=identity([key,obj['digest'],obj['seconds'],obj['memory']])
        save(receipt,obj)
    save(OUT/'correction.json',log)
    print('Repaired',len(log['replaced']),'target requests',flush=True)


if __name__=='__main__':
    repair(parser().parse_args())

