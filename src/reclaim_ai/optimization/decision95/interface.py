"""Typed policy requests against pinned evidence. No service layer."""
from dataclasses import dataclass, asdict
from typing import Literal
from .evidence import *
from .topsis import solve,weights,hybrid,data_weights,SIGN

LIMIT = 'Illustrative synthetic model and policy assumptions. Scores are relative to this set, not probabilities. Independent confirmation is required for a new selection.'


@dataclass(frozen=True)
class Request:
    operating_mode:str='SCIENTIFIC'
    acknowledge_illustrative:bool=False
    scope:str='unrestricted'
    profile:str='BALANCED'
    custom:tuple[float,...]|None=None
    recovery:Literal['balanced_recovery','Au','Ag','Cu']='balanced_recovery'
    method:Literal['preference','entropy','critic','hybrid_entropy','hybrid_critic']='preference'
    normalization:Literal['vector','minmax','reference']='vector'
    alpha:float=.5
    limit:int=3
    detail:Literal['brief','full']='full'


@dataclass(frozen=True)
class Response:
    request_id:str
    status:str
    eligible:int
    excluded:int
    preferred:list
    alternatives:list
    explanation:str
    evidence:dict
    mathematics:dict
    def json(self):
        return encode(asdict(self))


def matrix(p,scope,target='balanced_recovery'):
    fields = list(p['criteria'])
    fields[1] = target
    bylabel = {v['label']:v for v in p['population']}
    ids = p['scopes'][scope]
    return np.asarray([[bylabel[k][f] for f in fields] for k in ids],float).reshape(-1,4)


class Engine:
    def __init__(self,mode='SCIENTIFIC',ack=False):
        self.p = authenticated(mode,ack)
        self.rows = {x['label']:x for x in self.p['population']}

    def decide(self,q:Request)->Response:
        authorize(q.operating_mode,q.acknowledge_illustrative)
        p = self.p
        ids = p['scopes'].get(q.scope,[])
        try:
            request = json.loads(encode(asdict(q)))
        except (TypeError,ValueError):
            return Response('invalid','INVALID_PREFERENCE_CONFIGURATION',len(ids),19-len(ids),[],[],LIMIT,{}, {})
        rid = identity([request,p['evidence_sha256']])
        info = dict(request=request,evidence=p['evidence_sha256'],criteria=p['criteria'].copy(),
                    population={k:v['id'] for k,v in self.rows.items()},eligibility={},limitations=LIMIT)
        info['criteria'][1] = q.recovery
        def reply(status,text,calc=None,top=None,alts=None):
            return Response(rid,status,len(ids),19-len(ids),top or [],alts or [],text+' '+LIMIT,info,calc or {})
        if q.scope not in p['scopes']:
            return reply('INSUFFICIENT_EVIDENCE','Unknown scope.')
        for a,row in self.rows.items():
            mask = row['eligibility'][q.scope]
            info['eligibility'][a] = ('inapplicable' if mask is None else 'meets requested mask' if mask
                                      else 'excluded by requested mask or unresolved bound')
        if not ids:
            return reply('NO_ELIGIBLE_ALTERNATIVE',f'{q.scope} has no eligible decisions. Six alternatives lack applicable GOLD evidence. All 13 GOLD simultaneous upper bounds are below 95%. Profit limits HR and R1, while I also fails expenditure. No substitution.')
        try:
            require(type(q.limit)==int and q.limit>0 and q.detail in ('brief','full') and
                q.recovery in ['balanced_recovery',*p['targets']] and q.normalization in p['normalizations'] and
                q.method in ('preference','entropy','critic','hybrid_entropy','hybrid_critic'),'Unsupported option')
            require((q.profile=='CUSTOM')==(q.custom is not None),'Explicit CUSTOM weights required')
            raw = q.custom if q.profile=='CUSTOM' else p['profiles'][q.profile]
            w = weights(raw,4)
            info['raw_preference'] = raw
            x = matrix(p,q.scope,q.recovery)
            if q.method!='preference' and len(ids)>1:
                fit = data_weights(x,SIGN,q.method.split('_')[-1])
                info['data_weights'] = fit
                if fit['weights'] is None:
                    return reply('NO_DISCRIMINATING_CRITERIA' if not np.ptp(x,0).any() else 'INSUFFICIENT_EVIDENCE',fit['reason'])
                w = hybrid(w,fit['weights'],q.alpha) if q.method.startswith('hybrid') else fit['weights']
        except (KeyError,TypeError,ValueError,OverflowError):
            return reply('INVALID_PREFERENCE_CONFIGURATION','Invalid profile, dimension, weights or method.')
        ref = matrix(p,'unrestricted',q.recovery) if q.normalization=='reference' else None
        out = solve(x,ids,w,SIGN,q.normalization,ref)
        if out['status']!='RANKED':
            return reply(out['status'],'No comparative score available.',out,out['preferred'])
        for g in out['groups']:
            g['ids'].sort(key=lambda a:self.rows[a]['id'])
        ordering = [k for g in out['groups'] for k in g['ids']]
        top = out['preferred']
        best = top[0]
        scores = dict(zip(ids,out['scores']))
        diffs = {}
        for a in ids:
            v = self.rows[a]
            diffs[a] = dict(score_gap=float(scores[best]-scores[a]),delta=x[ids.index(best)]-x[ids.index(a)],
                profit_se=v['profit_se'],tail_se=v['tail_se'],joint=v['joint'],bounds=v['simultaneous'])
        near = [k for k in ordering if k not in top and diffs[k]['score_gap']<=.01]
        info.update(differences_leader_minus_row=diffs,near=near,stability='0.01 score window is illustrative. Check normalization, weight perturbations and model sensitivity separately.')
        v = self.rows[best]
        info['baseline_delta'] = x[ids.index(best)]-matrix(p,'unrestricted',q.recovery)[p['scopes']['unrestricted'].index('A')]
        next_id = next((k for k in ordering if k not in top),None)
        reliability = 'E10 unavailable' if v['joint'] is None else f"E10 joint {v['joint']:.5%}, family bounds {v['simultaneous']}"
        text = (f"{', '.join(top)} met {q.scope} and shared the highest closeness. " if len(top)>1 else
                f"{best} met {q.scope} and had the highest closeness. ")
        text += (f"{q.profile}, {q.method}, {q.normalization}, effective weights {out['weights'].round(6).tolist()}. "
                 f"For {best}, mean EUR {v['operating_profit']:.6f}, {q.recovery} {v[q.recovery]:.5%}, burden {v['resource_burden']:.6f}, "
                 f"CVaR5 EUR {v['cvar05']:.6f}, {reliability}. Mean change versus A EUR {info['baseline_delta'][0]:+.7f}. ")
        if next_id:
            delta = diffs[next_id]
            text += f"Versus {next_id}, score gap {delta['score_gap']:.8g}, changes in criterion order {delta['delta'].round(8).tolist()}. "
        if q.detail=='full':
            j = ids.index(best)
            text += (f"Within the illustrative 0.01 score window {near}. Largest squared ideal gap on "
                     f"{info['criteria'][out['positive_components'][j].argmax()]}. Components describe geometry only. "
                     "The order can change with weights, normalization and model assumptions. ")
        return reply('RANKED',text,out,top,[k for g in out['groups'] if g['rank']<=q.limit for k in g['ids']])

