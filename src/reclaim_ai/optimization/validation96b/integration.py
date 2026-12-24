from .interfaces import *
from ..decision95.interface import Engine,Request
from ..decision95.topsis import solve
def fixture(mass_g=1000,material='Cu',marking='synthetic',evidence=('fixture',),available=True,target='GOLD',pricing='historical',outputs=('profit',),ids=('A','B')):
    if material not in ('Cu','Ag','Au'):return 'UNSUPPORTED_COMPOSITION'
    if mass_g is None:return 'MISSING_MASS'
    if not np.isfinite(mass_g) or mass_g<=0:return 'INVALID_MASS'
    if not marking:return 'UNVERIFIED_IDENTITY'
    if not available:return 'RETRIEVAL_UNAVAILABLE'
    if not evidence:return 'MISSING_EVIDENCE'
    if len(set(evidence))>1:return 'CONFLICTING_EVIDENCE'
    if len(set(ids))!=len(ids):return 'DUPLICATE_PHYSICAL_ID'
    if target!='GOLD':return 'RELIABILITY_NOT_APPLICABLE'
    if pricing!='historical':return 'UNSUPPORTED_ECONOMICS'
    if 'profit' not in outputs:return 'MISSING_OUTPUT'
    return 'FIXTURE_READY'
def run():
    a=Engine('REVIEW',True);p=a.p
    point=read(O/'response_checks.json');bank=read(O/'reliability_integration.json')
    historical=get('5','ranking_results')['rankings']
    cases=[];traces={};examples=[]
    def add(label,level,source,expected,actual,values=None):
        n=f'I{len(cases)+1:02}'
        require(expected==actual,n+' '+str(actual))
        cases.append(dict(id=n,objective=label,level=level,source=source,dependencies='B09 verified inputs' if level>=3 else '9.4C primary',expected=expected,actual=actual,values=values,status='AUTHENTICATED_REPLAY_PASS' if level==2 else 'EXECUTABLE_PASS',trace=n if n in traces else source,limit='No live inference or new search. Synthetic tests validate only named guard.'))
    for l,title in zip(['A','C','D','R1','R3','K','J'],['baseline','deterministic profit','resource ceiling','expected profit','tail profit','low burden','balanced recovery']):
        x=a.rows[l]
        require(x['id'] in get('4b','finalists') and list(x['controls'])==get('4b','finalists')[x['id']]['controls'],'finalist '+l)
        add(title,3 if l=='A' else 2,'9.4B finalist and 9.4C primary',x['id'],get('4c','historical_authentication')['verified_ids'][l],dict(label=l,controls=x['controls'],point=point[l]['profit_eur'],mean=x['operating_profit'],tail=x['cvar05'],burden=x['resource_burden']))
    for scope,profile in [('unrestricted',k) for k in p['profiles']]+[(s,'BALANCED') for s in ['empirical_0.9','point_0.9','family_0.9','family_0.95','family_0.99']]:
        name=scope+'/'+profile
        q=Request('REVIEW',True,scope,profile,limit=19)
        r=json.loads(a.decide(q).json())
        require(r==historical[name],'decision replay')
        ids=p['scopes'][scope]
        if not ids:require(not r['preferred'] and not r['alternatives'] and not r['mathematics'].get('scores'),'empty')
        n=f'I{len(cases)+1:02}'
        winner=r['preferred'][0] if ids else None
        trace=dict(request=r['evidence']['request'],request_id=r['request_id'],assessment=get('8_3','phase_9_handoff')['assessment']['assessment_id'],physical_context='material_mass_validation.json',economics='economic_consistency.json',bank=bank['primary']['id'],scope=scope,members=ids,exclusions=r['evidence']['eligibility'],math=r['mathematics'],winner=winner,status=r['status'],explanation=r['explanation'],transitions={'image':'UNAVAILABLE','input':'ASSUMED_ILLUSTRATIVE_INPUT','source':'AUTHENTICATED_HISTORICAL_RESULT','point':'DIRECTLY_COMPUTED','optimization':'AUTHENTICATED_HISTORICAL_RESULT','primary':'AUTHENTICATED_HISTORICAL_RESULT','mask':'DIRECTLY_COMPUTED','ranking':'DIRECTLY_COMPUTED' if ids else 'BLOCKED'})
        if winner:
            x=a.rows[winner]
            trace.update(physical=x,point=point[winner],selection=get('4b','finalists')[x['id']],source_record=x['record'])
        traces[n]=trace
        examples.append('## '+n+'  '+name+'\n\n'+r['explanation']+' Academic REVIEW only. Primary scenarios and historical prices. A different scope requires an explicit request.')
        add(name,4 if ids else 3,'point and historical search joined to typed decision','RANKED' if ids else 'NO_ELIGIBLE_ALTERNATIVE',r['status'],winner)
    for kw,expected in [(dict(material='unknown'),'UNSUPPORTED_COMPOSITION'),(dict(mass_g=None),'MISSING_MASS'),(dict(mass_g=-1),'INVALID_MASS'),(dict(marking=None),'UNVERIFIED_IDENTITY'),(dict(evidence=[]),'MISSING_EVIDENCE'),(dict(evidence=['a','b']),'CONFLICTING_EVIDENCE')]:
        add(str(kw),3,'synthetic interface fixture',expected,fixture(**kw))
    def request(**kw):return a.decide(Request('REVIEW',True,**kw)).status
    add('invalid weights',3,'typed request','INVALID_PREFERENCE_CONFIGURATION',request(profile='CUSTOM',custom=(0,0,0,0)))
    def rejected(fn):
        try:fn()
        except ValueError:return 'REJECTED'
        return 'ACCEPTED'
    for mode,ack in [('SCIENTIFIC',True),('REVIEW',False)]:
        add(mode+' guard',3,'typed request','REJECTED',rejected(lambda:a.decide(Request(mode,ack))))
    add('digest drift',3,'synthetic expected hash','REJECTED',rejected(lambda:check(P,'0'*64)))
    add('nonfinite input',3,'synthetic TOPSIS','INSUFFICIENT_EVIDENCE',solve([[0]*4,[np.inf]*4],['X','Y'],[1]*4)['status'])
    require('F' in a.rows['D']['roles'],'alias')
    for kw,expected in [(dict(ids=[a.rows['D']['id']]*2),'DUPLICATE_PHYSICAL_ID'),(dict(target='SILVER'),'RELIABILITY_NOT_APPLICABLE'),(dict(pricing='guaranteed'),'UNSUPPORTED_ECONOMICS'),(dict(outputs=[]),'MISSING_OUTPUT'),(dict(available=False),'RETRIEVAL_UNAVAILABLE')]:
        add(str(kw),3,'synthetic interface fixture',expected,fixture(**kw))
    table('integration_reference_cases',cases);table('failure_handling',cases[15:])
    put('decision_traceability.json',traces);put('traces/examples.md','\n\n'.join(examples))
    contract=[
    ('analysis','analysis_id:str, mode:REVIEW, acknowledgement:true','image_id:str?','no automatic fallback'),
    ('physical','mass_g:positive number, basis:str','uncertainty_g:number?','no count to mass inference'),
    ('image','image_id:str, classification:int 0..3','detections:list?','model and license checks'),
    ('inventory','component_id:str, category:int 0..12, count:int','marking:str?','retain OCR uncertainty'),
    ('evidence','evidence_id:str, citation:str, applicability:bool','locator:str?','reject conflicts'),
    ('composition','material:Cu|Au|Ag, fraction:0..1, basis_g:number','uncharacterized_g:number?','conserve mass'),
    ('recovery','route_id:str, recovered_g:number, loss_g:number','efficiency:fraction?','bound residuals'),
    ('economic','currency:EUR, year:2023, price_per_kg:number, profit_per_batch:number','margin_percent:number?','historical only'),
    ('optimization','physical_id:str, target:GOLD|COPPER|SILVER|BALANCED, controls:float[3]','aliases:str[]?','pin archive and case'),
    ('uncertainty','bank_id:str, n:int, mean_EUR:number, CVaR05_EUR:number','interval:float[2]?','primary only'),
    ('eligibility','scope:9.5 enum, eligible:bool?','joint:fraction?, bounds:float[2]?','GOLD applicability'),
    ('preference','profile:9.5 enum, normalization:vector|minmax|reference','custom:nonnegative float[4]?','require positive total'),
    ('decision','status:str, groups:list, request_id:str','scores:float[]?','whole tie groups'),
    ('limitations','classification:str, warnings:str[]','notes:str?','persistent notice'),
    ('abstention','code:failure_handling.actual, reason:str','details:str?','no default recommendation')]
    gaps=[dict(domain=n,required=r,optional=o,validation=rule,status='PROPOSED',gap='versioned adapter and UI acceptance tests outstanding') for n,r,o,rule in contract]
    table('phase_10_interface_gaps',gaps)
    put('phase_10_interface_recommendations.json',dict(contracts=gaps,scope='Proposed. Historical schemas prevail. Enforce REVIEW and explicit acknowledgement. Require version and provenance IDs. Finite full precision, round display only, ? nullable. Never expose paths, credentials or raw source records.'))
    put('application_warning_requirements.json',['Illustrative process response','No independent scientific validation','Historical prices only','Composition unverified for individual boards','Mask-dependent eligibility','Normalization may change leader','Preferences affect rankings','Alternative removal may reverse ordering','No industrial, profit or environmental guarantee','Empty set means abstain'])
