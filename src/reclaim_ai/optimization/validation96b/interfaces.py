from .core import *
import yaml,jsonschema
from scipy.stats import beta
from ..response_model import Model,decision
def mass(g,f,r):
    require(g is not None and g>0 and set(f)==set(r)=={'Cu','Au','Ag'} and sum(f.values())<=1 and all(0<=v<=1 for v in [*f.values(),*r.values()]),'composition')
    c={k:g*v for k,v in f.items()}
    y={k:v*r[k] for k,v in c.items()}
    return dict(contained_g=c,recovered_g=y,total_g=sum(c.values()),remaining_g=g-sum(c.values()),recovered_total_g=sum(y.values()),unrecovered_g=sum(c.values())-sum(y.values()))
def value(g,price):return g*price/1000
def feasible(cost,profit,cu,burden):
    return max(cost-25,23-profit,.85-cu,burden-120)<=1e-10
def cvar(x):
    require(len(x)>0,'empty')
    z=sorted(x);q=D(len(x))/20;k=int(q)
    return (sum(z[:k])+(q-k)*z[k])/q
def reliability():
    d=get('4c','joint_reliability');p=get('5','decision_protocol')
    bank=get('4c','scenario_manifest')
    require(bank['primary']['meta']['id']==get('6a','phase_9_6b_handoff')['bank'] and bank['extension']['offset']==200000,'bank')
    err=[];classes={}
    for x in p['population']:
        l=x['label']
        if l not in d:
            require(x['target']!='GOLD' and x['joint'] is None and all(x['eligibility'][k] is None for k in p['scopes'] if '_' in k and k!='baseline_resource'),'not applicable')
            continue
        j=d[l]['joint'];k,n=j['k'],j['n']
        require(n==200000 and k/n==x['joint'] and x['target']=='GOLD','primary')
        classes[l]=j['classification']
        for key,a,bound in [('point',.05,'one'),('family',.025/len(d),'simultaneous')]:
            lo=beta.ppf(a,k,n-k+1) if k else 0
            hi=beta.isf(a,k+1,n-k) if k<n else 1
            err.extend(abs(np.array(j[bound])-[lo,hi]))
            for level,z in j['classification'].items():
                q=float(level)
                require(z[key]==('pass' if lo>=q else 'shortfall' if hi<q else 'ambiguous') and (lo>=q)==x['eligibility'][key+'_'+level] and (k/n>=q)==x['eligibility']['empirical_'+level],'CP')
    require(max(err)<1e-10 and len(d)==13,'bounds')
    for s,ids in p['scopes'].items():require(ids==[x['label'] for x in p['population'] if x['eligibility'][s] is True],'mask')
    put('reliability_integration.json',dict(primary=bank['primary']['meta'],extension_diagnostic=400000,scopes=p['scopes'],classes=classes,max_error=max(err)))
def run():
    for a,b in [('7_1','7_2'),('7_2','8'),('8_3','9')]:
        jsonschema.validate(get(a,'phase_'+b+'_handoff'),get(a,'phase_'+b+'_interface_schema'))
    tax=yaml.safe_load(Path('configs/taxonomies.yaml').read_text(encoding='utf8'))
    eligible=yaml.safe_load(Path('configs/component_inventory.yaml').read_text())['eligible_class_ids']
    require(set(eligible)<=set(tax['detection_classes']) and set(tax['classification_classes'])==set(range(4)),'vocabulary')
    a=get('8_3','phase_9_handoff')['assessment'];g=a['estimate']['groups'][0]
    require(g['mass']['unit']=='g' and all(x['detected_component_class'] in tax['detection_classes'].values() for x in g['observations']),'inventory')
    f={v['material']:D(v['normalized_fraction']) for v in g['results']}
    require(all(v['eligible'] and v['source_doi'] and v['evidence_id'] and D(v['original_value'])/100==f[v['material']] for v in g['results']),'source')
    r={k:D(v['model_efficiency']) for k,v in a['materials'].items()}
    m=mass(D(g['basis_mass_g']),f,r)
    old=get('8_1','phase_8_2_handoff')
    require(old['calculation_id']==get('8_1_1','phase_8_2_updated_handoff')['original_calculation'],'recovery link')
    for k in f:
        for name in ['contained_g','recovered_g']:
            require(m[name][k]==D(a['materials'][k][name])==D(old['materials'][k][name]),'conservation')
    put('material_mass_validation.json',dict(**m,fractions=f,recovery=r,evidence=[{k:v[k] for k in ['material','evidence_id','source_doi','source_locator','source_status']} for v in g['results']],inventory=g['inventory_reference'],basis=g['mass'],original_request_mass=g['original_request_mass'],assumptions=g['assumptions']))
    quotes={k:v['quote'] for k,v in a['valuation']['materials'].items()}
    prices={k:D(v['per_kg']) for k,v in quotes.items()}
    gross={k:value(m['recovered_g'][k],prices[k]) for k in f}
    pay=sum(gross[k]*D(a['commercial']['payable'][k]) for k in f)
    costs=sum(D(x['amount']) for x in a['commercial']['costs'] if x['amount'] is not None)
    require(all(v['currency']=='EUR' and v['period']==2023 for v in quotes.values()) and pay-costs==D(a['finance']['profit']) and sum(gross.values())==D(get('8_2','phase_8_3_handoff')['valuation']['total']),'valuation')
    model=Model('REVIEW',True)
    tested={}
    for x in get('4c','evidence'):
        q=model.evaluate(decision(*x['controls'],target=x['target'])).candidate
        require(all(0<=q.additional_g[k]<=q.contained_g[k]*(1-q.primary[k])+D('1e-20') and q.recovered_g[k]<=q.contained_g[k] for k in f) and abs(float(q.resource_index)-x['resource_burden'])<1e-10,'bounds')
        tested[x['label']]=q.model_dump(mode='json')
    require(D(tested['A']['profit_eur'])==pay-costs,'point')
    put('response_checks.json',tested)
    put('economic_consistency.json',dict(period=2023,prices_EUR_kg=prices,quote_ids={k:v['evidence_id'] for k,v in quotes.items()},gross_EUR=sum(gross.values()),payable_EUR=pay,cost_EUR=costs,profit_EUR=pay-costs,expected_primary_EUR=get('4c','evidence')[0]['operating_profit']))
    balanced=(r['Cu']*r['Ag']*r['Au'])**(D(1)/3)
    require(abs(float(balanced)-get('4a','phase_9_4b_handoff')['candidates']['A']['metrics']['balanced_recovery'])<1e-12,'geometric')
    for e in ['E8','E9','E10']:
        spec=get('3b','experiment_registry')['GOLD'][e]
        require([x['direction'] for x in spec['objectives']]==(['MAX','MIN'] if e=='E8' else ['MAX','MAX','MIN']),'orientation')
    put('unit_consistency.json',dict(balanced=balanced,expected_geometric=get('4c','evidence')[0]['balanced_recovery'],fixture_tail=cvar(range(25)),mass='g',prices='historical EUR/kg',profits='EUR/batch',burden='dimensionless',probability='fraction',targets=tax['primary_target_metals'],classification=tax['classification_classes'],detection=tax['detection_classes'],eligible=eligible))
    reliability()
    links=[
    ('classification','detection','image_id:str, class:int','image_id:str, boxes:list','pixel','taxonomy',1),
    ('detection','inventory','boxes:list, class_id:int','component_id:str, count:int','count','taxonomy',2),
    ('OCR','identity','crop_id:str','marking:str?','text','OCR contract',1),
    ('inventory','retrieval','component_id:str, inventory_hash:str','query_id:str','identifier','8.3 estimate group',2),
    ('retrieval','estimation','evidence_id:str, DOI:str, applicability:bool','fraction:number, mass:number','fraction, g','7.1 estimate',2),
    ('estimation','recovery','contained_g:map, route_id:str','recovered_g:map, loss:map','g','7.2 and 8.1',3),
    ('recovery','economics','recovered_g:map, quote_id:str','gross:number, payable:number, costs:number','EUR/batch','8.1.1 and 8.2',3),
    ('economics','objectives','profit:number, controls:array','objectives:array, signs:array','EUR/batch, fraction, index','8.3 and 9.1/2',3),
    ('objectives','archives','target:str, case:str, limits:array','archive_id:str, controls:array','normalized','9.3B',2),
    ('archives','robust validation','roles:list, physical_id:str','bank_id:str, expected:map','EUR/batch','9.4A/B/C',2),
    ('validation','masks','bank_id:str, joint:number?','scope:str, eligible:bool?','fraction','9.4C CP',3),
    ('masks','TOPSIS','scope:str, ids:list, profile:str','scores:array?, groups:list','unitless','9.5 typed request',3),
    ('TOPSIS','explanation','request_id:str, groups:list','status:str, preferred:list, explanation:str','relative','9.5 response',3)]
    table('interface_compatibility',[dict(producer=u,consumer=v,input_required=i,output_required=o,units=unit,contract=src,level=l,optional='? nullable, provenance mandatory',identifier='preserve producer identity, join by explicit ID only',failure='abstain on missing required evidence or mismatch',coverage={1:'static only',2:'historical subset',3:'bounded component'}[l],gap='live adapter, schema version and provenance verification') for u,v,i,o,unit,src,l in links])
