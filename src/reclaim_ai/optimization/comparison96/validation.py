"""Independent checks without search or scenario generation."""
from .statistics import *
import unittest,contextlib
from scipy.stats import binomtest
from scipy.spatial.distance import cdist
def verify_map(root,m):
    require(bool(m),'empty inventory')
    for name,digest in m.items():
        p=(root/name).resolve()
        require(p.is_relative_to(root.resolve()) and not Path(name).is_absolute(),'unsafe path')
        check(p,digest)
    return len(m)
def approved(original,observed,record):
    return original==observed or bool(record and record.get('approved') is True and record.get('prior')==original and record.get('replacement')==observed)
def tail(x,q=.05):
    require(0<q<=1 and len(x)>0,'tail')
    mass=len(x)*q
    return np.sort(x)@np.clip(mass-np.arange(len(x)),0,1)/mass
def archive(z,ok):
    v=np.unique(z[ok],axis=0)
    return v[front(v)]
def same(a,b):
    require(a==b and a in data('5','phase_9_6_handoff')['scopes'],'cross-scope comparison')
def independent():
    err=defaultdict(list);extra={}
    t=time.time()
    for i,e in enumerate(cases):
        p=file('3a','fronts/'+e+'.npz').as_posix()
        extra[p]=check(p,data('3a','artifact_fingerprints')[p])
        with np.load(p) as a:r=a['normalized']
        for x in rows('matched_algorithm_results'):
            if x['e']!=e:continue
            with np.load(file('3b','fronts/'+x['key']+'.npz')) as a:z=a['normalized']
            if x['method']=='Grid' and x['n']=='64':
                sub=r[::max(1,len(r)//100)]
                err['IGD_brute_subset'].append(abs(cdist(sub,z).min(1).mean()-igd(sub,z)))
            if e=='E8':
                # Integrate vertical intervals using rectangle cross sections.
                xx=np.unique(np.r_[z[:,0],1.1])
                v=sum((b-a)*(1.1-min(z[z[:,0]<=a,1])) for a,b in zip(xx,xx[1:]))
                err['HV2'].append(abs(v-float(x['hv'])))
            err['IGD_original'].append(abs(igd(r,z)-float(x['igd'])))
            err['feasible'].append(abs(int(x['feasible'])/int(x['valid'])-float(x['feasible_rate'])))
        progress('A10 original fronts',i+1,3,t)
    for x in rows('algorithm_pairwise_comparisons'):
        if x['against']=='Grid' and x['metric'] in ('igd','hv'):
            w,l=int(x['wins']),int(x['losses'])
            err['sign'].append(abs(sign(w,l)-binomtest(w,w+l).pvalue) if w+l else 0)
    pop={x['label']:x for x in data('4c','evidence')}
    for key,v in data('4c','paired_comparisons').items():
        a,b,k=key.split('-')
        field={'profit':'operating_profit','tail':'cvar05','joint':'joint'}[k]
        err['paired'].append(abs(pop[a][field]-pop[b][field]-v['delta']))
    for x in pop.values():err['ratio'].append(abs(x['operating_profit']*1000/x['feed']-x['ratio']))
    err['CP']=[read(O/'sensitivity_ranges.json')['cp_error']]
    err['fractional_CVaR']=[abs(tail(np.arange(30))-1/3)]
    err['HV3']=[abs(hypervolume(np.array([[.1,.2,.3],[.3,.1,.2]]))-(1*.9*.8+.8*1*.9-.8*.9*.8))]
    maximum={k:max(v) for k,v in err.items()}
    print(maximum)
    require(max(maximum.values())<1e-10,'numeric error')
    return dict(maximum=maximum,checks={k:len(v) for k,v in err.items()},tolerance=1e-10,extra_pinned_inputs=extra)
def tests():
    result=independent()
    stream=io.StringIO()
    suite=unittest.defaultTestLoader.discover('tests',pattern='test_comparison96.py')
    r=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    put('validation/tests.txt',stream.getvalue())
    print(stream.getvalue() if not r.wasSuccessful() else r)
    require(r.wasSuccessful() and r.testsRun>0 and not r.skipped,'targeted tests')
    put('validation_results.json',dict(**result,passed=r.testsRun,failed=0,skipped=0))
def validate(end):
    stage(10,tests,[S/'validation.py',Path('tests/test_comparison96.py')])
    if end>=11:
        from .research import document
        document(end)
