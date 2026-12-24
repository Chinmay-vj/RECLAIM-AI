from .core import *
import unittest
extras=[Path('tests/test_validation96b.py')]
def run():
    suite=unittest.defaultTestLoader.discover('tests',pattern='test_validation96b.py')
    names=[x._testMethodName for group in suite for unit in group for x in unit]
    stream=io.StringIO()
    r=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    put('validation/tests.txt',stream.getvalue())
    print(r if r.wasSuccessful() else stream.getvalue()[-1300:])
    require(r.wasSuccessful() and not r.skipped and r.testsRun==len(names)>0,'targeted tests')
    put('targeted_test_results.json',dict(collected=len(names),executed=r.testsRun,passed=r.testsRun,failed=0,errors=0,skipped=0,coverage=names,mapping='Numbers in test names are inclusive requirement ranges. Release and backup also require actual final payload verification.'))
    d=get('5','ranking_results')['rankings']
    errs=[]
    for name,v in d.items():
        a=v['mathematics'];q=v['evidence']['request']
        if q['method']=='preference':continue
        x=np.array(a['original'])
        y=(x-x.min(0))/np.ptp(x,0)
        y[:,2]=1-y[:,2]
        if q['method'].endswith('entropy'):
            p=y/y.sum(0)
            info=1+(p*np.log(np.maximum(p,1e-300))).sum(0)/np.log(len(p))
        else:
            z=y-y.mean(0)
            length=np.linalg.norm(z,axis=0)
            u=z/length
            info=length*(1-u.T@u).sum(1)
        errs.append(max(abs(info/info.sum()-v['evidence']['data_weights']['weights'])))
    require(max(errs)<1e-10,'weight verification')
    vals=[]
    for row in csv.DictReader(path('5','rankings.csv').open()):
        v=d[row['experiment']]['mathematics']
        vals.append(abs(float(row['score'])-v['scores'][v['ids'].index(row['label'])]))
    require(len(vals)==1200 and max(vals)<1e-10,'ranking csv')
    for tag in ['global','local']:
        g=get('5',tag+'_weights')
        for x in csv.DictReader(path('5',tag+'_weight_statistics.csv').open()):
            rec=g[x['study']]
            require(float(x['win'])==rec['win'][rec['ids'].index(x['label'])],'weight statistics')
    for x in csv.DictReader(path('5','primary_decision_matrix.csv').open()):
        v=next(a for a in get('4c','evidence') if a['id']==x['id'])
        require(all(float(x[k])==v[k] for k in get('5','decision_protocol')['criteria']),'matrix')
    pr=read(O/'topsis_precision_validation.json')
    require(max(map(float,pr['maxima'].values()))<1e-10 and read(O/'reliability_integration.json')['max_error']<1e-10,'numerical acceptance')
    put('validation_results.json',dict(accuracy=True,tolerance=1e-10,weight_checks=len(errs),max_weight_error=max(errs),rank_csv_max=max(vals),precision=pr['maxima'],pairwise=read(O/'discrepancy_register.json')['topsis'],tests=r.testsRun))
