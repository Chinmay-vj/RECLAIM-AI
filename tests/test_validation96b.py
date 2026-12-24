import unittest
from reclaim_ai.optimization.validation96b.integration import *
from reclaim_ai.optimization.validation96b.ranking import *
from reclaim_ai.optimization.validation96b.budget import budget
from reclaim_ai.optimization.validation96b.efficiency import rate,comparable
from reclaim_ai.optimization.validation96b.reconciliation import volume

from reclaim_ai.optimization.decision95.topsis import hybrid,weights

class Academic(unittest.TestCase):
    def test_01_03_identity(self):
        self.assertEqual(sha(path('6a','artifact_fingerprints.json')),cfg['prior'])
        self.assertRaises(ValueError,check,P,'a'*64)
        r=get('8_3_1','historical_fingerprint_supersession')['intentional'][0]
        self.assertTrue(approved(r['path'],r['before'],r['after'],[r]))
        self.assertFalse(approved(r['path'],r['before'],'fake',[r]))
    def test_04_09_counts(self):
        self.assertEqual(budget('E9',128),65536)
        self.assertEqual(budget('E10',64),4096)
        d=rows('combined_budget')
        self.assertEqual(sum(x['method']=='Grid' for x in d),6)
        for x in rows('evaluation_budget_matrix'):
            self.assertEqual(int(x['nominal'])*int(x['target_count']),int(x['combined']))
            self.assertEqual(int(x['unique'])+int(x['duplicates']),int(x['attempted']))
            if x['method']=='NSGA':self.assertEqual(int(x['initial'])+int(x['offspring']),int(x['nominal']))
    def test_10_14_windows(self):
        self.assertFalse(comparable('PARTIALLY_COMPARABLE','PARTIALLY_COMPARABLE'))
        self.assertTrue(comparable('DIRECTLY_COMPARABLE','DIRECTLY_COMPARABLE'))
        self.assertEqual(rate(10,2),5)
        for x in [0,None]:self.assertIsNone(rate(2,x))
    def test_15_18_memory(self):
        self.assertGreater(mem()['rss_MiB'],1)
        self.assertAlmostEqual(mem()['rss_MiB']*1048576,psutil.Process().memory_info().rss,delta=1048576)
        self.assertEqual(read(O/'microbenchmark_results.json')['workload'],sha(path('5','decision_protocol.json')))
        self.assertFalse(valid(read(receipt(2)),{}))
        self.assertTrue(all(not x['hardware'] for x in rows('runtime_comparability')))
    def test_19_24_geometry(self):
        z=compute([[D(3),D(0),D(4),D(1)],[D(4),D(0),D(3),D(1)]],[1,1,2,1])
        self.assertEqual(z['normalized'][0][0],D('.6'))
        self.assertAlmostEqual(float(z['weights'][2]),2/3)
        self.assertEqual(z['scores'],[0,1])
        self.assertEqual(z['positive'],z['weighted'][1])
        self.assertEqual(z['negative'],z['weighted'][0])
        self.assertAlmostEqual(float(z['d_positive'][0]),.2*5**.5/3)
    def test_25_31_chain(self):
        self.assertEqual(boundaries()['groups'],[1,1,1,1,2,2])
        self.assertEqual(order({'B':D(0),'A':T,'C':2*T},{'A':3,'B':2,'C':1})[0]['ids'],['C','B','A'])
        self.assertEqual(classify(0,1),'TIE_TO_STRICT_CHANGE')
        self.assertEqual(classify(-1,0),'STRICT_TO_TIE_CHANGE')
    def test_32_33_inversion(self):
        self.assertEqual(classify(1,-1),'ORDER_INVERSION')
        self.assertNotEqual(order({'a':D(1),'b':D(0)},{})[0],order({'a':D(0),'b':D(1)},{})[0])
        self.assertTrue(all(x['status'].startswith('STABLE') for x in rows('pairwise_tie_analysis')))
    def test_34_36_scope(self):
        d=read(O/'reliability_integration.json')['scopes']
        self.assertNotIn('A',d['family_0.9'])
        self.assertEqual(read(O/'decision_traceability.json')['I15']['math']['ids'],d['family_0.9'])
        self.assertEqual(solve([],[],[1]*4)['status'],'NO_ELIGIBLE_ALTERNATIVE')
    def test_37_38_invalid(self):
        for w in [[0]*4,[-1,1,1,1],[np.nan]*4,[np.inf]*4,[1,2]]:
            self.assertRaises(ValueError,weights,w,4)
        for z in [np.nan,np.inf,None]:
            self.assertEqual(solve([[z]*4,[1]*4],['a','b'],[1]*4)['status'],'INSUFFICIENT_EVIDENCE')
        for opts in [dict(kind='invalid'),dict(d=[1,1,0,1])]:
            self.assertEqual(solve([[0]*4,[1]*4],['a','b'],[1]*4,**opts)['status'],'INSUFFICIENT_EVIDENCE')
    def test_39_40_degenerate(self):
        for n in (2,4):
            r=solve([[0,2,-3,-5]]*n,list(range(n)),[1]*4)
            self.assertEqual(r['status'],'NO_DISCRIMINATING_CRITERIA')
            self.assertIsNone(r['scores'])
        self.assertEqual(solve([[-1]*4],['a'],[1]*4)['status'],'SINGLE_ELIGIBLE_ALTERNATIVE')
        self.assertEqual(solve([[-1]*4,[-2]*4],['a','a'],[1]*4)['status'],'INSUFFICIENT_EVIDENCE')
        self.assertEqual(solve([[-1]*4,[-2]*4],['a','b'],[7,0,0,0])['preferred'],['a'])
    def test_41_42_reversal(self):
        x=rows('criterion_redundancy')[0]
        self.assertAlmostEqual(float(x['pearson']),.999421,places=6)
        self.assertAlmostEqual(float(x['spearman']),.940351,places=6)
        k=next(x for x in rows('rank_reversal_validation') if x['case']=='unrestricted/BALANCED' and x['removed']=='K')
        self.assertEqual((k['initial'],k['updated'],k['inversions']),('["R5"]','["D"]','5'))
    def test_43_schema(self):
        schema=get('8_3','phase_9_interface_schema')
        self.assertRaises(jsonschema.ValidationError,jsonschema.validate,{},schema)
    def test_44_47_mass(self):
        f=dict(Cu=.1,Ag=.1,Au=.1)
        m=mass(1000,f,dict.fromkeys(f,.9))
        self.assertEqual(m['recovered_total_g'],270)
        self.assertEqual(m['remaining_g']+m['total_g'],1000)
        for a,b in [(dict.fromkeys(f,.5),f),(f,dict.fromkeys(f,1.1))]:self.assertRaises(ValueError,mass,1000,a,b)
    def test_48_49_money(self):
        self.assertEqual(value(100,10),1)
        self.assertEqual(fixture(pricing='live'),'UNSUPPORTED_ECONOMICS')
        self.assertEqual(D(read(O/'economic_consistency.json')['profit_EUR']),D('23.785960085625'))
    def test_50_51_risk(self):
        self.assertAlmostEqual(float(read(O/'unit_consistency.json')['balanced']),(.9*.85*.8)**(1/3))
        self.assertEqual(cvar(range(30)),D(1)/3)
    def test_52_53_constraints(self):
        self.assertTrue(feasible(25,23,.85,120))
        for j in range(4):
            for h in [.999,1.001]:
                v=[25,23,.85,120];v[j]+=h*1e-10*[1,-1,-1,1][j]
                self.assertEqual(feasible(*v),h<1)
    def test_54_60_masks(self):
        r=read(O/'reliability_integration.json')
        self.assertEqual(r['primary']['n'],200000)
        self.assertEqual(r['extension_diagnostic'],400000)
        self.assertEqual([len(x) for x in r['scopes'].values()],[19,5,8,7,4]+[0]*6)
        self.assertEqual(r['classes']['C']['0.9']['family'],'ambiguous')
        self.assertEqual(fixture(ids=['D','D']),'DUPLICATE_PHYSICAL_ID')
    def test_61_63_missing(self):
        for kw in [dict(mass_g=None),dict(mass_g=-1),dict(evidence=[]),dict(marking=None),dict(available=False),dict(evidence=['x','y'])]:
            self.assertNotEqual(fixture(**kw),'FIXTURE_READY')
    def test_64_66_access(self):
        self.assertRaises(ValueError,authorize,'SCIENTIFIC',True)
        self.assertRaises(ValueError,authorize,'REVIEW',False)
        e=Engine('REVIEW',True)
        for kw in [dict(scope='invalid'),dict(method='invalid'),dict(normalization='invalid'),dict(recovery='invalid')]:
            self.assertFalse(e.decide(Request('REVIEW',True,**kw)).preferred)
    def test_67_trace(self):
        d=read(O/'decision_traceability.json')
        self.assertEqual(d['I15']['winner'],'HR')
        for k in ['I16','I17']:
            self.assertIsNone(d[k]['winner'])
            self.assertFalse(d[k]['math'].get('scores'))
    def test_68_70_integrity(self):
        self.assertRaises(ValueError,verify,O,{'../x':'invalid'})
        self.assertRaises(ValueError,verify,O,{})
        self.assertEqual(verify(O,{'validation_protocol.json':sha(P)}),1)
        r=read(receipt(11))
        self.assertTrue(valid(r,r['inputs']))
        r['status']='failed'
        self.assertFalse(valid(r,r['inputs']))
        self.assertRaises(ValueError,verify,O,{P.name:'0'*64})
    def test_hybrid_endpoints(self):
        for a in [0,1]:
            np.testing.assert_allclose(hybrid([1,0],[0,1],a),[a,1-a])
    def test_volume_dominance(self):
        self.assertAlmostEqual(volume(np.array([[.1,.2,.3],[.4,.5,.6],[.1,.2,.3]])),.72)
    def test_fixtures(self):
        self.assertEqual(len(rows('integration_reference_cases')),33)
        for v in read(O/'figure_inventory.json'):self.assertEqual(verify(Path.cwd(),v['files']),2)
