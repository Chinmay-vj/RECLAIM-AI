import unittest
from unittest.mock import patch
from reclaim_ai.optimization.comparison96.validation import (C, O, P, Path, approved, archive, authorize, cfg, check, classify, compare, data, file, groups, holm, hypervolume, igd, normalize, np, pins, practical, read, receipt, relative, rows, same, sha, sign, table, tail, valid, verify_map)
from reclaim_ai.optimization.comparison96.policies import physical,scope,cp,difference
from reclaim_ai.optimization.comparison96 import core

class TestComparison(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(len(pins()),6)
        self.assertRaises(ValueError,check,P,'0'*64)
    def test_dependencies(self):
        self.assertEqual(check(file('5','decision_protocol.json'),cfg['decision']),cfg['decision'])
        self.assertRaises(ValueError,check,P,cfg['decision'])
    def test_supersession(self):
        rec=dict(prior='a',replacement='b',approved=True)
        self.assertTrue(approved('a','b',rec))
        self.assertFalse(approved('a','c',rec))
        self.assertFalse(approved('a','b',{}))
    def test_eligibility(self):
        d=rows('comparison_eligibility')
        self.assertEqual({x['target'] for x in d if x['e']=='E10'},{'GOLD'})
        self.assertEqual(len(d),18)
    def test_orientation(self):
        spec=[dict(bounds=[0,10],direction=x) for x in ['MAX','MIN']]
        np.testing.assert_allclose(normalize(np.array([[2,2]]),spec),[[.8,.2]])
        self.assertRaises(ValueError,normalize,np.ones((1,3)),spec)
    def test_bad_budget(self):
        d=rows('matched_algorithm_results');d[0]['nominal']='1'
        self.assertRaises(ValueError,groups,d)
    def test_seed(self):
        d=rows('matched_algorithm_results');d[0]['seed']=d[1]['seed']
        self.assertRaises(ValueError,groups,d)
    def test_grid(self):
        d=rows('matched_algorithm_results');d.append(next(x for x in d if x['method']=='Grid'))
        self.assertRaises(ValueError,groups,d)
    def test_hv(self):
        self.assertAlmostEqual(hypervolume(np.array([[.1,.6],[.6,.1]])),.75)
        self.assertRaises(ValueError,hypervolume,np.array([[1.1,.1]]))
    def test_igd(self):
        self.assertEqual(igd([[0,0],[3,4]],[[0,0]]),2.5)
        self.assertIsNone(igd([],[]))
    def test_filter(self):
        z=np.array([[0,0],[1,1],[1,1],[2,2]])
        np.testing.assert_equal(archive(z,np.array([False,True,True,True])),[[1,1]])
        self.assertEqual(hypervolume(z[:0]),0)
    def test_feasible(self):
        for x in rows('feasibility_comparisons'):
            self.assertEqual(int(x['feasible'])+int(x['infeasible']),int(x['nominal']))
            self.assertEqual(float(x['feasible_rate']),int(x['feasible'])/int(x['nominal']))
    def test_units(self):
        x=data('4c','evidence')[0]
        self.assertAlmostEqual(x['ratio'],1000*x['operating_profit']/x['feed'])
        self.assertNotEqual(x['profit_per_kg'],x['ratio'])
    def test_cvar(self):
        self.assertAlmostEqual(tail(range(25)),.2)
        self.assertRaises(ValueError,tail,[])
    def test_recovery(self):
        x=data('4c','evidence')[0]
        self.assertNotAlmostEqual(x['balanced_recovery'],np.cbrt(x['Cu']*x['Ag']*x['Au']),places=9)
    def test_alias(self):
        d=data('4c','evidence')
        self.assertIn('F',physical(d,cfg['bank'])['D']['roles'])
        self.assertRaises(ValueError,physical,d+[d[0]],cfg['bank'])
    def test_pairing(self):
        d=data('4c','evidence')
        self.assertRaises(ValueError,physical,d,'diagnostic')
        self.assertIsNone(difference(d[0],d[1])['joint'])
    def test_missing(self):
        d=data('4c','evidence');d[0]['joint']=0
        self.assertRaises(ValueError,physical,d,cfg['bank'])
    def test_bounds(self):
        self.assertEqual(cp(0,10,.05)[0],0)
        self.assertRaises(ValueError,cp,11,10,.05)
        self.assertEqual(scope(data('4c','evidence'),'family_0.9')['members'],['B','R1','HR','P90'])
    def test_empty(self):
        self.assertEqual(scope(data('4c','evidence'),'family_0.95')['status'],'NO_ELIGIBLE_ALTERNATIVE')
        self.assertRaises(ValueError,same,'unrestricted','baseline_resource')
    def test_primary(self):
        self.assertEqual({int(x['n']) for x in rows('scenario_count_sensitivity') if x['role']=='primary'},{25000,50000,100000,200000})
    def test_sign(self):
        self.assertEqual(sign(5,0),.0625)
        self.assertEqual(sign(0,0),1)
        self.assertEqual(compare([0,1e-13,1],[0],'hv')['ties'],2)
    def test_holm(self):
        np.testing.assert_allclose(holm([.04,.01,.03]),[.06,.03,.06])
        self.assertRaises(ValueError,holm,[1.1])
        for k in ('hv','igd'):self.assertEqual(sum(x['family']==k for x in rows('statistical_results')),12)
    def test_margin(self):
        self.assertEqual(practical(.001,.01,.001),'supported but small')
        self.assertEqual(practical(.1,.01,.4),'notable but inconclusive')
        self.assertIsNone(relative(1,0))
    def test_ablation(self):
        self.assertEqual(classify(6),'NOT_IDENTIFIABLE')
        self.assertNotIn('CONTROLLED_ABLATION',[classify(i) for i in range(1,13)])
    def test_guard(self):
        for args in [('SCIENTIFIC',True),('REVIEW',False),('REVIEW',1)]:self.assertRaises(ValueError,authorize,*args)
    def test_deferred(self):
        d=read(O/'deferred_historical_requirements.json')
        self.assertIn('Batch 1R paused',d['state'])
        self.assertTrue(d['batch'] and d['trace'])
    def test_receipt(self):
        r=read(receipt(3))
        self.assertTrue(valid(r,r['inputs']))
        self.assertFalse(valid(r,{}))
        r['status']='failed'
        self.assertFalse(valid(r,r['inputs']))
    def test_csv(self):
        with patch.object(core,'put') as mock:
            for _ in range(2):table('test',[dict(x=None,y='x,y')])
            self.assertEqual(mock.call_args_list[0],mock.call_args_list[1])
            self.assertEqual(mock.call_args.args[1],'x,y\n,"x,y"\n')
    def test_figures(self):
        inv=read(O/'figure_inventory.json')
        self.assertEqual(len(inv),14)
        for x in inv:self.assertEqual(verify_map(Path.cwd(),x['paths_sha256']),2)
    def test_release(self):
        self.assertRaises(ValueError,verify_map,O,{'../outside':'x'})
        self.assertEqual(verify_map(O,{P.name:sha(P)}),1)
    def test_backup(self):
        self.assertRaises(ValueError,verify_map,O,{P.name:sha(C)})
        self.assertRaises(ValueError,verify_map,O,{})
