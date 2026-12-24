import sys,argparse,importlib
sys.path.insert(0,'src')
from reclaim_ai.optimization.validation96b.core import *
a=argparse.ArgumentParser()
a.add_argument('--operating-mode',default='SCIENTIFIC')
a.add_argument('--acknowledge-illustrative',action='store_true')
a.add_argument('--through',type=int,choices=range(2,14),default=2)
q=a.parse_args()
authorize(q.operating_mode,q.acknowledge_illustrative)
for i,name in enumerate('startup authenticate freeze reconciliation budget efficiency precision ranking robustness interfaces integration figures validation documentation'.split()[:q.through+1]):
    if i<3:stage(i,globals()[name],[O/'startup_external.json'])
    else:
        check(P,(O/'protocol.sha256').read_text())
        module=importlib.import_module('reclaim_ai.optimization.validation96b.'+name)
        stage(i,module.run,[S/(name+'.py'),*getattr(module,'extras',[])])