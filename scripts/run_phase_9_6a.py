"""Run from repository root with the existing rag interpreter."""
import sys,argparse
sys.path.insert(0,'src')
from reclaim_ai.optimization.comparison96.core import *
a=argparse.ArgumentParser()
a.add_argument('--operating-mode',default='SCIENTIFIC')
a.add_argument('--acknowledge-illustrative',action='store_true')
a.add_argument('--through',type=int,default=2)
args=a.parse_args()
authorize(args.operating_mode,args.acknowledge_illustrative)
run(args.through)