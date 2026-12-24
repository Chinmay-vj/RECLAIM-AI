import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from reclaim_ai.optimization.decision95.evidence import *


def parser():
    cli = argparse.ArgumentParser()
    cli.add_argument('--operating-mode',default='SCIENTIFIC')
    cli.add_argument('--acknowledge-illustrative',action='store_true')
    return cli


if __name__=='__main__':
    a = parser().parse_args()
    authorize(a.operating_mode,a.acknowledge_illustrative)
    require(not OUT.exists(),'Existing study')
    p = build()
    save(PROTO,p)
    LOCK.write_text(digest(PROTO))
    print('Frozen',digest(PROTO),p['scopes'],flush=True)

