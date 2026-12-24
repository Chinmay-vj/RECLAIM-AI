import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from reclaim_ai.optimization.validation94.protocol import *


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--operating-mode',default='SCIENTIFIC')
    p.add_argument('--acknowledge-illustrative',action='store_true')
    return p


if __name__=='__main__':
    r = context(parser().parse_args())
    require(not OUT.exists(),'Existing protocol')
    for k,v in load(B/'artifact_fingerprints.json').items():
        require(digest(ROOT/k)==v,k)
    p = frozen(r)
    save(PROTOCOL,p)
    LOCK.write_text(digest(PROTOCOL))
    print('Frozen',authenticate(r)['ids'].keys(),digest(PROTOCOL),flush=True)

