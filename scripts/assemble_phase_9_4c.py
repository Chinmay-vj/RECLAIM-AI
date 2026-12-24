from freeze_phase_9_4c import *
from reclaim_ai.optimization.validation94.evidence import assemble

if __name__=='__main__':
    r = context(parser().parse_args())
    require(not (OUT/'artifact_fingerprints.json').exists(),'Sealed')
    assemble(r,authenticate(r))

