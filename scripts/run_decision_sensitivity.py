from freeze_phase_9_5 import parser
from reclaim_ai.optimization.decision95.campaign import campaign


if __name__=='__main__':
    a = parser().parse_args()
    campaign(a.operating_mode,a.acknowledge_illustrative)

