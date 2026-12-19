"""Review assessment. The repository's existing CLI adapters live under scripts."""
import sys
from reclaim_ai.rag.common import ROOT

if str(ROOT/'scripts') not in sys.path:
    sys.path.insert(0,str(ROOT/'scripts'))

from .pipeline import assess, evaluate, replay
from .schemas import Request, Assessment, Contract
