from reclaim_ai import phase9_paths as portable
from .statistics import *
plot=Path('scripts/plot_phase_9_6a.py')
def figures():
    subprocess.run([portable.interpreter(),'-B','-u',str(plot),'REVIEW','--acknowledge-illustrative'],check=True)
    for p in [O/'figure_inventory.json',*(O/'figures').glob('*')]:
        outputs[p.as_posix()]=sha(p)
def deliver(end):
    stage(9,figures,[S/'reporting.py',plot])
    if end>=10:
        from .validation import validate
        validate(end)
