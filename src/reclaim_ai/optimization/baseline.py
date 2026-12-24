"""Authenticate the archived contract and replay only the historical point."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from .schemas import Registry

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT/'configs/phase_9_1_demo.json'
ARCHIVE = ROOT/'reports/phase_8_3/phase_9_handoff.json'
METALS = ('Cu','Au','Ag')
TARGETS = dict(zip(('COPPER','GOLD','SILVER'),METALS))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def authorize(operating_mode='SCIENTIFIC', acknowledge_illustrative=False):
    require(operating_mode == 'REVIEW' and acknowledge_illustrative is True,
            'No scientifically validated response. Require REVIEW and --acknowledge-illustrative.')


def pinned(path, digest):
    raw = path.read_bytes()
    require(sha256(raw.replace(b'\r\n',b'\n')).hexdigest()==digest,
            'Changed dependency '+path.name)
    return raw


def registry():
    return Registry.model_validate_json(pinned(CONFIG,
        '5c2d59a7e0db8220ec3a9c4698a7e2a7380235d70dabb5b54c0b1b43b1806d4d'))


def load_point():
    from reclaim_ai.assessment import Contract, assess
    from run_integrated_assessment import request
    start = perf_counter()
    raw = ARCHIVE.read_bytes()
    digest = sha256(raw).hexdigest()
    require(digest=='03d7e5a1147c33c659954174796d34b1d9a42e05081d4e5c5201bacba2723ba9',
            'Unverified Phase 8 handoff')
    receipt = Contract.model_validate_json(raw)
    a = assess(request('point','REVIEW',True))
    require(not receipt.variables and not receipt.scientific_eligible and
            not a.statistics and a.classification=='ILLUSTRATIVE' and
            not a.scientific_approved and len(a.route.stages)==1 and
            a.request.mass_g==1000 and set(a.materials)==set(METALS) and
            a.valuation.currency=='EUR' and a.valuation.period==2023 and
            all(getattr(a,k)==getattr(receipt.assessment,k) for k in
                ('materials','finance','commercial','valuation','route')),
            'Incompatible point or product boundary')
    return a, digest, perf_counter()-start
