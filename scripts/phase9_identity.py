"""Exact, path-bound SHA256 pins. Only the checkout flag enables alternatives."""
from hashlib import sha256
from pathlib import Path

POLICY = {
    "version": "phase9-checkout-v1",
    "head": "14abd532606e6e06a5f03e9b1d2002e688a0786a",
    "provenance": "Reviewed original and HEAD blob, exact CRLF conversion only",
    "files": {
        "tests/test_yolo11s_production.py": {
            "owner": "tests/test_yolo11s_production.py",
            "original": "e76a2ebf8c4c2765be4438ffbc20c003d5291dd2c63d78cce729675645a9bf76",
            "oid": "ad1d9ddf7b666426ec25c299700d47af21672a55",
            "blob": "ee54cc7e87e1a0cdb9806f97a5d920f46511badd825c3ac1fc36cf044d1fc233",
            "lf": "ee54cc7e87e1a0cdb9806f97a5d920f46511badd825c3ac1fc36cf044d1fc233",
            "crlf": "25cfd96903d8e6d3b2d6c480c50914fabf4d1297ce741d05e68ad9b0d047b595"
        },
        "tests/test_yolo11s_training.py": {
            "owner": "tests/test_yolo11s_training.py",
            "original": "f04cd2b2ddf4a5c1c380fabfcc219b1d87f2d4ceb762830c987bad5eab39dac4",
            "oid": "150f6f11614cfc1ae159cae8399dafe7cf3109d7",
            "blob": "d988b27b6510b507a9abb8c2a4bc2015d4e9cddecf6a0a597db7630fc9022f8c",
            "lf": "d988b27b6510b507a9abb8c2a4bc2015d4e9cddecf6a0a597db7630fc9022f8c",
            "crlf": "e55e8c2009d5cc4e2e70f24fd9bc30a3485a8a4833f6b5dd05e9b563a3d7e316"
        }
    }
}

def verify(root, name, path, historical, checkout=False):
    pins = POLICY["files"][name]
    expected = Path(root).resolve()/name
    path = Path(path)
    if path.absolute() != expected or path.resolve(strict=True) != expected or historical != pins["original"]:
        raise ValueError("Protected path or historical pin mismatch")
    allowed = {historical}
    if checkout:
        allowed.update((pins["lf"], pins["crlf"]))
    if sha256(path.read_bytes()).hexdigest() not in allowed:
        raise ValueError("Unregistered protected bytes")
