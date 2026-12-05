from hashlib import sha256
import os
from pathlib import Path
import tempfile

from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.scientific_discovery.schemas import timestamp
from . import manufacturer
from .schema import evidence_record
from .validation import validate


def import_nexperia(root, path, part, url, provenance, component_class=None):
    manufacturer.official_url(part, url)
    if not provenance.strip():
        raise ValueError("Describe how the official declaration was legally obtained")
    with path.open("rb") as stream:
        raw = stream.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024:
        raise ValueError("Declaration exceeds 2 MiB")
    metadata, rows = manufacturer.parse(part, raw.decode("utf-8-sig"))
    checksum = sha256(raw).hexdigest()
    folder = root / "composition_data/raw/nexperia"
    if folder.resolve() != folder:
        raise ValueError("Unsafe declaration storage directory")
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / (checksum + ".html")
    temporary = None
    try:
        if output.is_symlink() or (output.exists() and file_hash(output) != checksum):
            raise ValueError("Declaration storage collision")
        if not output.exists():
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(raw)
            os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    receipt = {"path": output.relative_to(root).as_posix(), "sha256": checksum,
               "imported_at": timestamp(), "acquisition_provenance": provenance}
    spec = {"part": part, "url": url, "component_class": component_class}
    return [validate(evidence_record(source, claim, passage, "nexperia_local_import"), passage, declaration=True)
            for source, claim, passage in manufacturer.claims(spec, receipt, metadata, rows)]

