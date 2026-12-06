"""Fetch only the selected official PaddlePaddle model files and verify host digests."""

import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
FILES = ("inference.json", "inference.pdiparams", "inference.yml")
REVISIONS = {
    "PP-OCRv5_server_det": "ca867c897ecbca8873081573a802ad70d499cb94",
    "en_PP-OCRv5_mobile_rec": "267c36e24c331595590fe7bd72bde2436fd286f2",
}


def verify_file(path, metadata):
    if not path.is_file() or path.stat().st_size != metadata["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == metadata["sha256"]


def fetch(cache, name, existing):
    repo = f"PaddlePaddle/{name}"
    base = f"https://huggingface.co/{repo}"
    directory = cache / name
    revision = REVISIONS[name]
    if existing and existing["path"] == str(directory) and existing["revision"] == revision and all(
        verify_file(directory / file, existing["files"][file]) for file in FILES
    ):
        print(f"Verified existing model {name}", flush=True)
        return existing
    start = perf_counter()
    with urlopen(f"https://huggingface.co/api/models/{repo}/revision/{revision}", timeout=30) as stream:
        model = json.load(stream)
    if model["sha"] != revision or model["cardData"]["license"] != "apache-2.0":
        raise ValueError(f"Unexpected upstream model revision or license for {name}")
    with urlopen(f"https://huggingface.co/api/models/{repo}/tree/{revision}", timeout=30) as stream:
        entries = {row["path"]: row for row in json.load(stream)}
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for filename in FILES:
        entry = entries[filename]
        url = f"{base}/resolve/{revision}/{filename}"
        target = directory / filename
        temporary = target.with_suffix(target.suffix + ".partial")
        sha256 = hashlib.sha256()
        blob = hashlib.sha1(f"blob {entry['size']}\0".encode(), usedforsecurity=False)
        print(f"Downloading {name}/{filename} ({entry['size']:,} bytes)", flush=True)
        with urlopen(url, timeout=60) as source, temporary.open("wb") as destination:
            while chunk := source.read(1024 * 1024):
                destination.write(chunk)
                sha256.update(chunk)
                blob.update(chunk)
        upstream = entry.get("lfs")
        expected = upstream["oid"] if upstream else entry["oid"]
        actual = sha256.hexdigest() if upstream else blob.hexdigest()
        if temporary.stat().st_size != entry["size"] or actual != expected:
            temporary.unlink()
            raise ValueError(f"Upstream integrity check failed for {name}/{filename}")
        temporary.replace(target)
        manifest[filename] = {"url": url, "bytes": entry["size"], "sha256": sha256.hexdigest(),
                              "upstream_digest": expected, "upstream_digest_type": "sha256" if upstream else "git_blob_sha1"}
    return {"identifier": name, "release": "PP-OCRv5", "revision": revision, "source": base,
            "license": "Apache-2.0", "path": str(directory), "files": manifest,
            "download_seconds": perf_counter() - start, "bytes": sum(x["bytes"] for x in manifest.values())}


def main():
    cache = Path(sys.argv[1]).resolve()
    output = ROOT / "reports/phase_5_1/model_inventory.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    saved = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    models = saved.get("models", {})
    for name in REVISIONS:
        models[name] = fetch(cache, name, models.get(name))
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps({"models": models}, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)


if __name__ == "__main__":
    main()
