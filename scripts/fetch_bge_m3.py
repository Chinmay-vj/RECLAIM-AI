"""Download only verified files from the pinned official BAAI BGE-M3 revision."""

from hashlib import file_digest, sha1, sha256
import json
from pathlib import Path
from time import perf_counter, time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "models/pretrained/rag/bge-m3"
REPO = "BAAI/bge-m3"
REVISION = "80087bf0b7876bc948d3b5677706633f6c795fa2"
HOST = "https://huggingface.co"
FILES = ("config.json", "tokenizer_config.json", "tokenizer.json", "sentencepiece.bpe.model",
         "special_tokens_map.json", "model.safetensors", "sparse_linear.pt", "colbert_linear.pt")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    receipt = CACHE / "model_receipt.json"
    if receipt.is_file():
        data = json.loads(receipt.read_text(encoding="utf-8"))
        if (data["revision"] == REVISION and set(data["files"]) == set(FILES)
                and all((CACHE / name).is_file() and digest(CACHE / name) == row["sha256"]
                        for name, row in data["files"].items())):
            print("Pinned BGE-M3 files verified in local cache", flush=True)
            return
    started = perf_counter()
    CACHE.mkdir(parents=True, exist_ok=True)
    with urlopen(f"{HOST}/api/models/{REPO}/revision/{REVISION}", timeout=60) as stream:
        model = json.load(stream)
    if model["sha"] != REVISION or model["cardData"]["license"] != "mit":
        raise ValueError("BGE-M3 revision or model-card license differs")
    with urlopen(f"{HOST}/api/models/{REPO}/tree/{REVISION}", timeout=60) as stream:
        entries = {row["path"]: row for row in json.load(stream)}
    data = {"model_id": REPO, "revision": REVISION, "license": "MIT", "files": {}}
    for name in FILES:
        entry = entries[name]
        path = CACHE / name
        large = entry.get("lfs")
        expected = (large or entry)["oid"]
        url = f"{HOST}/{REPO}/resolve/{REVISION}/{name}"
        if path.is_file() and path.stat().st_size == entry["size"]:
            with path.open("rb") as stream:
                existing = file_digest(stream, "sha256").hexdigest() if large else sha1(
                    f"blob {entry['size']}\0".encode() + stream.read(), usedforsecurity=False).hexdigest()
        else:
            existing = None
        if existing != expected:
            partial = path.with_suffix(path.suffix + ".partial")
            hashed = sha256()
            blob = sha1(f"blob {entry['size']}\0".encode(), usedforsecurity=False)
            received = 0
            next_progress = 0
            tick = perf_counter()
            with urlopen(f"{url}?download=true&ts={int(time())}", timeout=90) as remote, partial.open("wb") as target:
                while chunk := remote.read(4 * 1024 * 1024):
                    received += len(chunk)
                    if received > entry["size"]:
                        raise ValueError(f"Upstream byte limit exceeded for {name}")
                    target.write(chunk)
                    hashed.update(chunk)
                    if not large:
                        blob.update(chunk)
                    if received >= next_progress:
                        elapsed = perf_counter() - tick
                        print(f"{name}: {received:,}/{entry['size']:,} bytes, {elapsed:.1f}s", flush=True)
                        next_progress = received + 128 * 1024 * 1024
            actual = hashed.hexdigest() if large else blob.hexdigest()
            if received != entry["size"] or actual != expected:
                raise ValueError(f"Model upstream integrity mismatch: {name}")
            partial.replace(path)
            sha = hashed.hexdigest()
        else:
            sha = digest(path)
        data["files"][name] = {"bytes": entry["size"], "url": url, "sha256": sha,
                               "upstream_digest": expected, "upstream_algorithm": "sha256" if large else "git_blob_sha1"}
    data["bytes"] = sum(row["bytes"] for row in data["files"].values())
    data["setup_seconds"] = perf_counter() - started
    receipt.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"BGE-M3 ready: {data['bytes']:,} bytes in {data['setup_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
