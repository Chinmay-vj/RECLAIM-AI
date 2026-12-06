"""Collect two named open publisher documents under a fixed source and byte budget."""

from datetime import datetime, timezone
from pathlib import Path
import sys
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reclaim_ai.rag.common import config, file_sha, read_json, write_json

TARGET = ROOT / "knowledge_base/research_papers/phase_6_1"
SOURCES = (
    {"doi": "10.3390/min13030321", "source_key": "10.3390/min13030321",
     "title": "Recovery of Copper and Gold from Waste Printed Circuit Boards Using Monosodium Glutamate Supplemented with Hydrogen Peroxide",
     "authors": ["Natrawee Khetwunchai", "Saengchai Akeprathumchai", "Paitip Thiravetyan"],
     "publication_year": 2023, "publisher": "MDPI Minerals", "license": "CC BY 4.0",
     "url": "https://www.mdpi.com/2075-163X/13/3/321",
     "locations": ("https://mdpi-res.com/d_attachment/minerals/minerals-13-00321/article_deploy/minerals-13-00321.pdf",
                   "https://www.mdpi.com/2075-163X/13/3/321"), "file": "minerals-13-00321"},
    {"doi": None, "source_key": "jestec:2024:19:5:2038",
     "title": "Gold, Silver, and Copper Recovery from Mobile Printed Circuit Boards: Utilising Cyanogenic Bioleaching and Electrowinning Techniques",
     "authors": ["W. N. F. Abdol Jani", "N. H. Abdul Rani", "N. F. Mohamad", "S. I. S. Jamaludin"],
     "publication_year": 2024, "publisher": "Taylor's University, Journal of Engineering Science and Technology",
     "license": None, "url": "https://jestec.taylors.edu.my/Vol%2019%20Issue%205%20October%202024/19_5_27.pdf",
     "locations": ("https://jestec.taylors.edu.my/Vol%2019%20Issue%205%20October%202024/19_5_27.pdf",),
     "file": "jestec-19-5-27"},
)


def collect(source, maximum_bytes):
    result = {**source, "source_type": "primary_research", "access_status": "unavailable", "failures": [],
              "retrieved_at": datetime.now(timezone.utc).isoformat()}
    for url in source["locations"]:
        try:
            with urlopen(Request(url, headers={"User-Agent": "RECLAIM-AI Academic Evidence Inventory/1.0"}),
                         timeout=25) as response:
                data = response.read(maximum_bytes + 1)
                final_url = response.url
            if len(data) > maximum_bytes:
                raise ValueError("Document exceeds collection budget")
            if data.startswith(b"%PDF-"):
                suffix = ".pdf"
            elif b"10.3390/min13030321" in data and b"Table 2" in data and b"36905" in data.replace(b",", b""):
                suffix = ".html"
            else:
                raise ValueError("Document lacks the expected PDF or publisher full-text identifiers")
            path = TARGET / (source["file"] + suffix)
            path.write_bytes(data)
            return {**result, "access_status": "public_full_text_downloaded", "final_url": final_url,
                    "path": path.relative_to(ROOT / "knowledge_base").as_posix(),
                    "sha256": file_sha(path), "bytes": len(data)}
        except (OSError, ValueError, URLError) as exc:
            result["failures"].append({"url": url, "error": str(exc)})
    return result


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    receipt = TARGET / "source_inventory.json"
    settings = config("rag_knowledge_base")["discovery"]
    saved = {r["source_key"]: r for r in read_json(receipt)} if receipt.exists() else {}
    for source in SOURCES[:settings["max_sources"]]:
        previous = saved.get(source["source_key"], {})
        if previous.get("path") and file_sha(ROOT / "knowledge_base" / previous["path"]) == previous["sha256"]:
            continue
        result = collect(source, settings["max_document_bytes"])
        saved[source["source_key"]] = result
        write_json(receipt, list(saved.values()))
        print(f"{source['source_key']}: {result['access_status']}", flush=True)


if __name__ == "__main__":
    main()
