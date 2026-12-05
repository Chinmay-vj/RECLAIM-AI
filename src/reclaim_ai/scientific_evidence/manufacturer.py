"""Retrieve and parse the explicit Nexperia part chemical-content table."""

from html.parser import HTMLParser
from pathlib import Path
import re
import ssl
import tempfile

import urllib3

from reclaim_ai.scientific_discovery.downloader import public_target
from reclaim_ai.scientific_discovery.schemas import identifier, timestamp
from .schema import Claim


class DeclarationHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows, self.text = [], []
        self.row = self.cell = None
        self.ignore = False

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.ignore = True
        if tag == "tr":
            self.row = []
        elif tag in {"td", "th"} and self.row is not None:
            self.cell = []
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.ignore = False
        if tag in {"td", "th"} and self.cell is not None and self.row is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = self.cell = None

    def handle_data(self, data):
        if not self.ignore:
            self.text.append(data)
            if self.cell is not None:
                self.cell.append(data)


HEADER = ["Material", "Material Group", "Substance", "CAS No.", "Mass (mg)", "Material (%)", "Product (%)"]
CAS = {"7440-50-8": "Cu", "7440-57-5": "Au", "7440-22-4": "Ag"}
DECIMAL = re.compile(r"\d+(?:\.\d+)?")


def official_url(part, url):
    if not isinstance(part, str) or not re.fullmatch(r"[A-Za-z0-9-]{1,45}", part):
        raise ValueError("Invalid exact Nexperia part number")
    allowed = {f"https://{host}/chemical-content/{part}.html" for host in ("nexperia.com", "www.nexperia.com")}
    if url not in allowed:
        raise ValueError("Expected an official HTTPS Nexperia declaration URL for the exact part")
    return url


def retrieve(part, url, root):
    official_url(part, url)
    parsed, port, address = public_target(url)
    pool = urllib3.HTTPSConnectionPool(address, port, server_hostname=parsed.hostname,
                                       assert_hostname=parsed.hostname, ssl_context=ssl.create_default_context())
    try:
        response = pool.urlopen("GET", parsed.path, headers={"Host": parsed.hostname,
                                "User-Agent": "RECLAIM-AI scientific-evidence/1", "Accept-Encoding": "identity"},
                                retries=False, redirect=False, timeout=12, preload_content=False)
        try:
            if response.status != 200:
                raise ValueError(f"Nexperia HTTP {response.status}")
            if response.headers.get("Content-Type", "").split(";")[0].lower().strip() != "text/html":
                raise ValueError("Unexpected declaration content type")
            raw = response.read(2 * 1024 * 1024 + 1, decode_content=False)
            if len(raw) > 2 * 1024 * 1024:
                raise ValueError("Declaration exceeds 2 MiB")
        finally:
            response.close()
    finally:
        pool.close()
    text = raw.decode("utf-8-sig")
    parse(part, text)  # Validate the source layout and exact identity before publishing the original.
    from hashlib import sha256
    checksum = sha256(raw).hexdigest()
    folder = root / "composition_data" / "raw" / "nexperia"
    if folder.resolve() != folder:
        raise ValueError("Unsafe declaration storage directory")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (checksum + ".html")
    temp = None
    try:
        if not path.is_file():
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
                temp = Path(stream.name)
                stream.write(raw)
            temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return {"path": path.relative_to(root).as_posix(), "sha256": checksum, "retrieved_at": timestamp()}


def parse(part, text):
    parser = DeclarationHTML()
    parser.feed(text)
    flattened = " ".join(" ".join(parser.text).split())
    if not re.search(r"\bChemical content(?: for)?\s+" + re.escape(part) + r"(?![\w-])", flattened, re.I):
        raise ValueError("Exact part identity not found")
    header_index = next((index for index, row in enumerate(parser.rows) if row == HEADER), None)
    if header_index is None:
        raise ValueError("Expected Nexperia material header not found")
    package = next((row[3] for row in parser.rows[:header_index] if len(row) == 6 and row[2] == part), None)
    material_rows = []
    component_mass = None
    for row in parser.rows[header_index + 1:]:
        if len(row) != len(HEADER):
            continue
        if row[2] == f"{part} Total":
            if DECIMAL.fullmatch(row[4]):
                component_mass = float(row[4])
            break
        if row[3] in CAS and DECIMAL.fullmatch(row[4]) and "(" + CAS[row[3]] + ")" in row[2]:
            material_rows.append(row)
    if component_mass is None:
        raise ValueError("Exact product total missing from Nexperia table")
    version = re.search(r"\bReport created on\s+(\d{4}-\d\d-\d\d(?: \d\d:\d\d:\d\d(?: \S+)? )?)", flattened + " ")
    metadata = {"manufacturer": "Nexperia", "exact_part_number": part, "package_type": package,
                "component_mass_mg": component_mass, "declaration_version": version.group(1).strip() if version else None}
    return metadata, material_rows


def claims(spec, receipt, metadata, rows):
    part, url = spec["part"], spec["url"]
    source = {"source_id": identifier("nexperia:" + part), "doi": None, "source_url": url,
              **receipt, "declaration_version": metadata["declaration_version"]}
    identity = {key: value for key, value in metadata.items() if key != "declaration_version"}
    for row in rows:
        excerpt = " | ".join(HEADER) + "\n" + " | ".join(row)
        claim = Claim(CAS[row[3]], None, excerpt, original_value=float(row[4]), original_unit="mg",
                      measurement_basis="metal_mass_per_component", measurement_status="declared",
                      sample_description=part, material_description=" / ".join(row[:2]),
                      component_class=spec.get("component_class"), **identity)
        yield source, claim, {"page": None, "text": excerpt, "table": "Chemical content",
                              "section": "Materials and substances"}

