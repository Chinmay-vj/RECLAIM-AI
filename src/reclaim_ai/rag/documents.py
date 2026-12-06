"""Page-aware and section-aware local document parsing and scientific chunking."""

import csv
import json
from pathlib import Path
import re

from .common import key
from reclaim_ai.scientific_evidence.pdf import HEADING

PARSER_VERSION = "scientific-document-v1"
CAPTION = re.compile(r"^\s*(?:Table|Figure|Fig\.)\s+[A-Z]?\d+[a-z]?\b", re.I)
ATOMS = re.compile(r"(?:[<>≤≥~]?\d[\d.,]*\s+(?:mg/kg|g/kg|mg/g|kg/t|g/t|mg/component|g/component|wt%|ppm|kWh|MPa|°C|%)(?!\w)|\S+)")
SHORT_HEADING = re.compile(r"^\d+(?:\.\d+)*\.?\s+[A-Z][^.;]{3,85}$")


def block(text, section, page=None, kind="text", headers=None, rows=None):
    return {"text": text.strip(), "section": section, "page": page, "kind": kind,
            "headers": headers or [], "rows": rows or []}


def prose(text, section, page=None):
    output, paragraph = [], []
    for line in text.splitlines() + [""]:
        clean = " ".join(line.split())
        if not clean or (HEADING.fullmatch(clean) or SHORT_HEADING.fullmatch(clean)
                         or clean.startswith("#") or CAPTION.match(clean)):
            if paragraph:
                output.append(block(" ".join(paragraph), section, page))
                paragraph = []
            if HEADING.fullmatch(clean) or SHORT_HEADING.fullmatch(clean) or clean.startswith("#"):
                section = clean.lstrip("# ").strip()
            elif CAPTION.match(clean):
                output.append(block(clean, section, page, "caption"))
        else:
            paragraph.append(clean)
    return output, section


def pdf_blocks(path, max_pages):
    import pymupdf

    output, flags, section = [], [], "Document"
    with pymupdf.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError("Password-protected PDF")
        page_count = len(pdf)
        if page_count > max_pages:
            flags.append("page_limit")
        for page in pdf[:max_pages]:
            number = page.number + 1
            text = page.get_text(sort=True)
            if len(text.strip()) < 50:
                flags.append(f"page_{number}_sparse_or_scanned")
            table_boxes = []
            tables = []
            if re.search(r"\bTable\s+\d", text, re.I):
                try:
                    for entry in page.find_tables().tables:
                        rows = entry.extract()
                        heads = entry.header.names
                        if len(rows) < 2:
                            continue
                        nearest = [(entry.bbox[1]-item[3], " ".join(item[4].split()))
                                   for item in page.get_text("blocks")
                                   if 0 <= entry.bbox[1]-item[3] < 120 and CAPTION.match(item[4])]
                        label = min(nearest)[1] if nearest else "Table detected; caption needs review"
                        table_boxes.append(pymupdf.Rect(entry.bbox))
                        headers = [heads] if heads else []
                        # Preserve the first row even when it contains units or grouped header labels.
                        if not entry.header.external and rows[0] != heads:
                            headers.append(rows[0])
                        if not headers:
                            headers = [rows[0]]
                        tables.append((label, headers, rows[1:] if not entry.header.external else rows))
                    if not tables:
                        flags.append(f"page_{number}_table_layout_unresolved")
                except (ValueError, RuntimeError, IndexError, TypeError):
                    flags.append(f"page_{number}_table_extraction_failed")
            for item in page.get_text("blocks", sort=True):
                if len(item) > 6 and item[6] != 0:
                    continue
                rect = pymupdf.Rect(item[:4])
                if any((rect & table).get_area() > rect.get_area() * .7 for table in table_boxes):
                    continue
                segments, section = prose(item[4], section, number)
                output.extend(segments)
            for label, headers, rows in tables:
                output.append(block(label, section, number, "table", headers, rows))
    return output, page_count, flags


def load_document(path, *, max_pages=45, max_bytes=16777216):
    path = Path(path)
    if path.stat().st_size > max_bytes:
        raise ValueError("Document exceeds the ingestion byte budget")
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        blocks, page_count, flags = pdf_blocks(path, max_pages)
    else:
        text = path.read_text(encoding="utf-8-sig")
        page_count, flags = None, []
        if suffix == ".csv":
            rows = list(csv.reader(text.splitlines()))
            blocks = [block(path.name, "CSV", kind="table", headers=rows[:1], rows=rows[1:])] if rows else []
        elif suffix == ".json":
            data = json.loads(text)
            if isinstance(data, list) and data and all(isinstance(row, dict) for row in data):
                headers = list(dict.fromkeys(name for row in data for name in row))
                blocks = [block(path.name, "Structured JSON", kind="table", headers=[headers],
                                rows=[[row.get(name) for name in headers] for row in data])]
            else:
                blocks = [block(json.dumps(data, ensure_ascii=True), "Structured JSON")]
        elif suffix in {".html", ".htm"}:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(text, "html.parser")
            for item in soup(["script", "style", "nav", "footer"]):
                item.decompose()
            scope = soup.find("article") or soup
            blocks, section = [], "Document"
            for item in scope.find_all(["h1", "h2", "h3", "h4", "p", "table", "figcaption"]):
                if item.name.startswith("h"):
                    section = item.get_text(" ", strip=True)
                elif item.name == "table":
                    rows, headers = [], []
                    for tr in item.find_all("tr"):
                        values = [td.get_text(" ", strip=True) for td in tr.find_all(["th", "td"])]
                        if not values:
                            continue
                        (headers if tr.find("th") and not tr.find("td") else rows).append(values)
                    if not headers and rows:
                        headers = [rows.pop(0)]
                    caption = item.caption.get_text(" ", strip=True) if item.caption else "HTML table"
                    blocks.append(block(caption, section, kind="table", headers=headers, rows=rows))
                elif not item.find_parent("table"):
                    blocks.append(block(item.get_text(" ", strip=True), section, kind="caption" if item.name == "figcaption" else "text"))
        elif suffix in {".txt", ".md", ".markdown"}:
            blocks, _ = prose(text, "Document")
        else:
            raise ValueError(f"Unsupported scientific document format: {suffix}")
    return {"parser_version": PARSER_VERSION, "page_count": page_count, "blocks": blocks,
            "quality_flags": flags or ([] if blocks else ["no_extractable_content"])}


def table_segments(item):
    def render(row):
        def cell(value):
            if value is None:
                return ""
            return str(value).replace("\n", " ") if not isinstance(value, (dict, list)) else json.dumps(value, ensure_ascii=True)
        return " | ".join(cell(value) for value in row)
    header = "\n".join(render(row) for row in item["headers"])
    for i, row in enumerate(item["rows"], 1):
        yield f"{item['text']}\nHeaders and units: {header}\nRow {i}: {render(row)}"


def chunks(document, source, length, settings, related=()):
    target, maximum, overlap = (settings[k] for k in ("target_tokens", "max_tokens", "overlap_tokens"))
    if not 0 <= overlap < target <= maximum:
        raise ValueError("Invalid chunk tokenizer budget")
    output, seen, skipped = [], set(), []
    configuration = key(settings)

    def emit(text, section, page, refs=(), kind="prose"):
        if not text.strip():
            return
        tokens = length(text)
        if tokens > maximum:
            skipped.append({"section": section, "page": page, "kind": kind, "reason": "atomic_text_exceeds_token_limit"})
            return
        content = key(text)
        signature = (page, section, content)
        if signature in seen:
            return
        seen.add(signature)
        output.append({
            "chunk_id": "chunk-" + key([document["document_id"], page, section, content, configuration]),
            "document_id": document["document_id"], "source_id": source["source_id"], "source_page": page,
            "section_path": section, "chunk_text": text, "token_count": tokens, "content_fingerprint": content,
            "chunking_version": settings["version"], "chunking_config_sha256": configuration,
            "related_evidence_ids": list(refs), "source_access_status": source["access_status"], "kind": kind,
        })

    grouped = {}
    for item in document["parsed"]["blocks"]:
        section, page = item["section"], item["page"]
        if item["kind"] == "table":
            for segment in table_segments(item):
                emit(segment, section, page, kind="scientific_table_row")
        elif item["text"]:
            grouped.setdefault((section, page), []).append(item["text"])

    for (section, page), texts in grouped.items():
        # Prose may wrap across native PDF blocks, but never across pages or sections.
        segments = []
        for paragraph in texts:
            if length(paragraph) <= target:
                segments.append(paragraph)
                continue
            prefix = []
            for atom in ATOMS.findall(paragraph):
                if prefix and length(" ".join([*prefix, atom])) > target:
                    segments.append(" ".join(prefix))
                    prefix = []
                prefix.append(atom)
            if prefix:
                segments.append(" ".join(prefix))
        window, contextual = [], 0
        for segment in segments:
            if window and length("\n\n".join([*window, segment])) > target:
                if contextual < len(window):
                    emit("\n\n".join(window), section, page)
                tail = []
                for prior in reversed(window):
                    if length("\n\n".join([prior, *tail])) > overlap:
                        break
                    tail.insert(0, prior)
                window = tail if length("\n\n".join([*tail, segment])) <= maximum else []
                contextual = len(window)
            window.append(segment)
        if contextual < len(window):
            emit("\n\n".join(window), section, page)

    for evidence in related:
        if evidence["source_fingerprint"] != document["content_fingerprint"]:
            continue
        text = evidence_text(evidence, source)
        emit(text, evidence["source_section"] or "Structured evidence", evidence["source_page"],
             [evidence["evidence_id"]], "structured_evidence")
    return output, skipped


def evidence_text(row, source):
    fields = {"source": source.get("title") or source["source_key"], "category": row["evidence_category"],
              "material": row["material"], "metric": row["metric"], "value": row["measured_value"],
              "unit": row["original_unit"], "basis": row["measurement_basis"], "denominator": row["denominator"],
              "method": row["measurement_method"], "sample and conditions": row["experimental_conditions"],
              "uncertainty type": row["uncertainty_type"], "uncertainty value": row["uncertainty_value"],
              "verification": row["verification_status"], "source table": row["source_table"]}
    return "\n".join(f"{name}: {value}" for name, value in fields.items() if value is not None)
