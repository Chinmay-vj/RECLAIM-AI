"""Bounded source passages with page and table provenance."""

import re

import pymupdf

METAL = re.compile(r"\b(?:copper|gold|silver|Cu|Au|Ag)\b", re.I)
QUANTITY = re.compile(r"\d\s*(?:wt\s*\.?\s*%|%|ppm|m?g\s*/\s*(?:kg|component)|mg\b|g\b)", re.I)
CONTEXT = re.compile(r"component mass|ICP[- ](?:MS|OES)|XRF|material composition|printed circuit|waste PCB", re.I)
HEADING = re.compile(r"(?:\d+(?:\.\d+)*\.?\s+)?(?:materials and methods|experimental|results(?: and discussion)?|discussion|conclusions?|abstract|material composition of PCBs|references|annex\s+\w+)\b", re.I)
TABLE = re.compile(r"\bTable\s+[A-Z]?\d+[a-z]?\b", re.I)
PARSER_VERSION = 2


def extract(path, logger, max_pages=80):
    pages = []
    with pymupdf.open(path) as document:
        if document.needs_pass:
            raise ValueError("PDF requires a password")
        section = None
        for page in document:
            if page.number >= max_pages:
                break
            logger.info("PDF page %d/%d", page.number + 1, min(len(document), max_pages))
            text = page.get_text(sort=False)
            headings = [line.strip() for line in text.splitlines()
                        if len(line.strip()) <= 90 and HEADING.fullmatch(line.strip())]
            if headings:
                section = headings[-1]
            tables = []
            if TABLE.search(text) and METAL.search(text):
                try:
                    labels = [(block[:4], match.group()) for block in page.get_text("blocks")
                              if (match := TABLE.search(block[4]))]
                    for table in page.find_tables().tables:
                        nearby = [(table.bbox[1] - box[3], name) for box, name in labels
                                  if 0 <= table.bbox[1] - box[3] < 90
                                  and box[0] < table.bbox[2] and box[2] > table.bbox[0]]
                        rows = [" | ".join(" ".join((cell or "").split()) for cell in row)
                                for row in table.extract()[:80]]
                        if table.header.names and table.header.external:
                            rows.insert(0, " | ".join(cell or "" for cell in table.header.names))
                        tables.append({"table": min(nearby)[1] if nearby else None, "rows": rows})
                except (ValueError, RuntimeError, TypeError, IndexError):
                    logger.warning("PDF table layout could not be parsed on page %d", page.number + 1)
            pages.append({"page": page.number + 1, "text": text, "headings": headings,
                          "section": section, "tables": tables})
        return {"metadata": document.metadata, "page_count": len(document), "pages": pages}


def passages(parsed, maximum_chars=1300):
    selections = []
    for page in parsed["pages"]:
        for table in page["tables"]:
            if len(table["rows"]) < 2:
                continue
            header, *rows = table["rows"]
            for index, row in enumerate(rows):
                if METAL.search(header + " " + row) and re.search(r"\d", row):
                    text = "\n".join([header, *rows[max(0, index-1):index+2]])[:maximum_chars]
                    selections.append((7 + int(bool(QUANTITY.search(text))), {
                        "page": page["page"], "section": page["section"], "table": table["table"],
                        "text": text, "ambiguous_layout": True}))
        # Select around each quantified span. Flatten wrapped lines to preserve sentence context.
        content = re.split(r"^\s*References\s*$", page["text"], maxsplit=1, flags=re.I | re.M)
        text = " ".join(content[0].split())
        appendix = bool(re.search(r"\bAnnex\s+[IVX]+\b", text, re.I))
        if (page["section"] or "").lower() == "references" and len(content) == 1:
            continue
        for quantity in QUANTITY.finditer(text):
            left = max(0, quantity.start() - maximum_chars // 2)
            right = min(len(text), left + maximum_chars)
            context = text[left:right]
            local = text[max(0, quantity.start()-125):quantity.end()+45]
            if not METAL.search(local):
                continue
            layout = appendix or bool(TABLE.search(local)) or len(re.findall(r"\d+", local)) > 10
            score = 6 + 3 * bool(CONTEXT.search(local)) + 3 * (not layout)
            score += 2 * bool(re.search(r"wt\s*\.?\s*%|ppm|mg\s*/", quantity.group(), re.I))
            score -= 2 * (page["page"] == 1)
            selections.append((score, {"page": page["page"], "section": page["section"], "table": None,
                                        "text": context, "ambiguous_layout": layout}))
    result = []
    for _, item in sorted(selections, key=lambda entry: (-entry[0], entry[1]["page"])):
        text = item["text"]
        middle = text[len(text)//4:len(text)*3//4]
        if middle and any(old["page"] == item["page"] and middle in old["text"] for old in result):
            continue
        result.append(item)
    return result

