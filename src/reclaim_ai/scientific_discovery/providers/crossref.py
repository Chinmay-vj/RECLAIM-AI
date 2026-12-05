from datetime import datetime, timezone
from urllib.parse import quote, urlsplit

from ..schemas import Candidate, Publication, clean
from .base import Provider


class Crossref(Provider):
    name = "crossref"
    url = "https://api.crossref.org"
    first = 0

    def __init__(self, transport, policy, environ):
        super().__init__(transport, policy, environ)
        if email := environ.get("SCIENTIFIC_CONTACT_EMAIL"):
            self.auth["mailto"] = email

    def page(self, query, token, size):
        data = self.get("/works", {"query.bibliographic": query, "rows": size, "offset": token})["message"]
        rows = data["items"]
        return rows, token + size if token + size < min(10000, data["total-results"]) else None

    def lookup(self, doi):
        data = self.get("/works/" + quote(doi, safe="/"))
        if data.get("_not_found"):
            return None
        publication = self.normalize(data["message"], "")
        if self.transport.cache.saved_at:
            publication.discovered_at = self.transport.cache.saved_at
        return publication

    def normalize(self, row, query):
        date = next((row.get(key) for key in ("published", "issued", "published-print", "published-online")
                     if row.get(key)), {})
        updates = row.get("update-to") or []
        license_urls = [item["URL"] for item in row.get("license", []) if item.get("URL")]
        candidates = []
        for link in row.get("link", []):
            version = link.get("content-version")
            if (not version or link.get("content-type") != "application/pdf"
                    or link.get("intended-application") != "text-mining" or not link.get("URL")):
                continue
            for license_entry in row.get("license", []):
                url = license_entry.get("URL") or ""
                parsed = urlsplit(url)
                starts = license_entry.get("start", {}).get("timestamp")
                if (license_entry.get("content-version") == version
                        and parsed.hostname == "creativecommons.org"
                        and parsed.path.startswith(("/licenses/by", "/publicdomain/zero/"))
                        and isinstance(starts, (int, float))
                        and starts <= datetime.now(timezone.utc).timestamp() * 1000):
                    candidates.append(Candidate(link["URL"], self.name, url, version, priority=55))
        return Publication(
            clean((row.get("title") or [""])[0]) or "", self.name, row.get("DOI"), query,
            doi=row.get("DOI"),
            authors=[name for author in row.get("author", [])
                     if (name := author.get("name") or " ".join(filter(None, (author.get("given"), author.get("family")))))],
            year=(date.get("date-parts") or [[]])[0][0] if (date.get("date-parts") or [[]])[0] else None,
            venue=(row.get("container-title") or [None])[0],
            abstract=clean(row.get("abstract")), landing_url=row.get("URL"), publication_type=row.get("type"),
            status=next(("notice:" + update["type"] for update in updates if update.get("type")), None),
            license=license_urls[0] if len(set(license_urls)) == 1 else None,
            candidates=candidates,
        )

