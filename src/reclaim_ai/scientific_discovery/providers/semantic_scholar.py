from ..schemas import Candidate, Publication, clean
from .base import Provider


class SemanticScholar(Provider):
    name = "semantic_scholar"
    url = "https://api.semanticscholar.org"
    first = 0
    fields = "paperId,externalIds,title,authors,year,venue,abstract,url,publicationTypes,openAccessPdf"

    def __init__(self, transport, policy, environ):
        super().__init__(transport, policy, environ)
        if key := environ.get("SEMANTIC_SCHOLAR_API_KEY"):
            self.headers["x-api-key"] = key

    def page(self, query, token, size):
        data = self.get("/graph/v1/paper/search", {"query": query, "offset": token,
                                                   "limit": size, "fields": self.fields})
        return data.get("data", []) if data.get("total") == 0 else data["data"], data.get("next")

    def normalize(self, row, query):
        oa = row.get("openAccessPdf") or {}
        return Publication(
            clean(row.get("title")) or "", self.name, row.get("paperId"), query,
            doi=(row.get("externalIds") or {}).get("DOI"),
            authors=[a["name"] for a in row.get("authors") or [] if a.get("name")],
            year=row.get("year"), venue=row.get("venue") or None, abstract=clean(row.get("abstract")),
            landing_url=row.get("url"), publication_type=", ".join(row.get("publicationTypes") or []) or None,
            candidates=[Candidate(oa["url"], self.name, oa.get("license"), priority=40)] if oa.get("url") else [],
        )

