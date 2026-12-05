from ..schemas import Candidate, Publication, clean
from .base import Provider


class OpenAlex(Provider):
    name = "openalex"
    url = "https://api.openalex.org"
    first = 1

    def __init__(self, transport, policy, environ):
        super().__init__(transport, policy, environ)
        if key := environ.get("OPENALEX_API_KEY"):
            self.headers["Authorization"] = f"Bearer {key}"
        # Bound requests conservatively even when a key is supplied.
        self.policy = policy | {"daily_requests": min(policy["daily_requests"], 80 if key else 8)}

    def page(self, query, token, size):
        data = self.get("/works", {"search": query, "page": token, "per_page": size})
        rows = data["results"]
        return rows, token + 1 if len(rows) == size and token * size < 10000 else None

    def normalize(self, row, query):
        loc = row.get("primary_location") or {}
        abstract = sorted((i, word) for word, positions in (row.get("abstract_inverted_index") or {}).items()
                          for i in positions)
        return Publication(
            clean(row.get("title")) or "", self.name, row.get("id"), query,
            doi=row.get("doi"), authors=[a["author"]["display_name"] for a in row.get("authorships", [])
                                         if (a.get("author") or {}).get("display_name")],
            year=row.get("publication_year"), venue=(loc.get("source") or {}).get("display_name"),
            abstract=" ".join(word for _, word in abstract) or None,
            landing_url=loc.get("landing_page_url"), publication_type=row.get("type"),
            status={True: "retracted", False: "not_flagged"}.get(row.get("is_retracted")),
            candidates=[Candidate(l["pdf_url"], self.name, l.get("license"), l.get("version"), priority=30)
                        for l in row.get("locations", []) if l.get("is_oa") is True and l.get("pdf_url")],
        )

