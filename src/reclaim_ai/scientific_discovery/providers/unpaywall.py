from urllib.parse import quote

from ..schemas import Candidate
from .base import Provider


class Unpaywall(Provider):
    name = "unpaywall"
    url = "https://api.unpaywall.org"

    def __init__(self, transport, policy, environ):
        super().__init__(transport, policy, environ)
        if email := environ.get("SCIENTIFIC_CONTACT_EMAIL"):
            self.auth["email"] = email
        else:
            self.missing = "SCIENTIFIC_CONTACT_EMAIL"

    def lookup(self, doi):
        data = self.get("/v2/" + quote(doi, safe="/"))
        best = data.get("best_oa_location") or {}
        locations = data.get("oa_locations") or []
        return [Candidate(loc["url_for_pdf"], self.name, loc.get("license"), loc.get("version"), priority=priority)
                for loc, priority in [(best, 10), *((loc, 15) for loc in locations)] if loc.get("url_for_pdf")]

