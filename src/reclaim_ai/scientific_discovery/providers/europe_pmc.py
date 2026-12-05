from ..schemas import Candidate, Publication, clean
from .base import Provider


class EuropePMC(Provider):
    name = "europe_pmc"
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest"
    first = "*"

    def page(self, query, token, size):
        data = self.get("/search", {"query": query, "format": "json", "resultType": "core",
                                    "cursorMark": token, "pageSize": size})
        return data["resultList"]["result"], data.get("nextCursorMark")

    def normalize(self, row, query):
        links = (row.get("fullTextUrlList") or {}).get("fullTextUrl", [])
        license_name = row.get("license")
        openly_archived = row.get("isOpenAccess") == "Y"
        candidates = [Candidate(link["url"], self.name, license_name, priority=20)
                      for link in links if link.get("url") and link.get("documentStyle", "").lower() == "pdf"
                      and (link.get("availabilityCode") == "OA"
                           or (openly_archived and link.get("availabilityCode") == "F"))]
        pmcid = row.get("pmcid")
        if pmcid and openly_archived and row.get("hasSuppl") == "Y":
            candidates.append(Candidate(f"{self.url}/{pmcid}/supplementaryFiles",
                                        self.name, kind="supplement", priority=60))
        return Publication(
            clean(row.get("title")) or "", self.name, f'{row["source"]}:{row["id"]}' if row.get("id") else None,
            query, doi=row.get("doi"), authors=[a["fullName"] for a in (row.get("authorList") or {}).get("author", [])
                                               if a.get("fullName")],
            year=int(row["pubYear"]) if str(row.get("pubYear")).isdigit() else None,
            venue=((row.get("journalInfo") or {}).get("journal") or {}).get("title") or row.get("journalTitle"),
            abstract=clean(row.get("abstractText")),
            landing_url=f"https://europepmc.org/articles/{pmcid}" if pmcid else None,
            publication_type=", ".join((row.get("pubTypeList") or {}).get("pubType", [])) or None,
            status=", ".join(sorted({item["type"] for item in
                                    (row.get("commentCorrectionList") or {}).get("commentCorrection", [])
                                    if item.get("type")})) or None,
            license=license_name, candidates=candidates,
        )

