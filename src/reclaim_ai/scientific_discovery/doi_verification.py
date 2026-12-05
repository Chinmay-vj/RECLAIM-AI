"""Conservative identity matching and registry metadata comparison."""

from dataclasses import asdict
from difflib import SequenceMatcher
import re
import unicodedata
from urllib.parse import unquote

from .providers.base import RequestFailure
from .schemas import identifier


def normalize_doi(value):
    if not value:
        return None
    value = unquote(value.strip())
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value, flags=re.I).lower()
    return value if re.fullmatch(r"10\.\d{4,9}/[^\s<>\x00-\x1f]+", value) else None


def normalized(value):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold()))


def compatible_identity(left, right):
    return (normalized(left.title) == normalized(right.title)
            and len(normalized(left.title).split()) >= 4
            and left.year is not None and left.year == right.year
            and bool(left.authors and right.authors)
            and normalized(left.authors[0]) == normalized(right.authors[0])
            and (not left.venue or not right.venue or normalized(left.venue) == normalized(right.venue))
            and (not left.publication_type or not right.publication_type
                 or normalized(left.publication_type) == normalized(right.publication_type)))


def contradictory(left, right):
    title_left, title_right = normalized(left.title), normalized(right.title)
    return bool((title_left and title_right and SequenceMatcher(None, title_left, title_right).ratio() < .9)
                or (left.year and right.year and abs(left.year - right.year) > 1))


def deduplicate(records):
    groups, by_title, missing = {}, {}, []
    for item in sorted(records, key=lambda p: (p.provider, p.provider_id or "", p.title, p.query)):
        raw = item.doi
        item.doi = normalize_doi(raw)
        source = asdict(item)
        source["doi_as_reported"] = raw
        source.pop("provenance")
        item.provenance = [source]
        if item.doi:
            groups.setdefault("doi:" + item.doi, []).append(item)
            by_title.setdefault(normalized(item.title), set()).add(item.doi)
        else:
            if raw:
                item.metadata_verification = "rejected"
            missing.append(item)
    for item in missing:
        possible = by_title.get(normalized(item.title), set())
        doi = next(iter(possible)) if len(possible) == 1 else None
        target = "doi:" + doi if doi else None
        if target and any(compatible_identity(item, p) for p in groups[target]):
            groups[target].append(item)
        else:
            identity = (f"{item.provider}:{item.provider_id}" if item.provider_id else
                        f"{item.provider}:{normalized(item.title)}:{item.year}:{item.authors}:{item.venue}")
            if not possible and compatible_identity(item, item):
                # Exact title, year and lead author with compatible venue/type.
                for key, group in groups.items():
                    if key.startswith("source:") and all(compatible_identity(item, p) for p in group):
                        identity = key.removeprefix("source:")
                        break
            groups.setdefault("source:" + identity, []).append(item)
    result = []
    for key, items in sorted(groups.items()):
        primary = items[0]
        if any(contradictory(left, right) for i, left in enumerate(items) for right in items[i + 1:]):
            primary.metadata_verification = "conflicting_metadata"
        primary.provenance = [source for item in items for source in item.provenance]
        primary.candidates = list(dict.fromkeys(c for item in items for c in item.candidates))
        for field in ("authors", "year", "venue", "abstract", "landing_url", "publication_type", "status", "license"):
            setattr(primary, field, next((getattr(item, field) for item in items if getattr(item, field)),
                                        getattr(primary, field)))
        if any((source["status"] or "").lower() == "retracted" for source in primary.provenance):
            primary.status = "retracted"
        primary.publication_id = identifier(key)
        result.append(primary)
    return result


def verify(publication, registry, logger):
    if not publication.doi or registry is None:
        return
    try:
        reference = registry.lookup(publication.doi)
    except (RequestFailure, KeyError, TypeError, ValueError) as exc:
        logger.warning("Crossref DOI lookup failed: %s", exc)
        return
    if reference is None:
        return
    publication.provenance.append({"role": "doi_registry", **asdict(reference)})
    if (publication.metadata_verification == "conflicting_metadata"
            or normalize_doi(reference.doi) != publication.doi or contradictory(publication, reference)):
        publication.metadata_verification = "conflicting_metadata"
    elif (normalized(publication.title) == normalized(reference.title)
          and publication.year is not None and reference.year == publication.year):
        publication.metadata_verification = "verified"
    else:
        publication.metadata_verification = "partially_verified"
    if publication.metadata_verification in {"verified", "partially_verified"}:
        publication.candidates.extend(reference.candidates)

