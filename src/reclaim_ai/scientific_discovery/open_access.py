"""Resolve explicitly free direct locations in priority order."""

from urllib.parse import urlsplit

from .providers.base import RequestFailure


def resolve(publication, unpaywall, logger):
    candidates = list(publication.candidates)
    if unpaywall is not None and publication.doi and publication.metadata_verification != "conflicting_metadata":
        try:
            candidates.extend(unpaywall.lookup(publication.doi))
        except (RequestFailure, KeyError, TypeError, ValueError) as exc:
            logger.warning("Unpaywall lookup failed: %s", exc)
    result = {}
    for candidate in sorted(candidates, key=lambda c: (c.priority, c.provider, c.url)):
        try:
            parsed = urlsplit(candidate.url)
            if parsed.scheme in {"https", "http"} and parsed.hostname:
                result.setdefault((candidate.kind, candidate.url), candidate)
        except ValueError:
            continue
    return list(result.values())

