from collections import Counter

from .providers.base import RequestFailure


def discover(providers, queries, limits, logger):
    records, outcomes = [], {}
    for name, provider in providers.items():
        if name == "unpaywall":
            continue
        counts = Counter()
        for index, query in enumerate(queries, 1):
            previous = len(records)
            logger.info("%s search %d/%d %s", name, index, len(queries), query)
            try:
                records.extend(provider.search(query, limits["max_results_per_provider"],
                                               limits["max_pages"], limits["page_size"]))
                counts["completed"] += 1
            except (RequestFailure, KeyError, TypeError, ValueError, AttributeError) as exc:
                counts["failed"] += 1
                logger.warning("%s search failed (%s)", name,
                               str(exc) if isinstance(exc, RequestFailure) else type(exc).__name__)
            found = len(records) - previous
            counts["publications"] += found
            logger.info("%s discovered %d publications on this query", name, found)
        outcomes[name] = dict(counts)
    return records, outcomes

