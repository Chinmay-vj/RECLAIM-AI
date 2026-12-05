"""Use the shared open-access downloader for explicitly listed public reports."""

import json

from reclaim_ai.scientific_discovery.cache import Cache
from reclaim_ai.scientific_discovery.downloader import Downloader, DownloadError
from reclaim_ai.scientific_discovery.inventory import atomic_write
from reclaim_ai.scientific_discovery.providers.base import Transport
from reclaim_ai.scientific_discovery.schemas import Candidate


def fetch(root, cache_path, sources, logger):
    receipt_path = root / "metadata/recovery_reference_documents.json"
    receipts = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
    with Cache(cache_path, 1, 30*86400) as cache:
        transport = Transport(cache, logger, {"timeout": 15}, False)
        downloader = Downloader(root, cache, transport, 5*1024**2, 15*1024**2)
        try:
            with cache.download_lock():
                for source, url in sorted(sources.items()):
                    logger.info("Reference report %s", source)
                    candidate = Candidate(url, "official_public_report")
                    try:
                        receipts[source] = downloader.known(candidate) or downloader.download(
                            candidate, "recycling_research")
                    except DownloadError as exc:
                        logger.warning("Reference unavailable %s: %s", source, exc)
        finally:
            downloader.close()
            transport.session.close()
        logger.info("Reference cache %s; HTTP requests %s; transferred bytes %d",
                    dict(cache.stats), dict(transport.calls), downloader.bytes)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(receipt_path, lambda out: json.dump(receipts, out, sort_keys=True, indent=2))
    return receipts

