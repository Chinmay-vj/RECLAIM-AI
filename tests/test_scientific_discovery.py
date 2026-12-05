import io
import json
import logging
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import requests

from scripts.discover_scientific_sources import parser
from reclaim_ai.config import load_config
from reclaim_ai.scientific_discovery.cache import Cache
from reclaim_ai.scientific_discovery.config import read_settings
from reclaim_ai.scientific_discovery.deepseek_client import DeepSeekClient
from reclaim_ai.scientific_discovery.doi_verification import deduplicate, normalize_doi, verify
from reclaim_ai.scientific_discovery.downloader import DownloadError, Downloader, file_hash, public_target, validate_file
from reclaim_ai.scientific_discovery.inventory import write_inventory
from reclaim_ai.scientific_discovery.open_access import resolve
from reclaim_ai.scientific_discovery.pipeline import run
from reclaim_ai.scientific_discovery.providers import ADAPTERS
from reclaim_ai.scientific_discovery.providers.base import RequestFailure, Transport
from reclaim_ai.scientific_discovery.query_generator import generate_queries, validate_queries
from reclaim_ai.scientific_discovery.schemas import Candidate, Publication

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/scientific_discovery.yaml"
DOI = "10.12345/fixture"
TITLE = "Measured copper composition in waste circuit boards"


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.log = Mock()
        self.cache_path = self.root / "test.sqlite3"

    def publication(self, name, doi=None, title=TITLE, year=2000):
        return Publication(title, name, name, "fixture query", doi=doi, year=year,
                           authors=["Fixture Author"], discovered_at="test")

    def test_doi_normalization(self):
        self.assertEqual(normalize_doi("https://doi.org/10.12345%2FFixture"), DOI)
        self.assertIsNone(normalize_doi("10.12/no"))
        self.assertIsNone(normalize_doi("10.12345/white space"))

    def test_deduplication_and_missing_doi(self):
        items = [self.publication("a", DOI), self.publication("b", DOI.upper()), self.publication("c")]
        merged, = deduplicate(items)
        self.assertEqual(len(merged.provenance), 3)
        self.assertEqual(merged.doi, DOI)
        missing, = deduplicate([self.publication("d")])
        self.assertIsNone(missing.doi)
        self.assertEqual(missing.metadata_verification, "unresolved")

    def test_ambiguous_title(self):
        items = [self.publication("a", DOI), self.publication("b", DOI + "2"), self.publication("c")]
        self.assertEqual(len(deduplicate(items)), 3)

    def test_conflicting_metadata(self):
        row, = deduplicate([self.publication("a", DOI), self.publication("b", DOI, year=2010)])
        verify(row, Mock(lookup=Mock(return_value=self.publication("registry", DOI))), self.log)
        self.assertEqual(row.metadata_verification, "conflicting_metadata")
        exact, = deduplicate([self.publication("a", DOI)])
        verify(exact, Mock(lookup=Mock(return_value=self.publication("registry", DOI))), self.log)
        self.assertEqual(exact.metadata_verification, "verified")

    def test_normalization(self):
        fixtures = {
            "openalex": {"title": TITLE, "doi": DOI, "id": "fixture", "publication_year": 2000,
                         "abstract_inverted_index": {"mass": [1], "component": [0]}},
            "crossref": {"title": [TITLE], "DOI": DOI, "published": {"date-parts": [[2000]]}},
            "semantic_scholar": {"title": TITLE, "year": 2000, "externalIds": {"DOI": DOI}},
            "europe_pmc": {"title": TITLE, "pubYear": "2000", "doi": DOI},
        }
        for name, row in fixtures.items():
            with self.subTest(provider=name):
                adapter = ADAPTERS[name](Mock(), {"daily_requests": 80}, {})
                publication = adapter.normalize(row, "fixture query")
                self.assertEqual((publication.title, publication.year, publication.doi), (TITLE, 2000, DOI))
                self.assertIsNone(publication.venue)
                if name == "openalex":
                    self.assertEqual(publication.abstract, "component mass")

    def test_credentials_retry_and_timeout(self):
        with Cache(self.cache_path, 1, 100) as cache:
            transport = Transport(cache, self.log, {"timeout": 1, "retries": 2, "max_retry_wait": 5}, False)
            self.addCleanup(transport.session.close)
            unpaywall = ADAPTERS["unpaywall"](transport, {}, {})
            with self.assertRaisesRegex(RequestFailure, "SCIENTIFIC_CONTACT_EMAIL"):
                unpaywall.lookup(DOI)
            limited = Mock(status_code=429, headers={"Retry-After": "4"})
            success = Mock(status_code=200, json=Mock(return_value={"success": True}))
            first = Mock()
            first.__enter__ = Mock(return_value=limited)
            first.__exit__ = Mock(return_value=False)
            last = Mock()
            last.__enter__ = Mock(return_value=success)
            last.__exit__ = Mock(return_value=False)
            with patch.object(transport.session, "request", side_effect=[first, requests.Timeout(), last]), \
                    patch("time.sleep") as sleep:
                self.assertEqual(transport.request("test", "https://example.org"), {"success": True})
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [4, 2])

    def test_cache_reuse_refresh_and_version(self):
        with Cache(self.cache_path, 1, 100) as cache:
            self.assertIsNone(cache.get("provider", {"q": "test"}))
            cache.put("provider", {"q": "test"}, [42])
        with Cache(self.cache_path, 1, 100) as cache:
            self.assertEqual(cache.get("provider", {"q": "test"}), [42])
        with Cache(self.cache_path, 1, -1) as cache:
            self.assertIsNone(cache.get("provider", {"q": "test"}))
            self.assertEqual(cache.stats["expired"], 1)
        with Cache(self.cache_path, 1, 100, refresh=True) as cache:
            self.assertIsNone(cache.get("provider", {"q": "test"}))
        with Cache(self.cache_path, 2, 100) as cache:
            self.assertIsNone(cache.get("provider", {"q": "test"}))

    def test_deepseek_invalid_responses_and_deterministic_fallback(self):
        settings = read_settings(load_config(), CONFIG, parser().parse_args(["--smoke-test"]))
        cases = [
            ({"done": True, "done_reason": "stop", "message": {"content": "", "thinking": "reasoning"}}, "empty"),
            ({"done": True, "done_reason": "length", "message": {"content": "{"}}, "truncated"),
            ({"done": True, "done_reason": "stop", "message": {"content": "{}"}}, "invalid structured"),
        ]
        for data, expected in cases:
            client = DeepSeekClient(Mock(), settings["ollama"])
            client.transport.request.side_effect = [{"models": [{"name": client.model}]}, data]
            with self.subTest(expected=expected), self.assertRaisesRegex(RequestFailure, expected):
                client.generate("prompt", lambda text: validate_queries(text, 3))
        with Cache(self.cache_path, 1, 100) as cache:
            client.transport.offline = False
            client.transport.request.side_effect = RequestFailure("unavailable")
            self.assertEqual(generate_queries(client, cache, 3, False), generate_queries(client, cache, 3, True))

    def test_open_access_priority(self):
        paper = self.publication("a", DOI)
        paper.candidates = [Candidate("https://example.org/paper", "openalex")]
        preferred = Candidate("https://example.org/paper", "unpaywall", priority=10)
        lookup = Mock(lookup=Mock(return_value=[preferred, Candidate("file:///fixture", "test")]))
        self.assertEqual(resolve(paper, lookup, self.log), [preferred])

    def test_valid_deepseek_response_is_reused(self):
        settings = read_settings(load_config(), CONFIG, parser().parse_args(["--smoke-test"]))
        client = DeepSeekClient(Mock(), settings["ollama"])
        client.transport.offline = False
        client.transport.avoided = {"ollama": 0}
        content = json.dumps({"queries": [TITLE]})
        client.transport.request.side_effect = [
            {"models": [{"name": client.model}]},
            {"done": True, "done_reason": "stop", "message": {"content": content, "thinking": "ignored"}},
        ]
        with Cache(self.cache_path, 1, 100) as cache:
            self.assertEqual(generate_queries(client, cache, 1, False), ([TITLE], "deepseek"))
            self.assertEqual(generate_queries(client, cache, 1, False), ([TITLE], "deepseek_cache"))
        self.assertEqual(client.transport.request.call_count, 2)
        self.assertEqual(client.transport.request.call_args.kwargs["payload"]["keep_alive"], 0)

    def test_unsafe_urls(self):
        for url in ("file:///test", "http://127.0.0.1/", "http://[::1]/", "http://10.0.0.1/",
                    "https://user:password@example.org/"):
            with self.subTest(url=url), self.assertRaises(DownloadError):
                public_target(url)
        with patch("socket.getaddrinfo", return_value=[(None, None, None, None, ("192.168.1.1", 443))]):
            with self.assertRaises(DownloadError):
                public_target("https://example.org/")

    def test_invalid_pdf_and_html(self):
        path = self.root / "test.pdf"
        for body in (b"<html>error</html>", b"%PDF-1.7\ncorrupt"):
            with self.subTest(body=body), self.assertRaises(DownloadError):
                path.write_bytes(body)
                validate_file(path, "application/pdf", "paper")

    def test_redirect_is_checked_before_network_connection(self):
        transport = Mock(offline=False, settings={"timeout": 1}, calls={"downloads": 0})
        downloader = Downloader(self.root, Mock(), transport, 1024, 4096)
        response = Mock(status=302, headers={"Location": "http://127.0.0.1/private"})
        public_address = (None, None, None, None, ("93.184.216.34", 443))
        private_address = (None, None, None, None, ("127.0.0.1", 80))
        with patch("socket.getaddrinfo", side_effect=[[public_address], [private_address]]), \
                patch("urllib3.HTTPSConnectionPool") as pool:
            pool.return_value.urlopen.return_value = response
            with self.assertRaisesRegex(DownloadError, "non-public download address"):
                downloader.download(Candidate("https://example.org/paper", "fixture"), "pcb_composition")
            self.assertEqual(pool.call_args.args[0], "93.184.216.34")
        self.assertEqual(transport.calls["downloads"], 1)

    def test_save_hash_reuse_and_recovery(self):
        from pypdf import PdfWriter
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        fixture = io.BytesIO()
        writer.write(fixture)
        body = fixture.getvalue()
        with Cache(self.cache_path, 1, 100) as cache:
            transport = Mock()
            transport.avoided = {"downloads": 0}
            downloader = Downloader(self.root, cache, transport, 1024, 4096)
            directory = downloader.directory("pcb_composition")
            directory.mkdir(parents=True)
            interrupted = directory / "reclaim-stale.part"
            interrupted.write_bytes(b"partial")
            with cache.download_lock():
                downloader.recover()
                self.assertFalse(interrupted.exists())
                candidate = Candidate("https://example.org/document", "fixture")
                response = Mock(headers={"Content-Type": "application/pdf", "Content-Length": str(len(body))})
                response.read = lambda count, **kwargs: fixture.read(count)
                fixture.seek(0)
                saved = downloader.save(response, candidate, directory, candidate.url, 1024)
                self.assertEqual(saved["sha256"], file_hash(self.root / saved["path"]))
                self.assertEqual(downloader.known(candidate), saved)
                self.assertEqual(transport.avoided["downloads"], 1)
                with self.assertRaisesRegex(DownloadError, "download limit"):
                    downloader.save(response, candidate, directory, candidate.url, 1)
                (self.root / saved["path"]).write_bytes(b"tampered")
                self.assertIsNone(downloader.known(candidate))

    def test_deterministic_inventory(self):
        pubs = deduplicate([self.publication("a", DOI), self.publication("b", DOI + "2")])
        write_inventory(self.root, pubs, [])
        before = {path.name: path.read_bytes() for path in self.root.iterdir()}
        write_inventory(self.root, list(reversed(pubs)), [])
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.root.iterdir()})

    def test_offline_execution_preserves_dataset_and_flushes(self):
        dataset = self.root / "datasets/annotations/example.txt"
        dataset.parent.mkdir(parents=True)
        dataset.write_text("fixture", encoding="utf-8")
        args = parser().parse_args(["--offline", "--smoke-test", "--skip-llm"])
        settings = read_settings(load_config(), CONFIG, args)
        settings.update(knowledge_base=self.root / "knowledge_base", cache_path=self.cache_path)
        stream = Mock(wraps=io.StringIO())
        handler = logging.StreamHandler(stream)
        logger = logging.Logger("scientific-test", logging.INFO)
        logger.addHandler(handler)
        with patch.object(requests.Session, "request", side_effect=AssertionError("offline network")), \
                patch.object(socket, "getaddrinfo", side_effect=AssertionError("offline DNS")):
            result = run(settings, args, logger, environ={})
        self.assertEqual(result["network_requests"], {})
        self.assertGreater(stream.flush.call_count, 5)
        written = "".join(call.args[0] for call in stream.write.call_args_list)
        self.assertIn("Stage started", written)
        self.assertIn("Stage completed", written)
        self.assertEqual(dataset.read_text(encoding="utf-8"), "fixture")
        self.assertTrue((settings["knowledge_base"] / "metadata/scientific_publications.jsonl").is_file())

