"""Stream and validate documents over DNS-pinned connections."""

from dataclasses import asdict
import hashlib
import ipaddress
from pathlib import Path
import socket
import ssl
import tempfile
import time
from urllib.parse import urljoin, urlsplit
import zipfile

import urllib3

from .schemas import timestamp
from .providers.base import retry_delay


CATEGORIES = ("component_composition", "pcb_composition", "material_characterization",
              "recycling_research", "supplementary")


class DownloadError(RuntimeError):
    pass


def public_target(url):
    try:
        parts = urlsplit(url)
        hostname = parts.hostname
        if (parts.scheme not in {"http", "https"} or not hostname or parts.username is not None
                or parts.password is not None or "%" in hostname
                or any(ord(char) <= 32 for char in url)):
            raise DownloadError("unsafe download URL")
        port = parts.port or (443 if parts.scheme == "https" else 80)
        addresses = {entry[4][0] for entry in socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)}
        for address in addresses:
            ip = ipaddress.ip_address(address)
            if (not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_loopback
                    or (ip.version == 6 and (ip.ipv4_mapped or ip.sixtofour or ip.teredo))):
                raise DownloadError("non-public download address")
        if not addresses:
            raise DownloadError("download host has no public address")
        return parts, port, sorted(addresses, key=lambda address: (":" in address, address))[0]
    except (OSError, ValueError):
        raise DownloadError("invalid or unresolvable download URL") from None


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_file(path, content_type, kind):
    with path.open("rb") as stream:
        signature = stream.read(8)
    if signature.startswith(b"%PDF-") and content_type in {"application/pdf", "application/octet-stream"}:
        try:
            from pypdf import PdfReader

            with path.open("rb") as stream:
                reader = PdfReader(stream, strict=True)
                if reader.is_encrypted or len(reader.pages) < 1:
                    raise ValueError("PDF has no readable pages")
                _ = reader.pages[0].mediabox
        except ImportError:
            raise DownloadError("pypdf dependency unavailable") from None
        except Exception as exc:
            raise DownloadError(f"unreadable PDF ({type(exc).__name__})") from None
        return ".pdf"
    if kind == "supplement" and signature.startswith((b"PK\x03\x04", b"PK\x05\x06")) and content_type in {
        "application/zip", "application/x-zip-compressed", "application/octet-stream",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    } and zipfile.is_zipfile(path):
        return ".zip"
    raise DownloadError("unsupported content type or file signature")


class Downloader:
    def __init__(self, root, cache, transport, maximum, budget):
        self.root = root
        self.cache = cache
        self.transport = transport
        self.maximum = maximum
        self.budget = budget
        self.bytes = 0
        self.pools = {}
        self.cooldown = {}

    def close(self):
        for pool in self.pools.values():
            pool.close()

    def recover(self):
        for category in CATEGORIES:
            directory = self.directory(category)
            for path in directory.glob("reclaim-*.part"):
                path.unlink()

    def directory(self, category):
        if category not in CATEGORIES:
            raise DownloadError("unknown document category")
        base = self.root / "research_papers"
        directory = base / category
        if directory.resolve() != directory:
            raise DownloadError("unsafe document storage directory")
        return directory

    def known(self, candidate):
        previous = self.cache.get("download", candidate.url, durable=True)
        if previous:
            path = self.root / previous["path"]
            if (path.resolve() == path and path.is_relative_to(self.root / "research_papers")
                    and path.is_file() and file_hash(path) == previous["sha256"]):
                self.transport.avoided["downloads"] += 1
                self.transport.logger.info("Document cache hit")
                return previous
        return None

    def download(self, candidate, category):
        if self.transport.offline:
            raise DownloadError("offline")
        limit = min(self.maximum, self.budget - self.bytes)
        if limit <= 0:
            raise DownloadError("download budget exhausted")
        directory = self.directory(category if candidate.kind == "paper" else "supplementary")
        directory.mkdir(parents=True, exist_ok=True)
        url = candidate.url
        for _ in range(6):
            parts, port, address = public_target(url)
            if self.cooldown.get(parts.hostname, 0) > time.monotonic():
                raise DownloadError("download host is in Retry-After cooldown")
            key = (parts.scheme, parts.hostname, port, address)
            if key not in self.pools:
                if parts.scheme == "https":
                    self.pools[key] = urllib3.HTTPSConnectionPool(
                        address, port, server_hostname=parts.hostname, assert_hostname=parts.hostname,
                        ssl_context=ssl.create_default_context())
                else:
                    self.pools[key] = urllib3.HTTPConnectionPool(address, port)
            self.transport.calls["downloads"] += 1
            try:
                response = self.pools[key].urlopen(
                    "GET", (parts.path or "/") + ("?" + parts.query if parts.query else ""),
                    headers={"Host": parts.netloc, "User-Agent": "RECLAIM-AI scientific-discovery/1",
                             "Accept-Encoding": "identity"},
                    timeout=self.transport.settings["timeout"], retries=False, redirect=False,
                    preload_content=False, decode_content=False,
                )
                try:
                    self.transport.logger.info("Download %s HTTP %s", candidate.provider, response.status)
                    if response.status in {301, 302, 303, 307, 308} and response.headers.get("Location"):
                        url = urljoin(url, response.headers["Location"])
                        continue
                    if response.status != 200:
                        if response.status in {429, 503}:
                            wait = retry_delay(response.headers.get("Retry-After"), 2)
                            self.cooldown[parts.hostname] = time.monotonic() + wait
                            self.transport.logger.info("Download host cooldown %.2fs", wait)
                        raise DownloadError(f"HTTP {response.status}")
                    return self.save(response, candidate, directory, url, limit)
                finally:
                    response.close()
                    response.release_conn()
            except (urllib3.exceptions.HTTPError, OSError, ValueError) as exc:
                raise DownloadError(f"download failed ({type(exc).__name__})") from None
        raise DownloadError("too many redirects")

    def save(self, response, candidate, directory, final_url, limit):
        content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
        valid_types = {"application/pdf", "application/octet-stream"}
        if candidate.kind == "supplement":
            valid_types |= {"application/zip", "application/x-zip-compressed",
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}
        if content_type not in valid_types:
            raise DownloadError("unsupported HTTP content type")
        length = response.headers.get("Content-Length", "")
        expected = int(length) if length.isdecimal() else None
        if expected is not None and expected > limit:
            raise DownloadError("content length exceeds download limit")
        size, reported = 0, 0
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, prefix="reclaim-", suffix=".part", delete=False) as stream:
                temporary = Path(stream.name)
                while size < limit:
                    chunk = response.read(min(65536, limit - size), decode_content=False)
                    if not chunk:
                        break
                    size += len(chunk)
                    self.bytes += len(chunk)
                    stream.write(chunk)
                    if size - reported >= 1048576:
                        self.transport.logger.info("Download %s bytes %s/%s", candidate.provider, size, expected)
                        reported = size
            if expected is None and size == limit and not response.isclosed():
                raise DownloadError("stream reached download limit before EOF")
            if expected is not None and size != expected:
                raise DownloadError("incomplete download")
            self.transport.logger.info("Download %s bytes %s/%s", candidate.provider, size, expected)
            suffix = validate_file(temporary, content_type, candidate.kind)
            checksum = file_hash(temporary)
            filename = checksum + suffix
            destination = directory / filename
            # A mirror can serve identical bytes at a different URL or under a different topic.
            if candidate.kind == "paper" and not destination.exists():
                for category in CATEGORIES[:-1]:
                    other = self.directory(category) / filename
                    if not other.is_symlink() and other.is_file() and file_hash(other) == checksum:
                        destination = other
                        break
            if destination.exists() or destination.is_symlink():
                if destination.is_symlink() or file_hash(destination) != checksum:
                    raise DownloadError("document path collision")
            else:
                temporary.replace(destination)
            record = {
                **asdict(candidate), "final_url": final_url, "retrieved_at": timestamp(),
                "access_status": "downloaded", "integrity": "validated", "content_type": content_type,
                "file_size": size, "sha256": checksum, "path": destination.relative_to(self.root).as_posix(),
            }
            self.cache.put("download", candidate.url, record)
            return record
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

