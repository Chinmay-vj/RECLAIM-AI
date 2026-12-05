from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import html
import re


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def identifier(value):
    return sha256(value.encode("utf-8")).hexdigest()


def clean(value):
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", value or "")).split()) or None


@dataclass(frozen=True)
class Candidate:
    url: str
    provider: str
    license: str | None = None
    version: str | None = None
    kind: str = "paper"
    priority: int = 50


@dataclass
class Publication:
    title: str
    provider: str
    provider_id: str | None
    query: str
    doi: str | None = None
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    abstract: str | None = None
    landing_url: str | None = None
    publication_type: str | None = None
    status: str | None = None
    license: str | None = None
    discovered_at: str = field(default_factory=timestamp)
    candidates: list[Candidate] = field(default_factory=list)
    provenance: list[dict] = field(default_factory=list)
    publication_id: str = ""
    metadata_verification: str = "unresolved"
    full_text_availability: str = "unknown"
    evidence_verification: str = "pending"
    relevance_score: int = 0
    ranking_signals: dict = field(default_factory=dict)
    category: str = "material_characterization"

