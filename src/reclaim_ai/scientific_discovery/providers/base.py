"""Shared pooled transport, retry policy, pagination and accounting."""

from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import time

import requests


class RequestFailure(RuntimeError):
    def __init__(self, reason, status=None):
        super().__init__(reason)
        self.status = status


def retry_delay(value, default):
    if value:
        try:
            return max(0, int(value))
        except ValueError:
            try:
                when = parsedate_to_datetime(value)
                return max(0, (when - datetime.now(timezone.utc)).total_seconds())
            except (ValueError, TypeError, OverflowError):
                pass
    return default


class Transport:
    def __init__(self, cache, logger, settings, offline):
        self.cache = cache
        self.logger = logger
        self.settings = settings
        self.offline = offline
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.headers["User-Agent"] = "RECLAIM-AI scientific-discovery/1"
        self.calls = Counter()
        self.avoided = Counter()
        self.next_request = {}

    def request(self, name, url, *, params=None, headers=None, payload=None, policy=None):
        if self.offline:
            raise RequestFailure("offline cache miss")
        policy = self.settings | (policy or {})
        for attempt in range(policy["retries"] + 1):
            wait = self.next_request.get(name, 0) - time.monotonic()
            if wait > policy["max_retry_wait"]:
                raise RequestFailure("provider cooldown exceeds bounded wait")
            if wait > 0:
                self.logger.info("%s rate-limit wait %.2fs", name, wait)
                time.sleep(wait)
            if not self.cache.reserve(name, policy.get("daily_requests")):
                raise RequestFailure("daily request budget reached")
            self.calls[name] += 1
            self.next_request[name] = time.monotonic() + policy.get("interval", 0)
            delay = 2 ** attempt
            try:
                with self.session.request(
                    "GET" if payload is None else "POST", url, params=params, headers=headers,
                    json=payload, timeout=policy["timeout"], allow_redirects=False,
                ) as response:
                    status = response.status_code
                    self.logger.info("%s HTTP %s", name, status)
                    if status == 200:
                        try:
                            data = response.json()
                        except ValueError:
                            raise RequestFailure("invalid JSON response") from None
                        if not isinstance(data, dict):
                            raise RequestFailure("unexpected JSON response")
                        return data
                    failure = RequestFailure(f"HTTP {status}", status)
                    if status not in {408, 429} and not 500 <= status <= 599:
                        raise failure
                    delay = retry_delay(response.headers.get("Retry-After"), delay)
                    if name == "openalex" and status == 429:
                        try:
                            if response.json().get("reason") == "daily_budget":
                                self.next_request[name] = float("inf")
                                raise RequestFailure("HTTP 429 daily budget exhausted", 429)
                        except (ValueError, AttributeError):
                            pass
            except requests.RequestException as exc:
                failure = RequestFailure(type(exc).__name__)
            if attempt == policy["retries"] or delay > policy["max_retry_wait"]:
                # Keep the cooldown for subsequent queries on the same provider.
                self.next_request[name] = max(self.next_request[name], time.monotonic() + delay)
                if delay > policy["max_retry_wait"]:
                    self.next_request[name] = float("inf")
                    self.logger.warning("%s Retry-After %.2fs exceeds configured wait", name, delay)
                raise failure
            self.logger.warning("%s %s; retrying in %.2fs", name, failure, delay)
            time.sleep(delay)
        raise AssertionError("retry loop exhausted")

    def cached(self, name, path, *, params=None, auth=None, headers=None, policy=None, missing=None):
        request = [path, params]
        cached = self.cache.get(name, request)
        if cached is not None:
            self.avoided[name] += 1
            self.logger.info("%s cache hit", name)
            return cached
        self.logger.info("%s cache miss", name)
        if missing and not self.offline:
            raise RequestFailure(f"missing {missing}")
        try:
            data = self.request(name, path, params=(params or {}) | (auth or {}),
                                headers=headers, policy=policy)
        except RequestFailure as exc:
            if exc.status != 404:
                raise
            data = {"_not_found": True}
        self.cache.put(name, request, data)
        return data


class Provider:
    def __init__(self, transport, policy, environ):
        self.transport = transport
        self.policy = policy
        self.environ = environ
        self.auth = {}
        self.headers = {}
        self.missing = None

    def get(self, path, params=None):
        return self.transport.cached(self.name, self.url + path, params=params,
                                     auth=self.auth, headers=self.headers, policy=self.policy, missing=self.missing)

    def search(self, query, maximum, pages, size):
        token = self.first
        count = 0
        for _ in range(pages):
            requested = min(maximum - count, max(1, min(size, 100)))
            rows, next_token = self.page(query, token, requested)
            for row in rows[:requested]:
                count += 1
                result = self.normalize(row, query)
                if result.title:
                    if self.transport.cache.saved_at:
                        result.discovered_at = self.transport.cache.saved_at
                    yield result
            if count >= maximum or not rows or next_token is None or next_token == token:
                break
            token = next_token

