"""HTTP fetcher routed through the content-addressed fetch cache (T4).

Modes:
  record            — always live-fetch, write-through to cache.
  replay            — cache only; a miss raises CacheMiss (frozen corpus).
  live-prefer-cache — cache hit wins; miss falls through to live + write-through.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from parsec import ids
from parsec.config import CacheMode, Clock
from parsec.errors import CacheMiss, TransientFetchError
from parsec.retrieval.net import (
    MAX_FETCH_BYTES,
    HostResolver,
    safe_get,
    validate_target_url,
)
from parsec.store.blobs import BlobStore
from parsec.store.documents import DocumentStore
from parsec.store.event_log import CURRENT_STREAM

_TRACKING_PARAMS_PREFIXES = ("utm_",)
_TRACKING_PARAMS = {"fbclid", "gclid", "ref"}

USER_AGENT = "parsec-research-harness/0.1 (+local-first; polite)"
FETCH_TIMEOUT_S = 20.0
PER_DOMAIN_MIN_INTERVAL_S = 1.0


class _RobotsBlocked(Exception):
    def __init__(self, license_url: str | None = None):
        self.license_url = license_url
        super().__init__("blocked by robots.txt")


def canonicalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    if scheme == "http" and netloc.endswith(":80"):
        netloc = netloc[:-3]
    if scheme == "https" and netloc.endswith(":443"):
        netloc = netloc[:-4]
    query_pairs = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k not in _TRACKING_PARAMS and not k.startswith(_TRACKING_PARAMS_PREFIXES)
    ]
    query = urlencode(sorted(query_pairs))
    path = parts.path or "/"
    return urlunsplit((scheme, netloc, path, query, ""))  # fragment dropped


@dataclass
class FetchedDoc:
    doc_hash: str
    canonical_url: str
    status_code: int
    content_type: str | None
    text: str
    title: str | None
    from_cache: bool
    # Politeness 2.0 typed outcomes: "ok" | "blocked_by_robots" | "licensed".
    # Non-ok outcomes are cached as content-addressed outcome documents so a
    # replayed session reproduces them byte-identically.
    outcome: str = "ok"
    license_url: str | None = None
    # Extractor note ("unsupported content type: ...", "pdf extraction
    # failed: ..."): surfaced to the model so an unusable fetch is
    # diagnosable, not a bare "no content".
    note: str | None = None


class Fetcher:
    def __init__(
        self,
        documents: DocumentStore,
        blobs: BlobStore,
        clock: Clock,
        mode: CacheMode,
        transport: httpx.AsyncBaseTransport | None = None,
        robots=None,  # RobotsPolicy | None; None = don't consult robots
        user_agent: str = USER_AGENT,
        max_bytes: int = MAX_FETCH_BYTES,
        timeout_s: float = FETCH_TIMEOUT_S,
        resolver: HostResolver | None = None,
    ):
        self.documents = documents
        self.blobs = blobs
        self.clock = clock
        self.mode = mode
        self._transport = transport
        self.robots = robots
        self.user_agent = user_agent
        self.max_bytes = max_bytes
        self.timeout_s = timeout_s
        self._resolver = resolver
        self._last_fetch_by_domain: dict[str, float] = {}
        # Replay/fork pinning (T4, M14.2): (stream_id, cache_key) -> the
        # doc_hashes the session being re-executed recorded for that URL in
        # that stream, in fetch order. The shared cache_index row for a URL
        # advances every time a LATER session re-fetches it (`parsec refresh`
        # does so on purpose), so a replay that consulted the index would
        # read bytes the recording never saw. A RECORD session never consults
        # the index either, so it can fetch one URL twice and see different
        # bytes — hence a queue, not a scalar: each replayed fetch consumes
        # the next recorded version, and streams are sequential actors, so
        # per-stream order is stable however concurrent streams interleave.
        # Pinned fetches resolve straight off the content-addressed documents
        # table; exhausted or missing keys fall through to the index/live
        # path (fork's diverged tail fetches with normal cache behavior).
        self.pinned_docs: dict[tuple[str, str], deque[str]] = {}

    def pin(self, stream_id: str, cache_key: str, doc_hash: str) -> None:
        """Queue one recorded byte version for the next fetch of cache_key
        in stream_id. Call in recorded event order."""
        self.pinned_docs.setdefault((stream_id, cache_key), deque()).append(doc_hash)

    async def fetch(self, url: str) -> FetchedDoc:
        canonical_url = canonicalize_url(url)
        cache_key = ids.cache_key(canonical_url)

        if self.mode in (CacheMode.REPLAY, CacheMode.LIVE_PREFER_CACHE):
            pins = self.pinned_docs.get((CURRENT_STREAM.get(), cache_key))
            if pins:
                pinned_hash = pins.popleft()
                pinned = self.documents.get_document(pinned_hash)
                if pinned is not None:
                    return self._doc_from_row(pinned, pinned_hash, canonical_url)
            cached = self.documents.cache_lookup(cache_key)
            if cached is not None:
                return self._doc_from_row(cached, cached["doc_hash"], canonical_url)
            if self.mode == CacheMode.REPLAY:
                raise CacheMiss(canonical_url)

        return await self._live_fetch(canonical_url, cache_key)

    def _doc_from_row(self, row, doc_hash: str, canonical_url: str) -> FetchedDoc:
        import json

        meta = json.loads(row["meta_json"])
        return FetchedDoc(
            doc_hash=doc_hash,
            canonical_url=canonical_url,
            status_code=row["status_code"],
            content_type=row["content_type"],
            text=self.blobs.get_text(row["text_blob"]),
            title=meta.get("title"),
            from_cache=True,
            outcome=meta.get("outcome", "ok"),
            license_url=meta.get("license_url"),
            note=meta.get("note"),
        )

    async def _live_fetch(self, canonical_url: str, cache_key: str) -> FetchedDoc:
        from parsec.retrieval.extract import EXTRACTOR_VERSION, extract_published, extract_text

        await validate_target_url(
            canonical_url, resolve=self._transport is None, resolver=self._resolver
        )

        async def _before_hop(hop_url: str) -> None:
            if self.robots is not None:
                decision = await self.robots.check(hop_url)
                if not decision.allowed:
                    raise _RobotsBlocked(decision.license_url)
            domain = urlsplit(hop_url).netloc.lower()
            last = self._last_fetch_by_domain.get(domain)
            if last is not None:
                wait = PER_DOMAIN_MIN_INTERVAL_S - (self.clock.monotonic() - last)
                if wait > 0:
                    await self.clock.sleep(wait)
            self._last_fetch_by_domain[domain] = self.clock.monotonic()

        try:
            resp = await safe_get(
                canonical_url,
                headers={"User-Agent": self.user_agent},
                max_bytes=self.max_bytes,
                total_timeout_s=self.timeout_s,
                transport=self._transport,
                resolver=self._resolver,
                before_hop=_before_hop,
            )
        except _RobotsBlocked as exc:
            return self._record_outcome(
                canonical_url, cache_key, "blocked_by_robots", 999, exc.license_url
            )

        if resp.status_code == 402:  # machine-negotiable licensing (Cloudflare 402 / RSL)
            license_url = None
            if self.robots is not None:
                license_url = (await self.robots.check(resp.url)).license_url
            return self._record_outcome(canonical_url, cache_key, "licensed", 402, license_url)

        if resp.status_code >= 500 or resp.status_code == 429:
            # Never poison the fetch cache with a transient server/rate-limit error.
            raise TransientFetchError(f"HTTP {resp.status_code} fetching {resp.url}")

        raw = resp.content
        content_type = resp.headers.get("content-type")
        doc_hash = ids.doc_hash(raw)
        text, title, note = extract_text(raw, content_type)

        self.blobs.put(raw)
        text_blob = self.blobs.put(text)
        meta = {"title": title, "extractor_version": EXTRACTOR_VERSION}
        if note:
            meta["note"] = note
        published = extract_published(raw, content_type)
        if published:
            meta["published"] = published
        self.documents.put_document(
            doc_hash, canonical_url, content_type, resp.status_code, len(raw), text_blob, meta
        )
        self.documents.cache_put(cache_key, canonical_url, doc_hash, self.mode.value if self.mode != CacheMode.REPLAY else "record")
        return FetchedDoc(
            doc_hash=doc_hash,
            canonical_url=canonical_url,
            status_code=resp.status_code,
            content_type=content_type,
            text=text,
            title=title,
            from_cache=False,
            note=note,
        )

    def _record_outcome(
        self,
        canonical_url: str,
        cache_key: str,
        outcome: str,
        status_code: int,
        license_url: str | None,
    ) -> FetchedDoc:
        """Cache a non-ok fetch outcome as a content-addressed outcome document
        (unique raw bytes per URL+outcome) so replays reproduce it exactly."""
        raw = f"parsec-outcome:{outcome}:{canonical_url}".encode()
        doc_hash = ids.doc_hash(raw)
        self.blobs.put(raw)
        text_blob = self.blobs.put("")
        meta: dict = {"outcome": outcome}
        if license_url:
            meta["license_url"] = license_url
        self.documents.put_document(
            doc_hash, canonical_url, None, status_code, len(raw), text_blob, meta
        )
        self.documents.cache_put(
            cache_key,
            canonical_url,
            doc_hash,
            self.mode.value if self.mode != CacheMode.REPLAY else "record",
        )
        return FetchedDoc(
            doc_hash=doc_hash,
            canonical_url=canonical_url,
            status_code=status_code,
            content_type=None,
            text="",
            title=None,
            from_cache=False,
            outcome=outcome,
            license_url=license_url,
        )
