"""Unit tests for web-facing fetcher, robots.txt and tool wall-budget hardening."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from pydantic import BaseModel

from parsec.config import CacheMode
from parsec.errors import ResponseTooLarge, TransientFetchError, UnsafeURL
from parsec.models.tools import ToolIntent
from parsec.retrieval.fetcher import Fetcher
from parsec.retrieval.net import MAX_REDIRECTS, validate_target_url
from parsec.retrieval.robots import RobotsPolicy
from parsec.store.documents import DocumentStore
from parsec.tools.base import ToolContext, ToolRegistry


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/resource",
        "gopher://example.com/",
        "http://user:pass@example.com/page",
        "http://127.0.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/",
        "http://172.16.0.1/",
        "http://192.168.1.1/",
        "http://100.64.0.1/",
        "http://0.0.0.0/",
        "http://[::1]/",
        "http://[fe80::1]/",
        "http://[fc00::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:169.254.169.254]/",
        "http://localhost/",
        "http://api.localhost/",
        "http://printer.local/",
        "http://metadata.google.internal/",
    ],
)
async def test_validate_target_url_rejects_unsafe_targets(url):
    with pytest.raises(UnsafeURL):
        await validate_target_url(url, resolve=False)


async def test_validate_target_url_checks_dns_resolution():
    # Mixed public + private resolution must be rejected.
    with pytest.raises(UnsafeURL, match="non-public"):
        await validate_target_url(
            "https://rebind.example/data",
            resolver=lambda host: ["93.184.216.34", "10.0.0.5"],
        )

    # Empty resolution must be rejected.
    with pytest.raises(UnsafeURL, match="no addresses"):
        await validate_target_url("https://empty.example/data", resolver=lambda host: [])

    # Pure public resolution passes.
    assert (
        await validate_target_url(
            "https://public.example/data",
            resolver=lambda host: ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"],
        )
        == "https://public.example/data"
    )


async def test_fetcher_dns_ssrf_blocks_before_http_request(db, blobs, clock):
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, text="should not run")

    fetcher = Fetcher(
        DocumentStore(db, clock),
        blobs,
        clock,
        CacheMode.RECORD,
        transport=httpx.MockTransport(handler),
        resolver=lambda host: ["169.254.169.254"],
    )
    with pytest.raises(UnsafeURL):
        await fetcher.fetch("https://evil.example/page")
    assert not called


async def test_fetcher_follows_public_redirect_and_checks_robots_per_hop(db, blobs, clock):
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen.append(url)
        if url == "https://a.test/robots.txt":
            return httpx.Response(404, text="not found")
        if url == "https://b.test/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /secret/\n")
        if url == "https://a.test/go-ok":
            return httpx.Response(302, headers={"location": "https://b.test/public"})
        if url == "https://a.test/go-blocked":
            return httpx.Response(302, headers={"location": "https://b.test/secret/page"})
        if url == "https://b.test/public":
            return httpx.Response(
                200,
                content=b"<html><body><p>Public target text.</p></body></html>",
                headers={"content-type": "text/html"},
            )
        return httpx.Response(200, text="should not be fetched")

    transport = httpx.MockTransport(handler)
    robots = RobotsPolicy(db, clock, "parsec-research-harness/0.1", transport=transport)
    fetcher = Fetcher(
        DocumentStore(db, clock), blobs, clock, CacheMode.RECORD, transport=transport, robots=robots
    )

    ok_doc = await fetcher.fetch("https://a.test/go-ok")
    assert ok_doc.outcome == "ok" and "Public target text." in ok_doc.text

    blocked_doc = await fetcher.fetch("https://a.test/go-blocked")
    assert blocked_doc.outcome == "blocked_by_robots"
    assert "https://b.test/secret/page" not in seen


async def test_fetcher_rejects_redirect_loop(db, blobs, clock):
    hops = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal hops
        hops += 1
        return httpx.Response(302, headers={"location": f"https://loop.test/hop-{hops}"})

    fetcher = Fetcher(
        DocumentStore(db, clock), blobs, clock, CacheMode.RECORD,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(UnsafeURL, match="too many redirects"):
        await fetcher.fetch("https://loop.test/hop-0")
    assert hops == MAX_REDIRECTS + 1


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
async def test_transient_statuses_are_not_cached(status, db, blobs, clock):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(status, text="temporary failure")
        return httpx.Response(
            200,
            content=b"<html><body><p>Now healthy.</p></body></html>",
            headers={"content-type": "text/html"},
        )

    docs = DocumentStore(db, clock)
    transport = httpx.MockTransport(handler)
    fetcher = Fetcher(docs, blobs, clock, CacheMode.LIVE_PREFER_CACHE, transport=transport)
    with pytest.raises(TransientFetchError):
        await fetcher.fetch("https://flaky.test/page")
    assert db.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM cache_index").fetchone()[0] == 0
    assert list(blobs.root.glob("*/*")) == []

    doc = await fetcher.fetch("https://flaky.test/page")
    assert calls == 2 and doc.status_code == 200 and "Now healthy." in doc.text


async def test_size_cap_rejects_declared_and_chunked_oversized_bodies(db, blobs, clock):
    class _ChunkedStream(httpx.AsyncByteStream):
        def __init__(self, chunks: list[bytes]):
            self._chunks = chunks
            self.yielded = 0

        async def __aiter__(self):
            for c in self._chunks:
                self.yielded += 1
                yield c

    stream = _ChunkedStream([b"x" * 600, b"y" * 600, b"z" * 600])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/declared":
            return httpx.Response(200, headers={"content-length": "5000"}, content=b"short")
        return httpx.Response(200, stream=stream)

    fetcher = Fetcher(
        DocumentStore(db, clock),
        blobs,
        clock,
        CacheMode.RECORD,
        transport=httpx.MockTransport(handler),
        max_bytes=1024,
    )
    with pytest.raises(ResponseTooLarge, match="Content-Length"):
        await fetcher.fetch("https://example.test/declared")
    with pytest.raises(ResponseTooLarge, match="exceeded limit"):
        await fetcher.fetch("https://example.test/chunked")
    assert stream.yielded == 2  # aborted on the second chunk without reading the third
    assert list(blobs.root.glob("*/*")) == []


async def test_slow_trickle_stream_hits_total_fetch_timeout(db, blobs, clock):
    """A server trickling one small chunk faster than any per-read timeout
    must still fail at the total fetch deadline."""

    class _TrickleStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(20):
                await asyncio.sleep(0.03)
                yield b"a"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_TrickleStream())

    fetcher = Fetcher(
        DocumentStore(db, clock),
        blobs,
        clock,
        CacheMode.RECORD,
        transport=httpx.MockTransport(handler),
        timeout_s=0.10,
    )
    with pytest.raises(TimeoutError):
        await fetcher.fetch("https://slow.test/trickle")


async def test_robots_truncates_oversized_body_and_recovers_after_5xx(db, clock):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if str(request.url) == "https://flaky-robots.test/robots.txt":
            if calls == 1:
                return httpx.Response(503, text="unavailable")
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        # > 500 KiB robots.txt: rules at the start still take effect without OOM.
        prefix = "User-agent: *\nDisallow: /private/\n"
        return httpx.Response(200, text=prefix + ("# padding\n" * 60_000))

    policy = RobotsPolicy(
        db, clock, "parsec-research-harness/0.1", transport=httpx.MockTransport(handler)
    )
    # 503 disallows and does NOT cache; next check observes recovery.
    assert not (await policy.check("https://flaky-robots.test/a")).allowed
    assert (await policy.check("https://flaky-robots.test/a")).allowed
    assert calls == 2

    # Oversized robots.txt is safely truncated and still enforces its rules.
    assert not (await policy.check("https://big-robots.test/private/x")).allowed
    assert (await policy.check("https://big-robots.test/public/x")).allowed


async def test_tool_wall_budget_edge_cases(db, blobs, event_log, ledger, sessions, config, clock):
    class _Empty(BaseModel):
        pass

    class _InnerTimeoutTool:
        name = "inner"
        description = "raises inner timeout"
        input_model = _Empty
        max_context_chars = 200
        calls = 0

        async def run(self, input: _Empty, ctx: ToolContext) -> tuple[dict, str]:
            self.calls += 1
            raise TimeoutError("upstream socket timed out")

    class _FastTool:
        name = "fast"
        description = "fast"
        input_model = _Empty
        max_context_chars = 200
        calls = 0

        async def run(self, input: _Empty, ctx: ToolContext) -> tuple[dict, str]:
            self.calls += 1
            return {"ok": True}, "ok"

    # Already-exhausted wall budget fails BEFORE running the tool.
    live_cfg = config.model_copy(update={"adapter": "anthropic", "cache_mode": CacheMode.RECORD})
    sessions.create(live_cfg)
    fast = _FastTool()
    inner = _InnerTimeoutTool()
    reg = ToolRegistry([fast, inner])
    reg.wall_budget = lambda: (305.0, 300.0)
    ctx = ToolContext(db, blobs, event_log, ledger, live_cfg, clock)
    res = await reg.dispatch(ToolIntent(tool_use_id="tu1", tool_name="fast", input={}), ctx)
    assert not res.ok and fast.calls == 0 and "exhausted before tool call" in (res.error or "")

    # Inner TimeoutError when wall budget has plenty of room is preserved verbatim.
    reg.wall_budget = lambda: (1.0, 300.0)
    res_inner = await reg.dispatch(ToolIntent(tool_use_id="tu2", tool_name="inner", input={}), ctx)
    assert not res_inner.ok and "upstream socket timed out" in (res_inner.error or "")
    assert "wall-clock budget" not in (res_inner.error or "")

    # Replay mode ignores wall_budget completely.
    replay_cfg = config.model_copy(
        update={"session_id": "s-replay-wall", "adapter": "replay", "cache_mode": CacheMode.REPLAY}
    )
    sessions.create(replay_cfg)
    reg.wall_budget = lambda: (999.0, 300.0)
    replay_ctx = ToolContext(db, blobs, event_log, ledger, replay_cfg, clock)
    res_replay = await reg.dispatch(
        ToolIntent(tool_use_id="tu3", tool_name="fast", input={}), replay_ctx
    )
    assert res_replay.ok and fast.calls == 1
