"""Exercise worker visibility and exact span paging through the real registry."""

import json
from itertools import count

import httpx
import pytest

from parsec import ids
from parsec.models.events import EventType
from parsec.models.tools import ToolIntent
from parsec.retrieval.fetcher import Fetcher
from parsec.store.dag import DagStore
from parsec.store.documents import DocumentStore
from parsec.store.event_log import stream_scope
from parsec.store.spans import SpanStore
from parsec.tools.base import ToolContext, ToolRegistry
from parsec.tools.search_within import VISIBILITY_RULE, matched_preview
from parsec.tools.subagent import subagent_tools

URL = "https://water.example.gov/capacity"
FACT = "Marlow reservoir holds 7381 gallons."
PAGE = "Café data. " * 65 + FACT + " More data." * 61
HASH = ids.doc_hash(PAGE.encode())
REF = ids.span_id(HASH, 0, len(PAGE))
DRAFT = {"text": FACT, "span_refs": [REF]}


@pytest.fixture
def worker(db, blobs, clock, config, event_log, sessions, ledger):
    def make(level=1, status=200):
        cfg = config.model_copy(update={"span_reading": level})
        sessions.create(cfg)
        ctx = ToolContext(db, blobs, event_log, ledger, cfg, clock)
        docs = DocumentStore(db, clock)
        transport = httpx.MockTransport(lambda req: httpx.Response(status, text=PAGE))
        fetcher = Fetcher(docs, blobs, clock, cfg.cache_mode, transport=transport)
        registry = ToolRegistry(subagent_tools(
            cfg, None, fetcher, SpanStore(db), DagStore(db, event_log), docs
        ))
        calls = count()

        async def call(name, **kwargs):
            intent = ToolIntent(tool_use_id=str(next(calls)), tool_name=name, input=kwargs)
            return await registry.dispatch(intent, ctx)

        return call

    return make


async def test_exact_pages_and_audit_blob(worker, blobs):
    call = worker()
    fetched = await call("fetch", url=URL)
    assert "use read_span" in fetched.truncated_text and FACT not in fetched.truncated_text
    first = await call("read_span", span_id=REF)
    assert first.truncated_text == f"[{REF} 0–800 of {len(PAGE)}] {PAGE[:800]}\nnext_offset: 800"
    assert json.loads(blobs.get_text(first.full_blob)) == {
        "span_id": REF, "offset": 0, "end": 800, "total": len(PAGE),
        "text": PAGE[:800], "next_offset": 800,
    }
    last = await call("read_span", span_id=REF, offset=800)
    assert last.truncated_text == (
        f"[{REF} 800–{len(PAGE)} of {len(PAGE)}] {PAGE[800:]}\n(end of span)"
    )
    maximum = await call("read_span", span_id=REF, offset=3, length=1200)
    assert PAGE[3:1203] in maximum.truncated_text
    assert maximum.truncated_text.endswith("next_offset: 1203")
    found = await call("search_within", query="MARLOW")
    assert found.truncated_text == f"[{REF}] {matched_preview(PAGE, {'marlow'})}"


async def test_invalid_reads_return_tool_errors(worker):
    call = worker()
    await call("fetch", url=URL)
    for kwargs in ({"length": 1201}, {"length": 0}, {"offset": -1}):
        result = await call("read_span", span_id=REF, **kwargs)
        assert not result.ok and "invalid input" in result.error
    for offset in (len(PAGE), len(PAGE) + 1):
        result = await call("read_span", span_id=REF, offset=offset)
        assert not result.ok and "outside span" in result.error
    missing = await call("read_span", span_id="unknown")
    assert not missing.ok and VISIBILITY_RULE in missing.error


async def test_only_later_workers_inherit_completed_fetches(worker, event_log, config):
    call = worker()

    def log(stream, event):
        event_log.append(config.session_id, "loop", event, {"sq_id": stream})

    with stream_scope("sq-1"):
        log("sq-1", EventType.SUBAGENT_STARTED)
        # On replay the same document already exists in the shared corpus.
        await assert_invisible(call)
        await call("fetch", url=URL)
    with stream_scope("sq-2"):
        log("sq-2", EventType.SUBAGENT_STARTED)
    with stream_scope("sq-1"):
        log("sq-1", EventType.SUBAGENT_COMPLETED)
    with stream_scope("sq-2"):
        await assert_invisible(call)
    with stream_scope("sq-3"):
        log("sq-3", EventType.SUBAGENT_STARTED)
        assert (await call("read_span", span_id=REF)).ok
        recorded = await call("record_premises", premises=[DRAFT])
        assert "premise:" in recorded.truncated_text


async def assert_invisible(call):
    result = await call("read_span", span_id=REF)
    assert not result.ok and VISIBILITY_RULE in result.error
    search = await call("search_within", query="Marlow")
    assert "no matching spans" in search.truncated_text
    recorded = await call("record_premises", premises=[DRAFT])
    assert VISIBILITY_RULE in recorded.truncated_text


async def test_http_error_body_does_not_become_evidence(worker):
    call = worker(status=404)
    fetched = await call("fetch", url=URL)
    assert "HTTP error" in fetched.truncated_text
    await assert_invisible(call)


async def test_legacy_previews_and_intake_are_unchanged(worker):
    call = worker(level=0)
    preview = f"[{REF}] " + " ".join(PAGE[:200].split())
    fetched = await call("fetch", url=URL)
    assert fetched.truncated_text == (
        f"fetched {URL}\ndoc_hash: {HASH[:12]}  status: 200  (1 spans, {len(PAGE)} chars)\n"
        + preview
    )
    assert (await call("search_within", query="Marlow")).truncated_text == preview
    assert "unknown tool" in (await call("read_span", span_id=REF)).error
    with stream_scope("another"):
        recorded = await call("record_premises", premises=[DRAFT])
        assert "premise:" in recorded.truncated_text


def test_preview_centers_first_whole_token_and_marks_clipped_sides():
    text = "start Marlowe " + "x" * 240 + " MARLOW " + "y" * 240 + " end"
    middle = text.index("MARLOW") + 3
    assert matched_preview(text, {"end", "marlow"}) == "…" + text[middle-100:middle+100] + "…"
    assert matched_preview(text, {"start"}) == text[:200] + "…"
    assert matched_preview(text, {"end"}) == "…" + text[-200:]
    assert matched_preview(text, {"absent"}) == text[:200] + "…"
    assert matched_preview("small", {"small"}) == "small"
