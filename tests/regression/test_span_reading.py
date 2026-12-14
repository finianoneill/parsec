"""E4: a worker must be able to read a late fact before citing it."""

import httpx
import pytest

from parsec import cli, ids
from parsec.config import new_session_behaviour
from parsec.evals.scripted import PhaseScriptAdapter
from parsec.replay import run_replay
from parsec.store.dag import DagStore
from parsec.store.documents import DocumentStore
from parsec.store.spans import SpanStore
from parsec.tools.base import ToolContext
from parsec.tools.record_premises import RecordPremisesInputV3, RecordPremisesTool

FACT = "The reservoir holds 7381 gallons."
PAGE = "Introduction. " * 40 + FACT
HASH = ids.doc_hash(PAGE.encode())
REF = ids.span_id(HASH, 0, len(PAGE))
DRAFT = {"text": FACT, "span_refs": [REF]}


@pytest.mark.xfail(strict=True, reason="E4")
async def test_e4_text_late_in_a_span_can_be_read_and_recorded(
    db, blobs, clock, config, monkeypatch
):
    cfg = config.model_copy(update={**new_session_behaviour(clock.now_iso()), "respect_robots": False})
    pid = ids.node_id("Premise", {**DRAFT, "claim_class": "stable"})
    script = {
        "decomposer": [{"tool": "submit_subquestions", "input": {
            "scope": "Capacity", "effort": "standard", "subquestions": ["Reservoir capacity?"],
            "target_times": ["now"],
        }}],
        "subagents": {"sq-1": [
            {"tool": "fetch", "input": {"url": "https://water.example.gov/capacity"}},
            {"tool": "read_span", "input": {"span_id": REF, "offset": 500}},
            {"tool": "record_premises", "input": {"premises": [DRAFT]}},
            {"tool": "submit_report", "input": {"status": "answered"}},
        ]},
        "writer": [{"text": f"{FACT} [{pid}]"}],
    }
    # Inspect what the worker actually saw. A script can quote unseen text.
    observed = {}

    class Worker(PhaseScriptAdapter):
        async def complete(self, request):
            for message in request.messages:
                if isinstance(message["content"], list):
                    for block in message["content"]:
                        if block["type"] == "tool_result":
                            observed[block["tool_use_id"]] = block["content"]
            return await super().complete(request)

    monkeypatch.setattr(cli, "adapter_factory", lambda cfg: Worker(script))
    monkeypatch.setattr(cli, "fetch_transport", httpx.MockTransport(
        lambda req: httpx.Response(200, text=PAGE)
    ))
    result = await cli._build_loop(cfg, db, blobs, clock).run()
    assert len(PAGE) == 593
    assert FACT not in observed["tu_sq-1_0"]
    assert FACT in observed["tu_sq-1_1"]
    assert pid in observed["tu_sq-1_2"]
    assert result.status == "done"
    assert (await run_replay(db, blobs, clock, cfg.session_id)).verified


@pytest.mark.xfail(strict=True, reason="E4")
async def test_e4_premise_cannot_cite_an_unseen_document(
    db, blobs, clock, config, event_log, sessions, ledger
):
    cfg = config.model_copy(update=new_session_behaviour(clock.now_iso()))
    sessions.create(cfg)
    docs, spans, dag = DocumentStore(db, clock), SpanStore(db), DagStore(db, event_log)
    docs.put_document(HASH, "https://water.example.gov/", "text/plain", 200, len(PAGE),
                      blobs.put(PAGE), {})
    spans.put_spans(HASH, [(REF, 0, len(PAGE), PAGE)])
    ctx = ToolContext(db, blobs, event_log, ledger, cfg, clock)
    draft = RecordPremisesInputV3.model_validate({"premises": [DRAFT]})
    _, message = await RecordPremisesTool(dag, spans, docs).run(draft, ctx)
    assert "REJECTED" in message and "visible" in message
    assert not dag.nodes_for_session(cfg.session_id)
