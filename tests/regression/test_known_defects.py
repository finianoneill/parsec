"""One test per known correctness defect, each asserting the CORRECT
behaviour and marked as a strict expected failure until its fix lands.
Every defect listed here is now fixed, so no test carries the marker; each
stays as its fix's regression test.

These are the "before" half of every remediation change: the bug is pinned
by a failing test before the fix is written, so the fix is measured rather
than asserted. `strict=True` means a test that starts passing fails the
suite — the PR that fixes a defect must delete that test's marker, and
cannot fix it by accident or leave the marker behind.

Workstreams (see the remediation design brief):
  WS0  a report sentence is not checked against what it cites
  WS1  claim credence double-counts cited evidence; intake dedup ignores
       word order
  WS3  any transform_note exempts every number in a premise
  E2   intake drops signs and the fractional part of grouped decimals
  E8   make_case_from_session copies the whole data directory, leaking
       unrelated sessions and blobs into exported cases
  G1   intake merges premises that differ by one content word, or by a
       subject/object swap in a long sentence (claim_credence 3)

The defects found by the first GAIA run (G9, G10, G11) need a full run each
and live in tests/regression/test_first_gaia_run.py.

Two fixes are covered end to end elsewhere, because they need a full run:
the WS2 recency pair (one 2019 observation asked about "now" and about
"2019") in tests/integration/test_ws2_recency.py, and the WS3 unit
conversion in tests/integration/test_ws3_computations.py.
"""

from __future__ import annotations

import json

import pytest

import parsec.cli as cli
from parsec import demo, ids
from parsec.config import CURRENT_BEHAVIOUR
from parsec.db.connection import open_db
from parsec.gateway.fake_adapter import scripted_response
from parsec.models.events import EventType
from parsec.models.tools import ToolIntent
from parsec.store.dag import DagStore
from parsec.store.documents import DocumentStore
from parsec.store.spans import SpanStore
from parsec.tools.base import ToolContext, ToolRegistry
from parsec.tools.record_premises import RecordPremisesTool
from parsec.verify.credence import compute_credences, credence_settings

# -- WS0 ----------------------------------------------------------------------


def test_ws0_wrong_number_in_a_cited_sentence_is_caught(tmp_path, monkeypatch, capsys):
    """The demo's writer says 32.6 light-years while citing the premise that
    says 3.26. The run must not finish `done`, and `parsec verify` must
    report the sentence."""
    real_factory = demo.demo_adapter_factory

    def wrong_number_factory(config):
        adapter = real_factory(config)
        draft = adapter._responses[-1]
        wrong = draft.text.replace("3.26", "32.6")
        assert wrong != draft.text
        # the writer's draft, then the same wrong draft again for the repair round
        adapter._responses[-1:] = [
            scripted_response([{"type": "text", "text": wrong}], index=90 + i) for i in range(2)
        ]
        return adapter

    monkeypatch.setattr(demo, "demo_adapter_factory", wrong_number_factory)
    data_dir = tmp_path / "data"
    cli.main(["demo", "--data-dir", str(data_dir)])
    conn = open_db(data_dir / "parsec.db")
    session = conn.execute("SELECT session_id, status FROM sessions").fetchone()
    conn.close()
    capsys.readouterr()

    assert session["status"] == "partial"
    assert cli.main(["verify", session["session_id"], "--data-dir", str(data_dir), "--json"]) != 0
    violations = json.loads(capsys.readouterr().out)["violations"]
    assert any("32.6" in v["detail"] for v in violations)


# -- WS1: claim credence ------------------------------------------------------


@pytest.fixture
def dag(db, event_log, sessions, config):
    sessions.create(config)
    return DagStore(db, event_log)


def _span(dag, sid, url, span_id, text="Evidence text."):
    return dag.add_node(
        sid,
        "SourceSpan",
        {"span_id": span_id, "doc_hash": "a" * 64, "char_start": 0, "char_end": 10,
         "text": text, "url": url, "fetched_ts": "t"},
    )


def _premise(dag, sid, text, span_node, span_id):
    pid = dag.add_node(
        sid, "Premise", {"text": text, "span_refs": [span_id], "claim_class": "stable"}
    )
    dag.add_edge(sid, pid, span_node, "extracts")
    return pid


def _claim(dag, sid, text, refs):
    claim = dag.add_node(sid, "ReportClaim", {"text": text, "refs": refs, "narrative": False})
    for ref in refs:
        dag.add_edge(sid, claim, ref, "aggregates")
    return claim


def test_ws1_two_premises_from_one_span_do_not_corroborate_each_other(dag, db, config):
    """Two facts read off the same default-tier span (0.6), cited together:
    the claim rests on one source and is no more credible than it."""
    sid = config.session_id
    span_id = "doc:aaaaaaaaaaaa#0-10"
    span = _span(dag, sid, "https://unranked.example/page", span_id)
    p_height = _premise(dag, sid, "The tower is 300 metres tall.", span, span_id)
    p_width = _premise(dag, sid, "The tower is 125 metres wide.", span, span_id)
    claim = _claim(dag, sid, "The tower is 300 m tall and 125 m wide.", [p_height, p_width])

    report = compute_credences(db, sid, claim_credence=2)
    assert report.nodes[claim].credence == pytest.approx(0.60)
    assert claim in report.flagged_claims  # below the 0.7 stakes threshold


def test_ws1_finding_cited_with_its_own_parent_is_not_double_counted(dag, db, config):
    """A finding (min(0.9, 0.4) x 0.95 = 0.38) cited next to one of its own
    parent premises (0.9) is the same evidence twice, not two supports."""
    sid = config.session_id
    s_hi = _span(dag, sid, "https://data.census.gov/x", "doc:aaaaaaaaaaaa#0-10")
    s_lo = _span(dag, sid, "https://myblog.blogspot.com/y", "doc:dddddddddddd#0-10")
    p_hi = _premise(dag, sid, "Strong fact.", s_hi, "doc:aaaaaaaaaaaa#0-10")
    p_lo = _premise(dag, sid, "Weak fact.", s_lo, "doc:dddddddddddd#0-10")
    finding = dag.add_node(
        sid, "Finding", {"text": "Derived.", "premise_ids": [p_hi, p_lo], "edge_type": "deduces"}
    )
    dag.add_edge(sid, finding, p_hi, "deduces")
    dag.add_edge(sid, finding, p_lo, "deduces")
    claim = _claim(dag, sid, "Claimed.", [finding, p_hi])

    report = compute_credences(db, sid, claim_credence=2)
    assert report.nodes[finding].credence == pytest.approx(0.38)
    assert report.nodes[claim].credence == pytest.approx(0.38)


# -- WS1 intake dedup, WS3 transform notes: through record_premises -----------

DOC_TEXT = (
    "Alder acquired Birch in the merger.\n\n"
    "Birch acquired Alder in the merger.\n\n"
    "Olympus Mons is 21.9 kilometers tall."
)


@pytest.fixture
def intake_over(db, blobs, event_log, ledger, sessions, config, clock):
    """record_premises over one document whose paragraphs are its spans, in
    a session recording today's behaviour versions. Call it with the text."""

    def build(doc_text: str):
        current = config.model_copy(update=CURRENT_BEHAVIOUR)
        sessions.create(current)
        documents = DocumentStore(db, clock)
        spans = SpanStore(db)
        dag = DagStore(db, event_log)
        raw = doc_text.encode()
        doc_hash = ids.doc_hash(raw)
        blobs.put(raw)
        url = "https://example.test/doc"
        documents.put_document(doc_hash, url, "text/plain", 200, len(raw), blobs.put(doc_text), {})
        documents.cache_put(ids.cache_key(url), url, doc_hash, "record")
        event_log.append(current.session_id, "tool:fetch", EventType.FETCH_PERFORMED,
                         {"doc_hash": doc_hash, "url": url, "status_code": 200, "outcome": "ok"})
        rows, span_ids, pos = [], [], 0
        for sentence in doc_text.split("\n\n"):
            start, end = pos, pos + len(sentence)
            span_id = ids.span_id(doc_hash, start, end)
            rows.append((span_id, start, end, sentence))
            span_ids.append(span_id)
            pos = end + 2
        spans.put_spans(doc_hash, rows)
        registry = ToolRegistry([RecordPremisesTool(dag, spans, documents)])
        ctx = ToolContext(db, blobs, event_log, ledger, current, clock)

        async def record(*premises: dict) -> list[dict]:
            intent = ToolIntent(
                tool_use_id="tu", tool_name="record_premises", input={"premises": list(premises)}
            )
            result = await registry.dispatch(intent, ctx)
            assert result.ok
            return json.loads(blobs.get_text(result.full_blob))["results"]

        return record, dag, span_ids

    return build


@pytest.fixture
def intake(intake_over):
    """The three single-sentence spans of DOC_TEXT."""
    return intake_over(DOC_TEXT)


async def test_ws1_reversed_propositions_are_not_merged_at_intake(intake, config):
    """"Alder acquired Birch" and "Birch acquired Alder" share every token
    and say opposite things. They are two premises, not one."""
    record, dag, (alder_span, birch_span, _) = intake
    results = await record(
        {"text": "Alder acquired Birch in the merger.", "span_refs": [alder_span]},
        {"text": "Birch acquired Alder in the merger.", "span_refs": [birch_span]},
    )
    assert not any(r.get("duplicate") for r in results)
    assert results[0]["premise_id"] != results[1]["premise_id"]
    assert len(dag.nodes_for_session(config.session_id, tier=1)) == 2


async def test_ws3_transform_note_does_not_excuse_an_unrelated_wrong_number(intake, config):
    """A note explaining a unit conversion must not let a different, wrong
    figure (the 1975 here appears in no source) ride in with it. There is no
    transform_note any more: the premise is checked against its span, whole."""
    record, dag, (_, _, mons_span) = intake
    text = "Olympus Mons is about 13.6 miles tall and was first measured in 1975."
    results = await record({"text": text, "span_refs": [mons_span]})
    assert "error" in results[0]
    assert "'1975'" in results[0]["error"] and "'13.6'" in results[0]["error"]
    assert "computes finding" in results[0]["error"]
    assert dag.nodes_for_session(config.session_id, tier=1) == []


async def test_ws3_the_transform_note_field_is_gone(intake, config):
    record, dag, (_, _, mons_span) = intake
    with pytest.raises(AssertionError):  # the tool call itself is invalid now
        await record(
            {
                "text": "Olympus Mons is about 13.6 miles tall.",
                "span_refs": [mons_span],
                "transform_note": "21.9 km x 0.621371 = 13.6 mi",
            }
        )
    assert dag.nodes_for_session(config.session_id, tier=1) == []


# -- G1: intake dedup merges different facts ----------------------------------

# Each pair differs by one content word, or by which entity did what. The
# two sentences say different things, so intake must keep two premises: a
# merge attaches the second sentence's span to the first premise as
# corroboration, raising its credence on evidence that says the opposite.
DIFFERENT_FACTS = {
    "negation": (
        "The vaccine is safe for children under five.",
        "The vaccine is not safe for children under five.",
    ),
    "negation in a short sentence": (
        "The Calder vaccine is safe.",
        "The Calder vaccine is not safe.",
    ),
    "antonym": (
        "Revenue at Alder Corp rose 12 percent in fiscal 2025 compared with 2024.",
        "Revenue at Alder Corp fell 12 percent in fiscal 2025 compared with 2024.",
    ),
    "entity": (
        "The drug was approved by the FDA in March 2024 for adults with severe asthma.",
        "The drug was approved by the EMA in March 2024 for adults with severe asthma.",
    ),
    "affixed negation": (
        "The Calder study found the treatment was effective in patients over 65 years old.",
        "The Calder study found the treatment was ineffective in patients over 65 years old.",
    ),
    "subject and object swapped in a long sentence": (
        "Alder acquired Birch in the 2019 merger that was approved by regulators in Europe.",
        "Birch acquired Alder in the 2019 merger that was approved by regulators in Europe.",
    ),
    "direction": (
        "The central bank said inflation will stay above the target through the end of 2025.",
        "The central bank said inflation will stay below the target through the end of 2025.",
    ),
    "modality": (
        "The central bank said that inflation may fall before the end of the year 2025.",
        "The central bank said that inflation will fall before the end of the year 2025.",
    ),
}


@pytest.mark.parametrize("kind", sorted(DIFFERENT_FACTS))
async def test_g1_different_facts_are_not_merged_at_intake(kind, intake_over, config):
    first, second = DIFFERENT_FACTS[kind]
    record, dag, (first_span, second_span) = intake_over(f"{first}\n\n{second}")
    results = await record(
        {"text": first, "span_refs": [first_span]},
        {"text": second, "span_refs": [second_span]},
    )
    assert not any("error" in r for r in results), results
    assert not any(r.get("duplicate") for r in results)
    assert len(dag.nodes_for_session(config.session_id, tier=1)) == 2


async def test_g1_the_same_fact_reworded_only_in_articles_and_case_still_merges(
    intake_over, config
):
    """The guard on the other side of the G1 fix: dropping an article,
    changing case or punctuation is the same proposition, and its span is
    corroboration. Passes before the fix and must pass after it."""
    record, dag, (first_span, second_span) = intake_over(
        "The Calder bridge is painted green.\n\nCalder Bridge is painted green"
    )
    results = await record(
        {"text": "The Calder bridge is painted green.", "span_refs": [first_span]},
        {"text": "Calder Bridge is painted green", "span_refs": [second_span]},
    )
    assert results[1].get("duplicate") and results[1]["premise_id"] == results[0]["premise_id"]
    assert len(dag.nodes_for_session(config.session_id, tier=1)) == 1


async def test_g1_an_article_swap_in_a_short_sentence_merges(intake_over, config):
    """"The" for "A" changes nothing a premise says. In a five-word sentence
    the article is a large enough share of the tokens that the level-2
    overlap test splits the pair; level 3 compares content words only."""
    record, dag, (first_span, second_span) = intake_over(
        "The Calder bridge is green.\n\nA Calder bridge is green."
    )
    results = await record(
        {"text": "The Calder bridge is green.", "span_refs": [first_span]},
        {"text": "A Calder bridge is green.", "span_refs": [second_span]},
    )
    assert not any("error" in r for r in results), results
    assert results[1].get("duplicate") and results[1]["premise_id"] == results[0]["premise_id"]
    assert len(dag.nodes_for_session(config.session_id, tier=1)) == 1


async def test_g1_contradicting_sources_can_be_recorded_as_a_conflict(intake_over, db, config):
    """What the merge used to make impossible. "Rose" and "fell" are two
    premises, so a conflict can be declared between them — and then neither
    is believed as it would be alone. Merged, the second source's span was
    attached to the first premise and RAISED its credence."""
    rose, fell = DIFFERENT_FACTS["antonym"]
    record, dag, (rose_span, fell_span) = intake_over(f"{rose}\n\n{fell}")
    results = await record(
        {"text": rose, "span_refs": [rose_span]}, {"text": fell, "span_refs": [fell_span]}
    )
    p_rose, p_fell = (r["premise_id"] for r in results)
    sid = config.session_id
    settings = credence_settings(config.model_copy(update=CURRENT_BEHAVIOUR))
    alone = compute_credences(db, sid, **settings).nodes[p_rose].credence

    dag.add_edge(sid, p_rose, p_fell, "contradicts", {"note": "opposite directions"})
    report = compute_credences(db, sid, **settings)
    for premise in (p_rose, p_fell):
        assert report.nodes[premise].conflicted
        assert report.nodes[premise].credence < alone


# -- E2: quantity matching at premise intake ----------------------------------


async def test_e2_signed_figure_is_not_contained_in_unsigned(intake_over, config):
    record, dag, (span,) = intake_over("Marlow recorded a change of 12,400 units.")
    result, = await record({"text": "Marlow recorded a change of -12,400 units.",
                            "span_refs": [span]})
    assert "'-12400'" in result.get("error", "")
    assert not dag.nodes_for_session(config.session_id, tier=1)


async def test_e2_grouped_decimals_differ(intake_over, config):
    # The dedup tokeniser already sees different fractional digits. It is
    # containment that currently accepts the wrong value here.
    record, dag, (span,) = intake_over("Marlow recorded a change of 3,260.5 units.")
    result, = await record({"text": "Marlow recorded a change of 3,260.9 units.",
                            "span_refs": [span]})
    assert "'3260.9'" in result.get("error", "")
    assert not dag.nodes_for_session(config.session_id, tier=1)


@pytest.mark.parametrize("same_batch", [True, False])
async def test_e2_negative_and_positive_are_not_merged(intake_over, config, same_batch):
    first = "Marlow recorded a change of 5 units."
    second = "Marlow recorded a change of -5 units."
    record, dag, (a, b) = intake_over(f"{first}\n\n{second}")
    positive = {"text": first, "span_refs": [a]}
    negative = {"text": second, "span_refs": [b]}
    if same_batch:
        results = await record(positive, negative)
    else:
        results = await record(positive) + await record(negative)
    assert results[0]["premise_id"] != results[1]["premise_id"]
    assert len(dag.nodes_for_session(config.session_id, tier=1)) == 2


async def test_e2_legacy_intake_and_current_rescoring(intake_over, config, monkeypatch, capsys):
    with monkeypatch.context() as legacy:
        legacy.setitem(CURRENT_BEHAVIOUR, "quantities", 0)
        record, _, (span,) = intake_over("Marlow recorded a change of 12,400 units.")
        result, = await record({"text": "Marlow recorded a change of -12,400 units.",
                                "span_refs": [span]})
        assert "premise_id" in result

    args = ["verify", config.session_id, "--data-dir", str(config.data_dir), "--json"]
    assert cli.main(args) == cli.EXIT_OK
    assert json.loads(capsys.readouterr().out)["violations"] == []
    assert cli.main([*args, "--rescore-with", "current"]) != cli.EXIT_OK
    violation, = json.loads(capsys.readouterr().out)["violations"]
    assert violation["check"] == "containment" and "-12400" in violation["detail"]
    assert cli.main(args) == cli.EXIT_OK


async def test_e2_current_verification_accepts_equal_decimal_values(intake_over, config, capsys):
    text = "Marlow recorded a change of -3260.5 units."
    record, dag, (first, second) = intake_over(
        text + "\n\nMarlow recorded a change of −3,260.50 units."
    )
    initial, = await record({"text": text, "span_refs": [first]})
    repeat, = await record({"text": text, "span_refs": [second]})
    assert repeat["duplicate"] and repeat["premise_id"] == initial["premise_id"]
    edges = dag.edges_for_session(config.session_id)
    assert len([e for e in edges if e["edge_type"] == "extracts"]) == 2
    args = ["verify", config.session_id, "--data-dir", str(config.data_dir), "--json"]
    assert cli.main(args) == cli.EXIT_OK
    assert json.loads(capsys.readouterr().out)["violations"] == []


# -- E8: case creation and export scope ---------------------------------------


def _seed_unrelated_session(data_dir, marker: str) -> str:
    """Add a second, unrelated session whose query, document, span, caches and
    blobs all carry `marker`."""
    from parsec.config import RealClock, RunConfig
    from parsec.store.blobs import BlobStore
    from parsec.store.documents import DocumentStore
    from parsec.store.event_log import EventLog
    from parsec.store.sessions import SessionStore
    from parsec.store.spans import SpanStore

    conn = open_db(data_dir / "parsec.db")
    blobs = BlobStore(data_dir / "blobs")
    clock = RealClock()
    other_id = "unrelated-session-b"
    other_cfg = RunConfig(session_id=other_id, query=f"Unrelated query {marker}")
    sessions = SessionStore(conn, clock)
    sessions.create(other_cfg)

    raw = f"<html><body>Secret text {marker}</body></html>".encode()
    doc_hash = ids.doc_hash(raw)
    blobs.put(raw)
    text = f"Secret extracted text {marker}"
    text_blob = blobs.put(text)
    url = f"https://secret.example/{marker}"
    docs = DocumentStore(conn, clock)
    docs.put_document(doc_hash, url, "text/html", 200, len(raw), text_blob, {"title": marker})
    docs.cache_put(ids.cache_key(url), url, doc_hash, "record")
    SpanStore(conn).put_spans(doc_hash, [(ids.span_id(doc_hash, 0, len(text)), 0, len(text), text)])

    ev = EventLog(conn, clock)
    ev.append(
        other_id, "tool:fetch", EventType.FETCH_PERFORMED,
        {"cache_key": ids.cache_key(url), "doc_hash": doc_hash, "url": url,
         "status_code": 200, "outcome": "ok"},
    )
    ans_blob = blobs.put(f"Secret answer {marker}")
    sessions.finish(other_id, "done", ans_blob)
    conn.execute(
        "INSERT OR REPLACE INTO search_cache (provider, query_norm, fetched_ts, response_json)"
        " VALUES (?,?,?,?)",
        ("brave", f"secret {marker}", "2026-01-01T00:00:00+00:00",
         json.dumps([{"title": marker, "url": url, "snippet": marker, "rank": 1}])),
    )
    conn.execute(
        "INSERT OR REPLACE INTO robots_cache (domain, fetched_ts, robots_txt) VALUES (?,?,?)",
        ("secret.example", "2026-01-01T00:00:00+00:00", f"# {marker}\nUser-agent: *\nAllow: /\n"),
    )
    conn.commit()
    conn.close()
    return other_id


def test_e8_case_contains_only_its_session(tmp_path, capsys):
    """Making a case from session A must export only session A and its
    referenced records/blobs — never an unrelated session B in the same
    data directory."""
    import asyncio

    from parsec.config import RealClock
    from parsec.evals.case import copy_corpus
    from parsec.replay import run_replay
    from parsec.store.blobs import BlobStore

    data_dir = tmp_path / "data"
    assert cli.main(["demo", "--data-dir", str(data_dir)]) == cli.EXIT_OK
    conn = open_db(data_dir / "parsec.db")
    session_a = conn.execute("SELECT session_id FROM sessions").fetchone()["session_id"]
    conn.close()

    marker = "E8-SECRET-MARKER-9f3a"
    _seed_unrelated_session(data_dir, marker)
    fixtures = tmp_path / "queries.json"
    fixtures.write_text("{}\n", encoding="utf-8")
    case_dir = tmp_path / "case-a"
    capsys.readouterr()

    code = cli.main(
        [
            "eval", "make-case", session_a,
            "--data-dir", str(data_dir),
            "--fixtures", str(fixtures),
            "--out", str(case_dir),
        ]
    )
    assert code == cli.EXIT_OK
    assert (case_dir / "corpus" / "manifest.json").is_file()
    assert not (case_dir / "data").exists()

    marker_bytes = marker.encode("utf-8")
    leaks = [
        str(p.relative_to(case_dir))
        for p in sorted(case_dir.rglob("*"))
        if p.is_file() and marker_bytes in p.read_bytes()
    ]
    assert leaks == []

    rebuilt = copy_corpus(case_dir, tmp_path / "rebuilt")
    rebuilt_conn = open_db(rebuilt / "parsec.db")
    try:
        outcome = asyncio.run(
            run_replay(rebuilt_conn, BlobStore(rebuilt / "blobs"), RealClock(), session_a)
        )
        assert outcome.verified, outcome.first_divergence
    finally:
        rebuilt_conn.close()


def test_e8_export_case_refuses_unscoped_multi_session_data(tmp_path, capsys):
    """`eval export-case` on an old-style case whose data/ holds more than one
    session must refuse unless --full-archive is passed."""
    case_dir = tmp_path / "old-case"
    data_dir = case_dir / "data"
    assert cli.main(["demo", "--data-dir", str(data_dir)]) == cli.EXIT_OK
    _seed_unrelated_session(data_dir, "E8-UNSCOPED-MARKER")
    capsys.readouterr()

    code = cli.main(["eval", "export-case", str(case_dir)])
    assert code == cli.EXIT_USAGE
    assert not (case_dir / "corpus").exists()


# -- Fetcher & robots hardening -----------------------------------------------


@pytest.mark.xfail(strict=True, reason="fetcher-hardening: SSRF and redirect validation")
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
        "http://[::1]/secret",
        "http://localhost/local",
        "https://public.test/redirect-to-metadata",
    ],
)
async def test_fetcher_blocks_private_targets_and_redirects(url, db, blobs, clock):
    """Fetcher must refuse non-http(s) schemes, loopback/private/link-local
    IPs, localhost names, and redirects to any of them before sending a
    request to the blocked target."""
    import httpx

    from parsec.config import CacheMode
    from parsec.retrieval.fetcher import Fetcher

    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if str(request.url) == "https://public.test/redirect-to-metadata":
            return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data/"})
        return httpx.Response(200, text="sensitive")

    fetcher = Fetcher(
        DocumentStore(db, clock), blobs, clock, CacheMode.RECORD,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(Exception):  # noqa: B017
        await fetcher.fetch(url)
    assert not any("169.254.169.254" in u or "127.0.0.1" in u or "10.0.0.1" in u for u in seen)


@pytest.mark.xfail(strict=True, reason="fetcher-hardening: transient 5xx must not poison cache")
async def test_fetcher_does_not_cache_transient_503(db, blobs, clock):
    """A transient 503 response must not be cached in cache_index so a
    subsequent live-prefer-cache fetch retries and gets the recovered page."""
    import httpx

    from parsec.config import CacheMode
    from parsec.retrieval.fetcher import Fetcher

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(
            200,
            content=b"<html><body><p>Recovered page content.</p></body></html>",
            headers={"content-type": "text/html"},
        )

    transport = httpx.MockTransport(handler)
    docs = DocumentStore(db, clock)
    f1 = Fetcher(docs, blobs, clock, CacheMode.LIVE_PREFER_CACHE, transport=transport)
    with pytest.raises(Exception):  # noqa: B017
        await f1.fetch("https://example.test/flaky")

    f2 = Fetcher(docs, blobs, clock, CacheMode.LIVE_PREFER_CACHE, transport=transport)
    doc = await f2.fetch("https://example.test/flaky")
    assert calls == 2
    assert doc.status_code == 200
    assert "Recovered page content." in doc.text


@pytest.mark.xfail(strict=True, reason="fetcher-hardening: response body size cap")
async def test_fetcher_rejects_oversized_body(db, blobs, clock):
    """A response exceeding the size cap (e.g. 12 MB) must be rejected without
    archiving the body into the blob store."""
    import httpx

    from parsec.config import CacheMode
    from parsec.retrieval.fetcher import Fetcher

    big = b"A" * (12 * 1024 * 1024)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=big, headers={"content-type": "text/plain"})

    fetcher = Fetcher(
        DocumentStore(db, clock), blobs, clock, CacheMode.RECORD,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(Exception):  # noqa: B017
        await fetcher.fetch("https://example.test/huge")
    assert list(blobs.root.glob("*/*")) == []


@pytest.mark.xfail(strict=True, reason="fetcher-hardening: RFC 9309 robots 5xx/unreachable disallow")
@pytest.mark.parametrize("mode", ["503", "network_error"])
async def test_robots_5xx_and_unreachable_disallow(mode, db, clock):
    """Per RFC 9309, a 5xx or unreachable robots.txt must be treated as full
    disallow (and not cached as allow)."""
    import httpx

    from parsec.retrieval.robots import RobotsPolicy

    def handler(request: httpx.Request) -> httpx.Response:
        if mode == "503":
            return httpx.Response(503, text="server error")
        raise httpx.ConnectError("connection refused")

    policy = RobotsPolicy(
        db, clock, "parsec-research-harness/0.1", transport=httpx.MockTransport(handler)
    )
    decision = await policy.check("https://example.test/article")
    assert not decision.allowed
    assert db.execute("SELECT COUNT(*) FROM robots_cache").fetchone()[0] == 0


@pytest.mark.xfail(strict=True, reason="fetcher-hardening: wall-clock deadline on live tool dispatch")
async def test_tool_dispatch_is_cut_at_wall_clock_budget(db, blobs, event_log, ledger, sessions, config, clock):
    """A hanging live tool call must be cancelled at the remaining wall-clock
    budget instead of hanging past max_wall_seconds."""
    import asyncio

    from pydantic import BaseModel

    from parsec.config import CacheMode

    class _Empty(BaseModel):
        pass

    class _HangingTool:
        name = "hang"
        description = "hangs"
        input_model = _Empty
        max_context_chars = 200
        cancelled = False

        async def run(self, input: _Empty, ctx: ToolContext) -> tuple[dict, str]:
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            return {}, "done"

    live_cfg = config.model_copy(update={"adapter": "anthropic", "cache_mode": CacheMode.RECORD})
    sessions.create(live_cfg)
    tool = _HangingTool()
    registry = ToolRegistry([tool])
    registry.wall_budget = lambda: (299.95, 300.0)  # 0.05s remaining
    ctx = ToolContext(db, blobs, event_log, ledger, live_cfg, clock)

    result = await asyncio.wait_for(
        registry.dispatch(ToolIntent(tool_use_id="tu1", tool_name="hang", input={}), ctx),
        timeout=1.0,
    )
    assert not result.ok
    assert tool.cancelled
    assert "wall-clock" in (result.error or "").lower()
