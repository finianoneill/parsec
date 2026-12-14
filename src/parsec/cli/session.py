"""Session inspection, replay, verification, diff, refresh, watch, fork and judge commands."""

from __future__ import annotations

import asyncio
import json

from rich.markup import escape
from rich.table import Table

import parsec.cli as cli
from parsec.awake import keep_awake
from parsec.cli.render import _warn_version_skew, display_answer
from parsec.config import CURRENT_BEHAVIOUR, behaviour_level
from parsec.store.coverage import CoverageLedger
from parsec.store.documents import DocumentStore
from parsec.store.event_log import EventLog
from parsec.store.ledger import Ledger
from parsec.store.notebook import Notebook
from parsec.store.sessions import SessionStore
from parsec.store.spans import SpanStore


def cmd_replay(args) -> int:
    from parsec.replay import run_replay

    clock = cli.RealClock()
    conn, blobs = cli._open(args.data_dir)
    row = SessionStore(conn, clock).get(args.session_id)
    if row is None:
        cli.console.print(f"[red]unknown session {args.session_id}[/red]")
        return cli.EXIT_USAGE
    _warn_version_skew(row)
    outcome = asyncio.run(run_replay(conn, blobs, clock, args.session_id))
    cli.console.print(f"replayed as {outcome.result.session_id} · status {outcome.result.status}")
    if args.no_verify:
        return cli.EXIT_OK
    if outcome.verified:
        cli.console.print("[green]verified: projections and answer bytes identical[/green]")
        return cli.EXIT_OK
    cli.console.print("[red]replay verification FAILED[/red]")
    if not outcome.projections_match:
        cli.console.print(f"projection divergence:\n{outcome.first_divergence}")
    if not outcome.answers_match:
        cli.console.print("answer blobs differ")
    return cli.EXIT_ERROR


def cmd_verify(args) -> int:
    from parsec.verify.credence import (
        annotate,
        compute_credences,
        credence_settings,
        render_tier,
    )
    from parsec.verify.nli import make_grounded_checker
    from parsec.verify.omission import detect_omissions
    from parsec.verify.structural import verify_session

    clock = cli.RealClock()
    conn, blobs = cli._open(args.data_dir)
    store = SessionStore(conn, clock)
    if store.get(args.session_id) is None:
        cli.console.print(f"[red]unknown session {args.session_id}[/red]")
        return cli.EXIT_USAGE
    session_config = store.get_config(args.session_id)
    # A recording is verified under the behaviour it was recorded with, so the
    # verdict it got at run time is the verdict it gets now. --rescore-with
    # current applies today's checks instead; it never changes the recording.
    behaviour = CURRENT_BEHAVIOUR if args.rescore_with == "current" else session_config.model_dump()
    report = verify_session(
        conn, blobs, args.session_id,
        nli_checker=make_grounded_checker(session_config.nli_checker),
        sentence_check=behaviour_level(behaviour["sentence_check"]) >= 1,
        derivations=behaviour_level(behaviour["derivations"]),
        recency=behaviour_level(behaviour["recency"]),
        quantities=behaviour_level(behaviour["quantities"]),
    )
    credence = compute_credences(
        conn,
        args.session_id,
        **{
            **credence_settings(session_config),
            "claim_credence": behaviour_level(behaviour["claim_credence"]),
            "recency": behaviour_level(behaviour["recency"]),
        },
        # Read-only: verify inspects a recording, it must never rewrite the
        # credences the run itself persisted (calibration labels read them).
        persist=False,
    )
    omissions = detect_omissions(conn, EventLog(conn, clock), args.session_id)
    if args.as_json:
        payload = report.to_payload()
        payload["credence"] = {
            "flagged_claims": credence.flagged_claims,
            "tiers": {nid: render_tier(nc.credence) for nid, nc in sorted(credence.nodes.items())},
            # M10 uncertainty provenance: "conflicting sources", "possibly
            # stale", "superseded", "single source" — straight from the graph
            "provenance": {nid: annotate(nc) for nid, nc in sorted(credence.nodes.items())},
        }
        if credence.source_reliability:
            payload["credence"]["source_reliability"] = credence.source_reliability
        payload["omissions"] = omissions.to_payload()
        print(json.dumps(payload))
    else:
        cli.console.print(
            f"checked {report.checked_claims} claims, {report.checked_premises} premises, "
            f"{report.checked_spans} spans"
        )
        if report.ok:
            cli.console.print("[green]verification passed: every claim traces to intact spans[/green]")
        else:
            table = Table("check", "subject", "detail")
            for v in report.violations:
                table.add_row(v.check, v.subject, v.detail)
            cli.console.print(table)
        for v in report.advisories:
            cli.console.print(f"[yellow]advisory ({v.check}):[/yellow] {v.subject} — {v.detail}")
        if credence.flagged_claims:
            cli.console.print(
                f"[yellow]{len(credence.flagged_claims)} claims below the stakes threshold[/yellow]"
            )
        for nid, nc in sorted(credence.nodes.items()):
            if nc.conflicted or nc.superseded_by or nc.stale or nc.undated or nc.unverified:
                cli.console.print(f"[yellow]{annotate(nc)}:[/yellow] {nid}")
        for dom, provenance in sorted(credence.source_reliability.items()):
            cli.console.print(f"[dim]reliability {dom}: {provenance}[/dim]")
        if not omissions.empty:
            for d in omissions.unused_documents:
                cli.console.print(f"[yellow]consulted but unused:[/yellow] {d['url']}")
            for p in omissions.uncited_premises:
                cli.console.print(f"[yellow]recorded but uncited:[/yellow] {p['text']}")
    return cli.EXIT_OK if report.ok else cli.EXIT_PARTIAL


def cmd_diff(args) -> int:
    from parsec.verify.diff import diff_sessions

    clock = cli.RealClock()
    conn, _blobs = cli._open(args.data_dir)
    store = SessionStore(conn, clock)
    for sid in (args.session_a, args.session_b):
        if store.get(sid) is None:
            cli.console.print(f"[red]unknown session {sid}[/red]")
            return cli.EXIT_USAGE
    report = diff_sessions(conn, args.session_a, args.session_b, epsilon=args.epsilon)
    if args.as_json:
        print(json.dumps(report.to_payload()))
        return cli.EXIT_OK if report.unchanged else cli.EXIT_PARTIAL
    _render_diff(report)
    return cli.EXIT_OK if report.unchanged else cli.EXIT_PARTIAL


def _render_diff(report) -> None:
    """Human render of a DiffReport — shared by `parsec diff` and the diff
    `parsec refresh` emits at the end of its run.

    Session ids, queries, claim/premise text, and URLs are session-controlled
    — escape them so brackets can't restyle or break the render (same reason
    display_answer returns Text)."""
    cli.console.print(f"[bold]{escape(report.session_a)}[/bold] → [bold]{escape(report.session_b)}[/bold]")
    if report.query_a != report.query_b:
        cli.console.print(
            f"[yellow]queries differ — comparing anyway[/yellow]\n"
            f"[dim]A: {escape(report.query_a)}\nB: {escape(report.query_b)}[/dim]"
        )
    if report.rescored_under:
        versions = ", ".join(f"{k} {v}" for k, v in sorted(report.rescored_under.items()))
        cli.console.print(
            f"[dim]the sessions were recorded under different credence versions; both are "
            f"re-scored here under {versions}[/dim]"
        )
    if report.config_skew:
        cli.console.print(
            "[yellow]credence-relevant config differs between the sessions — part of "
            "any credence delta may be config, not evidence[/yellow]"
        )
    counts = report.counts
    cli.console.print(
        "[dim]"
        + " · ".join(f"{counts[s]} {s}" for s in ("held", "strengthened", "weakened", "superseded", "new", "retracted"))
        + "[/dim]"
    )
    changed = [c for c in report.claims if c.status != "held"]
    if changed:
        table = Table("status", "claim", "confidence", "why")
        for c in changed:
            color = {
                "superseded": "red", "weakened": "red", "retracted": "yellow",
                "strengthened": "green", "new": "green",
            }[c.status]
            match_note = f" [dim](fuzzy {c.similarity:.2f})[/dim]" if c.match == "fuzzy" else ""
            table.add_row(
                f"[{color}]{c.status}[/{color}]",
                escape(c.text[:70]) + match_note,
                escape(f"{c.provenance_a or '—'} → {c.provenance_b or '—'}"),
                escape("; ".join(c.drivers[:3])),
            )
        cli.console.print(table)
    else:
        cli.console.print("[green]every claim held — no material changes[/green]")
    if report.documents:
        doc_table = Table("source", "change")
        for d in report.documents:
            doc_table.add_row(escape(d.url), d.status + (" (content differs at the same URL)" if d.status == "changed" else ""))
        cli.console.print(doc_table)


def cmd_refresh(args) -> int:
    from parsec.refresh import run_refresh
    from parsec.verify.diff import diff_sessions

    clock = cli.RealClock()
    conn, blobs = cli._open(args.data_dir)
    store = SessionStore(conn, clock)
    row = store.get(args.session_id)
    if row is None:
        cli.console.print(f"[red]unknown session {args.session_id}[/red]")
        return cli.EXIT_USAGE
    _warn_version_skew(row)
    config = store.get_config(args.session_id)
    live_adapter = cli.make_adapter(config)
    with keep_awake(args.keep_awake):
        result = asyncio.run(
            run_refresh(
                conn, blobs, clock, args.session_id, live_adapter,
                fetch_transport=cli.fetch_transport, refresh_all=args.refresh_all,
            )
        )
    if result.status not in ("done", "partial"):
        cli.console.print(
            f"[red]refresh run {result.session_id} ended {result.status} — no diff emitted[/red]"
        )
        return cli.EXIT_ERROR

    report = diff_sessions(conn, args.session_id, result.session_id, epsilon=args.epsilon)
    material = not report.unchanged or result.status != "done"
    if args.as_json:
        print(
            json.dumps(
                {
                    "session_id": result.session_id,
                    "status": result.status,
                    "answer": result.answer,
                    "coverage": result.coverage,
                    "diff": report.to_payload(),
                }
            )
        )
        return cli.EXIT_PARTIAL if material else cli.EXIT_OK
    cli.console.print(
        f"[dim]refreshed as {result.session_id} · {result.status} · {result.turns} turns[/dim]\n"
    )
    _render_diff(report)
    if result.status != "done":
        cli.console.print(
            f"[yellow]refresh run finished {result.status} — the diff may be missing evidence[/yellow]"
        )
    return cli.EXIT_PARTIAL if material else cli.EXIT_OK


def cmd_watch(args) -> int:
    from parsec.watch import WatchRound, format_duration, run_watch

    clock = cli.RealClock()
    conn, blobs = cli._open(args.data_dir)
    store = SessionStore(conn, clock)
    row = store.get(args.session_id)
    if row is None:
        cli.console.print(f"[red]unknown session {args.session_id}[/red]")
        return cli.EXIT_USAGE
    _warn_version_skew(row)
    labels_path = args.labels or (args.data_dir / "watch-labels.json")
    unbounded = args.every is not None and args.rounds is None
    seen: list[WatchRound] = []  # survives a Ctrl-C mid-sleep

    def on_round(rnd: WatchRound) -> None:
        seen.append(rnd)
        if args.as_json:
            print(json.dumps(rnd.to_payload()), flush=True)
            return
        head = f"round {rnd.index}: {escape(rnd.parent_session_id)} → {escape(rnd.session_id)}"
        if rnd.material:
            cli.console.print(f"\n[bold]{head}[/bold] · {rnd.status} · [yellow]material change[/yellow]")
            _render_diff(rnd.report)
            if rnd.status != "done":
                cli.console.print(
                    f"[yellow]refresh finished {rnd.status} — the diff may be missing evidence[/yellow]"
                )
        else:
            cli.console.print(f"[dim]{head} · unchanged ({rnd.report.counts['held']} held)[/dim]")
        if rnd.labels:
            held = sum(1 for lb in rnd.labels if lb["label"] == 1)
            cli.console.print(
                f"[dim]labels: +{len(rnd.labels)} ({held} held, {len(rnd.labels) - held} overturned)"
                f" → {escape(str(labels_path))}[/dim]"
            )
        if args.every is not None and (unbounded or rnd.index < args.rounds):
            cli.console.print(f"[dim]next check in {format_duration(args.every)} (Ctrl-C to stop)[/dim]")

    try:
        with keep_awake(args.keep_awake):
            summary = asyncio.run(
                run_watch(
                    conn, blobs, clock, args.session_id,
                    cli.make_adapter, fetch_transport=cli.fetch_transport,
                    refresh_all=args.refresh_all, epsilon=args.epsilon,
                    every_s=args.every, rounds=args.rounds,
                    labels_path=labels_path, on_round=on_round,
                )
            )
    except KeyboardInterrupt:
        if not args.as_json:
            cli.console.print(f"\n[dim]watch stopped after {len(seen)} round(s)[/dim]")
        return cli.EXIT_PARTIAL if any(r.material for r in seen) else cli.EXIT_OK

    if args.as_json:
        print(json.dumps(summary.to_payload()), flush=True)
    else:
        cli.console.print(
            f"\n[dim]{len(summary.rounds)} round(s) · "
            f"{sum(1 for r in summary.rounds if r.material)} material · "
            f"{summary.labels_total} labels in {escape(str(labels_path))} "
            f"(`parsec calibrate {escape(str(labels_path))}`)[/dim]"
        )
    if summary.error:
        # --json stdout stays one JSON document per line: the summary line
        # already carries `error`, so the human message is human-mode only.
        if not args.as_json:
            cli.console.print(f"[red]{escape(summary.error)} — watch stopped[/red]")
        return cli.EXIT_ERROR
    return cli.EXIT_PARTIAL if summary.material else cli.EXIT_OK


def cmd_sessions(args) -> int:
    clock = cli.RealClock()
    conn, blobs = cli._open(args.data_dir)
    store = SessionStore(conn, clock)
    ledger = Ledger(conn, clock)
    if args.sessions_command == "list":
        table = Table("session", "status", "query", "usd", "tokens", "created")
        for listed in store.list():
            totals = ledger.totals(listed["session_id"])
            tokens = int(sum(totals.get(c, 0) for c in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens")))
            table.add_row(
                listed["session_id"],
                listed["status"],
                listed["query"][:50],
                f"{totals.get('usd', 0.0):.4f}",
                str(tokens),
                listed["created_ts"],
            )
        cli.console.print(table)
        return cli.EXIT_OK
    row = store.get(args.session_id)
    if row is None:
        cli.console.print(f"[red]unknown session {args.session_id}[/red]")
        return cli.EXIT_USAGE
    cli.console.print_json(row["config_json"])
    cli.console.print(ledger.totals(args.session_id))
    by_stream = ledger.totals_by_stream(args.session_id)
    if by_stream:
        stream_table = Table("stream", "usd", "in", "out", "cache", "wall_ms")
        for stream_id in sorted(by_stream):
            t = by_stream[stream_id]
            cached = int(t.get("cache_read_tokens", 0) + t.get("cache_creation_tokens", 0))
            stream_table.add_row(
                stream_id,
                f"{t.get('usd', 0.0):.4f}",
                str(int(t.get("input_tokens", 0))),
                str(int(t.get("output_tokens", 0))),
                str(cached),
                str(int(t.get("wall_ms", 0))),
            )
        cli.console.print(stream_table)
    n_events = conn.execute(
        "SELECT COUNT(*) FROM events WHERE session_id=?", (args.session_id,)
    ).fetchone()[0]
    cli.console.print(f"{n_events} events")
    coverage_rows = CoverageLedger(conn, EventLog(conn, clock)).all(args.session_id)
    if coverage_rows:
        table = Table("sq", "status", "question", "reason")
        for c in coverage_rows:
            table.add_row(c["sq_id"], c["status"], c["question"][:60], c["reason"] or "")
        cli.console.print(table)
    if row["answer_blob"]:
        cli.console.print(display_answer(blobs.get_text(row["answer_blob"])))
    return cli.EXIT_OK


def cmd_fork(args) -> int:
    from parsec.fork import run_fork

    clock = cli.RealClock()
    conn, blobs = cli._open(args.data_dir)
    row = SessionStore(conn, clock).get(args.session_id)
    if row is None:
        cli.console.print(f"[red]unknown session {args.session_id}[/red]")
        return cli.EXIT_USAGE
    _warn_version_skew(row)
    config = SessionStore(conn, clock).get_config(args.session_id)
    live_adapter = cli.make_adapter(config)
    with keep_awake(args.keep_awake):
        result = asyncio.run(
            run_fork(
                conn, blobs, clock, args.session_id, args.at_call, live_adapter,
                fetch_transport=cli.fetch_transport, steer=args.steer,
            )
        )
    if args.as_json:
        print(json.dumps({"session_id": result.session_id, "status": result.status, "answer": result.answer}))
    else:
        cli.console.print(display_answer(result.answer))
        cli.console.print(f"\n[dim]forked as {result.session_id} · {result.status} · {result.turns} turns[/dim]")
    return cli.EXIT_OK if result.status == "done" else cli.EXIT_PARTIAL


def cmd_judge(args) -> int:
    from parsec.gateway.openai_adapter import OpenAIAdapter
    from parsec.verify.judge_pass import judge_pass

    clock = cli.RealClock()
    conn, _blobs = cli._open(args.data_dir)
    if SessionStore(conn, clock).get(args.session_id) is None:
        cli.console.print(f"[red]unknown session {args.session_id}[/red]")
        return cli.EXIT_USAGE
    adapter = OpenAIAdapter()
    judgments = asyncio.run(
        judge_pass(conn, EventLog(conn, clock), args.session_id, adapter, args.judge_model)
    )
    if not judgments:
        cli.console.print("no deduces/induces derivations to judge")
        return cli.EXIT_OK
    table = Table("finding", "edge", "score", "rationale")
    for j in judgments:
        table.add_row(
            j.finding_id, j.edge_type,
            "—" if j.score is None else f"{j.score:.2f}", j.rationale[:80],
        )
    cli.console.print(table)
    cli.console.print("[dim]advisory only — judge scores gate nothing (§6)[/dim]")
    return cli.EXIT_OK


def cmd_notebook(args) -> int:
    clock = cli.RealClock()
    conn, _blobs = cli._open(args.data_dir)
    if SessionStore(conn, clock).get(args.session_id) is None:
        cli.console.print(f"[red]unknown session {args.session_id}[/red]")
        return cli.EXIT_USAGE
    notebook = Notebook(conn, EventLog(conn, clock), clock)
    print(notebook.render(args.session_id))
    return cli.EXIT_OK


def cmd_spans(args) -> int:
    conn, _blobs = cli._open(args.data_dir)
    spans = SpanStore(conn)
    row = spans.get(args.span_id)
    if row is None:
        cli.console.print(f"[red]unknown span {args.span_id}[/red]")
        return cli.EXIT_USAGE
    doc = DocumentStore(conn, cli.RealClock()).get_document(row["doc_hash"])
    if doc is None:
        cli.console.print(f"[red]span {args.span_id} has no document row[/red]")
        return cli.EXIT_USAGE
    cli.console.print(f"[bold]{args.span_id}[/bold] — {doc['url']} (fetched {doc['fetched_ts']})")
    cli.console.print(row["text"])
    return cli.EXIT_OK
