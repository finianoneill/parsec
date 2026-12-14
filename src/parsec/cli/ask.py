"""`parsec ask` and `parsec demo` command handlers."""

from __future__ import annotations

import asyncio
import json
import signal
import sys
from pathlib import Path

import parsec.cli as cli
from parsec.awake import keep_awake
from parsec.cli.parser import build_parser
from parsec.cli.render import (
    SteeringReader,
    _coverage_rows,
    display_answer,
    format_coverage,
    handle_steer_line,
)
from parsec.config import (
    Budgets,
    CacheMode,
    ModelRetry,
    make_session_id,
    new_session_behaviour,
)
from parsec.loop.final_answer import CITED_ONLY
from parsec.store.ledger import Ledger


def cmd_ask(args) -> int:
    clock = cli.RealClock()
    conn, blobs = cli._open(args.data_dir)
    session_id = args.session_id or make_session_id(args.query, clock.now_iso())
    config = cli.RunConfig(
        **new_session_behaviour(clock.now_iso()),
        session_id=session_id,
        query=args.query,
        model=args.model,
        cache_mode=CacheMode(args.cache_mode),
        cache_strategy=args.cache_strategy,
        adapter=args.adapter,
        aws_region=args.aws_region,
        aws_profile=args.aws_profile,
        budgets=Budgets(
            max_usd=args.max_usd,
            max_total_tokens=args.max_tokens,
            max_wall_seconds=args.max_seconds,
            max_turns=args.max_turns,
            max_gap_rounds=args.max_gap_rounds,
            max_coverage_gap_rounds=args.max_coverage_gap_rounds,
            max_turns_per_subagent=args.max_turns_per_subagent,
            parallel_subagents=args.parallel,
        ),
        request_timeout_s=args.request_timeout,
        model_max_retries=args.model_max_retries,
        model_retry=ModelRetry(max_attempts=args.retry_attempts),
        data_dir=args.data_dir,
        search_fixtures=args.search_fixtures,
        search_provider=args.search_provider,
        searxng_url=args.searxng_url,
        respect_robots=not args.no_robots,
        contact=args.contact,
        brief_gate=args.brief_gate,
        cost_gate_threshold=args.cost_gate,
        nli_checker=args.nli_checker,
        learned_reliability=args.learned_reliability,
        calibration=(
            json.loads(args.calibration.read_text(encoding="utf-8"))
            if args.calibration
            else None
        ),
        answer_format=args.answer_format,
    )
    loop = cli._build_loop(config, conn, blobs, clock)

    # Activity view: narrates the run from the event stream (thinking, searches,
    # fetches, subagents, phases). Default on a terminal; --live forces it on,
    # --json disables it.
    live_view = None
    if not args.as_json and (args.live or sys.stdout.isatty()):
        from parsec.activity import ActivityView

        live_view = ActivityView(cli.console)
        live_view.__enter__()
        loop.event_log.listener = live_view.on_event
        loop.reporter = live_view.on_snapshot

    # Steering (§3): lines typed on stdin mid-run are injected into the next
    # model call without tearing down the turn.
    steering = None
    if sys.stdin.isatty() and not args.as_json:
        if config.brief_gate:
            cli.console.print(
                "[dim]brief gate: type 'approve' to dispatch, 'edit' to open the "
                "proposed brief in $EDITOR, or any other text to request changes[/dim]"
            )
        if config.cost_gate_threshold is not None:
            cli.console.print(
                "[dim]cost gate: at the threshold, type 'approve' to continue or "
                "any other text to wrap up with what was gathered[/dim]"
            )
        steering = SteeringReader(lambda text: handle_steer_line(loop, text))
        steering.start()
    elif config.brief_gate or config.cost_gate_threshold is not None:
        cli.console.print(
            "[yellow]a gate is configured but stdin is not interactive — an unanswered "
            "gate waits until the wall-clock budget[/yellow]"
        )

    # Graceful abort: the first Ctrl-C asks the loop to halt at its next
    # gate, so the run journals USER_ABORT and finishes the session row as
    # halted_user instead of leaving it 'running' forever. A second Ctrl-C
    # forces the old hard abort.
    def _on_sigint(signum, frame):
        if loop.halt_requested:
            raise KeyboardInterrupt
        loop.request_halt()
        cli.console.print("\n[yellow]halting at the next gate — Ctrl-C again to force quit[/yellow]")

    try:
        prev_sigint = signal.signal(signal.SIGINT, _on_sigint)
    except ValueError:  # not the main thread (embedded callers): keep default behavior
        prev_sigint = None
    try:
        with keep_awake(args.keep_awake) as awake:
            if args.keep_awake and not awake and not args.as_json:
                cli.console.print("[dim]keep-awake unavailable here (needs macOS caffeinate); continuing[/dim]")
            result = asyncio.run(loop.run())
    except KeyboardInterrupt:
        cli.console.print("[red]aborted[/red]")
        return cli.EXIT_ERROR
    finally:
        if prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
        if steering is not None:
            steering.stop()
        if live_view is not None:
            live_view.__exit__()
            loop.event_log.listener = None

    ledger = Ledger(conn, clock)
    totals = ledger.totals(session_id)
    coverage_rows = _coverage_rows(conn, clock, session_id)
    if args.as_json:
        print(
            json.dumps(
                {
                    "session_id": result.session_id,
                    "status": result.status,
                    "answer": result.answer,
                    "claims_total": result.claims_total,
                    "unresolved": result.unresolved,
                    "violations": result.violations,
                    "coverage": result.coverage,
                    "coverage_reasons": {
                        r["sq_id"]: r["reason"] for r in coverage_rows if r.get("reason")
                    },
                    "low_confidence": result.low_confidence,
                    "unused_sources": result.unused_sources,
                    "turns": result.turns,
                    "totals": totals,
                    # "" unless --answer-format short produced a checked value
                    "final_answer": result.final_answer,
                    "final_answer_support": result.final_answer_support,
                }
            )
        )
    else:
        cli.console.print(display_answer(result.answer))
        coverage_note, coverage_line = format_coverage(coverage_rows)
        if coverage_rows:
            cli.console.print(f"[dim]{coverage_line}[/dim]")
        cached = int(
            totals.get("cache_read_tokens", 0) + totals.get("cache_creation_tokens", 0)
        )
        spent_budget, budget_cap = ledger.spent_tokens(session_id), config.budgets.max_total_tokens
        budget_note = f"budget {spent_budget}/{budget_cap}"
        if spent_budget >= budget_cap:
            # Research stops at the cap but the writer runs in the grace, so
            # a finished run can land over — say so instead of hiding it.
            budget_note = f"[red]{budget_note} (over)[/red]"
        token_note = (
            f"{int(totals.get('input_tokens', 0))} in / {int(totals.get('output_tokens', 0))} out"
            + (f" / {cached} cache" if cached else "")
            + f" tokens · {budget_note}"
        )
        cli.console.print(
            f"\n[dim]session {result.session_id} · {result.status}"
            + (f" · {coverage_note}" if coverage_rows else "")
            + f" · {result.turns} turns · {token_note} · "
            f"${totals.get('usd', 0.0):.4f} · claims {result.claims_total}"
            + (f" · [red]{len(result.unresolved)} unresolved[/red]" if result.unresolved else "")
            + (f" · [red]{len(result.violations)} verification violations[/red]" if result.violations else "")
            # The appendix's tier vocabulary (high / moderate / low) is not
            # this count: flagged = below the stakes threshold, which includes
            # moderate single-source claims. Name it the way `verify` does.
            + (
                f" · [yellow]{len(result.low_confidence)} claims below the stakes threshold[/yellow]"
                if result.low_confidence else ""
            )
            + (
                " · [red]no final answer[/red]"
                if config.answer_format == "short" and not result.final_answer else ""
            )
            + "[/dim]"
        )
        if result.final_answer:
            if result.final_answer_support == CITED_ONLY:
                cli.console.print(
                    "[dim]final answer is cited-only: a yes/no value carries a valid "
                    "citation but cannot be matched against the evidence text[/dim]"
                )
            # The value alone on the last line, unstyled, for whatever reads it next.
            print(result.final_answer)
    if result.status == "done":
        return cli.EXIT_OK
    if result.status in ("partial", "halted_budget"):
        return cli.EXIT_PARTIAL
    return cli.EXIT_ERROR


def cmd_demo(args) -> int:
    from parsec import demo as demo_mod

    fixtures = demo_mod.write_search_fixtures(args.data_dir)
    clock = cli.RealClock()
    session_id = make_session_id(demo_mod.DEMO_QUERY, clock.now_iso())
    cli.console.print(
        "[dim]offline demo: scripted model + bundled fixture corpus — "
        "no API keys, no network. The recording is a real session.[/dim]\n"
    )
    prev = (cli.adapter_factory, cli.fetch_transport)
    cli.adapter_factory = demo_mod.demo_adapter_factory
    cli.fetch_transport = demo_mod.demo_transport()
    try:
        ask_args = build_parser().parse_args(
            [
                "ask", demo_mod.DEMO_QUERY,
                "--session-id", session_id,
                "--adapter", "fake",
                "--model", "fake-model",
                "--cache-mode", "record",
                "--search-provider", "fixture",
                "--search-fixtures", str(fixtures),
                "--max-gap-rounds", "0",
                "--max-coverage-gap-rounds", "0",
                "--data-dir", str(args.data_dir),
            ]
        )
        code = cmd_ask(ask_args)
    finally:
        cli.adapter_factory, cli.fetch_transport = prev
    if code == cli.EXIT_OK:
        d = f" --data-dir {args.data_dir}" if args.data_dir != Path("data") else ""
        cli.console.print(
            f"\n[dim]poke at the recording:[/dim]\n"
            f"  parsec replay {session_id}{d}\n"
            f"  parsec verify {session_id}{d}\n"
            f"  parsec notebook {session_id}{d}"
        )
    return code
