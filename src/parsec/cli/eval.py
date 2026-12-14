"""`parsec eval` subcommand handlers."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
from pathlib import Path

from rich.markup import escape
from rich.table import Table

import parsec.cli as cli
from parsec.config import RunConfig
from parsec.store.blobs import BlobStore
from parsec.store.sessions import SessionStore


def cmd_eval(args) -> int:
    if args.eval_command == "run":
        return _eval_run(args)
    if args.eval_command == "compare":
        return _eval_compare(args)
    if args.eval_command == "analyze":
        return _eval_analyze(args)
    if args.eval_command in ("export-case", "import-case"):
        return _eval_port_case(args)
    return _eval_make_case(args)


def _eval_port_case(args) -> int:
    from parsec.evals.case import CORPUS_DIR, DATA_DIR
    from parsec.store.portable import (
        MultipleSessionsError,
        PortableCorpusError,
        export_corpus,
        import_corpus,
    )

    try:
        if args.eval_command == "export-case":
            source = args.case_data_dir or args.case_dir / DATA_DIR
            dest = args.out or args.case_dir / CORPUS_DIR
            summary = export_corpus(
                source, dest, force=args.force, full_archive=args.full_archive
            )
        else:
            source = args.corpus or args.case_dir / CORPUS_DIR
            dest = args.case_data_dir or args.case_dir / DATA_DIR
            summary = import_corpus(source, dest)
    except MultipleSessionsError as exc:
        cli.console.print(
            f"[red]{exc} — pass --full-archive to export all of them, or use "
            "'parsec eval make-case <session>' for one session[/red]"
        )
        return cli.EXIT_USAGE
    except PortableCorpusError as exc:
        cli.console.print(f"[red]{exc}[/red]")
        return cli.EXIT_USAGE
    cli.console.print(
        f"{source} → {dest}: {summary.rows} rows across "
        f"{sum(1 for n in summary.tables.values() if n)} tables, {summary.blobs} blobs"
    )
    return cli.EXIT_OK


def _eval_run(args) -> int:
    from parsec.evals.case import discover_cases, load_case
    from parsec.evals.metrics import default_metrics
    from parsec.evals.runner import run_cases
    from parsec.evals.support import make_support_checker

    found = discover_cases(args.cases_root)
    if not found:
        cli.console.print(f"[red]no cases found under {args.cases_root}[/red]")
        return cli.EXIT_USAGE
    case_dirs = [d for d in found if args.tier in load_case(d).tiers]
    if not case_dirs:
        cli.console.print(
            f"[red]none of the {len(found)} cases under {args.cases_root} "
            f"runs in the {args.tier} tier[/red]"
        )
        return cli.EXIT_USAGE
    if args.tier == "harness":
        return _eval_run_harness(args, case_dirs)
    names = [n.strip() for n in args.metrics.split(",") if n.strip()] if args.metrics else None

    def factory(config: RunConfig):
        return cli.make_adapter(config)

    judge_adapter = None
    if args.judge == "openai":
        from parsec.gateway.openai_adapter import OpenAIAdapter

        judge_adapter = OpenAIAdapter()
    try:
        metrics = default_metrics(judge_adapter, args.judge_model, names)
    except ValueError as exc:
        cli.console.print(f"[red]{exc}[/red]")
        return cli.EXIT_USAGE

    clock = cli.RealClock()
    with tempfile.TemporaryDirectory(prefix="parsec-eval-") as workdir:
        run = asyncio.run(
            run_cases(
                case_dirs, Path(workdir), factory, clock, args.model,
                label=args.label, runs=args.runs,
                support_checker=make_support_checker(args.support_checker), metrics=metrics,
            )
        )
    payload = run.to_payload()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    table = Table("case", "status", "citation", "coverage", "nuggets", "support", "synthesis", "gold%", "turns", "losses")
    for r in run.results:
        s = r.scores
        fmt = lambda v: "—" if v is None else f"{v:.2f}"  # noqa: E731
        gold = fmt(r.trajectory.gold_fetch_fraction) if r.trajectory else "—"
        table.add_row(
            r.case_id, r.status, fmt(s.get("citation_faithfulness")), fmt(s.get("coverage")),
            fmt(s.get("nugget_recall")), fmt(s.get("claim_support")), fmt(s.get("synthesis")),
            gold, str(r.turns), str(sum(loss.count for loss in r.losses)),
        )
        contradictions = getattr(s, "nugget_contradictions", None)
        if contradictions:
            cli.console.print(f"[red]{r.case_id}: report contradicts gold: {contradictions}[/red]")
    cli.console.print(table)
    cli.console.print(f"aggregate: {payload['aggregate']}  →  {args.out}")
    if payload["loss_histogram"]:
        cli.console.print(f"losses: {_format_histogram(payload['loss_histogram'])}  (`parsec eval analyze {args.out}`)")
    return cli.EXIT_OK if all(r.error is None for r in run.results) else cli.EXIT_ERROR


def _eval_run_harness(args, case_dirs: list[Path]) -> int:
    """The keyless tier: a scripted model over each case's own pages, then
    its recorded graph re-scored. Never builds a model adapter."""
    from parsec.evals.harness import run_harness_cases

    with tempfile.TemporaryDirectory(prefix="parsec-eval-") as workdir:
        run = asyncio.run(
            run_harness_cases(case_dirs, Path(workdir), cli.RealClock(), label=args.label)
        )
    payload = run.to_payload()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    table = Table(
        "case", "status", "citation", "support", "separation", "credence err", "verdicts", "exact"
    )
    fmt = lambda v: "—" if v is None else f"{v:.2f}"  # noqa: E731
    for r in run.results:
        s = r.scores
        table.add_row(
            r.case_id, r.status, fmt(s.get("citation_faithfulness")), fmt(s.get("claim_support")),
            fmt(s.get("premise_separation")), fmt(s.get("credence_error")),
            fmt(s.get("verdict_match")), fmt(s.get("exact_match")),
        )
    cli.console.print(table)
    for r in run.results:
        if r.error is not None:
            cli.console.print(f"[red]{escape(r.case_id)}: {escape(r.error)}[/red]")
    cli.console.print(
        f"{len(case_dirs)} cases, {len(run.results)} results · "
        f"aggregate: {payload['aggregate']}  →  {args.out}"
    )
    return cli.EXIT_OK if all(r.error is None for r in run.results) else cli.EXIT_ERROR


def _eval_compare(args) -> int:
    from parsec.evals.regression import compare_runs

    a = json.loads(args.results_a.read_text(encoding="utf-8"))
    b = json.loads(args.results_b.read_text(encoding="utf-8"))
    comparison = compare_runs(
        a, b, epsilon=args.epsilon, strict=args.strict, allow_added=args.allow_added
    )
    if args.as_json:
        print(json.dumps(comparison.to_payload()))
    else:
        table = Table("case", "axis", "before", "after", "delta", "flag")
        for d in comparison.deltas:
            fmt = lambda v: "—" if v is None else f"{v:.2f}"  # noqa: E731
            table.add_row(
                d.case_id, d.axis, fmt(d.before), fmt(d.after),
                "—" if d.delta is None else f"{d.delta:+.2f}",
                "[red]drop[/red]" if d.regressed else "",
            )
        cli.console.print(table)
        verdicts = Table("axis", "verdict", "n", "mean Δ", "±CI95")
        for v in comparison.verdicts:
            color = {"regressed": "red", "improved": "green"}.get(v.verdict, "yellow")
            verdicts.add_row(
                v.axis, f"[{color}]{v.verdict}[/{color}]", str(v.n_cases),
                "—" if v.mean_delta is None else f"{v.mean_delta:+.3f}",
                "—" if v.ci95 is None else f"{v.ci95:.3f}",
            )
        cli.console.print(verdicts)
        if comparison.loss_deltas:
            losses = Table("loss pattern", "category", "before", "after", "Δ")
            for ld in comparison.loss_deltas:
                color = "red" if ld.delta > 0 else "green" if ld.delta < 0 else "dim"
                losses.add_row(
                    ld.pattern, ld.category, str(ld.before), str(ld.after),
                    f"[{color}]{ld.delta:+d}[/{color}]",
                )
            cli.console.print(losses)
        for problem in comparison.coverage_problems:
            cli.console.print(f"[red]not comparable — {problem}[/red]")
        if comparison.allow_added and (comparison.only_in_b or comparison.metrics_only_in_b):
            added = comparison.only_in_b + comparison.metrics_only_in_b
            cli.console.print(f"[dim]added in B (allowed): {escape(', '.join(added))}[/dim]")
        for d in comparison.strict_failures:
            cli.console.print(
                f"[red]strict: {escape(d.case_id)}/{escape(d.axis)} "
                f"{d.before:.4f} → {d.after:.4f}[/red]"
            )
        if comparison.strict:
            for case_id in comparison.newly_errored:
                cli.console.print(f"[red]strict: {escape(case_id)} errored in B only[/red]")
        if comparison.advisory_regressions:
            axes = ", ".join(v.axis for v in comparison.advisory_regressions)
            cli.console.print(f"[yellow]advisory axis regressed (never gates): {axes}[/yellow]")
        if comparison.regressed_axes:
            axes = ", ".join(v.axis for v in comparison.regressed_axes)
            cli.console.print(f"[red]significant regression on: {axes} (epsilon={args.epsilon})[/red]")
        elif comparison.ok:
            cli.console.print(
                "[green]no per-case regressions[/green]" if comparison.strict
                else "[green]no significant regressions[/green]"
            )
    return cli.EXIT_OK if comparison.ok else cli.EXIT_PARTIAL


def _format_histogram(hist: dict) -> str:
    return ", ".join(f"{pattern}×{count}" for pattern, count in hist.items()) or "none"


def _eval_analyze(args) -> int:
    """Loss taxonomy (M15.2) read back from a results file — no re-run:
    the diagnosis was computed at eval time from the recording."""
    from parsec.evals.losses import CATEGORY, CATEGORY_ORDER, LossPattern, histogram_from_results

    payload = json.loads(args.results.read_text(encoding="utf-8"))
    results = payload.get("results", [])
    if args.case:
        results = [r for r in results if r["case_id"] == args.case]
        if not results:
            cli.console.print(f"[red]no case {args.case!r} in {args.results}[/red]")
            return cli.EXIT_USAGE
    if results and not any("losses" in r for r in results):
        cli.console.print("[yellow]results file predates the loss taxonomy (M15); re-run `parsec eval run`[/yellow]")
        return cli.EXIT_USAGE
    hist = histogram_from_results(results)
    by_category: dict[str, dict[str, int]] = {}
    for pattern, count in hist.items():
        by_category.setdefault(CATEGORY[LossPattern(pattern)], {})[pattern] = count
    if args.as_json:
        print(json.dumps({
            "label": payload.get("label", ""),
            "loss_histogram": hist,
            "by_category": by_category,
            "cases": [
                {"case_id": r["case_id"], "status": r.get("status"), "losses": r.get("losses", [])}
                for r in results
            ],
        }))
        return cli.EXIT_OK

    summary = Table("category", "pattern", "count", title=f"losses — {payload.get('label') or args.results.name}")
    for category in CATEGORY_ORDER:
        for pattern, count in by_category.get(category, {}).items():
            summary.add_row(category, pattern, str(count))
    if hist:
        cli.console.print(summary)
    else:
        cli.console.print("[green]no losses: every gold item found, every claim verified, no incidents[/green]")
    for r in results:
        losses = r.get("losses") or []
        if not losses:
            continue
        table = Table("pattern", "subject", "detail", "n", title=f"{r['case_id']} ({r.get('status')})")
        for loss in losses:
            table.add_row(
                loss["pattern"], escape(str(loss["subject"])[:80]),
                escape(str(loss.get("detail", ""))[:120]), str(loss.get("count", 1)),
            )
        cli.console.print(table)
    return cli.EXIT_OK


def _eval_make_case(args) -> int:
    from parsec.evals.case import make_case_from_session
    from parsec.store.portable import PORTABLE_TABLES, PortableCorpusError
    from parsec.store.scope import session_closure

    clock = cli.RealClock()
    if args.dry_run:
        # A preview never writes: no database or blob dir is created, and
        # the database is neither migrated nor locked for writing.
        db_path = args.data_dir / "parsec.db"
        if not db_path.is_file():
            cli.console.print(f"[red]no database at {db_path}[/red]")
            return cli.EXIT_USAGE
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, isolation_level=None)
        conn.row_factory = sqlite3.Row
        blobs = BlobStore(args.data_dir / "blobs", create=False)
    else:
        conn, blobs = cli._open(args.data_dir)
    try:
        row = SessionStore(conn, clock).get(args.session_id)
        if row is None:
            cli.console.print(f"[red]unknown session {args.session_id}[/red]")
            return cli.EXIT_USAGE
        if args.dry_run:
            # One read snapshot, as the export uses: event counts and the
            # documents/blobs/hosts walked from them cannot disagree.
            conn.execute("BEGIN")
            try:
                closure = session_closure(
                    conn, blobs, [args.session_id], include_parents=args.include_parents
                )
            finally:
                conn.execute("ROLLBACK")
            cli.console.print(f"sessions ({len(closure.sessions)}): {', '.join(closure.sessions)}")
            if closure.excluded_parents:
                cli.console.print(
                    f"excluded parents: {', '.join(closure.excluded_parents)} "
                    "(pass --include-parents to include)"
                )
            table = Table("table", "rows", title="scoped export preview")
            for name in PORTABLE_TABLES:
                table.add_row(name, str(closure.table_counts.get(name, 0)))
            cli.console.print(table)
            cli.console.print(f"blobs: {len(closure.blobs)}")
            hosts = ", ".join(closure.hosts) if closure.hosts else "(none)"
            cli.console.print(f"hosts: {hosts}")
            if closure.replayable:
                cli.console.print("replay: yes")
            else:
                cli.console.print(f"replay: no ({'; '.join(closure.replay_issues)})")
            return cli.EXIT_OK
        query = row["query"]
    finally:
        conn.close()

    try:
        case = make_case_from_session(
            args.data_dir,
            args.fixtures,
            args.out,
            case_id=args.case_id or args.session_id,
            query=query,
            session_id=args.session_id,
            include_parents=args.include_parents,
        )
    except (PortableCorpusError, FileExistsError) as exc:
        cli.console.print(f"[red]{exc}[/red]")
        return cli.EXIT_USAGE
    cli.console.print(
        f"case [bold]{case.case_id}[/bold] created at {args.out} — "
        f"edit case.json to add the gold must_find list"
    )
    return cli.EXIT_OK
