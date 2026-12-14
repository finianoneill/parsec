"""Argument parser and CLI value validators."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from parsec.config import DEFAULT_MODEL, Budgets, CacheMode, ModelRetry, RunConfig


def _duration(value: str) -> float:
    from parsec.watch import parse_duration

    try:
        return parse_duration(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _positive_int(value: str) -> int:
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value!r}")
    return n


def _positive_float(value: str) -> float:
    """argparse type for thresholds that must be a finite value > 0 — the
    diff status comparisons use >=, so 0/negative/nan would misclassify
    every unchanged claim rather than error somewhere visible."""
    try:
        x = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from None
    if not math.isfinite(x) or x <= 0:
        raise argparse.ArgumentTypeError(f"must be a finite value > 0, got {value}")
    return x


def build_parser() -> argparse.ArgumentParser:
    from parsec import __version__

    p = argparse.ArgumentParser(
        prog="parsec",
        description="Local-first research harness. No subcommand starts the interactive shell.",
    )
    p.add_argument("--version", action="version", version=f"parsec {__version__}")
    p.add_argument(
        "--data-dir", type=Path, default=Path("data"),
        help="Data directory for the interactive shell (subcommands take their own)",
    )
    sub = p.add_subparsers(dest="command", required=False)

    demo = sub.add_parser(
        "demo",
        help="Run the built-in offline demo: a full recorded run, no API keys, no network",
    )
    demo.add_argument("--data-dir", type=Path, default=Path("data"))

    ask = sub.add_parser("ask", help="Run a research query")
    ask.add_argument("query")
    ask.add_argument("--session-id")
    ask.add_argument("--cache-mode", choices=[m.value for m in CacheMode], default=CacheMode.LIVE_PREFER_CACHE.value)
    ask.add_argument(
        "--adapter", choices=["anthropic", "bedrock", "fake", "replay"], default="anthropic"
    )
    ask.add_argument(
        "--aws-region", default=None,
        help="Bedrock region (adapter=bedrock); also settable as aws_region in config",
    )
    ask.add_argument(
        "--aws-profile", default=None,
        help="AWS credentials profile for Bedrock (e.g. the one okta-awscli writes)",
    )
    ask.add_argument("--model", default=DEFAULT_MODEL)
    ask.add_argument(
        "--keep-awake", action="store_true", dest="keep_awake",
        help="macOS: hold off idle sleep for the run (caffeinate -i). A sleeping machine drops "
             "every in-flight model call and pauses the wall clock; also settable as keep_awake in config",
    )
    ask.add_argument(
        "--cache-strategy", choices=["system", "full"], default="full",
        help="Prompt-cache breakpoints: 'full' (default) caches system + tool schemas + "
        "the rolling message prefix; 'system' is the pre-Phase-4 system-block-only shape",
    )
    ask.add_argument("--max-usd", type=float, default=Budgets().max_usd)
    ask.add_argument("--max-tokens", type=int, default=Budgets().max_total_tokens)
    ask.add_argument("--max-seconds", type=int, default=Budgets().max_wall_seconds)
    ask.add_argument("--max-turns", type=int, default=Budgets().max_turns)
    ask.add_argument("--max-gap-rounds", type=int, default=Budgets().max_gap_rounds)
    ask.add_argument(
        "--max-coverage-gap-rounds", type=int, default=Budgets().max_coverage_gap_rounds,
        help="Retries for subquestions still PARTIAL while budget headroom remains (0 disables)",
    )
    ask.add_argument(
        "--request-timeout", type=float,
        default=RunConfig.model_fields["request_timeout_s"].default, metavar="SECONDS",
        help="Per-request HTTP timeout for model calls (default 180); a tripped "
        "timeout is journaled as a transient failure and retried, never a silent hang",
    )
    ask.add_argument(
        "--retry-attempts", type=int, default=ModelRetry().max_attempts,
        help="Max attempts per model call for retryable failures "
        "(throttled/overloaded/transient); each retry is journaled; 1 disables",
    )
    ask.add_argument(
        "--model-max-retries", type=int, default=RunConfig.model_fields["model_max_retries"].default,
        help="SDK-internal transparent retries per model call (default 0: the "
        "harness owns and journals retries — escape hatch only)",
    )
    ask.add_argument(
        "--max-turns-per-subagent", type=int, default=Budgets().max_turns_per_subagent,
        help="Model calls each subagent may spend (search/fetch/record/report all count)",
    )
    ask.add_argument(
        "--parallel", type=int, default=Budgets().parallel_subagents,
        help="Concurrent subagents per wave (1-5); 1 = sequential (required for fork --at-call)",
    )
    ask.add_argument(
        "--brief-gate", action="store_true",
        help="Pause after the research brief for approval/edits via stdin steering (type 'approve' to dispatch)",
    )
    ask.add_argument(
        "--cost-gate", type=float, default=None, metavar="FRACTION", dest="cost_gate",
        help="Pause once for approval when spend crosses this fraction of --max-usd "
        "(e.g. 0.5); 'approve' continues, any other reply wraps up with what was gathered",
    )
    ask.add_argument("--data-dir", type=Path, default=Path("data"))
    ask.add_argument("--search-fixtures", type=Path, default=None)
    ask.add_argument(
        "--search-provider", choices=["fixture", "searxng", "brave", "serper"], default="fixture",
        help="Live providers need keys/urls: BRAVE_API_KEY / SERPER_API_KEY env, --searxng-url",
    )
    ask.add_argument("--searxng-url", default=None)
    ask.add_argument("--contact", default=None, help="Contact info appended to the fetch User-Agent")
    ask.add_argument("--no-robots", action="store_true", help="Skip robots.txt checks (not recommended)")
    ask.add_argument(
        "--nli-checker", choices=["lexical", "hhem", "none"], default="lexical",
        help="Grounded premise-support tier (advisory): hhem needs the `nli` extra",
    )
    ask.add_argument(
        "--calibration", type=Path, default=None,
        help="calibration.json from `parsec calibrate`; enables range-backed tiers (\"high (72–96%%)\")",
    )
    ask.add_argument(
        "--learned-reliability", action="store_true",
        help="Adjust source-tier priors ±cap by truth-discovery over the session's own graph",
    )
    ask.add_argument(
        "--answer-format", choices=["report", "short"], default="report",
        help="short: for a question with one value as its answer. The report ends with a "
        "FINAL ANSWER line, the harness checks the value against what the line cites, and "
        "prints it alone as the last line (final_answer in --json). No value it can stand "
        "behind means no final answer and a partial run",
    )
    ask.add_argument("--json", action="store_true", dest="as_json")
    ask.add_argument(
        "--live", action="store_true",
        help="Force the live activity view (on by default in a terminal; --json disables)",
    )

    fork = sub.add_parser("fork", help="Rewind a recorded session to call N and continue live")
    fork.add_argument("session_id")
    fork.add_argument("--at-call", type=int, required=True, help="Model-call index to branch at (0-based)")
    fork.add_argument("--steer", default=None, help="Steering message injected at the fork point")
    fork.add_argument("--data-dir", type=Path, default=Path("data"))
    fork.add_argument(
        "--keep-awake", action="store_true", dest="keep_awake",
        help="macOS: hold off idle sleep for the run (caffeinate -i). A sleeping machine drops "
             "every in-flight model call and pauses the wall clock; also settable as keep_awake in config",
    )
    fork.add_argument("--json", action="store_true", dest="as_json")

    judge = sub.add_parser(
        "judge", help="Advisory judge pass over deduces/induces derivations (different model family)"
    )
    judge.add_argument("session_id")
    judge.add_argument("--judge-model", default=os.environ.get("OPENAI_JUDGE_MODEL", "gpt-4o"))
    judge.add_argument("--data-dir", type=Path, default=Path("data"))

    replay = sub.add_parser("replay", help="Re-run a recorded session against the frozen corpus")
    replay.add_argument("session_id")
    replay.add_argument("--data-dir", type=Path, default=Path("data"))
    replay.add_argument("--no-verify", action="store_true")

    verify = sub.add_parser(
        "verify",
        help="Run mechanical verification (structural + temporal + NLI advisories) over a session's evidence DAG",
    )
    verify.add_argument("session_id")
    verify.add_argument("--data-dir", type=Path, default=Path("data"))
    verify.add_argument("--json", action="store_true", dest="as_json")
    verify.add_argument(
        "--rescore-with", choices=["recorded", "current"], default="recorded",
        help="Checks to apply: the behaviour the session was recorded with (default), "
        "or today's. Read-only either way.",
    )

    diff = sub.add_parser(
        "diff",
        help="Claim-level diff of two recorded sessions of the same question (M14): "
        "held/strengthened/weakened/superseded/retracted/new, with the premise-level "
        "evidence delta behind each change. Exits 3 when material changes exist.",
    )
    diff.add_argument("session_a", help="The earlier session")
    diff.add_argument("session_b", help="The later session")
    diff.add_argument(
        "--epsilon", type=_positive_float, default=0.05,
        help="Credence movement below this reads as held (default 0.05)",
    )
    diff.add_argument("--data-dir", type=Path, default=Path("data"))
    diff.add_argument("--json", action="store_true", dest="as_json")

    refresh = sub.add_parser(
        "refresh",
        help="Re-run a recorded session's query as a new session seeded by its brief and "
        "coverage ledger (M14.2): stable-evidence subquestions carry forward, mutable ones "
        "re-research live, and the run ends by emitting the claim-level diff against the "
        "original. Exits 3 when material changes exist.",
    )
    refresh.add_argument("session_id", help="The recorded session to refresh")
    refresh.add_argument(
        "--all", action="store_true", dest="refresh_all",
        help="Re-research every subquestion, including stable-evidence ones",
    )
    refresh.add_argument(
        "--epsilon", type=_positive_float, default=0.05,
        help="Credence movement below this reads as held in the final diff (default 0.05)",
    )
    refresh.add_argument("--data-dir", type=Path, default=Path("data"))
    refresh.add_argument(
        "--keep-awake", action="store_true", dest="keep_awake",
        help="macOS: hold off idle sleep for the run (caffeinate -i). A sleeping machine drops "
             "every in-flight model call and pauses the wall clock; also settable as keep_awake in config",
    )
    refresh.add_argument("--json", action="store_true", dest="as_json")

    watch = sub.add_parser(
        "watch",
        help="Scheduled refresh (M14.3): re-check a recorded session's query on an "
        "interval, refreshing the newest session in the chain each round, report only "
        "material diffs, and label the prior run's claims held/overturned as "
        "(credence, outcome) pairs for `parsec calibrate`. Without --every, one round "
        "runs and exits (cron-friendly). Exits 3 when any round was material.",
    )
    watch.add_argument("session_id", help="The recorded session to watch (the chain's root)")
    watch.add_argument(
        "--every", type=_duration, default=None, metavar="DURATION",
        help="Re-check interval: 30m, 6h, 1d, or seconds. Loops until --rounds or Ctrl-C",
    )
    watch.add_argument(
        "--rounds", type=_positive_int, default=None,
        help="Stop after N rounds (default: 1 without --every, unbounded with it)",
    )
    watch.add_argument(
        "--all", action="store_true", dest="refresh_all",
        help="Re-research every subquestion each round, including stable-evidence ones",
    )
    watch.add_argument(
        "--epsilon", type=_positive_float, default=0.05,
        help="Credence movement below this reads as held (default 0.05)",
    )
    watch.add_argument(
        "--labels", type=Path, default=None, metavar="PATH",
        help="Labels file to append (credence, outcome) pairs to "
        "(default <data-dir>/watch-labels.json); pass it to `parsec calibrate`",
    )
    watch.add_argument("--data-dir", type=Path, default=Path("data"))
    watch.add_argument(
        "--keep-awake", action="store_true", dest="keep_awake",
        help="macOS: hold off idle sleep for the run (caffeinate -i). A sleeping machine drops "
             "every in-flight model call and pauses the wall clock; also settable as keep_awake in config",
    )
    watch.add_argument("--json", action="store_true", dest="as_json")

    sessions = sub.add_parser("sessions", help="Inspect sessions")
    sessions_sub = sessions.add_subparsers(dest="sessions_command", required=True)
    s_list = sessions_sub.add_parser("list")
    s_list.add_argument("--data-dir", type=Path, default=Path("data"))
    s_show = sessions_sub.add_parser("show")
    s_show.add_argument("session_id")
    s_show.add_argument("--data-dir", type=Path, default=Path("data"))

    ev = sub.add_parser("eval", help="Eval harness: frozen-corpus runs, scoring, regression compare")
    ev_sub = ev.add_subparsers(dest="eval_command", required=True)
    ev_run = ev_sub.add_parser("run", help="Run all cases under a directory and score them")
    ev_run.add_argument("cases_root", type=Path)
    ev_run.add_argument("--out", type=Path, required=True, help="Write results JSON here")
    ev_run.add_argument("--label", default="")
    ev_run.add_argument(
        "--tier", choices=["live", "harness"], default="live",
        help="live: a real model over each case's frozen corpus. harness: no model, no "
        "network, no keys — a scripted model over each case's own pages (A1) and its "
        "recorded graph re-scored (A2); only cases that declare the tier run",
    )
    ev_run.add_argument("--model", default=DEFAULT_MODEL)
    ev_run.add_argument(
        "--judge", choices=["openai", "none"], default="none",
        help="Synthesis judge (axis 3, advisory). openai needs OPENAI_API_KEY.",
    )
    ev_run.add_argument("--judge-model", default=os.environ.get("OPENAI_JUDGE_MODEL", "gpt-4o"))
    ev_run.add_argument(
        "--runs", type=int, default=1,
        help="Runs per case (scores are means; frozen corpora leave only agent sampling variance)",
    )
    ev_run.add_argument(
        "--support-checker", choices=["mechanical", "grounded"], default="mechanical",
        help="Claim-support axis grader: grounded adds the M9 lexical-NLI tier over the exact-match floor",
    )
    ev_run.add_argument(
        "--metrics", default=None,
        help="Comma-separated subset of the registered mechanical metrics to score "
             "(default: all; the advisory synthesis judge is always in the manifest)",
    )
    ev_cmp = ev_sub.add_parser("compare", help="Compare two results files for regressions")
    ev_cmp.add_argument("results_a", type=Path)
    ev_cmp.add_argument("results_b", type=Path)
    ev_cmp.add_argument("--epsilon", type=float, default=0.05)
    ev_cmp.add_argument(
        "--strict", action="store_true",
        help="Fail on any per-case mechanical score that moved the wrong way, by any amount, "
        "and on any case that errored in B only. For the deterministic harness tier",
    )
    ev_cmp.add_argument(
        "--allow-added", action="store_true",
        help="Cases, metrics and scores present only in B (the newer run) are not a failure; "
        "anything present only in A still is",
    )
    ev_cmp.add_argument("--json", action="store_true", dest="as_json")
    ev_an = ev_sub.add_parser(
        "analyze",
        help="Loss taxonomy over a results file: why each case lost points, by pattern and category",
    )
    ev_an.add_argument("results", type=Path)
    ev_an.add_argument("--case", default=None, help="Only this case_id")
    ev_an.add_argument("--json", action="store_true", dest="as_json")
    ev_make = ev_sub.add_parser("make-case", help="Snapshot a recorded session's corpus into a frozen case")
    ev_make.add_argument("session_id")
    ev_make.add_argument("--data-dir", type=Path, default=Path("data"))
    ev_make.add_argument("--fixtures", type=Path, required=True, help="Search fixtures used for the recording")
    ev_make.add_argument("--out", type=Path, required=True, help="New case directory")
    ev_make.add_argument("--case-id", default=None)
    ev_make.add_argument(
        "--include-parents",
        action="store_true",
        help="Include referenced parent sessions (e.g. refresh or fork origin)",
    )
    ev_make.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be exported (sessions, rows, blobs, hosts, replayability) without writing",
    )
    ev_exp = ev_sub.add_parser(
        "export-case",
        help="Write a case's corpus as text (JSONL tables + blobs) so it can be committed",
    )
    ev_exp.add_argument("case_dir", type=Path)
    # dest is NOT data_dir on these two commands: a configured data_dir (user
    # config) is installed as the default of every option with that dest, and
    # it must never stand in for a case's own data/.
    ev_exp.add_argument(
        "--data-dir", dest="case_data_dir", type=Path, default=None,
        help="Source (default: <case_dir>/data)",
    )
    ev_exp.add_argument("--out", type=Path, default=None, help="Destination (default: <case_dir>/corpus)")
    ev_exp.add_argument("--force", action="store_true", help="Replace an existing text corpus")
    ev_exp.add_argument(
        "--full-archive",
        action="store_true",
        help="Allow exporting a data/ directory that contains more than one session",
    )
    ev_imp = ev_sub.add_parser(
        "import-case", help="Rebuild a case's data/ (SQLite + blobs) from its text corpus"
    )
    ev_imp.add_argument("case_dir", type=Path)
    ev_imp.add_argument("--corpus", type=Path, default=None, help="Source (default: <case_dir>/corpus)")
    ev_imp.add_argument(
        "--data-dir", dest="case_data_dir", type=Path, default=None,
        help="Destination (default: <case_dir>/data)",
    )

    cal = sub.add_parser(
        "calibrate",
        help="Fit Platt scaling over labeled credences; report Brier, smooth ECE, risk-coverage",
    )
    cal.add_argument(
        "labels", nargs="+", type=Path,
        help="Labels JSON: a list of {credence, label} pairs, or eval results files carrying per-case labels",
    )
    cal.add_argument("--out", type=Path, default=None, help="Output path (default <data-dir>/calibration.json)")
    cal.add_argument("--data-dir", type=Path, default=Path("data"))

    notebook = sub.add_parser("notebook", help="Print a session's notebook (append-only markdown)")
    notebook.add_argument("session_id")
    notebook.add_argument("--data-dir", type=Path, default=Path("data"))

    spans = sub.add_parser("spans", help="Inspect spans")
    spans_sub = spans.add_subparsers(dest="spans_command", required=True)
    sp_show = spans_sub.add_parser("show")
    sp_show.add_argument("span_id")
    sp_show.add_argument("--data-dir", type=Path, default=Path("data"))

    return p
