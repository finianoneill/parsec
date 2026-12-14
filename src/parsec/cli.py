"""Parsec CLI: ask / replay / sessions / spans."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import select
import signal
import sqlite3
import sys
import tempfile
import threading
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from parsec.awake import keep_awake
from parsec.config import (
    CURRENT_BEHAVIOUR,
    DEFAULT_MODEL,
    Budgets,
    CacheMode,
    Clock,
    ModelRetry,
    RealClock,
    RunConfig,
    behaviour_level,
    make_session_id,
    new_session_behaviour,
)
from parsec.db.connection import open_db
from parsec.gateway.gateway import ModelGateway
from parsec.loop.agent import OrchestratorLoop
from parsec.loop.final_answer import CITED_ONLY
from parsec.loop.status import shortfall
from parsec.retrieval.fetcher import USER_AGENT, Fetcher
from parsec.retrieval.providers import build_search_provider
from parsec.retrieval.robots import RobotsPolicy
from parsec.store.blobs import BlobStore
from parsec.store.coverage import CoverageLedger
from parsec.store.dag import DagStore
from parsec.store.documents import DocumentStore
from parsec.store.event_log import EventLog
from parsec.store.ledger import Ledger
from parsec.store.notebook import Notebook
from parsec.store.sessions import SessionStore
from parsec.store.spans import SpanStore
from parsec.tools.base import ToolContext, ToolRegistry
from parsec.tools.subagent import subagent_tools

console = Console()

EXIT_OK = 0
EXIT_USAGE = 1
EXIT_PARTIAL = 3
EXIT_ERROR = 4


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


def _open(data_dir: Path):
    conn = open_db(data_dir / "parsec.db")
    blobs = BlobStore(data_dir / "blobs")
    return conn, blobs


# Test seams: the M1 exit test patches these to run the full CLI path with a
# scripted adapter and a mock HTTP transport, no network or keys required.
adapter_factory = None  # callable(config) -> ModelAdapter, or None for default
fetch_transport = None  # httpx.AsyncBaseTransport, or None for real HTTP


def make_adapter(config: RunConfig):
    if adapter_factory is not None:
        return adapter_factory(config)
    if config.adapter == "anthropic":
        from parsec.gateway.anthropic_adapter import AnthropicAdapter

        return AnthropicAdapter(
            max_retries=config.model_max_retries, timeout=config.request_timeout_s
        )
    if config.adapter == "bedrock":
        from parsec.gateway.bedrock_adapter import BedrockAdapter

        return BedrockAdapter(
            aws_region=config.aws_region or os.environ.get("AWS_REGION"),
            aws_profile=config.aws_profile,
            max_retries=config.model_max_retries,
            timeout=config.request_timeout_s,
        )
    raise SystemExit(
        f"adapter {config.adapter!r} is not runnable from `parsec ask` without a test adapter factory"
    )


def _build_loop(config: RunConfig, conn, blobs: BlobStore, clock: Clock) -> OrchestratorLoop:
    event_log = EventLog(conn, clock)
    ledger = Ledger(conn, clock)
    sessions = SessionStore(conn, clock)
    documents = DocumentStore(conn, clock)
    spans = SpanStore(conn)
    dag = DagStore(conn, event_log)
    coverage = CoverageLedger(conn, event_log)
    notebook = Notebook(conn, event_log, clock)

    adapter = make_adapter(config)
    gateway = ModelGateway(adapter, event_log, blobs, ledger, config)
    user_agent = USER_AGENT + (f" contact:{config.contact}" if config.contact else "")
    robots = (
        RobotsPolicy(conn, clock, user_agent, config.robots_ttl_s, transport=fetch_transport)
        if config.respect_robots
        else None
    )
    fetcher = Fetcher(
        documents, blobs, clock, config.cache_mode,
        transport=fetch_transport, robots=robots, user_agent=user_agent,
    )
    provider = build_search_provider(config, conn, clock, transport=fetch_transport)
    registry = ToolRegistry(
        subagent_tools(config, provider, fetcher, spans, dag, documents)
    )
    ctx = ToolContext(conn, blobs, event_log, ledger, config, clock)
    return OrchestratorLoop(
        config, gateway, registry, ctx, sessions, dag, spans, documents, coverage, notebook
    )


# A bracketed citation group ([premise:...] / [finding:...], possibly several
# comma-separated) or a [narrative] tag, as the writer emits them.
_CITATION_TAG_RE = re.compile(
    r"\[(?:\s*(?:premise|finding):[0-9a-f]{16}\s*,?)+\]|\[narrative\]"
)


def display_answer(answer: str) -> Text:
    """Answer text prepared for the terminal: citation tags stripped and the
    whitespace they leave before punctuation closed up. Returned as Text so
    printing is markup-safe — previously Rich happened to eat the tags as
    unknown markup, which also meant any bracketed text in an answer could
    style or break the output."""
    text = _CITATION_TAG_RE.sub("", answer)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    return Text(text)


class SteeringReader:
    """Reads steering lines from stdin only while a run is in flight.

    Polls with select() instead of blocking in a read so stop() can end the
    thread at run completion — a reader left blocked on stdin would race the
    interactive shell's readline for every later keystroke.
    """

    _POLL_SECONDS = 0.2

    def __init__(self, on_line, stdin=None):
        self._on_line = on_line
        self._stdin = stdin if stdin is not None else sys.stdin
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2 * self._POLL_SECONDS)

    def _read(self) -> None:
        try:
            while not self._stop.is_set():
                ready, _, _ = select.select([self._stdin], [], [], self._POLL_SECONDS)
                if not ready:
                    continue
                line = self._stdin.readline()
                if not line:  # EOF
                    return
                text = line.strip()
                if text:
                    self._on_line(text)
        except (ValueError, OSError):
            pass


def format_coverage(rows: list[dict]) -> tuple[str, str]:
    """(summary, detail) for the run footer. The summary is the count, plus
    the commonest cause when a planned subquestion went unanswered:
    "coverage 1/4 answered (turn cap)". The detail is the per-row line
    carrying the ledger's recorded reason on every row that did not end
    answered — "sq-1 partial — subagent turn cap (9) reached before
    submit_report" says what a bare "partial" never did."""
    answered = sum(1 for r in rows if r["status"] == "answered")
    summary = f"coverage {answered}/{len(rows)} answered"
    cause = shortfall(rows)
    if cause:
        # Why the question was not fully answered, next to the status it
        # explains: "partial · coverage 0/3 answered (turn cap)".
        summary += f" ({cause})"
    parts = []
    for r in sorted(rows, key=lambda r: r["sq_id"]):
        part = f"{r['sq_id']} {r['status']}"
        if r["status"] != "answered" and r.get("reason"):
            part += f" — {escape(r['reason'])}"
        parts.append(part)
    return summary, "coverage: " + " · ".join(parts)


def _coverage_rows(conn, clock, session_id: str) -> list[dict]:
    return [dict(r) for r in CoverageLedger(conn, EventLog(conn, clock)).all(session_id)]


def cmd_ask(args) -> int:
    clock = RealClock()
    conn, blobs = _open(args.data_dir)
    session_id = args.session_id or make_session_id(args.query, clock.now_iso())
    config = RunConfig(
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
    loop = _build_loop(config, conn, blobs, clock)

    # Activity view: narrates the run from the event stream (thinking, searches,
    # fetches, subagents, phases). Default on a terminal; --live forces it on,
    # --json disables it.
    live_view = None
    if not args.as_json and (args.live or sys.stdout.isatty()):
        from parsec.activity import ActivityView

        live_view = ActivityView(console)
        live_view.__enter__()
        loop.event_log.listener = live_view.on_event
        loop.reporter = live_view.on_snapshot

    # Steering (§3): lines typed on stdin mid-run are injected into the next
    # model call without tearing down the turn.
    steering = None
    if sys.stdin.isatty() and not args.as_json:
        if config.brief_gate:
            console.print(
                "[dim]brief gate: type 'approve' to dispatch, 'edit' to open the "
                "proposed brief in $EDITOR, or any other text to request changes[/dim]"
            )
        if config.cost_gate_threshold is not None:
            console.print(
                "[dim]cost gate: at the threshold, type 'approve' to continue or "
                "any other text to wrap up with what was gathered[/dim]"
            )
        steering = SteeringReader(lambda text: handle_steer_line(loop, text))
        steering.start()
    elif config.brief_gate or config.cost_gate_threshold is not None:
        console.print(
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
        console.print("\n[yellow]halting at the next gate — Ctrl-C again to force quit[/yellow]")

    try:
        prev_sigint = signal.signal(signal.SIGINT, _on_sigint)
    except ValueError:  # not the main thread (embedded callers): keep default behavior
        prev_sigint = None
    try:
        with keep_awake(args.keep_awake) as awake:
            if args.keep_awake and not awake and not args.as_json:
                console.print("[dim]keep-awake unavailable here (needs macOS caffeinate); continuing[/dim]")
            result = asyncio.run(loop.run())
    except KeyboardInterrupt:
        console.print("[red]aborted[/red]")
        return EXIT_ERROR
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
        console.print(display_answer(result.answer))
        coverage_note, coverage_line = format_coverage(coverage_rows)
        if coverage_rows:
            console.print(f"[dim]{coverage_line}[/dim]")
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
        console.print(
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
                console.print(
                    "[dim]final answer is cited-only: a yes/no value carries a valid "
                    "citation but cannot be matched against the evidence text[/dim]"
                )
            # The value alone on the last line, unstyled, for whatever reads it next.
            print(result.final_answer)
    if result.status == "done":
        return EXIT_OK
    if result.status in ("partial", "halted_budget"):
        return EXIT_PARTIAL
    return EXIT_ERROR


def cmd_demo(args) -> int:
    global adapter_factory, fetch_transport
    from parsec import demo as demo_mod

    fixtures = demo_mod.write_search_fixtures(args.data_dir)
    clock = RealClock()
    session_id = make_session_id(demo_mod.DEMO_QUERY, clock.now_iso())
    console.print(
        "[dim]offline demo: scripted model + bundled fixture corpus — "
        "no API keys, no network. The recording is a real session.[/dim]\n"
    )
    prev = (adapter_factory, fetch_transport)
    adapter_factory = demo_mod.demo_adapter_factory
    fetch_transport = demo_mod.demo_transport()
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
        adapter_factory, fetch_transport = prev
    if code == EXIT_OK:
        d = f" --data-dir {args.data_dir}" if args.data_dir != Path("data") else ""
        console.print(
            f"\n[dim]poke at the recording:[/dim]\n"
            f"  parsec replay {session_id}{d}\n"
            f"  parsec verify {session_id}{d}\n"
            f"  parsec notebook {session_id}{d}"
        )
    return code


def _warn_version_skew(row) -> None:
    """Recordings only replay byte-identically against the code that produced
    them — on a version mismatch, skew is the first thing to suspect."""
    from parsec import __version__

    recorded = json.loads(row["config_json"]).get("parsec_version")
    if recorded != __version__:
        console.print(
            f"[yellow]session recorded by parsec {recorded or '(unstamped, pre-0.1.0)'}, "
            f"current is {__version__} — a divergence may be version skew, not corruption[/yellow]"
        )


def cmd_replay(args) -> int:
    from parsec.replay import run_replay

    clock = RealClock()
    conn, blobs = _open(args.data_dir)
    row = SessionStore(conn, clock).get(args.session_id)
    if row is None:
        console.print(f"[red]unknown session {args.session_id}[/red]")
        return EXIT_USAGE
    _warn_version_skew(row)
    outcome = asyncio.run(run_replay(conn, blobs, clock, args.session_id))
    console.print(f"replayed as {outcome.result.session_id} · status {outcome.result.status}")
    if args.no_verify:
        return EXIT_OK
    if outcome.verified:
        console.print("[green]verified: projections and answer bytes identical[/green]")
        return EXIT_OK
    console.print("[red]replay verification FAILED[/red]")
    if not outcome.projections_match:
        console.print(f"projection divergence:\n{outcome.first_divergence}")
    if not outcome.answers_match:
        console.print("answer blobs differ")
    return EXIT_ERROR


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

    clock = RealClock()
    conn, blobs = _open(args.data_dir)
    store = SessionStore(conn, clock)
    if store.get(args.session_id) is None:
        console.print(f"[red]unknown session {args.session_id}[/red]")
        return EXIT_USAGE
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
        console.print(
            f"checked {report.checked_claims} claims, {report.checked_premises} premises, "
            f"{report.checked_spans} spans"
        )
        if report.ok:
            console.print("[green]verification passed: every claim traces to intact spans[/green]")
        else:
            table = Table("check", "subject", "detail")
            for v in report.violations:
                table.add_row(v.check, v.subject, v.detail)
            console.print(table)
        for v in report.advisories:
            console.print(f"[yellow]advisory ({v.check}):[/yellow] {v.subject} — {v.detail}")
        if credence.flagged_claims:
            console.print(
                f"[yellow]{len(credence.flagged_claims)} claims below the stakes threshold[/yellow]"
            )
        for nid, nc in sorted(credence.nodes.items()):
            if nc.conflicted or nc.superseded_by or nc.stale or nc.undated or nc.unverified:
                console.print(f"[yellow]{annotate(nc)}:[/yellow] {nid}")
        for dom, provenance in sorted(credence.source_reliability.items()):
            console.print(f"[dim]reliability {dom}: {provenance}[/dim]")
        if not omissions.empty:
            for d in omissions.unused_documents:
                console.print(f"[yellow]consulted but unused:[/yellow] {d['url']}")
            for p in omissions.uncited_premises:
                console.print(f"[yellow]recorded but uncited:[/yellow] {p['text']}")
    return EXIT_OK if report.ok else EXIT_PARTIAL


def cmd_diff(args) -> int:
    from parsec.verify.diff import diff_sessions

    clock = RealClock()
    conn, _blobs = _open(args.data_dir)
    store = SessionStore(conn, clock)
    for sid in (args.session_a, args.session_b):
        if store.get(sid) is None:
            console.print(f"[red]unknown session {sid}[/red]")
            return EXIT_USAGE
    report = diff_sessions(conn, args.session_a, args.session_b, epsilon=args.epsilon)
    if args.as_json:
        print(json.dumps(report.to_payload()))
        return EXIT_OK if report.unchanged else EXIT_PARTIAL
    _render_diff(report)
    return EXIT_OK if report.unchanged else EXIT_PARTIAL


def _render_diff(report) -> None:
    """Human render of a DiffReport — shared by `parsec diff` and the diff
    `parsec refresh` emits at the end of its run.

    Session ids, queries, claim/premise text, and URLs are session-controlled
    — escape them so brackets can't restyle or break the render (same reason
    display_answer returns Text)."""
    console.print(f"[bold]{escape(report.session_a)}[/bold] → [bold]{escape(report.session_b)}[/bold]")
    if report.query_a != report.query_b:
        console.print(
            f"[yellow]queries differ — comparing anyway[/yellow]\n"
            f"[dim]A: {escape(report.query_a)}\nB: {escape(report.query_b)}[/dim]"
        )
    if report.rescored_under:
        versions = ", ".join(f"{k} {v}" for k, v in sorted(report.rescored_under.items()))
        console.print(
            f"[dim]the sessions were recorded under different credence versions; both are "
            f"re-scored here under {versions}[/dim]"
        )
    if report.config_skew:
        console.print(
            "[yellow]credence-relevant config differs between the sessions — part of "
            "any credence delta may be config, not evidence[/yellow]"
        )
    counts = report.counts
    console.print(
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
        console.print(table)
    else:
        console.print("[green]every claim held — no material changes[/green]")
    if report.documents:
        doc_table = Table("source", "change")
        for d in report.documents:
            doc_table.add_row(escape(d.url), d.status + (" (content differs at the same URL)" if d.status == "changed" else ""))
        console.print(doc_table)


def cmd_refresh(args) -> int:
    from parsec.refresh import run_refresh
    from parsec.verify.diff import diff_sessions

    clock = RealClock()
    conn, blobs = _open(args.data_dir)
    store = SessionStore(conn, clock)
    row = store.get(args.session_id)
    if row is None:
        console.print(f"[red]unknown session {args.session_id}[/red]")
        return EXIT_USAGE
    _warn_version_skew(row)
    config = store.get_config(args.session_id)
    live_adapter = make_adapter(config)
    with keep_awake(args.keep_awake):
        result = asyncio.run(
            run_refresh(
                conn, blobs, clock, args.session_id, live_adapter,
                fetch_transport=fetch_transport, refresh_all=args.refresh_all,
            )
        )
    if result.status not in ("done", "partial"):
        console.print(
            f"[red]refresh run {result.session_id} ended {result.status} — no diff emitted[/red]"
        )
        return EXIT_ERROR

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
        return EXIT_PARTIAL if material else EXIT_OK
    console.print(
        f"[dim]refreshed as {result.session_id} · {result.status} · {result.turns} turns[/dim]\n"
    )
    _render_diff(report)
    if result.status != "done":
        console.print(
            f"[yellow]refresh run finished {result.status} — the diff may be missing evidence[/yellow]"
        )
    return EXIT_PARTIAL if material else EXIT_OK


def cmd_watch(args) -> int:
    from parsec.watch import WatchRound, format_duration, run_watch

    clock = RealClock()
    conn, blobs = _open(args.data_dir)
    store = SessionStore(conn, clock)
    row = store.get(args.session_id)
    if row is None:
        console.print(f"[red]unknown session {args.session_id}[/red]")
        return EXIT_USAGE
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
            console.print(f"\n[bold]{head}[/bold] · {rnd.status} · [yellow]material change[/yellow]")
            _render_diff(rnd.report)
            if rnd.status != "done":
                console.print(
                    f"[yellow]refresh finished {rnd.status} — the diff may be missing evidence[/yellow]"
                )
        else:
            console.print(f"[dim]{head} · unchanged ({rnd.report.counts['held']} held)[/dim]")
        if rnd.labels:
            held = sum(1 for lb in rnd.labels if lb["label"] == 1)
            console.print(
                f"[dim]labels: +{len(rnd.labels)} ({held} held, {len(rnd.labels) - held} overturned)"
                f" → {escape(str(labels_path))}[/dim]"
            )
        if args.every is not None and (unbounded or rnd.index < args.rounds):
            console.print(f"[dim]next check in {format_duration(args.every)} (Ctrl-C to stop)[/dim]")

    try:
        with keep_awake(args.keep_awake):
            summary = asyncio.run(
                run_watch(
                    conn, blobs, clock, args.session_id,
                    make_adapter, fetch_transport=fetch_transport,
                    refresh_all=args.refresh_all, epsilon=args.epsilon,
                    every_s=args.every, rounds=args.rounds,
                    labels_path=labels_path, on_round=on_round,
                )
            )
    except KeyboardInterrupt:
        if not args.as_json:
            console.print(f"\n[dim]watch stopped after {len(seen)} round(s)[/dim]")
        return EXIT_PARTIAL if any(r.material for r in seen) else EXIT_OK

    if args.as_json:
        print(json.dumps(summary.to_payload()), flush=True)
    else:
        console.print(
            f"\n[dim]{len(summary.rounds)} round(s) · "
            f"{sum(1 for r in summary.rounds if r.material)} material · "
            f"{summary.labels_total} labels in {escape(str(labels_path))} "
            f"(`parsec calibrate {escape(str(labels_path))}`)[/dim]"
        )
    if summary.error:
        # --json stdout stays one JSON document per line: the summary line
        # already carries `error`, so the human message is human-mode only.
        if not args.as_json:
            console.print(f"[red]{escape(summary.error)} — watch stopped[/red]")
        return EXIT_ERROR
    return EXIT_PARTIAL if summary.material else EXIT_OK


def cmd_sessions(args) -> int:
    clock = RealClock()
    conn, blobs = _open(args.data_dir)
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
        console.print(table)
        return EXIT_OK
    row = store.get(args.session_id)
    if row is None:
        console.print(f"[red]unknown session {args.session_id}[/red]")
        return EXIT_USAGE
    console.print_json(row["config_json"])
    console.print(ledger.totals(args.session_id))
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
        console.print(stream_table)
    n_events = conn.execute(
        "SELECT COUNT(*) FROM events WHERE session_id=?", (args.session_id,)
    ).fetchone()[0]
    console.print(f"{n_events} events")
    coverage_rows = CoverageLedger(conn, EventLog(conn, clock)).all(args.session_id)
    if coverage_rows:
        table = Table("sq", "status", "question", "reason")
        for c in coverage_rows:
            table.add_row(c["sq_id"], c["status"], c["question"][:60], c["reason"] or "")
        console.print(table)
    if row["answer_blob"]:
        console.print(display_answer(blobs.get_text(row["answer_blob"])))
    return EXIT_OK


def cmd_fork(args) -> int:
    from parsec.fork import run_fork

    clock = RealClock()
    conn, blobs = _open(args.data_dir)
    row = SessionStore(conn, clock).get(args.session_id)
    if row is None:
        console.print(f"[red]unknown session {args.session_id}[/red]")
        return EXIT_USAGE
    _warn_version_skew(row)
    config = SessionStore(conn, clock).get_config(args.session_id)
    live_adapter = make_adapter(config)
    with keep_awake(args.keep_awake):
        result = asyncio.run(
            run_fork(
                conn, blobs, clock, args.session_id, args.at_call, live_adapter,
                fetch_transport=fetch_transport, steer=args.steer,
            )
        )
    if args.as_json:
        print(json.dumps({"session_id": result.session_id, "status": result.status, "answer": result.answer}))
    else:
        console.print(display_answer(result.answer))
        console.print(f"[dim]forked as {result.session_id} · {result.status}[/dim]")
    return EXIT_OK if result.status == "done" else EXIT_PARTIAL


def cmd_judge(args) -> int:
    from parsec.gateway.openai_adapter import OpenAIAdapter
    from parsec.verify.judge_pass import judge_pass

    clock = RealClock()
    conn, _blobs = _open(args.data_dir)
    if SessionStore(conn, clock).get(args.session_id) is None:
        console.print(f"[red]unknown session {args.session_id}[/red]")
        return EXIT_USAGE
    adapter = OpenAIAdapter()
    judgments = asyncio.run(
        judge_pass(conn, EventLog(conn, clock), args.session_id, adapter, args.judge_model)
    )
    if not judgments:
        console.print("no deduces/induces derivations to judge")
        return EXIT_OK
    table = Table("finding", "edge", "score", "rationale")
    for j in judgments:
        table.add_row(
            j.finding_id, j.edge_type,
            "—" if j.score is None else f"{j.score:.2f}", j.rationale[:80],
        )
    console.print(table)
    console.print("[dim]advisory only — judge scores gate nothing (§6)[/dim]")
    return EXIT_OK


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
        console.print(
            f"[red]{exc} — pass --full-archive to export all of them, or use "
            "'parsec eval make-case <session>' for one session[/red]"
        )
        return EXIT_USAGE
    except PortableCorpusError as exc:
        console.print(f"[red]{exc}[/red]")
        return EXIT_USAGE
    console.print(
        f"{source} → {dest}: {summary.rows} rows across "
        f"{sum(1 for n in summary.tables.values() if n)} tables, {summary.blobs} blobs"
    )
    return EXIT_OK


def _eval_run(args) -> int:
    from parsec.evals.case import discover_cases, load_case
    from parsec.evals.metrics import default_metrics
    from parsec.evals.runner import run_cases
    from parsec.evals.support import make_support_checker

    found = discover_cases(args.cases_root)
    if not found:
        console.print(f"[red]no cases found under {args.cases_root}[/red]")
        return EXIT_USAGE
    case_dirs = [d for d in found if args.tier in load_case(d).tiers]
    if not case_dirs:
        console.print(
            f"[red]none of the {len(found)} cases under {args.cases_root} "
            f"runs in the {args.tier} tier[/red]"
        )
        return EXIT_USAGE
    if args.tier == "harness":
        return _eval_run_harness(args, case_dirs)
    names = [n.strip() for n in args.metrics.split(",") if n.strip()] if args.metrics else None

    def factory(config: RunConfig):
        return make_adapter(config)

    judge_adapter = None
    if args.judge == "openai":
        from parsec.gateway.openai_adapter import OpenAIAdapter

        judge_adapter = OpenAIAdapter()
    try:
        metrics = default_metrics(judge_adapter, args.judge_model, names)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return EXIT_USAGE

    clock = RealClock()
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
            console.print(f"[red]{r.case_id}: report contradicts gold: {contradictions}[/red]")
    console.print(table)
    console.print(f"aggregate: {payload['aggregate']}  →  {args.out}")
    if payload["loss_histogram"]:
        console.print(f"losses: {_format_histogram(payload['loss_histogram'])}  (`parsec eval analyze {args.out}`)")
    return EXIT_OK if all(r.error is None for r in run.results) else EXIT_ERROR


def _eval_run_harness(args, case_dirs: list[Path]) -> int:
    """The keyless tier: a scripted model over each case's own pages, then
    its recorded graph re-scored. Never builds a model adapter."""
    from parsec.evals.harness import run_harness_cases

    with tempfile.TemporaryDirectory(prefix="parsec-eval-") as workdir:
        run = asyncio.run(
            run_harness_cases(case_dirs, Path(workdir), RealClock(), label=args.label)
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
    console.print(table)
    for r in run.results:
        if r.error is not None:
            console.print(f"[red]{escape(r.case_id)}: {escape(r.error)}[/red]")
    console.print(
        f"{len(case_dirs)} cases, {len(run.results)} results · "
        f"aggregate: {payload['aggregate']}  →  {args.out}"
    )
    return EXIT_OK if all(r.error is None for r in run.results) else EXIT_ERROR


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
        console.print(table)
        verdicts = Table("axis", "verdict", "n", "mean Δ", "±CI95")
        for v in comparison.verdicts:
            color = {"regressed": "red", "improved": "green"}.get(v.verdict, "yellow")
            verdicts.add_row(
                v.axis, f"[{color}]{v.verdict}[/{color}]", str(v.n_cases),
                "—" if v.mean_delta is None else f"{v.mean_delta:+.3f}",
                "—" if v.ci95 is None else f"{v.ci95:.3f}",
            )
        console.print(verdicts)
        if comparison.loss_deltas:
            losses = Table("loss pattern", "category", "before", "after", "Δ")
            for ld in comparison.loss_deltas:
                color = "red" if ld.delta > 0 else "green" if ld.delta < 0 else "dim"
                losses.add_row(
                    ld.pattern, ld.category, str(ld.before), str(ld.after),
                    f"[{color}]{ld.delta:+d}[/{color}]",
                )
            console.print(losses)
        for problem in comparison.coverage_problems:
            console.print(f"[red]not comparable — {problem}[/red]")
        if comparison.allow_added and (comparison.only_in_b or comparison.metrics_only_in_b):
            added = comparison.only_in_b + comparison.metrics_only_in_b
            console.print(f"[dim]added in B (allowed): {escape(', '.join(added))}[/dim]")
        for d in comparison.strict_failures:
            console.print(
                f"[red]strict: {escape(d.case_id)}/{escape(d.axis)} "
                f"{d.before:.4f} → {d.after:.4f}[/red]"
            )
        if comparison.strict:
            for case_id in comparison.newly_errored:
                console.print(f"[red]strict: {escape(case_id)} errored in B only[/red]")
        if comparison.advisory_regressions:
            axes = ", ".join(v.axis for v in comparison.advisory_regressions)
            console.print(f"[yellow]advisory axis regressed (never gates): {axes}[/yellow]")
        if comparison.regressed_axes:
            axes = ", ".join(v.axis for v in comparison.regressed_axes)
            console.print(f"[red]significant regression on: {axes} (epsilon={args.epsilon})[/red]")
        elif comparison.ok:
            console.print(
                "[green]no per-case regressions[/green]" if comparison.strict
                else "[green]no significant regressions[/green]"
            )
    return EXIT_OK if comparison.ok else EXIT_PARTIAL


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
            console.print(f"[red]no case {args.case!r} in {args.results}[/red]")
            return EXIT_USAGE
    if results and not any("losses" in r for r in results):
        console.print("[yellow]results file predates the loss taxonomy (M15); re-run `parsec eval run`[/yellow]")
        return EXIT_USAGE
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
        return EXIT_OK

    summary = Table("category", "pattern", "count", title=f"losses — {payload.get('label') or args.results.name}")
    for category in CATEGORY_ORDER:
        for pattern, count in by_category.get(category, {}).items():
            summary.add_row(category, pattern, str(count))
    if hist:
        console.print(summary)
    else:
        console.print("[green]no losses: every gold item found, every claim verified, no incidents[/green]")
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
        console.print(table)
    return EXIT_OK


def _eval_make_case(args) -> int:
    from parsec.evals.case import make_case_from_session
    from parsec.store.portable import PORTABLE_TABLES, PortableCorpusError
    from parsec.store.scope import session_closure

    clock = RealClock()
    if args.dry_run:
        # A preview never writes: no database or blob dir is created, and
        # the database is neither migrated nor locked for writing.
        db_path = args.data_dir / "parsec.db"
        if not db_path.is_file():
            console.print(f"[red]no database at {db_path}[/red]")
            return EXIT_USAGE
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, isolation_level=None)
        conn.row_factory = sqlite3.Row
        blobs = BlobStore(args.data_dir / "blobs", create=False)
    else:
        conn, blobs = _open(args.data_dir)
    try:
        row = SessionStore(conn, clock).get(args.session_id)
        if row is None:
            console.print(f"[red]unknown session {args.session_id}[/red]")
            return EXIT_USAGE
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
            console.print(f"sessions ({len(closure.sessions)}): {', '.join(closure.sessions)}")
            if closure.excluded_parents:
                console.print(
                    f"excluded parents: {', '.join(closure.excluded_parents)} "
                    "(pass --include-parents to include)"
                )
            table = Table("table", "rows", title="scoped export preview")
            for name in PORTABLE_TABLES:
                table.add_row(name, str(closure.table_counts.get(name, 0)))
            console.print(table)
            console.print(f"blobs: {len(closure.blobs)}")
            hosts = ", ".join(closure.hosts) if closure.hosts else "(none)"
            console.print(f"hosts: {hosts}")
            if closure.replayable:
                console.print("replay: yes")
            else:
                console.print(f"replay: no ({'; '.join(closure.replay_issues)})")
            return EXIT_OK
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
        console.print(f"[red]{exc}[/red]")
        return EXIT_USAGE
    console.print(
        f"case [bold]{case.case_id}[/bold] created at {args.out} — "
        f"edit case.json to add the gold must_find list"
    )
    return EXIT_OK


def _extract_label_pairs(data) -> list[tuple[float, int]]:
    """Accept a bare list of {credence, label} pairs, an object with a
    top-level "labels" list, or an eval results file whose per-case results
    carry harvested labels."""
    if isinstance(data, dict):
        if "results" in data:
            items = [pair for result in data["results"] for pair in (result.get("labels") or [])]
        else:
            items = data.get("labels", [])
    else:
        items = data
    return [(float(item["credence"]), int(item["label"])) for item in items]


def cmd_calibrate(args) -> int:
    from parsec.verify.calibration import MIN_LABELS, RECOMMENDED_LABELS, calibration_report

    pairs: list[tuple[float, int]] = []
    for path in args.labels:
        pairs += _extract_label_pairs(json.loads(path.read_text(encoding="utf-8")))
    if len(pairs) < MIN_LABELS:
        console.print(
            f"[red]calibration needs at least {MIN_LABELS} labeled claims; got {len(pairs)}[/red]"
        )
        return EXIT_USAGE

    payload = calibration_report(pairs)
    out = args.out or (args.data_dir / "calibration.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    console.print(f"fitted Platt scaling on {payload['n']} labeled claims")
    metrics = Table("metric", "raw heuristic", "calibrated")
    metrics.add_row("Brier", f"{payload['brier_raw']:.4f}", f"{payload['brier_calibrated']:.4f}")
    metrics.add_row(
        "smooth ECE", f"{payload['smooth_ece_raw']:.4f}", f"{payload['smooth_ece_calibrated']:.4f}"
    )
    console.print(metrics)
    ranges = ", ".join(f"{t} = {lo}–{hi}%" for t, (lo, hi) in payload["tier_ranges"].items())
    console.print(f"tier ranges (calibrated): {ranges}")
    rc = Table("coverage", "risk")
    for point in payload["risk_coverage"]:
        rc.add_row(f"{point['coverage']:.0%}", f"{point['risk']:.1%}")
    console.print(rc)
    if payload["underpowered"]:
        console.print(
            f"[yellow]only {payload['n']} labels (< {RECOMMENDED_LABELS}): the fit is weak — "
            "treat ranges as provisional and keep labeling[/yellow]"
        )
    console.print(f"→ {out}  (pass to `parsec ask --calibration {out}` for range-backed tiers)")
    return EXIT_OK


def cmd_notebook(args) -> int:
    clock = RealClock()
    conn, _blobs = _open(args.data_dir)
    if SessionStore(conn, clock).get(args.session_id) is None:
        console.print(f"[red]unknown session {args.session_id}[/red]")
        return EXIT_USAGE
    notebook = Notebook(conn, EventLog(conn, clock), clock)
    print(notebook.render(args.session_id))
    return EXIT_OK


def cmd_spans(args) -> int:
    conn, _blobs = _open(args.data_dir)
    spans = SpanStore(conn)
    row = spans.get(args.span_id)
    if row is None:
        console.print(f"[red]unknown span {args.span_id}[/red]")
        return EXIT_USAGE
    doc = DocumentStore(conn, RealClock()).get_document(row["doc_hash"])
    if doc is None:
        console.print(f"[red]span {args.span_id} has no document row[/red]")
        return EXIT_USAGE
    console.print(f"[bold]{args.span_id}[/bold] — {doc['url']} (fetched {doc['fetched_ts']})")
    console.print(row["text"])
    return EXIT_OK


def compose_in_editor(initial: str = "") -> str | None:
    """Open $VISUAL/$EDITOR on a temp file seeded with `initial`; return the
    saved text (stripped), or None on abort/empty."""
    import shlex
    import subprocess
    import tempfile

    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi"
    fd, path = tempfile.mkstemp(suffix=".md", prefix="parsec-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(initial)
        code = subprocess.call([*shlex.split(editor), path])
        text = Path(path).read_text(encoding="utf-8").strip()
    finally:
        os.unlink(path)
    return text if code == 0 and text else None


def render_brief_for_editor(brief) -> str:
    questions = "".join(f"- {q}\n" for q in brief.questions)
    return (
        "<!-- Edit the research brief below, then save and quit to submit it\n"
        "     as one brief-edit steering message. Quit without saving (or save\n"
        "     empty) to abort the edit and keep waiting at the gate. -->\n\n"
        f"## Scope\n{brief.scope or '(none)'}\n\n"
        f"## Effort\n{brief.effort}\n\n"
        f"## Subquestions\n{questions}"
    )


def handle_steer_line(loop, text: str) -> None:
    """One stdin line during a live run. At the brief gate, `edit` opens
    $EDITOR seeded with the proposed brief; the saved text is what gets
    steered (and recorded), so replay semantics are untouched."""
    brief = getattr(loop, "current_brief", None)
    if text.lower() == "edit" and brief is not None:
        edited = compose_in_editor(render_brief_for_editor(brief))
        if edited:
            loop.steer(edited)
        else:
            console.print("[dim]edit aborted; still at the brief gate[/dim]")
        return
    loop.steer(text)


def main(argv: list[str] | None = None) -> int:
    from parsec.user_config import apply_config, load_user_config

    parser = build_parser()
    config, _sources = load_user_config()
    apply_config(parser, config)
    args = parser.parse_args(argv)
    if args.command is None:
        from parsec.interactive import run_interactive

        return run_interactive(args.data_dir, config_sources=_sources, user_config=config)
    handlers = {
        "ask": cmd_ask,
        "demo": cmd_demo,
        "replay": cmd_replay,
        "verify": cmd_verify,
        "diff": cmd_diff,
        "refresh": cmd_refresh,
        "watch": cmd_watch,
        "fork": cmd_fork,
        "judge": cmd_judge,
        "eval": cmd_eval,
        "calibrate": cmd_calibrate,
        "sessions": cmd_sessions,
        "notebook": cmd_notebook,
        "spans": cmd_spans,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
