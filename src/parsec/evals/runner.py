"""Eval runner: execute cases against their frozen corpora and score them.

Each case run: fork the corpus by file copy → run the full orchestrator
loop in replay cache mode (any fetch outside the corpus is a CacheMiss, so
the world is frozen) → score every configured metric (M15.1 seam) →
diagnose losses (M15.2 taxonomy). The model itself is LIVE (or a scripted
fake in tests) — that is the point: same corpus, different harness/model,
measurable difference (T4).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from parsec.config import Budgets, CacheMode, Clock, RunConfig, new_session_behaviour
from parsec.evals.case import FIXTURES_FILE, EvalCase, copy_corpus, load_case
from parsec.evals.losses import Loss, diagnose_losses, histogram, merge_losses
from parsec.evals.metrics import (
    Metric,
    MetricContext,
    Scores,
    default_metrics,
    manifest,
    run_metrics,
)
from parsec.evals.support import MechanicalSupportChecker, SupportChecker, score_claim_support
from parsec.evals.trajectory import TrajectoryMetrics, compute_trajectory
from parsec.gateway.base import ModelAdapter
from parsec.gateway.gateway import ModelGateway
from parsec.loop.agent import OrchestratorLoop
from parsec.retrieval.embeddings import EmbeddingCache, HashedNgramEmbedder
from parsec.retrieval.fetcher import Fetcher
from parsec.retrieval.search_provider import FixtureSearchProvider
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
from parsec.tools.fetch import FetchTool
from parsec.tools.record_premises import RecordPremisesTool
from parsec.tools.search_broad import SearchBroadTool
from parsec.tools.search_within import SearchWithinTool

AdapterFactory = Callable[[RunConfig], ModelAdapter]


@dataclass
class CaseResult:
    case_id: str
    session_id: str
    status: str
    scores: Scores                           # means across runs
    trajectory: TrajectoryMetrics | None = None
    runs: int = 1
    per_run_scores: list[dict] = None  # type: ignore[assignment]
    turns: int = 0
    error: str | None = None
    # Calibration labels (M10): mechanically-labeled (credence, outcome)
    # pairs harvested from the run — the eval corpus is the label source
    # `parsec calibrate` consumes.
    labels: list[dict] = None  # type: ignore[assignment]
    # Loss taxonomy (M15.2): why points went missing, summed across runs.
    losses: list[Loss] = field(default_factory=list)

    def to_payload(self) -> dict:
        return {
            "case_id": self.case_id,
            "session_id": self.session_id,
            "status": self.status,
            "scores": self.scores.to_payload(),
            "trajectory": self.trajectory.to_payload() if self.trajectory else None,
            "runs": self.runs,
            "per_run_scores": self.per_run_scores or [],
            "turns": self.turns,
            "error": self.error,
            "labels": self.labels or [],
            "losses": [loss.to_payload() for loss in self.losses],
            "loss_histogram": histogram(self.losses),
        }


@dataclass
class EvalRun:
    label: str
    results: list[CaseResult] = field(default_factory=list)
    metrics: list[dict] = field(default_factory=list)  # the manifest: [{name, tier}]

    def to_payload(self) -> dict:
        return {
            "label": self.label,
            "metrics": self.metrics,
            "results": [r.to_payload() for r in self.results],
            "aggregate": self.aggregate(),
            "loss_histogram": histogram(loss for r in self.results for loss in r.losses),
        }

    def axes(self) -> list[str]:
        names = [m["name"] for m in self.metrics]
        for r in self.results:
            for name in r.scores.values:
                if name not in names:
                    names.append(name)
        return names

    def aggregate(self) -> dict:
        agg: dict[str, float | None] = {}
        for axis in self.axes():
            values = [
                v
                for r in self.results
                if (v := r.scores.values.get(axis)) is not None
            ]
            agg[axis] = round(sum(values) / len(values), 4) if values else None
        return agg


async def run_case(
    case_dir: Path,
    workdir: Path,
    adapter_factory: AdapterFactory,
    clock: Clock,
    model: str,
    judge_adapter: ModelAdapter | None = None,
    judge_model: str = "",
    runs: int = 1,
    support_checker: SupportChecker | None = None,
    metrics: list[Metric] | None = None,
) -> CaseResult:
    """Run a case `runs` times (fresh corpus fork each); scores are per-run
    means — with frozen corpora the only residual variance is agent sampling."""
    case: EvalCase = load_case(case_dir)
    metrics = metrics if metrics is not None else default_metrics(judge_adapter, judge_model)
    results: list[CaseResult] = []
    for r in range(runs):
        run_workdir = workdir / case.case_id / f"run-{r + 1}"
        result = await _run_once(
            case, case_dir, run_workdir, adapter_factory, clock, model,
            metrics, run_index=r, support_checker=support_checker,
        )
        results.append(result)
        if result.error is not None:
            break
    return _aggregate(case, results, runs)


def _aggregate(case: EvalCase, results: list[CaseResult], runs: int) -> CaseResult:
    first = results[0]
    if len(results) == 1:
        first.runs = runs if first.error is None else len(results)
        first.per_run_scores = [first.scores.to_payload()]
        return first
    return CaseResult(
        case_id=first.case_id,
        session_id=first.session_id,
        status=first.status,
        scores=Scores.mean([r.scores for r in results]),
        trajectory=first.trajectory,
        runs=len(results),
        per_run_scores=[r.scores.to_payload() for r in results],
        turns=first.turns,
        error=next((r.error for r in results if r.error), None),
        labels=[pair for r in results for pair in (r.labels or [])],
        losses=merge_losses([r.losses for r in results]),
    )


async def _run_once(
    case: EvalCase,
    case_dir: Path,
    workdir: Path,
    adapter_factory: AdapterFactory,
    clock: Clock,
    model: str,
    metrics: list[Metric],
    run_index: int,
    support_checker: SupportChecker | None = None,
) -> CaseResult:
    from parsec.db.connection import open_db

    data_dir = copy_corpus(case_dir, workdir)
    session_id = f"eval-{case.case_id}-r{run_index + 1}"

    config = RunConfig(
        **new_session_behaviour(case.as_of or clock.now_iso()),
        session_id=session_id,
        query=case.query,
        model=model,
        cache_mode=CacheMode.REPLAY,
        adapter="anthropic",  # informational; the factory decides
        budgets=Budgets(max_turns=case.max_turns, max_gap_rounds=case.max_gap_rounds),
        data_dir=data_dir,
        search_fixtures=case_dir / FIXTURES_FILE,
        answer_format="short" if case.expected_answer is not None else "report",
    )

    conn = open_db(data_dir / "parsec.db")
    blobs = BlobStore(data_dir / "blobs")
    return await run_and_score(
        case, config, conn, blobs, clock, adapter_factory(config), metrics,
        fixtures=case_dir / FIXTURES_FILE, support_checker=support_checker,
    )


async def run_and_score(
    case: EvalCase,
    config: RunConfig,
    conn,
    blobs: BlobStore,
    clock: Clock,
    adapter: ModelAdapter,
    metrics: list[Metric],
    fixtures: Path,
    support_checker: SupportChecker | None = None,
    transport=None,
    result_id: str | None = None,
    score_on_error: bool = False,
) -> CaseResult:
    """One session of `case` under `config`, then every metric over it.
    Fetches follow config.cache_mode: replay reads the frozen corpus, record
    goes to `transport` (the harness tier's fake web). result_id names the
    result when it is not the case id alone. score_on_error scores what a
    failed run left in the graph: a scripted run that dies because two
    premises were merged should still say so, not only that it died."""
    session_id = config.session_id
    case_id = result_id or case.case_id
    event_log = EventLog(conn, clock)
    ledger = Ledger(conn, clock)
    sessions = SessionStore(conn, clock)
    documents = DocumentStore(conn, clock)
    spans = SpanStore(conn)
    dag = DagStore(conn, event_log)

    gateway = ModelGateway(adapter, event_log, blobs, ledger, config)
    fetcher = Fetcher(documents, blobs, clock, config.cache_mode, transport=transport)
    registry = ToolRegistry(
        [
            FetchTool(fetcher, spans),
            RecordPremisesTool(dag, spans, documents),
            SearchWithinTool(spans, EmbeddingCache(conn, HashedNgramEmbedder())),
            SearchBroadTool(FixtureSearchProvider(fixtures)),
        ]
    )
    ctx = ToolContext(conn, blobs, event_log, ledger, config, clock)
    loop = OrchestratorLoop(
        config, gateway, registry, ctx, sessions, dag, spans, documents,
        CoverageLedger(conn, event_log), Notebook(conn, event_log, clock),
    )

    checker = support_checker or MechanicalSupportChecker()
    try:
        result = await loop.run()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        # The recording up to the failure is still diagnosable: the loop
        # journals its own error before re-raising (halted_error).
        mctx = MetricContext(
            conn, blobs, event_log, ledger, session_id, case,
            status="error", answer=None, support_checker=checker,
        )
        partial_scores = await run_metrics(metrics, mctx) if score_on_error else Scores([])
        return CaseResult(
            case_id, session_id, "error", partial_scores,
            error=error, losses=diagnose_losses(mctx, error=error),
        )

    mctx = MetricContext(
        conn, blobs, event_log, ledger, session_id, case,
        status=result.status, answer=result.answer, support_checker=checker,
        final_answer=result.final_answer,
    )
    scores = await run_metrics(metrics, mctx)
    trajectory = compute_trajectory(
        conn, event_log, ledger, session_id, case.gold_docs, case.distractor_docs
    )
    labels = _harvest_labels(conn, session_id, checker)
    return CaseResult(
        case_id, session_id, result.status, scores,
        trajectory=trajectory, turns=result.turns, labels=labels,
        losses=diagnose_losses(mctx),
    )


def _harvest_labels(conn, session_id: str, support_checker: SupportChecker) -> list[dict]:
    """Calibration labels (M10): every claim's persisted heuristic credence
    paired with a mechanical outcome from the claim-support grade
    (full -> correct, none -> incorrect; ambiguous partials are skipped)."""
    _, details = score_claim_support(conn, session_id, support_checker)
    credences = {
        row["node_id"]: row["credence"]
        for row in conn.execute(
            "SELECT node_id, credence FROM nodes WHERE session_id=? AND tier=4", (session_id,)
        )
    }
    labels = []
    for d in details:
        credence = credences.get(d.claim_id)
        if d.grade == "partial" or credence is None:
            continue
        labels.append({"credence": round(credence, 6), "label": 1 if d.grade == "full" else 0})
    return labels


async def run_cases(
    case_dirs: list[Path],
    workdir: Path,
    adapter_factory: AdapterFactory,
    clock: Clock,
    model: str,
    label: str = "",
    judge_adapter: ModelAdapter | None = None,
    judge_model: str = "",
    runs: int = 1,
    support_checker: SupportChecker | None = None,
    metrics: list[Metric] | None = None,
) -> EvalRun:
    metrics = metrics if metrics is not None else default_metrics(judge_adapter, judge_model)
    run = EvalRun(label=label, metrics=manifest(metrics))
    for case_dir in case_dirs:
        run.results.append(
            await run_case(
                case_dir, workdir, adapter_factory, clock, model,
                runs=runs, support_checker=support_checker, metrics=metrics,
            )
        )
    return run
