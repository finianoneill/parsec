"""The harness tier: a case measured with no model and no network.

Two measurements per case, each its own result row (`<case>@a1`,
`<case>@a2`), because they answer different questions:

  A1, ingestion   An empty data dir. The case's own pages are served by a
                  mock transport and fetched in record mode, so extraction,
                  span indexing, premise intake, computations and dating
                  all run under the code being tested. The model is the
                  case's script (parsec.evals.scripted). This is the tier
                  that catches an intake bug: two different facts merged
                  into one premise shows up here and nowhere downstream.

  A2, re-scoring  The graph the case recorded once (`corpus/`), imported
                  and scored again under today's rules: credence,
                  verification, the sentence check. No run happens. The
                  graph is frozen, so a number that moves here moved
                  because scoring changed, not because intake did.

Neither builds a live adapter. A case opts in with `"harness"` in its
`tiers`; it needs `script.json`, `pages/` and `corpus/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from parsec.config import Budgets, CacheMode, Clock, RunConfig, new_session_behaviour
from parsec.db.connection import open_db
from parsec.evals.case import (
    CORPUS_DIR,
    FIXTURES_FILE,
    PAGES_DIR,
    PAGES_MANIFEST,
    SCRIPT_FILE,
    EvalCase,
    copy_corpus,
    load_case,
)
from parsec.evals.metrics import (
    Metric,
    MetricContext,
    Scores,
    manifest,
    mechanical_metrics,
    run_metrics,
)
from parsec.evals.runner import CaseResult, EvalRun, run_and_score
from parsec.evals.scripted import SCRIPTED_MODEL, PhaseScriptAdapter, load_script
from parsec.store.blobs import BlobStore
from parsec.store.event_log import EventLog
from parsec.store.ledger import Ledger

A1, A2 = "a1", "a2"
# What re-scoring can move: everything else about a recorded graph (how many
# premises it has, what its final answer was) is fixed the day it is recorded.
RESCORING_METRICS = ("citation_faithfulness", "claim_support", "credence_error", "verdict_match")
# Used when a case does not fix its own reference time.
DEFAULT_AS_OF = "2026-01-01T00:00:00.000+00:00"


def result_id(case_id: str, tier: str) -> str:
    return f"{case_id}@{tier}"


def session_id(case_id: str) -> str:
    """The id of a case's ingestion session — and so of the session in its
    committed corpus, which is one such run."""
    return f"eval-{case_id}-{A1}"


def supports_harness(case: EvalCase) -> bool:
    return "harness" in case.tiers


def load_pages(case_dir: Path) -> dict[str, tuple[bytes, str]]:
    """url -> (raw bytes, content type) of the case's fake web."""
    pages_dir = case_dir / PAGES_DIR
    listing = json.loads((pages_dir / PAGES_MANIFEST).read_text(encoding="utf-8"))
    return {
        url: ((pages_dir / entry["file"]).read_bytes(), entry["content_type"])
        for url, entry in listing.items()
    }


def pages_transport(pages: dict[str, tuple[bytes, str]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        page = pages.get(str(request.url))
        if page is None:
            return httpx.Response(404, text="not found")
        raw, content_type = page
        return httpx.Response(200, content=raw, headers={"content-type": content_type})

    return httpx.MockTransport(handler)


def harness_config(case: EvalCase, case_dir: Path, data_dir: Path) -> RunConfig:
    return RunConfig(
        **new_session_behaviour(case.as_of or DEFAULT_AS_OF),
        session_id=session_id(case.case_id),
        query=case.query,
        model=SCRIPTED_MODEL,
        cache_mode=CacheMode.RECORD,
        adapter="fake",
        budgets=Budgets(
            max_turns=case.max_turns,
            max_gap_rounds=case.max_gap_rounds,
            # A script says what the model does in the calls the case is
            # about; a coverage retry is a call no script anticipated.
            max_coverage_gap_rounds=0,
        ),
        data_dir=data_dir,
        search_fixtures=case_dir / FIXTURES_FILE,
        answer_format="short" if case.expected_answer is not None else "report",
    )


async def run_ingestion(
    case_dir: Path, workdir: Path, clock: Clock, metrics: list[Metric]
) -> CaseResult:
    """A1. `workdir` is left holding the session's data dir."""
    case = load_case(case_dir)
    data_dir = workdir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    config = harness_config(case, case_dir, data_dir)
    conn = open_db(data_dir / "parsec.db")
    adapter = PhaseScriptAdapter(load_script(case_dir / SCRIPT_FILE))
    result = await run_and_score(
        case, config, conn, BlobStore(data_dir / "blobs"), clock, adapter, metrics,
        fixtures=case_dir / FIXTURES_FILE,
        transport=pages_transport(load_pages(case_dir)),
        result_id=result_id(case.case_id, A1),
        score_on_error=True,
    )
    unused = adapter.unused()
    if result.error is None and unused:
        # The run finished without asking for everything the script holds:
        # the harness skipped a call the case was written around.
        result.error = "script replies never requested: " + ", ".join(
            f"{phase} ({n})" for phase, n in sorted(unused.items())
        )
    conn.close()
    return result


async def run_rescoring(
    case_dir: Path, workdir: Path, clock: Clock, metrics: list[Metric]
) -> CaseResult:
    """A2: the committed graph under today's scoring."""
    case = load_case(case_dir)
    name = result_id(case.case_id, A2)
    sid = session_id(case.case_id)
    if not (case_dir / CORPUS_DIR).is_dir():
        return CaseResult(name, sid, "error", Scores([]), error=f"{case_dir} has no {CORPUS_DIR}/")
    data_dir = copy_corpus(case_dir, workdir)
    conn = open_db(data_dir / "parsec.db")
    try:
        if conn.execute("SELECT 1 FROM sessions WHERE session_id=?", (sid,)).fetchone() is None:
            return CaseResult(
                name, sid, "error", Scores([]),
                error=f"{CORPUS_DIR}/ holds no session {sid}",
            )
        ctx = MetricContext(
            conn, BlobStore(data_dir / "blobs"), EventLog(conn, clock), Ledger(conn, clock),
            sid, case, status=None, answer=None,
        )
        scores = await run_metrics(metrics, ctx)
        return CaseResult(name, sid, "rescored", scores)
    finally:
        conn.close()


async def run_harness_cases(
    case_dirs: list[Path], workdir: Path, clock: Clock, label: str = ""
) -> EvalRun:
    """Both harness measurements for every case that supports the tier."""
    ingestion = mechanical_metrics()
    rescoring = mechanical_metrics(RESCORING_METRICS)
    run = EvalRun(label=label, metrics=manifest(ingestion))
    for case_dir in case_dirs:
        case = load_case(case_dir)
        if not supports_harness(case):
            continue
        scratch = workdir / case.case_id
        for tier, measure, metrics in (
            (A1, run_ingestion, ingestion),
            (A2, run_rescoring, rescoring),
        ):
            result = await measure(case_dir, scratch / tier, clock, metrics)
            result.per_run_scores = [result.scores.to_payload()]
            run.results.append(result)
    return run
