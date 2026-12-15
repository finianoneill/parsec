"""OrchestratorLoop: plan → dispatch subagents → write → verify.

The harness owns every cycle (T1). The orchestrator makes exactly two kinds
of model calls itself — decomposition and writing — and neither ever
contains a raw document (T6): subagents are the only consumers of fetched
content, each in its own context with retrieval tools only. The recursion
ban is structural: a subagent's registry simply has no dispatch tool (§3).

M11 (T8 — concurrency is recorded, not forbidden): subagents may run
CONCURRENTLY in waves of `budgets.parallel_subagents` (≤5). Determinism
comes from the Temporal pattern, not sequentialism:
  - each subagent is its own event stream (contextvar-scoped), internally
    sequential exactly as before; replay serves its calls per-stream;
  - the one nondeterministic cross-stream fact — completion order — is
    journaled as SUBAGENT_JOINED events, and results are FOLDED into
    shared state (DAG findings, coverage, notebook, writer input order)
    only at join time, in that order; replay folds in the recorded order;
  - in-flight budget gates read only stream-local spend against a wave
    allowance snapshotted at the (deterministic) dispatch boundary, never
    live global totals that vary with interleaving;
  - parallel fan-out happens ONLY at the dispatch boundary, research only —
    the writer is always single (WS-E.3), and gap-fill stays one targeted
    subagent.
Sequential mode (parallel_subagents=1) remains the default and the
permanent config fallback; it is also what `fork --at-call` requires.
"""

from __future__ import annotations

import json
import sqlite3
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from parsec.config import (
    EffortLimits,
    RunConfig,
    behaviour_level,
    effort_limits,
)
from parsec.errors import (
    BudgetExceeded,
    HaltRequested,
)
from parsec.gateway.gateway import ModelGateway
from parsec.loop import gates, prompts, waves, writer
from parsec.loop.citations import (
    CitationCheck,
    final_answer_of,
    write_claims,
)
from parsec.loop.compute import run_compute_step
from parsec.loop.gates import WaveAllowance
from parsec.loop.gates import cap_reason as _cap_reason
from parsec.loop.states import AgentState, StateMachine
from parsec.loop.status import unanswered_subquestions
from parsec.loop.structured import (
    BriefSubmission,
    BriefSubmissionV2,
    structured_call,
    validate_tool_call,
)
from parsec.loop.waves import SubagentOutcome, Submission, Subquestion
from parsec.loop.writer import MAX_REPAIR_ROUNDS
from parsec.models.events import EventType
from parsec.models.gateway import ModelResponse
from parsec.models.report import FindingDraft, FindingDraftV2
from parsec.store.coverage import CoverageLedger
from parsec.store.dag import DagStore
from parsec.store.documents import DocumentStore
from parsec.store.notebook import Notebook
from parsec.store.sessions import SessionStore
from parsec.store.spans import SpanStore
from parsec.tools.base import ToolContext, ToolRegistry
from parsec.verify.calibration import PlattScaling, tier_ranges
from parsec.verify.computations import ComputationCheck
from parsec.verify.conflict import dual_perspective_question
from parsec.verify.credence import (
    CredenceReport,
    annotate,
    compute_credences,
    credence_settings,
    source_tier,
)
from parsec.verify.dating import NOW
from parsec.verify.nli import make_grounded_checker
from parsec.verify.omission import OmissionReport, detect_omissions, extraction_note
from parsec.verify.structural import verify_session

if TYPE_CHECKING:
    from parsec.refresh import RefreshSeed  # refresh imports this module

MAX_BRIEF_ROUNDS = 3  # brief-gate edit rounds before the latest brief proceeds

# Source-tier prior at/above which a source counts as PRIMARY: a fetch of
# such a source that yields no citable text is a loud coverage failure, never
# a silent downgrade to whatever secondary sources happened to extract.
PRIMARY_SOURCE_TIER = 0.8

_APPROVALS = frozenset({"approve", "approved", "ok", "yes", "y", "lgtm"})

__all__ = [
    "MAX_BRIEF_ROUNDS",
    "MAX_REPAIR_ROUNDS",
    "PRIMARY_SOURCE_TIER",
    "Brief",
    "OrchestratorLoop",
    "RunResult",
    "SubagentOutcome",
    "Submission",
    "Subquestion",
    "WaveAllowance",
    "_cap_reason",
]


@dataclass
class Brief:
    """The scoping artifact (M12, WS-F.1): what the research will cover, how
    hard to try, and the decomposition. Persisted as a RESEARCH_BRIEF event
    and (with --brief-gate) approvable/editable via recorded steering."""

    scope: str
    effort: str  # quick | standard | deep
    questions: list[str]
    # recency >= 2: one target time per question; None = all "now".
    target_times: list[str] | None = None


@dataclass
class RunResult:
    session_id: str
    status: str  # done | partial | halted_budget | halted_error | halted_user
    answer: str
    claims_total: int = 0
    unresolved: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    coverage: dict[str, str] = field(default_factory=dict)
    low_confidence: list[str] = field(default_factory=list)  # claims below stakes threshold
    unused_sources: list[str] = field(default_factory=list)  # consulted-but-unused URLs
    turns: int = 0
    # answer_format "short": the checked value of the FINAL ANSWER line, ""
    # when there is none the harness can stand behind; and how it was checked
    # ("verified" | "cited-only"). See loop.final_answer.
    final_answer: str = ""
    final_answer_support: str | None = None


class OrchestratorLoop:
    def __init__(
        self,
        config: RunConfig,
        gateway: ModelGateway,
        registry: ToolRegistry,
        tool_ctx: ToolContext,
        sessions: SessionStore,
        dag: DagStore,
        spans: SpanStore,
        documents: DocumentStore,
        coverage: CoverageLedger,
        notebook: Notebook,
        parent_session_id: str | None = None,
    ):
        self.config = config
        self.gateway = gateway
        self.registry = registry
        self.ctx = tool_ctx
        self.sessions = sessions
        self.dag = dag
        self.spans = spans
        self.documents = documents
        self.coverage = coverage
        self.notebook = notebook
        self.parent_session_id = parent_session_id
        self.event_log = tool_ctx.event_log
        self.ledger = tool_ctx.ledger
        self.blobs = tool_ctx.blobs
        self.clock = tool_ctx.clock
        self.halt_requested = False
        self.turns = 0
        # Which cap the research gate last tripped on (None while passing) —
        # blocked-coverage reasons name it instead of a bare "budget".
        self.gate_reason: str | None = None
        # Grounded-NLI tier for verification stage 2 (M9), from the frozen
        # config so replayed sessions verify identically.
        self.nli_checker = make_grounded_checker(config.nli_checker)
        # Range-backed tier rendering (M10): calibration is frozen into the
        # config at session start, so the appendix replays byte-identically.
        self._tier_ranges = (
            tier_ranges(PlattScaling.from_payload(config.calibration))
            if config.calibration
            else None
        )
        # Steering (§3): user messages injected without tearing down the turn.
        # Live input lands in the queue; replay re-injects the recorded
        # steering at the recorded turn indices via scripted_steering.
        self._steer_queue: deque[str] = deque()
        self.scripted_steering: dict[int, list[str]] = {}
        # The gate primitive's scripted replies (Phase 5, generalized from
        # the M12 brief gate): recorded approvals/edits keyed by (gate tag,
        # turn index) — they ARE steering events, payload-tagged with their
        # gate, so every gate that uses the primitive replays byte-identically.
        self.scripted_gates: dict[tuple[str, int], list[str]] = {}
        # The cost gate fires at most once per run.
        self._cost_gate_passed = False
        # The proposal currently waiting at the gate — read by the CLI's
        # stdin thread to seed $EDITOR; never consulted by loop logic.
        self.current_brief: Brief | None = None
        # Brief state: scope rides in subagent prompts; effort limits are the
        # harness-enforced dispatch caps. Defaults = full configured caps.
        self.brief_scope = ""
        self.effort_limits: EffortLimits = effort_limits("deep", config.budgets)  # see _plan
        # M14.2 refresh seed: when set, the plan is seeded from a prior
        # session's recorded brief (no decomposition call) and its
        # stable-evidence subquestions carry forward instead of
        # re-dispatching. Set by refresh.run_refresh — and by replay/fork
        # for sessions whose config records refresh_of, re-derived from the
        # same immutable parent, so seeded sessions replay byte-identically.
        self.refresh_seed: RefreshSeed | None = None
        # M11 replay scheduler: recorded join order per wave. Empty on live
        # runs (observed completion order is used and journaled); set by the
        # replay runner from the recorded SUBAGENT_JOINED events.
        self.scripted_join_order: list[list[str]] = []
        # Writer input order = fold order (deterministic under concurrency);
        # global created_seq would vary with cross-stream interleaving.
        self._writer_premises: list[str] = []
        self._writer_findings: list[str] = []
        # Set by run(): the state machine (so mid-subagent progress snapshots
        # can name the phase) and the writer's wall-clock grace flag.
        self._sm: StateMachine | None = None
        self._wall_grace = False
        # Writer degradation level (Phase 2): 0 = full evidence text, 1/2 =
        # clipped lines. Monotonic across writer rounds — once reduced, stay
        # reduced (deterministic under gap-fill rewrites).
        self._writer_level = 0
        self._writer_view: tuple | None = None
        # The newest writer draft and its citation problems (M15.8): a budget
        # halt after the writer has produced text returns that text, not a
        # premise dump — the draft is the run's most valuable artifact.
        self._latest_draft: str | None = None
        self._latest_problems: list[str] = []
        # WS0: check what each sentence SAYS against what it cites. Read once
        # from the frozen config, so a recording keeps the check it ran with.
        self.sentence_check = behaviour_level(config.sentence_check) >= 1
        # WS3: findings' numbers are checked, and `computes` findings are
        # recomputed, when the session records derivations >= 2.
        self.derivations = behaviour_level(config.derivations)
        # WS2: subquestions carry a target time and premises are dated.
        self.dated = behaviour_level(config.recency) >= 2
        self._brief_model = BriefSubmissionV2 if self.dated else BriefSubmission
        # G9: a compute step before each writer pass, with a turn kept for
        # it. What research may not spend: the writer's turn, plus that one.
        self.compute_step = behaviour_level(config.compute_step) >= 1
        self._turns_held_back = 2 if self.compute_step else 1
        self._computed_over: tuple[str, ...] | None = None  # premises the step last saw
        # G10: a subagent's last turn is reserved for submit_report.
        self.submit_reserved = behaviour_level(config.subagent_submit) >= 1
        # G11: `done` also requires every planned subquestion answered.
        self.run_status = behaviour_level(config.run_status)
        # G12: the answer ends with a checked FINAL ANSWER line.
        self.short_answer = config.answer_format == "short"
        # Optional progress hook for the live CLI view; called with snapshots.
        self.reporter: Callable[[dict], None] | None = None

    def steer(self, text: str) -> None:
        """Thread-safe enough for a stdin reader thread: deque.append is atomic."""
        self._steer_queue.append(text)

    def request_halt(self) -> None:
        """Graceful abort (the CLI's SIGINT handler, or any embedding caller).
        Thread-safe (a bool store): the next gate or gate-wait raises
        HaltRequested, which run() turns into a journaled USER_ABORT and a
        session row finished as halted_user — never a row stuck 'running'."""
        self.halt_requested = True

    async def run(self) -> RunResult:
        cfg = self.config
        sid = cfg.session_id
        self.sessions.create(cfg, parent_session_id=self.parent_session_id)
        self.event_log.append(
            sid,
            "harness",
            EventType.SESSION_STARTED,
            {"session_id": sid, "query": cfg.query, "config": cfg.to_json_dict()},
        )
        sm = StateMachine(self.event_log, sid)
        self._sm = sm
        self._start_mono = self.clock.monotonic()
        self.gateway.wall_budget = self._wall_budget
        self.registry.wall_budget = self._wall_budget

        try:
            subquestions = await self._plan()
            if self.refresh_seed is not None:
                subquestions = self._apply_refresh_seed(subquestions)
            partial = False

            if self.config.budgets.parallel_subagents > 1 and len(subquestions) > 1:
                partial = await self._run_parallel(sm, subquestions)
            else:
                for i, sq in enumerate(subquestions):
                    sm.transition(AgentState.DISPATCHING, sq.sq_id)
                    self._notify(sm)
                    if self._gate() or await self._cost_gate():
                        partial = True
                        break
                    sm.transition(AgentState.COLLECTING, sq.sq_id)
                    self._notify(sm)
                    await self._run_subagent(sq, remaining_sqs=len(subquestions) - i)
                    self._notify(sm)

            # Coverage gate (§2.3): the writer must not run over open items.
            # A budget break above leaves later items open — mark them blocked
            # with the cap that tripped, so the ledger is fully resolved AND
            # diagnosable.
            blocked_reason = f"{self.gate_reason or 'budget exhausted'} before dispatch"
            for row in self.coverage.open_items(sid):
                self.coverage.set_status(sid, row["sq_id"], "blocked", blocked_reason)
                partial = True

            # Primary-source audit: a high-tier fetch that yielded no citable
            # text demotes its subquestion from answered to partial — the
            # ledger (and the writer's gaps) must say the central document
            # went unread, not let secondary evidence stand in silently.
            failed_primary = self._failed_primary_sources()
            self._demote_for_failed_primaries(failed_primary)

            # Writer/verify rounds with bounded gap-filling (§3): a low-credence
            # verdict is a search gradient, not a pass/fail gate — localize the
            # weakest premise, dispatch ONE targeted subagent, rewrite. A
            # PARTIAL coverage row with budget headroom is the same kind of
            # gradient: retry the subquestion before settling for the gap.
            gap_rounds = 0
            coverage_rounds = 0
            retried_sqs: set[str] = set()
            while True:
                if self.compute_step:
                    await run_compute_step(self, sm)
                sm.transition(AgentState.WRITING, "writer over premises/findings")
                self._notify(sm)
                answer, writer_messages = await self._writer_phase()

                sm.transition(AgentState.VERIFYING, "citation check + structural verification")
                self._notify(sm)
                answer, check = await self._cite_check_with_repair(answer, writer_messages)
                claims = write_claims(sid, check, self.dag, self.sentence_check)

                vreport = verify_session(
                    self.ctx.conn, self.blobs, sid, nli_checker=self.nli_checker,
                    sentence_check=self.sentence_check,
                    derivations=self.derivations,
                    recency=2 if self.dated else 1,
                    quantities=behaviour_level(self.config.quantities),
                )
                self.event_log.append(
                    sid, "harness", EventType.VERIFICATION_COMPLETED, vreport.to_payload()
                )
                # §6 stage 3: recompute credence over the whole graph.
                credence = self._compute_credences()
                self.event_log.append(
                    sid,
                    "harness",
                    EventType.CREDENCE_COMPUTED,
                    {
                        "flagged": credence.flagged_claims,
                        "credences": {
                            nid: round(nc.credence, 6) for nid, nc in sorted(credence.nodes.items())
                        },
                    },
                )
                if (
                    credence.flagged_claims
                    and gap_rounds < self.effort_limits.max_gap_rounds
                    and not partial
                    and not self._gate()
                ):
                    sm.transition(AgentState.GAP_FILLING, f"round {gap_rounds + 1}")
                    self._notify(sm)
                    await self._gap_fill(credence, gap_rounds)
                    gap_rounds += 1
                    # This round's claims are superseded by the rewrite; their
                    # node_added events remain in the log as the audit trail.
                    self.dag.delete_claims(sid)
                    continue
                coverage_target = self._coverage_gap_target(retried_sqs)
                if (
                    coverage_target is not None
                    and coverage_rounds < self.effort_limits.max_coverage_gap_rounds
                    and not partial
                    and self._coverage_headroom()
                    and not self._gate()
                ):
                    sm.transition(
                        AgentState.GAP_FILLING,
                        f"coverage round {coverage_rounds + 1}: {coverage_target['sq_id']}",
                    )
                    self._notify(sm)
                    retried_sqs.add(coverage_target["sq_id"])
                    await self._coverage_gap_fill(coverage_target, coverage_rounds)
                    coverage_rounds += 1
                    self.dag.delete_claims(sid)
                    continue
                break

            violations = [f"{v.check}: {v.detail}" for v in vreport.violations]
            # §6 stage 4: bottom-up omission traversal over the final graph.
            omissions = detect_omissions(self.ctx.conn, self.event_log, sid)
            self.event_log.append(
                sid, "harness", EventType.OMISSION_DETECTED, omissions.to_payload()
            )
            answer = answer + self._build_appendix(credence, omissions, failed_primary, check)
            low_confidence = self._low_confidence_lines(credence)

            answer_blob = self.blobs.put(answer)
            coverage = self.coverage.summary(sid)
            emitted: dict = {
                "answer_blob": answer_blob,
                "claim_count": claims,
                "unresolved": check.problems,
                "verification_ok": vreport.ok,
                "coverage": coverage,
                "flagged_claims": credence.flagged_claims,
                "unused_documents": [d["url"] for d in omissions.unused_documents],
                "partial": partial,
            }
            # Read here, after gap-fill and coverage retries have had their
            # chance. Kept apart from `partial`, which means research was cut
            # short and also switches those recovery rounds off.
            unanswered: list[str] = []
            if self.run_status >= 1:
                unanswered = [
                    row["sq_id"] for row in unanswered_subquestions(self.coverage.all(sid))
                ]
                emitted["unanswered"] = unanswered
            # A short answer the harness cannot stand behind is no answer:
            # the report still ships, and the run is partial.
            final = final_answer_of(check) if self.short_answer else None
            if self.short_answer:
                emitted["final_answer"] = final.value if final else ""
                emitted["final_answer_support"] = final.support if final else None
            self.event_log.append(sid, "harness", EventType.ANSWER_EMITTED, emitted)
            answered = final is not None or not self.short_answer
            status = (
                "done"
                if (not partial and check.ok and vreport.ok and not unanswered and answered)
                else "partial"
            )
            sm.transition(AgentState.DONE, status)
            self._finish(sid, status, answer_blob)
            return RunResult(
                sid, status, answer, claims, check.problems, violations, coverage,
                low_confidence, [d["url"] for d in omissions.unused_documents], self.turns,
                final_answer=final.value if final else "",
                final_answer_support=final.support if final else None,
            )

        except BudgetExceeded as exc:
            answer = self._best_effort_answer(exc)
            answer_blob = self.blobs.put(answer)
            self.event_log.append(
                sid, "harness", EventType.ERROR, {"kind": "budget_exceeded", "detail": str(exc)}
            )
            sm.transition(AgentState.HALTED, f"budget: {exc.category}")
            self._finish(sid, "halted_budget", answer_blob)
            unresolved = [str(exc)]
            if self.config.halt_keeps_draft and self._latest_draft:
                unresolved += self._latest_problems
            return RunResult(
                sid, "halted_budget", answer, 0, unresolved, [],
                self.coverage.summary(sid), turns=self.turns,
            )
        except HaltRequested:
            self.event_log.append(sid, "user", EventType.USER_ABORT, {})
            sm.transition(AgentState.HALTED, "user abort")
            self._finish(sid, "halted_user", None)
            return RunResult(
                sid, "halted_user", "", 0, [], [], self.coverage.summary(sid), turns=self.turns
            )
        except Exception as exc:
            self.event_log.append(
                sid, "harness", EventType.ERROR, {"kind": type(exc).__name__, "detail": str(exc)}
            )
            sm.transition(AgentState.HALTED, f"error: {type(exc).__name__}")
            self._finish(sid, "halted_error", None)
            raise

    # -- planning ------------------------------------------------------------

    async def _plan(self) -> list[Subquestion]:
        """Scoping phase (M12): the decomposer produces a research BRIEF —
        scope, effort estimate, subquestions — persisted as a RESEARCH_BRIEF
        event. With --brief-gate, the brief waits for recorded steering:
        "approve" dispatches, anything else is an edit fed back to the
        decomposer. An invalid response gets one structured repair round
        (Phase 3: per-field errors back to the model, tool_choice pinned);
        only then does the harness fall back to the whole query as a single
        subquestion (never crashes)."""
        cfg = self.config
        sid = cfg.session_id
        if self.refresh_seed is not None:
            # M14.2: the parent already scoped this question — reuse its
            # recorded brief verbatim, spending zero model calls on planning.
            seed = self.refresh_seed
            brief = Brief(
                seed.scope, seed.effort, list(seed.questions), list(seed.target_times) or None
            )
            note = f"refresh: brief seeded from {seed.parent_session_id}"
        elif self._gate():
            brief = Brief("", "deep", [cfg.query])
            note = "decomposition skipped (budget); whole query as sq-1"
        else:
            brief, note, resp = await self._decompose()
            if cfg.brief_gate:
                brief, note = await self._brief_gate(brief, note, resp)

        self.brief_scope = brief.scope
        # WS-F.4: the effort estimate becomes harness-enforced dispatch caps.
        self.effort_limits = effort_limits(
            brief.effort, cfg.budgets, reserved_turns=1 + self._turns_held_back
        )
        questions = brief.questions[: self.effort_limits.max_subquestions]
        targets: list[str | None] = [None] * len(questions)
        if self.dated:
            # A brief without target times (the budget fallback, a seed from
            # a parent that predates them) asks about now.
            given = brief.target_times or []
            targets = [given[i] if i < len(given) else NOW for i in range(len(questions))]
        subquestions = [
            Subquestion(f"sq-{i + 1}", q, targets[i]) for i, q in enumerate(questions)
        ]

        brief_payload: dict = {
            "scope": brief.scope,
            "effort": brief.effort,
            "subquestions": questions,
            "limits": self.effort_limits.model_dump(),
            "gated": cfg.brief_gate,
        }
        if self.dated:
            brief_payload["target_times"] = targets
        if self.refresh_seed is not None:
            brief_payload["seeded_from"] = self.refresh_seed.parent_session_id
        self.event_log.append(sid, "harness", EventType.RESEARCH_BRIEF, brief_payload)
        self.event_log.append(
            sid,
            "harness",
            EventType.SUBQUESTIONS_PLANNED,
            {
                "subquestions": [
                    {"sq_id": s.sq_id, "question": s.question}
                    | ({"target_time": s.target_time} if self.dated else {})
                    for s in subquestions
                ]
            },
        )
        for s in subquestions:
            self.coverage.create(sid, s.sq_id, s.question)
        # No session id in notebook text: replayed sessions must produce
        # byte-identical entries (the entry hash is in the event projection).
        md = [f"**Query:** {cfg.query}", ""]
        if brief.scope:
            md += ["## Research brief", brief.scope, f"_Effort: {brief.effort}_", ""]
        md.append("## Plan")
        md += [f"- {s.sq_id}: {s.question}" for s in subquestions]
        if note:
            md.append(f"\n_{note}_")
        self.notebook.append(sid, "orchestrator", "\n".join(md))
        return subquestions

    async def _decompose(self) -> tuple[Brief, str, ModelResponse]:
        """The initial decomposition through the structured contract: one
        bounded repair round with per-field errors before falling back."""
        cfg = self.config

        async def complete(messages: list[dict], tool_choice: dict | None) -> ModelResponse:
            resp = await self.gateway.complete(
                prompts.build_decomposer_request(
                    cfg, cfg.query, messages=messages, tool_choice=tool_choice
                )
            )
            self.turns += 1
            return resp

        outcome = await structured_call(
            complete,
            [{"role": "user", "content": prompts.decomposer_user_prompt(cfg, cfg.query)}],
            self._brief_model,
            "submit_subquestions",
            "Call submit_subquestions again with a corrected brief.",
            max_repairs=MAX_REPAIR_ROUNDS,
        )
        if outcome.value is not None:
            sub = outcome.value
            note = (
                f"brief repaired after {outcome.repairs} invalid attempt(s)"
                if outcome.repairs
                else ""
            )
            return self._brief_from(sub), note, outcome.resp
        detail = "; ".join(outcome.problems)
        return (
            Brief("", "deep", [cfg.query]),
            f"decomposition invalid ({detail}); whole query as sq-1",
            outcome.resp,
        )

    @staticmethod
    def _brief_from(sub: BriefSubmission) -> Brief:
        return Brief(sub.scope, sub.effort, sub.subquestions, getattr(sub, "target_times", None))

    def _parse_brief(self, resp: ModelResponse) -> tuple[Brief, str]:
        """Single-shot validation for brief-gate revision rounds: the user
        is at the gate to steer again, so no automated repair is spent."""
        sub, _, problems = validate_tool_call(resp, "submit_subquestions", self._brief_model)
        if sub is not None:
            return self._brief_from(sub), ""
        detail = "; ".join(problems)
        return (
            Brief("", "deep", [self.config.query]),
            f"decomposition invalid ({detail}); whole query as sq-1",
        )

    async def _brief_gate(
        self, brief: Brief, note: str, resp: ModelResponse
    ) -> tuple[Brief, str]:
        """The approvable gate (M12): each proposal is journaled, then the
        loop blocks for one steering message. Approvals proceed; edits extend
        the decomposer transcript (append-only — the prefix stays cached) and
        produce a revised brief. Every message is a recorded steering event,
        so gated sessions replay byte-identically."""
        cfg = self.config
        sid = cfg.session_id
        messages: list[dict] = [
            {"role": "user", "content": prompts.decomposer_user_prompt(cfg, cfg.query)}
        ]
        for round_index in range(MAX_BRIEF_ROUNDS):
            self.event_log.append(
                sid,
                "harness",
                EventType.RESEARCH_BRIEF,
                {
                    "scope": brief.scope,
                    "effort": brief.effort,
                    "subquestions": brief.questions,
                    "proposal": round_index,
                    "status": "proposed",
                }
                | ({"target_times": brief.target_times} if self.dated else {}),
            )
            self.current_brief = brief
            try:
                text = await self._await_gate_message("brief")
            finally:
                self.current_brief = None
            if text.strip().lower() in _APPROVALS:
                return brief, note
            if self._gate():
                return brief, (note + "; " if note else "") + "brief edits cut short by budget"
            messages.append({"role": "assistant", "content": resp.content})
            tool_results = [
                {
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": "brief received; the user requested changes",
                }
                for block in resp.tool_uses
                if block.get("name") == "submit_subquestions"
            ]
            messages.append(
                {
                    "role": "user",
                    "content": [*tool_results, {"type": "text", "text": f"[brief edit] {text}\nRevise the brief and call submit_subquestions again."}],
                }
            )
            resp = await self.gateway.complete(
                prompts.build_decomposer_request(cfg, cfg.query, messages=list(messages))
            )
            self.turns += 1
            brief, note = self._parse_brief(resp)
        return brief, (note + "; " if note else "") + "brief edit rounds exhausted; proceeding"

    async def _await_gate_message(self, gate: str) -> str:
        """The gate primitive's reply channel (Phase 5): block until one
        steering message arrives (live) or take the recorded reply at this
        (gate, turn index) key (replay), then journal it gate-tagged so
        replay re-injects it through the same gate. Wall-clock budget still
        applies — an unattended gate degrades to the best-effort path."""
        sid = self.config.session_id
        while True:
            scripted = self.scripted_gates.get((gate, self.turns))
            if scripted:
                text = scripted.pop(0)
                break
            if self._steer_queue:
                text = self._steer_queue.popleft()
                break
            if self.halt_requested:
                raise HaltRequested()
            elapsed = self.clock.monotonic() - self._start_mono
            if elapsed >= self.config.budgets.max_wall_seconds:
                raise BudgetExceeded("wall_seconds", elapsed, self.config.budgets.max_wall_seconds)
            await self.clock.sleep(0.05)
        self.event_log.append(
            sid,
            "user",
            EventType.STEERING_INJECTED,
            {"turn_index": self.turns, "text": text, "gate": gate},
        )
        return text

    async def _cost_gate(self) -> bool:
        """The gate primitive's second consumer (Phase 5): once spend
        crosses the configured fraction of the USD cap at a dispatch
        boundary — a deterministic point — journal a proposal and block for
        one reply. Approval continues; anything else stops dispatching, so
        remaining subquestions resolve as declined and the writer wraps up
        what was gathered. Fires at most once per run."""
        threshold = self.config.cost_gate_threshold
        if threshold is None or self._cost_gate_passed:
            return False
        sid = self.config.session_id
        spent = self.ledger.spent_usd(sid)
        cap = self.config.budgets.max_usd
        if spent < threshold * cap:
            return False
        self._cost_gate_passed = True
        self.event_log.append(
            sid,
            "harness",
            EventType.GATE_PROPOSED,
            {
                "gate": "cost",
                "spent_usd": round(spent, 8),
                "cap_usd": cap,
                "threshold": threshold,
            },
        )
        text = await self._await_gate_message("cost")
        if text.strip().lower() in _APPROVALS:
            return False
        self.gate_reason = "declined at cost gate"
        return True

    def _apply_refresh_seed(self, subquestions: list[Subquestion]) -> list[Subquestion]:
        """M14.2: split the seeded plan into carried vs re-researched. Carried
        subquestions get their parent evidence re-recorded under this session
        (content-derived node IDs keep cross-session identity) and resolve as
        answered without a dispatch; only the remainder goes to research.
        Deterministic — the seed is a pure function of the immutable parent
        recording, so a refreshed session replays byte-identically (T4)."""
        from parsec.refresh import copy_carried_evidence  # lazy: refresh imports this module

        seed = self.refresh_seed
        if seed is None:  # run() only calls this for a seeded session
            return subquestions
        sid = self.config.session_id
        carried = [sq for sq in subquestions if sq.sq_id in seed.carried]
        remaining = [sq for sq in subquestions if sq.sq_id not in seed.carried]
        self.event_log.append(
            sid,
            "harness",
            EventType.REFRESH_SEEDED,
            {
                "parent": seed.parent_session_id,
                "refresh_all": self.config.refresh_all,
                "carried": [
                    {"sq_id": sq.sq_id, "reason": seed.carried[sq.sq_id].reason}
                    for sq in carried
                ],
                "researched": [
                    {"sq_id": sq.sq_id, "reason": seed.research_reasons.get(sq.sq_id, "")}
                    for sq in remaining
                ],
            },
        )
        if not carried:
            return remaining
        copied = copy_carried_evidence(
            self.ctx.conn, self.dag, seed.parent_session_id, sid,
            [seed.carried[sq.sq_id] for sq in carried],
        )
        # The parent id is stable across replay (it rides in refresh_of), so
        # naming it here keeps notebook entries byte-identical.
        md = [f"## Carried forward from {seed.parent_session_id}"]
        for sq in carried:
            premise_ids, finding_ids = copied[sq.sq_id]
            for pid in premise_ids:
                if pid not in self._writer_premises:
                    self._writer_premises.append(pid)
            for fid in finding_ids:
                if fid not in self._writer_findings:
                    self._writer_findings.append(fid)
            reason = seed.carried[sq.sq_id].reason
            self.coverage.set_status(
                sid, sq.sq_id, "answered", f"{reason} from {seed.parent_session_id}"
            )
            # Journal the carried evidence as this session's own completion
            # record: derive_seed reads per-subquestion premises/findings only
            # from SUBAGENT_COMPLETED, so without this a refresh of a refresh
            # would see "answered without premises" and re-research the row.
            self.event_log.append(
                sid,
                "harness",
                EventType.SUBAGENT_COMPLETED,
                {
                    "sq_id": sq.sq_id,
                    "status": "answered",
                    "premises": premise_ids,
                    "findings": finding_ids,
                    "dead_ends": [],
                    "carried_from": seed.parent_session_id,
                },
            )
            md.append(
                f"- {sq.sq_id}: {reason} "
                f"({len(premise_ids)} premises, {len(finding_ids)} findings)"
            )
        self.notebook.append(sid, "harness", "\n".join(md))
        return remaining

    # -- subagents & waves (loop/waves.py) -----------------------------------

    async def _run_subagent(self, sq: Subquestion, remaining_sqs: int = 1) -> None:
        await waves.run_subagent(self, sq, remaining_sqs)

    async def _run_parallel(self, sm: StateMachine, subquestions: list[Subquestion]) -> bool:
        return await waves.run_parallel(self, sm, subquestions)

    def _wave_allowance(self, n: int) -> WaveAllowance:
        return gates.wave_allowance(self, n)

    def _fair_turn_cap(self, remaining_sqs: int) -> int:
        return gates.fair_turn_cap(self, remaining_sqs)

    async def _subagent_task(
        self, sq: Subquestion, allowance: WaveAllowance | None, turn_cap: int
    ) -> SubagentOutcome:
        return await waves.subagent_task(self, sq, allowance, turn_cap)

    def _subagent_gate(
        self, stream: str, allowance: WaveAllowance | None, subagent_turns: int, turn_cap: int
    ) -> str | None:
        return gates.subagent_gate(self, stream, allowance, subagent_turns, turn_cap)

    def _journal_compaction(
        self, actor: str, trigger: str, action: str, evicted: int,
        tokens_before: int, tokens_after: int, level: int | None = None,
    ) -> None:
        payload = {
            "action": action,
            "trigger": trigger,  # proactive (estimate over cap) | overflow (API rejected)
            "evicted_results": evicted,
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
        }
        if level is not None:
            payload["level"] = level
        self.event_log.append(self.config.session_id, actor, EventType.CONTEXT_COMPACTED, payload)

    def _ordered_rows(self, tier: int, ordered_ids: list[str]) -> list:
        rows = {
            row["node_id"]: row
            for row in self.dag.nodes_for_session(self.config.session_id, tier=tier)
        }
        return [rows[nid] for nid in ordered_ids if nid in rows]

    def _premise_texts(self, premise_ids: list[str]) -> list[str]:
        payloads = {
            row["node_id"]: json.loads(row["payload_json"])
            for row in self.dag.nodes_for_session(self.config.session_id, tier=1)
        }
        return [payloads[pid]["text"] for pid in premise_ids if pid in payloads]

    def _premise_slice_lines(self, premise_ids: list[str]) -> list[str]:
        """The rung-2 DAG slice: this subagent's premises with span refs and
        source URLs, in record order — a deterministic render of the log."""
        payloads = {
            row["node_id"]: json.loads(row["payload_json"])
            for row in self.dag.nodes_for_session(self.config.session_id, tier=1)
        }
        sources = self._premise_sources(self.config.session_id)
        lines = []
        for pid in premise_ids:
            if pid not in payloads:
                continue
            p = payloads[pid]
            provenance = f"spans: {', '.join(p['span_refs'])}"
            if pid in sources:
                provenance += f"; source: {sources[pid]}"
            lines.append(f"- [{pid}] {p['text']} ({provenance})")
        return lines

    def _check_finding(self, finding: FindingDraft | FindingDraftV2) -> ComputationCheck:
        return waves.check_finding_draft(self, finding)

    def _fold_in(self, outcome: SubagentOutcome) -> None:
        waves.fold_in(self, outcome)

    # -- writer phase (loop/writer.py) ---------------------------------------

    async def _writer_phase(self) -> tuple[str, list[dict]]:
        return await writer.writer_phase(self)

    async def _writer_complete(self, messages: list[dict]) -> tuple[ModelResponse, list[dict]]:
        return await writer.writer_complete(self, messages)

    # -- gap-filling (§3) ----------------------------------------------------

    async def _gap_fill(self, credence, gap_rounds: int) -> None:
        """Localize the weakest premise behind the flagged claims and dispatch
        exactly one subagent to corroborate or refute it. The question is
        dual-perspective (M9): it targets the claim AND its negation, so
        conflicts are actively discovered instead of hoped for."""
        sid = self.config.session_id
        target_id, target_text = self._weakest_premise(credence)
        sq_id = f"sq-gap-{gap_rounds + 1}"
        question = dual_perspective_question(target_text)
        self.event_log.append(
            sid,
            "harness",
            EventType.GAP_FILL_STARTED,
            {
                "sq_id": sq_id,
                "target_premise": target_id,
                "flagged_claims": credence.flagged_claims,
            },
        )
        self.coverage.create(sid, sq_id, question)
        # The gap-fill looks for evidence about the same time the weak
        # premise is evidence for.
        target = self._premise_target(target_id) if self.dated else None
        await self._run_subagent(Subquestion(sq_id, question, target))

    def _premise_target(self, premise_id: str) -> str:
        for row in self.dag.nodes_for_session(self.config.session_id, tier=1):
            if row["node_id"] == premise_id:
                return str(json.loads(row["payload_json"]).get("target_time") or NOW)
        return NOW

    def _failed_primary_sources(self) -> list[dict]:
        """Fetches of PRIMARY-tier sources that yielded no citable text:
        outcome not ok, an HTTP error, or zero indexed spans (an unminable
        PDF, an empty extraction). Deduped by URL in event order; a URL that
        EVER yielded spans is readable, whatever earlier attempts did.
        Deterministic — a pure function of the event log."""
        sid = self.config.session_id
        spans_by_doc: dict[str, int] = {}
        fetches: list[tuple[str, str, str | None, int, str]] = []
        for ev in self.event_log.read(sid):
            if ev.event_type == EventType.SPAN_INDEXED:
                spans_by_doc[ev.payload["doc_hash"]] = len(ev.payload["span_ids"])
            elif ev.event_type == EventType.FETCH_PERFORMED:
                fetches.append(
                    (
                        ev.payload["url"],
                        ev.payload["doc_hash"],
                        ev.payload.get("outcome"),
                        ev.payload.get("status_code") or 0,
                        ev.stream_id,
                    )
                )
        readable = {url for url, doc_hash, _, _, _ in fetches if spans_by_doc.get(doc_hash)}
        seen: set[str] = set()
        failed: list[dict] = []
        for url, doc_hash, outcome, status, stream in fetches:
            if url in seen or url in readable:
                continue
            seen.add(url)
            if source_tier(url, self.config.source_tiers) < PRIMARY_SOURCE_TIER:
                continue
            if outcome == "ok" and status < 400 and spans_by_doc.get(doc_hash):
                continue
            note = extraction_note(self.ctx.conn, doc_hash)
            if not note:
                note = outcome if outcome != "ok" else f"HTTP {status}" if status >= 400 else "no indexable text"
            failed.append({"url": url, "sq_id": stream, "note": note})
        return failed

    def _demote_for_failed_primaries(self, failed_primary: list[dict]) -> None:
        """An 'answered' subquestion whose stream lost a primary source is
        really partial: the loss lands in the coverage reason (so the writer
        acknowledges it and coverage gap-fill can retry it) and the notebook."""
        if not failed_primary:
            return
        sid = self.config.session_id
        by_sq: dict[str, list[str]] = {}
        for f in failed_primary:
            by_sq.setdefault(f["sq_id"], []).append(f["url"])
        rows = {r["sq_id"]: r for r in self.coverage.all(sid)}
        for sq_id in sorted(by_sq):
            row = rows.get(sq_id)
            if row is None or row["status"] != "answered":
                continue
            self.coverage.set_status(
                sid, sq_id, "partial", "primary source unreadable: " + ", ".join(by_sq[sq_id])
            )
        md = ["## Primary sources that could not be read"]
        md += [f"- {f['url']} — {f['note']}" for f in failed_primary]
        self.notebook.append(sid, "harness", "\n".join(md))

    def _coverage_gap_target(self, retried: set[str]) -> sqlite3.Row | None:
        """The first original subquestion still PARTIAL and not yet retried
        (sq_id order — deterministic). Gap/retry rows are never themselves
        retried: a retry that comes back partial is the budget's answer."""
        for row in self.coverage.all(self.config.session_id):
            sq_id = row["sq_id"]
            if row["status"] != "partial" or sq_id in retried:
                continue
            if sq_id.startswith(("sq-gap-", "sq-cov-")):
                continue
            return row
        return None

    def _coverage_headroom(self) -> bool:
        return gates.coverage_headroom(self)

    async def _coverage_gap_fill(self, row: sqlite3.Row, coverage_rounds: int) -> None:
        """Re-dispatch one PARTIAL subquestion with its shortfall named. If
        the retry answers it, the original row is marked recovered — the
        writer's gap list then reflects what is STILL missing, not what was."""
        sid = self.config.session_id
        sq_id = f"sq-cov-{coverage_rounds + 1}"
        reason = row["reason"] or "no reason recorded"
        question = (
            f"{row['question']}\n\nA previous attempt left this subquestion PARTIAL — "
            f"{reason}. Close that gap: focus on what is missing. If a specific source "
            "could not be read, find an accessible version of it (an HTML rendering, "
            "the publisher's landing page, a mirror) or an equivalent primary source."
        )
        self.event_log.append(
            sid,
            "harness",
            EventType.GAP_FILL_STARTED,
            {"sq_id": sq_id, "kind": "coverage", "target_sq": row["sq_id"], "reason": reason},
        )
        self.coverage.create(sid, sq_id, question)
        # A retry asks about the same time as the subquestion it retries.
        target = self.ctx.stream_targets.get(row["sq_id"], NOW) if self.dated else None
        await self._run_subagent(Subquestion(sq_id, question, target))
        retry = {r["sq_id"]: r for r in self.coverage.all(sid)}[sq_id]
        if retry["status"] == "answered":
            self.coverage.set_status(sid, row["sq_id"], "answered", f"recovered by {sq_id}")

    def _weakest_premise(self, credence) -> tuple[str, str]:
        """Deterministic: lowest credence premise supporting any flagged claim
        (walking claim refs through findings), ties broken by node_id."""
        sid = self.config.session_id
        payloads = {
            row["node_id"]: json.loads(row["payload_json"])
            for row in self.dag.nodes_for_session(sid)
        }
        premise_ids: set[str] = set()
        for claim_id in credence.flagged_claims:
            for ref in payloads.get(claim_id, {}).get("refs", []):
                if ref.startswith("premise:"):
                    premise_ids.add(ref)
                elif ref.startswith("finding:"):
                    premise_ids.update(payloads.get(ref, {}).get("premise_ids", []))
        if not premise_ids:  # flagged claims with no resolvable premises
            premise_ids = {nid for nid in payloads if nid.startswith("premise:")}
        target = min(premise_ids, key=lambda nid: (credence.nodes[nid].credence, nid))
        return target, payloads[target]["text"]

    # -- steering & progress -------------------------------------------------

    def _drain_steering(self, messages: list[dict]) -> list[dict]:
        """Inject pending steering as user messages before the next model call
        (§3 STEERING: injected without tearing down the turn). Recorded with
        the turn index so replay re-injects identically."""
        pending = list(self.scripted_steering.get(self.turns, []))
        while self._steer_queue:
            pending.append(self._steer_queue.popleft())
        for text in pending:
            self.event_log.append(
                self.config.session_id,
                "user",
                EventType.STEERING_INJECTED,
                {"turn_index": self.turns, "text": text},
            )
            messages.append({"role": "user", "content": f"[user steering] {text}"})
        return messages

    def _notify_progress(self) -> None:
        """Mid-subagent refresh for the live view. _notify fires only on
        orchestrator state transitions, so for the length of a subagent the
        footer froze at the dispatch-time counts ("0 premises" while premises
        were landing). Display-only: never touches the journal."""
        if self._sm is not None:
            self._notify(self._sm)

    def _notify(self, sm: StateMachine) -> None:
        if self.reporter is None:
            return
        sid = self.config.session_id
        tiers = {
            row["tier"]: row["n"]
            for row in self.ctx.conn.execute(
                "SELECT tier, COUNT(*) AS n FROM nodes WHERE session_id=? GROUP BY tier", (sid,)
            )
        }
        self.reporter(
            {
                "state": sm.state.value,
                "coverage": self.coverage.summary(sid),
                "premises": tiers.get(1, 0),
                "findings": tiers.get(2, 0),
                "claims": tiers.get(4, 0),
                "turns": self.turns,
                "tokens": self.ledger.spent_tokens(sid),
                "usd": round(self.ledger.spent_usd(sid), 4),
            }
        )

    # -- credence & omission -------------------------------------------------

    def _compute_credences(self) -> CredenceReport:
        return compute_credences(
            self.ctx.conn, self.config.session_id, **credence_settings(self.config)
        )

    def _annotation(self, credence: CredenceReport, node_id: str) -> str:
        """Tier + uncertainty provenance (M10): "low (single source)",
        "moderate (conflicting sources)", "high (72–96%)"... computed by
        the credence model, never invented here."""
        return annotate(credence.nodes[node_id], self._tier_ranges)

    def _build_appendix(
        self,
        credence: CredenceReport,
        omissions: OmissionReport,
        failed_primary: list[dict] | None = None,
        check: CitationCheck | None = None,
    ) -> str:
        return writer.build_appendix(self, credence, omissions, failed_primary, check)

    def _low_confidence_lines(self, credence: CredenceReport) -> list[str]:
        return writer.low_confidence_lines(self, credence)

    def _premise_sources(self, sid: str) -> dict[str, str]:
        """premise node_id -> URL of its first cited span's document."""
        sources: dict[str, str] = {}
        for row in self.dag.nodes_for_session(sid, tier=1):
            payload = json.loads(row["payload_json"])
            span = self.spans.get(payload["span_refs"][0])
            if span is None:
                continue
            doc = self.documents.get_document(span["doc_hash"])
            if doc is not None:
                sources[row["node_id"]] = doc["url"]
        return sources

    # -- citation check & gates (loop/writer.py, loop/gates.py) --------------

    async def _cite_check_with_repair(self, answer: str, writer_messages: list[dict]):
        return await writer.cite_check_with_repair(self, answer, writer_messages)

    def _gate(self) -> bool:
        return gates.research_gate(self)

    def _wall_budget(self) -> tuple[float, float]:
        return gates.wall_budget(self)

    def _writer_gate(self) -> None:
        gates.writer_gate(self)

    # -- finishing -----------------------------------------------------------

    def _best_effort_answer(self, exc: BudgetExceeded) -> str:
        return writer.best_effort_answer(self, exc)

    def _finish(self, sid: str, status: str, answer_blob: str | None) -> None:
        totals = self.ledger.totals(sid)
        self.event_log.append(
            sid,
            "harness",
            EventType.SESSION_FINISHED,
            {"status": status, "totals": {k: v for k, v in sorted(totals.items()) if k != "wall_ms"}},
        )
        self.sessions.finish(sid, status, answer_blob)
