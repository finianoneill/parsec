"""Subagent dispatch, parallel wave execution, compaction and join folding (G7)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pydantic import ValidationError

from parsec.errors import (
    BudgetExceeded,
    HaltRequested,
    ModelCallFailed,
    ModelErrorKind,
    ReplayDivergence,
)
from parsec.loop import compaction, prompts, turns
from parsec.loop.gates import WaveAllowance
from parsec.loop.states import AgentState, StateMachine
from parsec.loop.structured import format_validation_errors
from parsec.models.events import EventType
from parsec.models.gateway import ModelResponse
from parsec.models.report import (
    FindingDraft,
    FindingDraftV2,
    SubagentSubmission,
    SubagentSubmissionV2,
    submission_model,
)
from parsec.models.tools import ToolIntent
from parsec.store.event_log import stream_scope
from parsec.verify.computations import ComputationCheck, check_finding

if TYPE_CHECKING:
    from parsec.loop.agent import OrchestratorLoop

Submission = SubagentSubmission | SubagentSubmissionV2
RUNG_ACTIONS: dict[int, str] = {1: "evict", 2: "reconstruct", 3: "reset"}


@dataclass
class Subquestion:
    sq_id: str
    question: str
    # recency >= 2: the time this subquestion asks about — "now" or a stored
    # interval. None for sessions that predate target times.
    target_time: str | None = None


@dataclass
class SubagentOutcome:
    """What a subagent task returns to the orchestrator; folding into shared
    state happens at JOIN time, never inside the task (M11)."""

    sq: Subquestion
    submission: Submission | None
    recorded_premises: list[str]
    end_reason: str
    turns: int
    counted_global_turns: bool  # sequential mode already advanced loop.turns
    # subagent_submit >= 1: the report came from the reserved final turn, and
    # what the harness had to drop from it to keep the rest.
    forced: bool = False
    dropped: list[str] = field(default_factory=list)
    turn_cap: int = 0


async def run_subagent(
    loop: OrchestratorLoop, sq: Subquestion, remaining_sqs: int = 1
) -> None:
    """Sequential-mode dispatch (and gap-fill): run one subagent inline,
    fold its report immediately — the v1 shape, byte-for-byte."""
    outcome = await subagent_task(
        loop, sq, allowance=None, turn_cap=loop._fair_turn_cap(remaining_sqs)
    )
    fold_in(loop, outcome)


async def run_parallel(
    loop: OrchestratorLoop, sm: StateMachine, subquestions: list[Subquestion]
) -> bool:
    """Concurrent waves of ≤ parallel_subagents (M11). Fan-out happens
    only here, at the dispatch boundary; folds are serialized in join
    order — observed live, scripted from the recording on replay."""
    sid = loop.config.session_id
    queue = list(subquestions)
    wave_index = 0
    partial = False
    while queue:
        if loop._gate() or await loop._cost_gate():
            partial = True  # leftover sqs stay open; run() closes them as blocked
            break
        n = min(loop.config.budgets.parallel_subagents, len(queue))
        wave, queue = queue[:n], queue[n:]
        sm.transition(
            AgentState.DISPATCHING,
            f"wave {wave_index + 1}: " + ", ".join(sq.sq_id for sq in wave),
        )
        loop._notify(sm)
        allowance = loop._wave_allowance(len(wave))
        turn_cap = loop._fair_turn_cap(len(wave) + len(queue))
        sm.transition(AgentState.COLLECTING, f"{len(wave)} subagents concurrent")
        loop._notify(sm)

        done_order: list[str] = []

        # Bound as defaults: each wave's tasks see that wave's values even
        # if a later refactor lets them outlive the loop iteration.
        async def run_one(
            sq: Subquestion,
            allowance: WaveAllowance = allowance,
            turn_cap: int = turn_cap,
            done_order: list[str] = done_order,
        ) -> SubagentOutcome:
            try:
                return await subagent_task(loop, sq, allowance, turn_cap)
            finally:
                done_order.append(sq.sq_id)

        outcomes = {
            o.sq.sq_id: o
            for o in await asyncio.gather(*(run_one(sq) for sq in wave))
        }
        scripted = (
            loop.scripted_join_order[wave_index]
            if wave_index < len(loop.scripted_join_order)
            else None
        )
        join_order = scripted if scripted and sorted(scripted) == sorted(done_order) else done_order
        for join_index, sq_id in enumerate(join_order):
            loop.event_log.append(
                sid,
                "harness",
                EventType.SUBAGENT_JOINED,
                {"wave": wave_index, "join_index": join_index, "sq_id": sq_id},
            )
            fold_in(loop, outcomes[sq_id])
        loop._notify(sm)
        wave_index += 1
    return partial


async def subagent_task(
    loop: OrchestratorLoop,
    sq: Subquestion,
    allowance: WaveAllowance | None,
    turn_cap: int,
) -> SubagentOutcome:
    """One subagent: own context, own event stream, retrieval tools only
    (T6). allowance=None means sequential mode (global gates, global turn
    counter, live steering — the v1 semantics, unchanged)."""
    with stream_scope(sq.sq_id):
        return await subagent_body(loop, sq, allowance, turn_cap)


async def subagent_body(
    loop: OrchestratorLoop,
    sq: Subquestion,
    allowance: WaveAllowance | None,
    turn_cap: int,
) -> SubagentOutcome:
    cfg = loop.config
    sid = cfg.session_id
    sequential = allowance is None
    actor = f"subagent:{sq.sq_id}"
    # Research calls get the plain wall cap: the writer's 1.25x grace must
    # not leak into gap-fill or coverage-retry subagents dispatched after
    # a writer pass (the next writer/repair call re-arms it).
    loop._wall_grace = False
    if sq.target_time is not None:
        # What record_premises stamps on premises this stream records.
        loop.ctx.stream_targets[sq.sq_id] = sq.target_time
    loop.event_log.append(sid, actor, EventType.SUBAGENT_STARTED, {"sq_id": sq.sq_id})
    tool_schemas = loop.registry.export_schemas(cfg)
    # The per-phase immutable prefix, counted by the compaction trigger
    # (the old char trigger ignored it and could not react to overflow).
    static_chars = compaction.static_prefix_chars(
        prompts.subagent_system(cfg), [*tool_schemas, prompts.submit_report_schema(cfg)]
    )
    messages: list[dict] = [
        {
            "role": "user",
            "content": prompts.subagent_user_prompt(
                sq.sq_id, sq.question, loop.brief_scope, sq.target_time,
                prompts.today_of(cfg),
            ),
        }
    ]
    recorded_premises: list[str] = []  # premise IDs this subagent recorded
    subagent_turns = 0
    submission: Submission | None = None
    end_reason = ""
    forced = False            # the accepted report came from the reserved turn
    dropped: list[str] = []   # what was cut from it to keep the rest
    # Token anchor for the compaction estimate: the total usage the model
    # reported for the previous turn (None after compaction rewrites the
    # transcript — the model has not seen the new one yet).
    last_usage: int | None = None
    overflow_rungs = 0

    try:
        while submission is None:
            gate_reason = loop._subagent_gate(sq.sq_id, allowance, subagent_turns, turn_cap)
            if gate_reason:
                end_reason = f"{gate_reason} before submit_report"
                break
            if sequential:
                # Live steering into a CONCURRENT subagent would be
                # interleaving-dependent; parallel mode drains steering
                # only at orchestrator-stream boundaries.
                messages = loop._drain_steering(messages)
            left = turns.turns_left(turn_cap, subagent_turns)
            reserved = loop.submit_reserved and turns.is_reserved(left)
            if (
                not loop.submit_reserved
                and subagent_turns == turn_cap - 1
                and (not messages or messages[-1].get("content") != prompts.FINAL_TURN_NUDGE)
            ):
                # Deterministic (pure function of the turn count and
                # transcript), so replay re-injects identically in both
                # dispatch modes; the tail guard keeps overflow-retry
                # iterations of the same turn from stacking duplicates.
                messages.append({"role": "user", "content": prompts.FINAL_TURN_NUDGE})
            messages, compacted = compact_if_needed(
                loop, messages, sq, recorded_premises, static_chars, last_usage
            )
            if compacted:
                last_usage = None
            nudge = turns.nudge_for(left) if loop.submit_reserved else None
            if nudge and (not messages or messages[-1].get("content") != nudge):
                # After compaction, so a rebuilt transcript still ends
                # with it. A pure function of the turn count, like the
                # legacy nudge: replay re-injects it identically.
                messages.append({"role": "user", "content": nudge})
            try:
                resp = await loop.gateway.complete(
                    prompts.build_subagent_request(
                        cfg, tool_schemas, list(messages),
                        tool_choice=turns.FORCE_SUBMIT if reserved else None,
                    )
                )
            except ModelCallFailed as exc:
                if exc.error_kind == ModelErrorKind.CONTEXT_OVERFLOW and overflow_rungs < 3:
                    # The estimate was wrong — the API said so. Escalate
                    # one rung per consecutive overflow and retry the
                    # turn (the failed call is journaled, costs no
                    # tokens, and does not count as a turn). Past rung 3
                    # the failure propagates and the subagent dies as
                    # before.
                    overflow_rungs += 1
                    est = compaction.estimate_tokens(messages, static_chars, last_usage)
                    messages = compact_reactive(
                        loop, messages, sq, recorded_premises, static_chars, overflow_rungs, est
                    )
                    last_usage = None
                    continue
                raise
            u = resp.usage
            last_usage = (
                u.input_tokens + u.output_tokens
                + u.cache_read_input_tokens + u.cache_creation_input_tokens
            )
            if sequential:
                loop.turns += 1
            subagent_turns += 1
            loop._notify_progress()

            if reserved:
                # The one call that had to be the report. Whatever came
                # back, this subagent is finished: keep what is valid.
                submission, dropped, failure = forced_submission(loop, resp, recorded_premises)
                if submission is None:
                    end_reason = (
                        f"subagent turn cap ({turn_cap}) reached; "
                        f"forced submit_report invalid: {failure}"
                    )
                else:
                    forced = True
                    await run_tools(loop, resp, recorded_premises, skip_submit=True)
                break
            if resp.stop_reason == "tool_use":
                submission, submit_problems = extract_submission(loop, resp, recorded_premises)
                if submission is not None:
                    # Report accepted — but first run the sibling tool
                    # calls: record_premises alongside submit_report must
                    # still land in the DAG, not be silently dropped.
                    await run_tools(loop, resp, recorded_premises, skip_submit=True)
                    break
                messages.append({"role": "assistant", "content": resp.content})
                messages.append(
                    {
                        "role": "user",
                        "content": await run_tools(
                            loop, resp, recorded_premises, submit_problems=submit_problems
                        ),
                    }
                )
                loop._notify_progress()
                continue
            if resp.stop_reason == "max_tokens":
                messages.append({"role": "assistant", "content": resp.content})
                messages.append({"role": "user", "content": prompts.TRUNCATED_NUDGE})
                continue
            if resp.stop_reason in ("end_turn", "stop_sequence"):
                end_reason = "subagent ended without calling submit_report"
                break
            raise RuntimeError(f"unhandled stop_reason in subagent: {resp.stop_reason}")
    except (HaltRequested, ReplayDivergence):
        raise  # session-level: user abort / replay integrity
    except ModelCallFailed as exc:
        # M11 failure semantics: the failure was journaled by the gateway
        # (replay reproduces it at the same per-stream call); this
        # subagent dies, the wave survives, the coverage row resolves.
        loop.event_log.append(
            sid, actor, EventType.ERROR,
            {"kind": "model_call_failed", "detail": str(exc), "sq_id": sq.sq_id},
        )
        return SubagentOutcome(
            sq, None, recorded_premises,
            f"model call failed: {exc}", subagent_turns, sequential,
        )
    except BudgetExceeded:
        raise  # hard session-level breach propagates
    except Exception as exc:
        # Harness-side failure: still resolvable, still journaled.
        loop.event_log.append(
            sid, actor, EventType.ERROR,
            {"kind": type(exc).__name__, "detail": str(exc), "sq_id": sq.sq_id},
        )
        return SubagentOutcome(
            sq, None, recorded_premises,
            f"subagent failed: {type(exc).__name__}: {exc}", subagent_turns, sequential,
        )
    return SubagentOutcome(
        sq, submission, recorded_premises, end_reason, subagent_turns, sequential,
        forced=forced, dropped=dropped, turn_cap=turn_cap,
    )


def apply_rung(
    loop: OrchestratorLoop,
    rung: int,
    messages: list[dict],
    sq: Subquestion,
    recorded_premises: list[str],
) -> tuple[list[dict], int]:
    """One ladder rung (§7); returns (messages, evicted_result_count)."""
    cfg = loop.config
    prompt = prompts.subagent_user_prompt(
        sq.sq_id, sq.question, loop.brief_scope, sq.target_time, prompts.today_of(cfg)
    )
    if rung == 1:
        return compaction.evict_tool_results(messages, cfg.evict_keep_last)
    if rung == 2:
        workspace = compaction.render_workspace(
            loop._premise_slice_lines(recorded_premises),
            loop.notebook.render(cfg.session_id),
        )
        return compaction.reconstruct_context(prompt, workspace), 0
    return compaction.reset_context(prompt, loop._premise_texts(recorded_premises)), 0


def compact_if_needed(
    loop: OrchestratorLoop,
    messages: list[dict],
    sq: Subquestion,
    recorded_premises: list[str],
    static_chars: int,
    last_usage: int | None,
) -> tuple[list[dict], bool]:
    """Proactive compaction (§7): when the token estimate — system +
    tools + transcript, floored by the previous response's journaled
    usage — crosses the cap, walk the ladder until the estimate fits
    (rung 3 is the floor either way). Pure function of the transcript
    and recorded data — replays deterministically."""
    cfg = loop.config
    before = compaction.estimate_tokens(messages, static_chars, last_usage)
    if before <= cfg.max_context_tokens:
        return messages, False
    rung = 1
    messages, evicted = apply_rung(loop, rung, messages, sq, recorded_premises)
    # Post-rung estimates carry no usage anchor: the model has not seen
    # the compacted transcript yet.
    while (
        rung < 3
        and compaction.estimate_tokens(messages, static_chars, None) > cfg.max_context_tokens
    ):
        rung += 1
        messages, _ = apply_rung(loop, rung, messages, sq, recorded_premises)
    loop._journal_compaction(
        f"subagent:{sq.sq_id}", "proactive", RUNG_ACTIONS[rung], evicted,
        before, compaction.estimate_tokens(messages, static_chars, None),
    )
    return messages, True


def compact_reactive(
    loop: OrchestratorLoop,
    messages: list[dict],
    sq: Subquestion,
    recorded_premises: list[str],
    static_chars: int,
    rung: int,
    tokens_before: int,
) -> list[dict]:
    """Reactive compaction: the API rejected the call as context_overflow,
    so the estimate was wrong — apply exactly the given rung (one harder
    per consecutive overflow) and let the caller retry the turn."""
    messages, evicted = apply_rung(loop, rung, messages, sq, recorded_premises)
    loop._journal_compaction(
        f"subagent:{sq.sq_id}", "overflow", RUNG_ACTIONS[rung], evicted,
        tokens_before, compaction.estimate_tokens(messages, static_chars, None),
    )
    return messages


def extract_submission(
    loop: OrchestratorLoop, resp: ModelResponse, recorded_premises: list[str]
) -> tuple[Submission | None, list[str]]:
    """Validate a submit_report call if present. Returns (submission,
    problems): an invalid submission comes back as None plus the
    per-field schema errors and semantic problems (Phase 3), which
    run_tools feeds to the model as the corrective — the subagent's
    turn loop is the bounded repair channel."""
    for block in resp.tool_uses:
        if block.get("name") != "submit_report":
            continue
        try:
            submission = submission_model(loop.config).model_validate(
                block.get("input", {})
            )
        except ValidationError as exc:
            return None, format_validation_errors(exc)
        # Semantic checks past the schema: findings and conflicts must
        # rest on premise IDs THIS subagent recorded (T6 ownership).
        problems: list[str] = []
        allowed = set(recorded_premises)
        findings: list[FindingDraft | FindingDraftV2] = list(submission.findings)
        for i, f in enumerate(findings):
            bad = sorted(set(f.premise_ids) - allowed)
            if bad:
                problems.append(
                    f"findings[{i}].premise_ids: {', '.join(bad)} were not recorded by you "
                    "in this subquestion (use record_premises first, then cite its IDs)"
                )
        for i, c in enumerate(submission.conflicts):
            bad = sorted({c.a, c.b} - allowed)
            if bad:
                problems.append(
                    f"conflicts[{i}]: {', '.join(bad)} were not recorded by you in this subquestion"
                )
        if not problems and loop.derivations >= 2:
            # A finding's numbers must come from its premises, and a
            # computes finding's arithmetic must hold. A mismatch goes
            # back with the expected value, so one round trip fixes it.
            for i, f in enumerate(findings):
                check = check_finding_draft(loop, f)
                problems += [f"findings[{i}]: {p}" for p in check.problems]
        if problems:
            return None, problems
        return submission, []
    return None, []


def forced_submission(
    loop: OrchestratorLoop, resp: ModelResponse, recorded_premises: list[str]
) -> tuple[Submission | None, list[str], str]:
    """The report from the reserved final turn: (submission, notes on
    what was dropped from it, why there is none). A report that fits the
    schema is always kept, less whatever in it breaks a rule; one that
    does not fit, or no report at all, leaves the subquestion to the
    no-submission path with the reason."""
    block = next((b for b in resp.tool_uses if b.get("name") == turns.SUBMIT_REPORT), None)
    if block is None:
        if resp.stop_reason == "max_tokens":
            return None, [], "the response was cut off by the length limit"
        return None, [], "the response did not call submit_report"
    try:
        submission = submission_model(loop.config).model_validate(block.get("input", {}))
    except ValidationError as exc:
        return None, [], "; ".join(format_validation_errors(exc))

    def finding_problems(finding: FindingDraft | FindingDraftV2) -> list[str]:
        if loop.derivations < 2:
            return []
        return check_finding_draft(loop, finding).problems

    kept, dropped = turns.salvage(submission, recorded_premises, finding_problems)
    return kept, dropped, ""


def check_finding_draft(
    loop: OrchestratorLoop, finding: FindingDraft | FindingDraftV2
) -> ComputationCheck:
    recorded = {
        row["node_id"]: json.loads(row["payload_json"])["text"]
        for row in loop.dag.nodes_for_session(loop.config.session_id, tier=1)
    }
    texts = {pid: recorded[pid] for pid in finding.premise_ids if pid in recorded}
    operation = getattr(finding, "operation", None)
    return check_finding(
        finding.text,
        finding.edge_type,
        operation.model_dump(exclude_none=True) if operation is not None else None,
        texts,
    )


async def run_tools(
    loop: OrchestratorLoop,
    resp: ModelResponse,
    recorded_premises: list[str],
    skip_submit: bool = False,
    submit_problems: list[str] | None = None,
) -> list[dict]:
    blocks = []
    for tool_use in resp.tool_uses:
        if tool_use.get("name") == "submit_report":
            if skip_submit:
                continue  # the submission validated; nothing to correct
            # Reached only when validation failed above: the corrective
            # names each problem (Phase 3) — the model can only fix what
            # it can locate.
            problem_text = "\n".join(f"- {p}" for p in submit_problems or [])
            blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_use["id"],
                    "content": (
                        "invalid submit_report:\n"
                        + (problem_text or "- the submission did not match the schema")
                        + "\nFix these problems and call submit_report again."
                    ),
                    "is_error": True,
                }
            )
            continue
        intent = ToolIntent(
            tool_use_id=tool_use["id"], tool_name=tool_use["name"], input=tool_use["input"]
        )
        result = await loop.registry.dispatch(intent, loop.ctx)
        if result.ok and result.tool_name == "record_premises" and result.full_blob:
            full = json.loads(loop.blobs.get_text(result.full_blob))
            recorded_premises += [
                r["premise_id"] for r in full.get("results", []) if "premise_id" in r
            ]
        blocks.append(
            {
                "type": "tool_result",
                "tool_use_id": result.tool_use_id,
                "content": result.truncated_text if result.ok else (result.error or "tool failed"),
                "is_error": not result.ok,
            }
        )
    return blocks


def fold_in(loop: OrchestratorLoop, outcome: SubagentOutcome) -> None:
    """The join: write Finding nodes/edges from a validated submission,
    set the coverage status, distill into the notebook, and fix the
    writer's input order. Runs in the orchestrator stream — under
    concurrency this is the ONLY place subagent results touch shared
    state, and it runs in the recorded join order (M11)."""
    sq = outcome.sq
    submission = outcome.submission
    recorded_premises = outcome.recorded_premises
    end_reason = outcome.end_reason
    if not outcome.counted_global_turns:
        loop.turns += outcome.turns
    for pid in recorded_premises:
        if pid not in loop._writer_premises:
            loop._writer_premises.append(pid)
    sid = loop.config.session_id
    actor = f"subagent:{sq.sq_id}"
    finding_ids: list[str] = []
    if submission is None:
        status = "blocked" if not recorded_premises else "partial"
        reason: str | None = end_reason or "no report submitted"
        loop.coverage.set_status(sid, sq.sq_id, status, reason)
        dead_ends: list[str] = []
    else:
        drafts: list[FindingDraft | FindingDraftV2] = list(submission.findings)
        for f in drafts:
            payload: dict = {
                "text": f.text, "premise_ids": f.premise_ids, "edge_type": f.edge_type,
            }
            operation = getattr(f, "operation", None)
            if operation is not None:
                # Recomputed here rather than carried over from validation:
                # the stored status is a pure function of what is stored.
                payload["operation"] = operation.model_dump(exclude_none=True)
                payload["status"] = check_finding_draft(loop, f).status
            fid = loop.dag.add_node(sid, "Finding", payload)
            for pid in f.premise_ids:
                loop.dag.add_edge(sid, fid, pid, f.edge_type)
            finding_ids.append(fid)
            if fid not in loop._writer_findings:
                loop._writer_findings.append(fid)
        for c in submission.conflicts:
            loop.dag.add_edge(sid, c.a, c.b, "contradicts", {"note": c.note})
        status = submission.status
        reason = "; ".join(submission.dead_ends) if status == "blocked" else None
        if status == "blocked" and not reason:
            reason = "subagent reported blocked"
        if status == "partial" and loop.submit_reserved:
            # A partial row used to carry no reason at all, so the
            # writer, the coverage retry and the footer had nothing to
            # say about what was missing.
            reason = turns.partial_reason(
                outcome.forced, outcome.turn_cap, submission.dead_ends,
                submission.summary, outcome.dropped,
            )
        loop.coverage.set_status(sid, sq.sq_id, status, reason)
        dead_ends = submission.dead_ends

    completed: dict = {
        "sq_id": sq.sq_id,
        "status": status,
        "premises": recorded_premises,
        "findings": finding_ids,
        "dead_ends": dead_ends,
    }
    if outcome.forced:
        # The audit trail for a report the harness had to ask for.
        completed["forced"] = True
        completed["dropped"] = outcome.dropped
    loop.event_log.append(sid, actor, EventType.SUBAGENT_COMPLETED, completed)
    md = [f"## {sq.sq_id}: {sq.question}", f"**Status:** {status}" + (f" — {reason}" if reason else "")]
    if recorded_premises:
        md.append("Premises: " + ", ".join(f"[{p}]" for p in recorded_premises))
    if finding_ids:
        md.append("Findings: " + ", ".join(f"[{f}]" for f in finding_ids))
    if submission is not None and submission.summary:
        md.append(submission.summary)
    if dead_ends:
        md.append("Dead ends: " + "; ".join(dead_ends))
    loop.notebook.append(sid, actor, "\n".join(md))
