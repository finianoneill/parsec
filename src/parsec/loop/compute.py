"""The compute step (G9): derive what the question needs from what was found.

A derived figure used to enter the graph only through a subagent's
submit_report, and a subagent may only compute from premises it recorded
itself. So a question whose inputs were found under different subquestions
— a distance by one subagent, a pace by another — had no one who could
combine them, and the writer, who may state no number the evidence does
not carry, could only say the arithmetic had not been done.

From compute_step 1, before each writer pass, the orchestrator makes one
call that sees the question and the recorded premises that state a number
(never a raw document: T6 holds) and answers with zero or more chains
(verify.computations). The harness recomputes each one:

  holds     recorded as a `computes` Finding, status verified, over the
            premises its operands name; the writer can cite it, and the
            sentence check accepts its output
  does not  sent back ONCE with what the harness computed; whatever still
            fails is dropped. Nothing unverified is recorded here.

The step is skipped, at no cost, when no premise states a number, and
when the premises have not changed since it last ran (a rewrite after a
gap-fill that recorded nothing new). One turn is reserved for it.

Failure is never fatal: a model error leaves the writer with the evidence
it would have had anyway.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from pydantic import ValidationError

from parsec.errors import HaltRequested, ModelCallFailed
from parsec.loop import prompts
from parsec.loop.states import AgentState, StateMachine
from parsec.loop.structured import format_validation_errors
from parsec.models.events import EventType
from parsec.models.gateway import ModelResponse
from parsec.models.report import ComputationDraft, ComputationSubmission
from parsec.verify.computations import VERIFIED, chain_premise_ids, check_finding
from parsec.verify.containment import sentence_numbers

if TYPE_CHECKING:
    from parsec.loop.agent import OrchestratorLoop

TOOL = "submit_computations"
# The first answer, and one correction.
MAX_ROUNDS = 2


def numeric_premises(loop: OrchestratorLoop) -> list[tuple[str, str]]:
    """(id, text) of every premise the writer will see that states a number,
    in the writer's order."""
    texts = {
        row["node_id"]: json.loads(row["payload_json"])["text"]
        for row in loop.dag.nodes_for_session(loop.config.session_id, tier=1)
    }
    return [
        (pid, texts[pid])
        for pid in loop._writer_premises
        if pid in texts and sentence_numbers(texts[pid])
    ]


def _parse(resp: ModelResponse) -> tuple[list[ComputationDraft], dict | None, list[str]]:
    """(computations, the tool_use block answered, problems with the reply
    as a whole)."""
    block = next((b for b in resp.tool_uses if b.get("name") == TOOL), None)
    if block is None:
        return [], None, [f"the response did not call {TOOL}"]
    try:
        submission = ComputationSubmission.model_validate(block.get("input", {}))
    except ValidationError as exc:
        return [], block, format_validation_errors(exc)
    return list(submission.computations), block, []


def _finding_payload(draft: ComputationDraft) -> dict:
    operation = draft.operation.model_dump(exclude_none=True)
    return {
        "text": draft.text,
        "premise_ids": chain_premise_ids(operation),
        "edge_type": "computes",
        "operation": operation,
        "status": VERIFIED,
    }


async def run_compute_step(loop: OrchestratorLoop, sm: StateMachine) -> None:
    """Run the step if there is anything for it to work on. Adds verified
    `computes` findings to the graph and to the writer's input."""
    sid = loop.config.session_id
    premises = numeric_premises(loop)
    seen = tuple(pid for pid, _ in premises)
    if not premises or seen == loop._computed_over:
        return
    loop._computed_over = seen
    texts = dict(premises)

    sm.transition(AgentState.COMPUTING, f"{len(premises)} premises state a number")
    loop._notify(sm)
    messages: list[dict] = [
        {"role": "user", "content": prompts.compute_user_prompt(loop.config.query, premises)}
    ]
    existing = {row["node_id"] for row in loop.dag.nodes_for_session(sid, tier=2)}
    for round_index in range(MAX_ROUNDS):
        if loop.halt_requested:
            raise HaltRequested()
        # Part of producing the answer, so it runs inside the same 1.25x usd
        # grace as the writer. Past that, leave the halt to the writer's own
        # gate: it has the draft-preserving path, and this step has nothing
        # worth preserving.
        if loop.ledger.spent_usd(sid) >= loop.config.budgets.max_usd * 1.25:
            return
        try:
            resp = await loop.gateway.complete(
                prompts.build_compute_request(loop.config, list(messages))
            )
        except ModelCallFailed as exc:
            loop.event_log.append(
                sid, "harness", EventType.ERROR,
                {"kind": "compute_step_failed", "detail": str(exc)},
            )
            return
        loop.turns += 1

        drafts, block, reply_problems = _parse(resp)
        accepted: list[str] = []
        rejected: list[dict] = []
        for index, draft in enumerate(drafts):
            payload = _finding_payload(draft)
            cited = {pid: texts[pid] for pid in payload["premise_ids"] if pid in texts}
            check = check_finding(draft.text, "computes", payload["operation"], cited)
            if not check.ok:
                rejected.append({"index": index, "problems": check.problems})
                continue
            fid = loop.dag.add_node(sid, "Finding", payload) if _new(payload, existing) else None
            if fid is not None:
                for pid in payload["premise_ids"]:
                    loop.dag.add_edge(sid, fid, pid, "computes")
                existing.add(fid)
                loop._writer_findings.append(fid)
                accepted.append(fid)
        loop.event_log.append(
            sid, "harness", EventType.COMPUTATIONS_CHECKED,
            {
                "round": round_index,
                "accepted": accepted,
                "rejected": rejected,
                "invalid": reply_problems,
            },
        )
        if not rejected and not reply_problems:
            return
        # One correction, and only if the writer's turn is still free after it.
        if round_index + 1 >= MAX_ROUNDS or loop.turns >= loop.config.budgets.max_turns - 1:
            return
        messages.append({"role": "assistant", "content": resp.content})
        messages.append({"role": "user", "content": _corrective(block, rejected, reply_problems)})


def _new(payload: dict, existing: set[str]) -> bool:
    """add_node journals an event even for a node that already exists, so
    the same computation offered twice must not reach it twice."""
    from parsec import ids

    return ids.node_id("Finding", payload) not in existing


def _corrective(block: dict | None, rejected: list[dict], reply_problems: list[str]) -> list[dict] | str:
    lines = [f"- {problem}" for problem in reply_problems]
    for item in rejected:
        lines += [f"- computations[{item['index']}]: {problem}" for problem in item["problems"]]
    text = (
        "Not accepted:\n" + "\n".join(lines) + "\nEvery other computation was accepted. Call "
        f"{TOOL} again with only the corrected ones, or an empty list to leave them out."
    )
    if block is None:
        return text
    return [{"type": "tool_result", "tool_use_id": block["id"], "content": text, "is_error": True}]
