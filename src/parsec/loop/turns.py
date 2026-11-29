"""The subagent's last turn belongs to its report (G10).

A subagent has a hard turn cap, and every model call counts against it:
search, fetch, record_premises, submit_report. Nothing used to keep a turn
back for the report, so a subagent that spent its turns gathering ended
with "turn cap reached before submit_report": its premises survived, and
its findings, computations, declared conflicts and dead ends did not.

The one nudge there was made it worse. On the final turn it asked for
record_premises AND submit_report in the same response — but premise ids
come back in the tool result, so a report sent alongside cannot cite the
premises recorded with it, and was rejected with no turn left to fix it.

From subagent_submit 1 the cap is spent like this:

  2 turns left   a warning: record now, the next turn is the report
  1 turn left    tool_choice is pinned to submit_report. The subagent
                 hands in what it has, as `partial` with the gap named.

A report the harness forced is still held to every rule. If parts of it
break one, those parts are dropped and the rest is kept: one finding with
a bad premise id should not cost the subquestion all its other findings.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from parsec.models.report import (
    FindingDraft,
    FindingDraftV2,
    SubagentSubmission,
    SubagentSubmissionV2,
)

Submission = SubagentSubmission | SubagentSubmissionV2
Finding = FindingDraft | FindingDraftV2

SUBMIT_REPORT = "submit_report"
FORCE_SUBMIT: dict = {"type": "tool", "name": SUBMIT_REPORT}

# Prompt bytes: frozen once a release records them (see loop.prompts).
SUBMIT_WARNING_NUDGE = (
    "[harness] 2 turns left. Use this turn to call record_premises for any facts not yet "
    "recorded. Your next turn is your last, and on it you can only call submit_report."
)
FINAL_SUBMIT_NUDGE = (
    "[harness] This is your final turn. Call submit_report now with what you have. Cite only "
    "premise IDs that record_premises has already returned. If the subquestion is not fully "
    "answered, set status to \"partial\" and say what is still missing in dead_ends."
)


def turns_left(turn_cap: int, turns_used: int) -> int:
    return turn_cap - turns_used


def nudge_for(left: int) -> str | None:
    """What the harness tells the subagent before a call made with `left`
    turns remaining (counting that call)."""
    if left == 1:
        return FINAL_SUBMIT_NUDGE
    if left == 2:
        return SUBMIT_WARNING_NUDGE
    return None


def is_reserved(left: int) -> bool:
    """True for the call that may only be submit_report."""
    return left == 1


def salvage(
    submission: Submission,
    recorded_premises: Sequence[str],
    finding_problems: Callable[[Finding], list[str]],
) -> tuple[Submission, list[str]]:
    """Keep what is valid in a forced report; return it with one note per
    dropped item. `finding_problems` is the harness's check of one finding's
    numbers and arithmetic.

    A report that lost something cannot stand as `answered`: it becomes
    `partial`. `blocked` is left alone — the subagent said it found nothing
    usable, and dropping an invalid item does not contradict that."""
    allowed = set(recorded_premises)
    dropped: list[str] = []
    submitted: list[Finding] = list(submission.findings)
    findings: list[Finding] = []
    for i, finding in enumerate(submitted):
        unknown = sorted(set(finding.premise_ids) - allowed)
        problems = (
            [f"cites {', '.join(unknown)}, not recorded in this subquestion"]
            if unknown
            else finding_problems(finding)
        )
        if problems:
            dropped.append(f"findings[{i}] dropped: {'; '.join(problems)}")
        else:
            findings.append(finding)
    conflicts = []
    for i, conflict in enumerate(submission.conflicts):
        unknown = sorted({conflict.a, conflict.b} - allowed)
        if unknown:
            dropped.append(
                f"conflicts[{i}] dropped: {', '.join(unknown)} not recorded in this subquestion"
            )
        else:
            conflicts.append(conflict)
    if not dropped:
        return submission, []
    status = "partial" if submission.status == "answered" else submission.status
    return (
        submission.model_copy(
            update={"findings": findings, "conflicts": conflicts, "status": status}
        ),
        dropped,
    )


def partial_reason(
    forced: bool, turn_cap: int, dead_ends: Sequence[str], summary: str, dropped: Sequence[str]
) -> str | None:
    """Why a submitted report left its subquestion `partial`, for the
    coverage row: the writer's gap list, the coverage retry and the run
    footer all read it. None when the subagent gave nothing to go on."""
    parts: list[str] = []
    if forced:
        parts.append(f"subagent turn cap ({turn_cap}) reached; submitted what it had")
    gap = "; ".join(dead_ends) or summary
    if gap:
        parts.append(gap)
    parts.extend(dropped)
    return ": ".join(parts[:2]) + ("".join(f"; {note}" for note in parts[2:])) if parts else None
