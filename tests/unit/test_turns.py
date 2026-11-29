"""The reserved submit turn: when the harness speaks, what it keeps from a
forced report, and what it writes on a partial coverage row."""

from __future__ import annotations

from parsec.config import LEGACY_BEHAVIOUR, RunConfig
from parsec.loop import prompts, turns
from parsec.models.report import SubagentSubmissionV2


def test_the_harness_speaks_on_the_last_two_turns_only():
    assert [turns.nudge_for(left) for left in (5, 3, 2, 1)] == [
        None, None, turns.SUBMIT_WARNING_NUDGE, turns.FINAL_SUBMIT_NUDGE,
    ]
    assert [turns.is_reserved(left) for left in (3, 2, 1)] == [False, False, True]
    assert turns.turns_left(10, 9) == 1
    assert turns.FORCE_SUBMIT == {"type": "tool", "name": "submit_report"}


def test_the_final_nudge_does_not_ask_for_what_the_turn_cannot_do():
    """The legacy nudge asked for record_premises on the final turn, whose
    ids a report in the same response cannot cite."""
    assert "record_premises now" in prompts.FINAL_TURN_NUDGE
    assert "already returned" in turns.FINAL_SUBMIT_NUDGE
    assert "record_premises now" not in turns.FINAL_SUBMIT_NUDGE


def _report(**fields) -> SubagentSubmissionV2:
    return SubagentSubmissionV2.model_validate({"status": "answered", **fields})


def _finding(text: str, *premises: str) -> dict:
    return {"text": text, "premise_ids": list(premises), "edge_type": "deduces"}


def test_a_valid_forced_report_is_kept_whole():
    report = _report(findings=[_finding("ok", "premise:a")])
    kept, dropped = turns.salvage(report, ["premise:a"], lambda finding: [])
    assert kept is report and dropped == []


def test_salvage_drops_only_what_breaks_a_rule():
    report = _report(
        findings=[
            _finding("good", "premise:a"),
            _finding("cites a stranger", "premise:a", "premise:zzz"),
            _finding("bad arithmetic", "premise:a"),
        ],
        conflicts=[{"a": "premise:a", "b": "premise:b"}, {"a": "premise:a", "b": "premise:zzz"}],
        dead_ends=["nothing on the length"],
    )

    def problems(finding) -> list[str]:
        return ["2 + 2 is 4; the finding says 5"] if finding.text == "bad arithmetic" else []

    kept, dropped = turns.salvage(report, ["premise:a", "premise:b"], problems)
    assert [f.text for f in kept.findings] == ["good"]
    assert [(c.a, c.b) for c in kept.conflicts] == [("premise:a", "premise:b")]
    assert kept.dead_ends == ["nothing on the length"]
    assert kept.status == "partial"  # it lost something: it is no longer "answered"
    assert dropped == [
        "findings[1] dropped: cites premise:zzz, not recorded in this subquestion",
        "findings[2] dropped: 2 + 2 is 4; the finding says 5",
        "conflicts[1] dropped: premise:zzz not recorded in this subquestion",
    ]


def test_salvage_leaves_a_blocked_report_blocked():
    report = _report(status="blocked", findings=[_finding("x", "premise:zzz")], dead_ends=["none"])
    kept, dropped = turns.salvage(report, [], lambda finding: [])
    assert kept.status == "blocked" and kept.findings == [] and len(dropped) == 1


def test_partial_reason_says_what_is_missing_and_why():
    cap = "subagent turn cap (10) reached; submitted what it had"
    assert turns.partial_reason(True, 10, ["no length found"], "", []) == f"{cap}: no length found"
    assert turns.partial_reason(True, 10, [], "", []) == cap
    assert turns.partial_reason(False, 10, ["a", "b"], "ignored", []) == "a; b"
    assert turns.partial_reason(False, 10, [], "the summary", []) == "the summary"
    assert turns.partial_reason(False, 10, [], "", []) is None
    assert turns.partial_reason(True, 4, ["gap"], "", ["findings[0] dropped: why"]) == (
        "subagent turn cap (4) reached; submitted what it had: gap; findings[0] dropped: why"
    )


def test_the_subagent_is_told_about_the_reserved_turn_only_from_subagent_submit_1():
    legacy = RunConfig(session_id="s", query="q", **LEGACY_BEHAVIOUR)
    reserved = legacy.model_copy(update={"subagent_submit": 1})
    assert prompts.subagent_system(reserved) == (
        prompts.subagent_system(legacy) + prompts._SUBAGENT_SUBMIT_RULE
    )
    request = prompts.build_subagent_request(legacy, [], [{"role": "user", "content": "x"}])
    assert request.tool_choice is None
