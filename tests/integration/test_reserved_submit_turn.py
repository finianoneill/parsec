"""subagent_submit 1 end to end. The defect itself — every report lost at
the turn cap — is pinned in tests/regression/test_first_gaia_run.py."""

from __future__ import annotations

import asyncio
import json

import pytest

import parsec.config as config_module
from parsec.config import RealClock
from parsec.loop import prompts, turns
from parsec.replay import run_replay
from parsec.store.blobs import BlobStore
from tests.regression.test_first_gaia_run import (
    BRIDGE,
    BRIDGE_ANSWER,
    BRIDGE_QUERY,
    NO_LENGTH,
    P_BRIDGE,
    URL_BRIDGE,
    Script,
    ask,  # noqa: F401  (the fixture)
    call,
    record,
    say,
)

GOOD = {"text": BRIDGE, "premise_ids": [P_BRIDGE], "edge_type": "deduces"}
STRANGER = {"text": "The bridge is old.", "premise_ids": ["premise:0000000000000000"],
            "edge_type": "deduces"}
ORCHESTRATOR = [call("submit_subquestions", effort="standard", subquestions=[BRIDGE_QUERY])]


def _run(ask, *subagent, cap: int = 4, answer: str = BRIDGE_ANSWER) -> tuple[dict, Script]:  # noqa: F811
    script = Script({"orchestrator": [ORCHESTRATOR[0], say(answer)], "sq-1": list(subagent)})
    run = ask(BRIDGE_QUERY, {URL_BRIDGE: BRIDGE}, script, "--max-turns-per-subagent", str(cap))
    return run, script


def _gathering() -> list:
    """Three turns that never report."""
    return [call("fetch", url=URL_BRIDGE), record(BRIDGE), call("fetch", url=URL_BRIDGE)]


def _row(run: dict) -> dict:
    return dict(run["conn"].execute("SELECT status, reason FROM coverage WHERE sq_id='sq-1'").fetchone())


def _completed(run: dict) -> dict:
    row = run["conn"].execute(
        "SELECT payload_json FROM events WHERE event_type='subagent_completed'"
    ).fetchone()
    return json.loads(row["payload_json"])


def _findings(run: dict) -> list[str]:
    return [
        json.loads(r["payload_json"])["text"]
        for r in run["conn"].execute("SELECT payload_json FROM nodes WHERE tier=2")
    ]


def _last_text(request) -> str:
    """The text of the newest message, whichever form the request sent it in."""
    content = request.messages[-1]["content"]
    return content if isinstance(content, str) else content[-1]["text"]


def test_the_subagent_is_warned_then_held_to_the_report(ask, tmp_path):  # noqa: F811
    run, script = _run(
        ask, *_gathering(),
        call("submit_report", status="partial", findings=[GOOD], dead_ends=[NO_LENGTH]),
    )
    sent = script.requests["sq-1"]
    assert _last_text(sent[2]) == turns.SUBMIT_WARNING_NUDGE
    assert _last_text(sent[3]) == turns.FINAL_SUBMIT_NUDGE
    assert sent[3].tool_choice == turns.FORCE_SUBMIT
    assert prompts.FINAL_TURN_NUDGE not in json.dumps([r.messages for r in sent])
    assert _row(run) == {
        "status": "partial",
        "reason": f"subagent turn cap (4) reached; submitted what it had: {NO_LENGTH}",
    }
    completed = _completed(run)
    assert completed["forced"] is True and completed["dropped"] == []

    blobs = BlobStore(tmp_path / "data" / "blobs")
    replay = asyncio.run(run_replay(run["conn"], blobs, RealClock(), "s-gaia"))
    assert replay.verified, replay.first_divergence


def test_a_complete_report_on_the_reserved_turn_is_simply_answered(ask):  # noqa: F811
    run, _ = _run(ask, *_gathering(), call("submit_report", status="answered", findings=[GOOD]))
    assert _row(run) == {"status": "answered", "reason": None}
    assert _findings(run) == [BRIDGE]


def test_a_forced_report_keeps_its_valid_findings(ask):  # noqa: F811
    """One finding cites a premise this subagent never recorded. It is
    dropped, with the reason on the record; the other finding survives."""
    run, _ = _run(
        ask, *_gathering(),
        call("submit_report", status="answered", findings=[GOOD, STRANGER]),
    )
    assert _findings(run) == [BRIDGE]
    row = _row(run)
    assert row["status"] == "partial"  # it lost a finding: not "answered"
    assert "findings[1] dropped" in row["reason"] and "premise:0000000000000000" in row["reason"]
    assert len(_completed(run)["dropped"]) == 1


@pytest.mark.parametrize(
    ("last", "why"),
    [
        (call("submit_report", status="finished"), "status"),          # not in the schema
        (call("fetch", url=URL_BRIDGE), "did not call submit_report"),  # ignored the pin
    ],
)
def test_no_usable_report_on_the_reserved_turn_still_resolves_the_row(ask, last, why):  # noqa: F811
    run, script = _run(ask, *_gathering(), last)
    assert len(script.requests["sq-1"]) == 4  # the cap holds: no extra turn to try again
    row = _row(run)
    assert row["status"] == "partial"  # its premise was recorded, so not blocked
    assert row["reason"].startswith("subagent turn cap (4) reached; forced submit_report invalid: ")
    assert why in row["reason"] and "before submit_report" not in row["reason"]
    assert _findings(run) == []
    assert "forced" not in _completed(run)


def test_short_caps(ask):  # noqa: F811
    """With two turns the warning is the first thing the subagent reads;
    with one, its only call is the report."""
    run, script = _run(
        ask, call("fetch", url=URL_BRIDGE),
        call("submit_report", status="blocked", dead_ends=["out of turns"]), cap=2,
        answer="Nothing could be established about the Calder bridge. [narrative]",
    )
    sent = script.requests["sq-1"]
    assert _last_text(sent[0]) == turns.SUBMIT_WARNING_NUDGE and sent[0].tool_choice is None
    assert sent[1].tool_choice == turns.FORCE_SUBMIT
    assert _row(run)["status"] == "blocked"


def test_a_report_made_before_the_cap_is_not_marked_forced(ask):  # noqa: F811
    run, script = _run(
        ask, call("fetch", url=URL_BRIDGE), record(BRIDGE),
        call("submit_report", status="partial", dead_ends=[NO_LENGTH]), cap=6,
    )
    assert all(request.tool_choice is None for request in script.requests["sq-1"])
    assert _row(run) == {"status": "partial", "reason": NO_LENGTH}
    assert "forced" not in _completed(run)


def test_a_session_recording_the_old_turn_rule_is_unchanged(ask, monkeypatch):  # noqa: F811
    """subagent_submit 0: the legacy nudge, no pin, and a partial row with
    no reason — what every earlier recording replays against."""
    monkeypatch.setitem(config_module.CURRENT_BEHAVIOUR, "subagent_submit", 0)
    run, script = _run(
        ask, *_gathering(),
        call("submit_report", status="partial", findings=[GOOD], dead_ends=[NO_LENGTH]),
    )
    sent = script.requests["sq-1"]
    assert all(request.tool_choice is None for request in sent)
    assert _last_text(sent[3]) == prompts.FINAL_TURN_NUDGE
    assert turns.SUBMIT_WARNING_NUDGE not in json.dumps([r.messages for r in sent])
    assert _row(run) == {"status": "partial", "reason": None}
