"""run_status 1 end to end: what makes a run `done`, what does not unmake
it, and that sessions recorded before it are left alone. The defect itself
is pinned in tests/regression/test_first_gaia_run.py."""

from __future__ import annotations

import asyncio
import json

import parsec.config as config_module
from parsec import cli
from parsec.config import RealClock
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
    premise_of,
    record,
    say,
)


def _one_partial_subquestion(*drafts: str) -> dict:
    return {
        "orchestrator": [
            call("submit_subquestions", effort="standard", subquestions=[BRIDGE_QUERY]),
            *(say(draft) for draft in drafts),
        ],
        "sq-1": [
            call("fetch", url=URL_BRIDGE),
            record(BRIDGE),
            call("submit_report", status="partial", dead_ends=[NO_LENGTH]),
        ],
    }


def _emitted(run: dict) -> dict:
    row = run["conn"].execute(
        "SELECT payload_json FROM events WHERE event_type='answer_emitted'"
    ).fetchone()
    return json.loads(row["payload_json"])


def test_the_unanswered_subquestions_are_journaled_and_the_run_replays(ask, tmp_path):  # noqa: F811
    run = ask(BRIDGE_QUERY, {URL_BRIDGE: BRIDGE}, Script(_one_partial_subquestion(BRIDGE_ANSWER)))
    assert run["result"]["status"] == "partial"
    emitted = _emitted(run)
    assert emitted["unanswered"] == ["sq-1"]
    assert emitted["partial"] is False  # research was not cut short; the question was not answered

    blobs = BlobStore(tmp_path / "data" / "blobs")
    replay = asyncio.run(run_replay(run["conn"], blobs, RealClock(), "s-gaia"))
    assert replay.verified, replay.first_divergence
    assert replay.result.status == "partial"


def test_a_subquestion_recovered_by_a_coverage_retry_counts_as_answered(ask):  # noqa: F811
    script = _one_partial_subquestion(BRIDGE_ANSWER, f"The Calder bridge is painted green. [{P_BRIDGE}]")
    script["sq-cov-1"] = [call("submit_report", status="answered")]
    run = ask(
        BRIDGE_QUERY, {URL_BRIDGE: BRIDGE}, Script(script), "--max-coverage-gap-rounds", "1"
    )
    assert run["result"]["coverage"] == {"sq-1": "answered", "sq-cov-1": "answered"}
    assert run["result"]["status"] == "done" and run["code"] == cli.EXIT_OK
    assert _emitted(run)["unanswered"] == []


def test_a_gap_fill_that_finds_nothing_does_not_unmake_an_answered_run(ask):  # noqa: F811
    """The gap-fill subagent is the harness's own follow-up on one weak
    premise. It reports blocked; the planned subquestion was answered, and
    the weak premise is already hedged by its credence."""
    url = "https://calderfan.blogspot.com/bridge"  # a low-tier source: the claim is flagged
    answer = f"One source suggests the Calder bridge is painted green. [{premise_of(BRIDGE)}]"
    script = Script(
        {
            "orchestrator": [
                call("submit_subquestions", effort="standard", subquestions=[BRIDGE_QUERY]),
                say(answer),
                say(answer),  # the rewrite after gap-fill
            ],
            "sq-1": [
                call("fetch", url=url),
                record(BRIDGE),
                call("submit_report", status="answered"),
            ],
            "sq-gap-1": [
                call("submit_report", status="blocked", dead_ends=["no second source found"]),
            ],
        }
    )
    run = ask(BRIDGE_QUERY, {url: BRIDGE}, script, "--max-gap-rounds", "1")
    assert run["result"]["coverage"] == {"sq-1": "answered", "sq-gap-1": "blocked"}
    assert run["result"]["status"] == "done" and run["code"] == cli.EXIT_OK


def test_a_session_recording_the_old_status_rule_still_ends_done(ask, monkeypatch):  # noqa: F811
    """run_status 0 is what every session recorded before this change
    carries: its status, and so its replay, must not move."""
    monkeypatch.setitem(config_module.CURRENT_BEHAVIOUR, "run_status", 0)
    run = ask(BRIDGE_QUERY, {URL_BRIDGE: BRIDGE}, Script(_one_partial_subquestion(BRIDGE_ANSWER)))
    assert run["result"]["coverage"] == {"sq-1": "partial"}
    assert run["result"]["status"] == "done"
    assert "unanswered" not in _emitted(run)
