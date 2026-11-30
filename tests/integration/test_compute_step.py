"""compute_step 1 end to end. The defect — no figure could be computed
once research ended — is pinned in tests/regression/test_first_gaia_run.py."""

from __future__ import annotations

import asyncio
import copy
import json

import parsec.config as config_module
from parsec import cli
from parsec.config import RealClock
from parsec.evals.support import MechanicalSupportChecker, score_claim_support
from parsec.gateway.fake_adapter import FakeAdapter, nothing_to_compute, scripted_response
from parsec.loop import prompts
from parsec.models.gateway import ModelRequest
from parsec.replay import run_replay
from parsec.store.blobs import BlobStore
from tests.regression.test_first_gaia_run import (
    BRIDGE,
    BRIDGE_ANSWER,
    BRIDGE_QUERY,
    COMPUTED,
    KIPCHOGE_CHAIN,
    KIPCHOGE_QUERY,
    MARATHON,
    P_MARATHON,
    P_PERIGEE,
    P_RECORD,
    PERIGEE,
    RECORD,
    URL_BRIDGE,
    URL_MOON,
    URL_RACE,
    URL_RECORD,
    Script,
    _kipchoge_writer,
    ask,  # noqa: F401  (the fixture)
    call,
    record,
    say,
)

PAGES = {URL_MOON: PERIGEE, URL_RACE: MARATHON, URL_RECORD: RECORD}
RIGHT = {"text": COMPUTED, "operation": KIPCHOGE_CHAIN}


def _wrong() -> dict:
    """The same chain claiming 18."""
    return {"text": COMPUTED.replace("17", "18"), "operation": {**KIPCHOGE_CHAIN, "output": "18"}}


def _run(ask, *orchestrator_replies) -> tuple[dict, Script]:  # noqa: F811
    """The Kipchoge research, then whatever the orchestrator says after it."""
    script = Script(
        {
            "orchestrator": [
                call(
                    "submit_subquestions", effort="standard",
                    subquestions=["How far is the Moon, and how long is a marathon?",
                                  "What is the marathon world record?"],
                ),
                *orchestrator_replies,
            ],
            "sq-1": [
                call("fetch", url=URL_MOON), record(PERIGEE),
                call("fetch", url=URL_RACE), record(MARATHON),
                call("submit_report", status="answered"),
            ],
            "sq-2": [
                call("fetch", url=URL_RECORD), record(RECORD),
                call("submit_report", status="answered"),
            ],
        }
    )
    return ask(KIPCHOGE_QUERY, PAGES, script, "--max-turns-per-subagent", "6"), script


def _events(run: dict, event_type: str) -> list[dict]:
    return [
        json.loads(row["payload_json"])
        for row in run["conn"].execute(
            "SELECT payload_json FROM events WHERE event_type=? ORDER BY idx", (event_type,)
        )
    ]


def _computed(run: dict) -> list[dict]:
    rows = run["conn"].execute("SELECT payload_json FROM nodes WHERE tier=2")
    return [f for f in map(lambda r: json.loads(r["payload_json"]), rows) if f["edge_type"] == "computes"]


def _text(request: ModelRequest) -> str:
    return json.dumps(request.messages)


def test_the_compute_call_sees_premises_never_documents_and_must_answer(ask):  # noqa: F811
    run, script = _run(ask, call("submit_computations", computations=[RIGHT]), _kipchoge_writer)
    _, compute, writer = script.requests["orchestrator"]
    assert compute.tool_choice == prompts.SUBMIT_COMPUTATIONS_CHOICE
    assert [tool["name"] for tool in compute.tools] == ["submit_computations"]
    for premise_id, text in ((P_PERIGEE, PERIGEE), (P_MARATHON, MARATHON), (P_RECORD, RECORD)):
        assert f"[{premise_id}] {text}" in compute.messages[0]["content"][0]["text"]
    assert "doc:" not in _text(compute)  # no span ids, so no raw document text
    # the writer is handed the finding like any other
    finding = _computed(run)[0]
    assert finding["text"] in _text(writer)
    states = [e["to_state"] for e in _events(run, "state_transition")]
    assert states[states.index("COMPUTING") + 1] == "WRITING"


def test_a_computed_figure_survives_verify_replay_and_eval_grading(ask, tmp_path, capsys):  # noqa: F811
    run, _ = _run(ask, call("submit_computations", computations=[RIGHT]), _kipchoge_writer)
    assert run["result"]["status"] == "done"
    data_dir = tmp_path / "data"

    # parsec verify recomputes the stored chain from the stored premises
    assert cli.main(["verify", "s-gaia", "--data-dir", str(data_dir), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["violations"] == [] and report["advisories"] == []

    # 17 is in no span, but eval grading does not fail it for that: the
    # harness derived it from spans. (Past that floor the grade is word
    # overlap with the spans, which a sentence about a derived figure only
    # partly has.)
    _, details = score_claim_support(run["conn"], "s-gaia", MechanicalSupportChecker())
    assert [d.grade for d in details] == ["partial"]

    replay = asyncio.run(run_replay(run["conn"], BlobStore(data_dir / "blobs"), RealClock(), "s-gaia"))
    assert replay.verified, replay.first_divergence


def test_a_tampered_stored_chain_is_caught_by_verify(ask, tmp_path, capsys):  # noqa: F811
    run, _ = _run(ask, call("submit_computations", computations=[RIGHT]), _kipchoge_writer)
    row = run["conn"].execute("SELECT node_id, payload_json FROM nodes WHERE tier=2").fetchone()
    payload = json.loads(row["payload_json"])
    payload["operation"]["steps"][3]["operands"][1]["value"] = "42"  # no premise says 42
    run["conn"].execute(
        "UPDATE nodes SET payload_json=? WHERE node_id=?", (json.dumps(payload), row["node_id"])
    )
    run["conn"].commit()
    assert cli.main(["verify", "s-gaia", "--data-dir", str(tmp_path / "data"), "--json"]) != 0
    violations = json.loads(capsys.readouterr().out)["violations"]
    assert any(v["check"] == "computation" and "42 does not appear" in v["detail"] for v in violations)


def test_a_wrong_computation_comes_back_once_with_what_the_harness_computed(ask):  # noqa: F811
    run, script = _run(
        ask,
        call("submit_computations", computations=[_wrong()]),
        call("submit_computations", computations=[RIGHT]),
        _kipchoge_writer,
    )
    correction = _text(script.requests["orchestrator"][2])
    assert "computations[0]: the chain computes 17.0; the output says 18" in correction
    assert "[4] 17054.9" in correction  # the step values, so the model can see where
    assert [f["operation"]["output"] for f in _computed(run)] == ["17"]
    checked = _events(run, "computations_checked")
    assert [(len(c["accepted"]), len(c["rejected"])) for c in checked] == [(0, 1), (1, 0)]
    assert "17 thousand hours" in run["result"]["answer"]


def test_a_computation_still_wrong_after_the_correction_is_dropped(ask):  # noqa: F811
    """Never recorded as unverified: the writer gets no finding, and says
    what the first GAIA run said."""
    run, script = _run(
        ask,
        call("submit_computations", computations=[_wrong()]),
        call("submit_computations", computations=[_wrong()]),
        _kipchoge_writer,
    )
    assert len(script.requests["orchestrator"]) == 4  # decomposer, two compute calls, writer
    assert _computed(run) == []
    assert "17" not in run["result"]["answer"].split("--- end of answer ---")[0]
    assert "No verified finding carries out that arithmetic." in run["result"]["answer"]


def test_valid_computations_are_kept_when_another_in_the_batch_is_wrong(ask):  # noqa: F811
    run, script = _run(
        ask,
        call("submit_computations", computations=[_wrong(), RIGHT]),
        call("submit_computations", computations=[]),  # gives up on the wrong one
        _kipchoge_writer,
    )
    assert "Every other computation was accepted" in _text(script.requests["orchestrator"][2])
    assert [f["operation"]["output"] for f in _computed(run)] == ["17"]


def test_the_same_computation_offered_twice_is_one_finding(ask):  # noqa: F811
    run, _ = _run(
        ask, call("submit_computations", computations=[RIGHT, copy.deepcopy(RIGHT)]), _kipchoge_writer
    )
    assert len(_computed(run)) == 1
    added = [e for e in _events(run, "node_added") if e["node_type"] == "Finding"]
    assert len(added) == 1  # and one event: add_node journals even a duplicate


def test_an_operand_no_premise_states_is_refused(ask):  # noqa: F811
    invented = copy.deepcopy(RIGHT)
    invented["operation"]["steps"][3]["operands"][1]["value"] = "42.2"  # the premise says 42.195
    run, script = _run(
        ask,
        call("submit_computations", computations=[invented]),
        call("submit_computations", computations=[]),
        _kipchoge_writer,
    )
    assert "42.2 does not appear in" in _text(script.requests["orchestrator"][2])
    assert _computed(run) == []


def test_nothing_to_compute_is_one_call_and_no_finding(ask):  # noqa: F811
    run, script = _run(ask, call("submit_computations", computations=[]), _kipchoge_writer)
    assert len(script.requests["orchestrator"]) == 3
    assert _computed(run) == []
    assert _events(run, "computations_checked") == [
        {"round": 0, "accepted": [], "rejected": [], "invalid": []}
    ]


def test_a_reply_that_is_not_a_computation_list_is_corrected_then_dropped(ask):  # noqa: F811
    run, script = _run(
        ask,
        call("submit_computations", computations="none needed"),  # not a list
        say("There is nothing to compute."),                      # not the tool at all
        _kipchoge_writer,
    )
    assert "computations" in _text(script.requests["orchestrator"][2])
    invalid = [c["invalid"] for c in _events(run, "computations_checked")]
    assert invalid[1] == ["the response did not call submit_computations"] and invalid[0]
    assert _computed(run) == [] and run["result"]["status"] == "done"


def test_a_failed_compute_call_does_not_cost_the_answer(ask):  # noqa: F811
    def overloaded(request: ModelRequest):
        raise RuntimeError("model unavailable")

    run, _ = _run(ask, overloaded, _kipchoge_writer)
    assert run["result"]["status"] == "done"  # every subquestion answered, every sentence clean
    errors = [e for e in _events(run, "error") if e["kind"] == "compute_step_failed"]
    assert len(errors) == 1 and "model unavailable" in errors[0]["detail"]
    assert _computed(run) == []


def test_no_premise_states_a_number_so_the_step_does_not_run(ask):  # noqa: F811
    script = Script(
        {
            "orchestrator": [
                call("submit_subquestions", effort="standard", subquestions=[BRIDGE_QUERY]),
                say(BRIDGE_ANSWER),
            ],
            "sq-1": [
                call("fetch", url=URL_BRIDGE), record(BRIDGE),
                call("submit_report", status="answered"),
            ],
        }
    )
    run = ask(BRIDGE_QUERY, {URL_BRIDGE: BRIDGE}, script)
    assert len(script.requests["orchestrator"]) == 2  # decomposer and writer: no model call spent
    assert _events(run, "computations_checked") == []
    assert "COMPUTING" not in [e["to_state"] for e in _events(run, "state_transition")]


def test_a_rewrite_over_unchanged_premises_does_not_compute_again(ask):  # noqa: F811
    """A gap-fill round that records nothing new leaves the step nothing
    new to work on: one compute call, two writer passes."""
    url = "https://moonfan.blogspot.com/perigee"  # a low-tier source: the claim is flagged
    script = Script(
        {
            "orchestrator": [
                call("submit_subquestions", effort="standard", subquestions=["How far is the Moon?"]),
                call("submit_computations", computations=[]),
                say(f"One source puts the Moon's minimum perigee at 356,400 km. [{P_PERIGEE}]"),
                say(f"One source puts the Moon's minimum perigee at 356,400 km. [{P_PERIGEE}]"),
            ],
            "sq-1": [
                call("fetch", url=url), record(PERIGEE), call("submit_report", status="answered"),
            ],
            "sq-gap-1": [call("submit_report", status="blocked", dead_ends=["no second source"])],
        }
    )
    run = ask("How far is the Moon?", {url: PERIGEE}, script, "--max-gap-rounds", "1")
    assert run["result"]["coverage"] == {"sq-1": "answered", "sq-gap-1": "blocked"}
    assert len(_events(run, "computations_checked")) == 1
    assert [e["to_state"] for e in _events(run, "state_transition")].count("WRITING") == 2


def test_a_session_recording_no_compute_step_makes_no_compute_call(ask, monkeypatch):  # noqa: F811
    """compute_step 0: what every earlier recording replays against."""
    monkeypatch.setitem(config_module.CURRENT_BEHAVIOUR, "compute_step", 0)
    run, script = _run(ask, _kipchoge_writer)
    assert len(script.requests["orchestrator"]) == 2
    assert _events(run, "computations_checked") == [] and _computed(run) == []
    assert "No verified finding carries out that arithmetic." in run["result"]["answer"]


# -- scripted test models answer the phase by default -------------------------


def _compute_request() -> ModelRequest:
    config = config_module.RunConfig(session_id="s", query="q", model="fake-model")
    return prompts.build_compute_request(config, [{"role": "user", "content": "premises"}])


async def test_a_scripted_model_has_nothing_to_compute_unless_its_script_says_otherwise():
    draft = scripted_response([{"type": "text", "text": "the draft"}])
    adapter = FakeAdapter([draft])
    reply = await adapter.complete(_compute_request())
    assert reply.tool_uses[0]["input"] == {"computations": []} and reply.usage.total == 0
    # the script was not touched: the draft is still next
    writer = prompts.build_writer_request(_compute_request_config(), [{"role": "user", "content": "x"}])
    assert (await adapter.complete(writer)).text == "the draft"

    scripted = call("submit_computations", computations=[RIGHT])
    assert nothing_to_compute(_compute_request(), scripted) is None  # the script's own reply wins
    assert nothing_to_compute(writer, draft) is None                 # and other phases never get one


def _compute_request_config() -> config_module.RunConfig:
    return config_module.RunConfig(session_id="s", query="q", model="fake-model")
