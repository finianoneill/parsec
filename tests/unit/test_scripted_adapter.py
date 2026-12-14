"""The harness tier's scripted model: replies keyed by stream and phase."""

from __future__ import annotations

import pytest

from parsec.evals.scripted import PhaseScriptAdapter, ScriptExhausted, phase_of, validate_script
from parsec.models.gateway import ModelRequest
from parsec.store.event_log import CURRENT_STREAM


def request(*tool_names: str, tool_choice: dict | None = None) -> ModelRequest:
    return ModelRequest(
        model="scripted", max_tokens=100, system=[], messages=[],
        tools=[{"name": name} for name in tool_names], tool_choice=tool_choice,
    )


DECOMPOSE = request("submit_subquestions")
COMPUTE = request("submit_computations", tool_choice={"type": "tool", "name": "submit_computations"})
WRITE = request()
RESEARCH = request("fetch", "record_premises", "submit_report")


def test_the_orchestrators_three_calls_are_three_phases():
    assert phase_of(DECOMPOSE, "orchestrator") == "decomposer"
    assert phase_of(COMPUTE, "orchestrator") == "compute"
    assert phase_of(WRITE, "orchestrator") == "writer"
    # a subagent's phase is its stream, whatever it is offered
    assert phase_of(RESEARCH, "sq-2") == "sq-2"
    assert phase_of(RESEARCH, "sq-gap-1") == "sq-gap-1"


async def test_each_phase_consumes_its_own_replies():
    adapter = PhaseScriptAdapter(
        {
            "decomposer": [{"tool": "submit_subquestions", "input": {"subquestions": ["q"]}}],
            "writer": [{"text": "draft"}, {"text": "repaired"}],
            "subagents": {"sq-1": [{"tool": "fetch", "input": {"url": "https://a.example"}}]},
        }
    )
    # an orchestrator call the script never mentions does not shift the writer's replies
    assert (await adapter.complete(WRITE)).text == "draft"
    plan = await adapter.complete(DECOMPOSE)
    assert plan.stop_reason == "tool_use" and plan.tool_uses[0]["name"] == "submit_subquestions"
    assert plan.tool_uses[0]["id"] == "tu_decomposer_0" and plan.id == "msg_decomposer_0"
    token = CURRENT_STREAM.set("sq-1")
    try:
        fetched = await adapter.complete(RESEARCH)
    finally:
        CURRENT_STREAM.reset(token)
    assert fetched.tool_uses[0]["input"] == {"url": "https://a.example"}
    assert adapter.unused() == {"writer": 1}
    assert (await adapter.complete(WRITE)).text == "repaired"
    assert adapter.unused() == {}


async def test_an_unscripted_compute_step_has_nothing_to_compute_and_costs_nothing():
    adapter = PhaseScriptAdapter({})
    reply = await adapter.complete(COMPUTE)
    assert reply.tool_uses[0]["input"] == {"computations": []}
    assert reply.usage.input_tokens == 0 and reply.usage.output_tokens == 0


async def test_any_other_phase_out_of_replies_says_which():
    adapter = PhaseScriptAdapter({"writer": [{"text": "only one"}]})
    await adapter.complete(WRITE)
    with pytest.raises(ScriptExhausted, match="no reply 1 for phase 'writer'"):
        await adapter.complete(WRITE)
    with pytest.raises(ScriptExhausted, match="phase 'decomposer'"):
        await adapter.complete(DECOMPOSE)


def test_a_malformed_script_is_refused_when_loaded():
    with pytest.raises(ValueError, match="unknown phases: orchestrator"):
        validate_script({"orchestrator": []})
    with pytest.raises(ValueError, match=r"writer\[0\]"):
        validate_script({"writer": [{"text": "a", "tool": "fetch"}]})
    with pytest.raises(ValueError, match=r"sq-1\[0\]"):
        validate_script({"subagents": {"sq-1": [{"tool": "fetch"}]}})
