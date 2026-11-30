"""A scripted model for the harness tier, keyed by stream AND phase.

A harness-tier case commits what the model says (`script.json`) so the run
needs no key and measures only the harness. The script is one list of
replies per phase:

    {"decomposer": [...], "compute": [...], "writer": [...],
     "subagents": {"sq-1": [...], "sq-2": [...]}}

Keying by phase, not only by stream, is what lets the harness grow: the
decomposer, the compute step and the writer all speak on the orchestrator's
stream, and a single orchestrator list would shift under every script the
day a new orchestrator-side call is added. Here a phase nobody scripted
simply has no replies.

A reply is `{"tool": <name>, "input": {...}}` or `{"text": "..."}`. Reply
ids and token counts are fixed functions of the phase and position, so a
run is reproducible byte for byte.

The compute step is the one phase with a default: with no reply left, the
scripted model says there is nothing to compute, at no cost. Every other
phase raises when its script runs out — a harness that asks for a call the
case did not expect has changed, and the case should say so.
"""

from __future__ import annotations

import json
from pathlib import Path

from parsec.gateway.fake_adapter import nothing_to_compute
from parsec.models.gateway import ModelRequest, ModelResponse, Usage
from parsec.store.event_log import CURRENT_STREAM, ORCHESTRATOR_STREAM

DECOMPOSER, COMPUTE, WRITER, SUBAGENTS = "decomposer", "compute", "writer", "subagents"
PHASES = (DECOMPOSER, COMPUTE, WRITER)
SCRIPTED_MODEL = "scripted"


class ScriptExhausted(IndexError):
    pass


def phase_of(request: ModelRequest, stream: str) -> str:
    """The phase a request belongs to: a subagent's stream id, or which of
    the orchestrator's three calls this is, read off the tools it offers."""
    if stream != ORCHESTRATOR_STREAM:
        return stream
    names = {tool.get("name") for tool in request.tools}
    if "submit_computations" in names:
        return COMPUTE
    if "submit_subquestions" in names:
        return DECOMPOSER
    return WRITER


def validate_script(script: dict) -> None:
    unknown = set(script) - {*PHASES, SUBAGENTS}
    if unknown:
        raise ValueError(f"script has unknown phases: {', '.join(sorted(unknown))}")
    lists = [(phase, script.get(phase, [])) for phase in PHASES]
    lists += list(script.get(SUBAGENTS, {}).items())
    for phase, replies in lists:
        for i, reply in enumerate(replies):
            if set(reply) not in ({"tool", "input"}, {"text"}):
                raise ValueError(
                    f"script {phase}[{i}]: a reply is {{tool, input}} or {{text}}, "
                    f"got keys {sorted(reply)}"
                )


def load_script(path: Path) -> dict:
    script = json.loads(path.read_text(encoding="utf-8"))
    validate_script(script)
    return script


class PhaseScriptAdapter:
    def __init__(self, script: dict):
        validate_script(script)
        self._replies: dict[str, list[dict]] = {
            **{phase: list(script.get(phase, [])) for phase in PHASES},
            **{stream: list(replies) for stream, replies in script.get(SUBAGENTS, {}).items()},
        }
        self._pos: dict[str, int] = {}

    def unused(self) -> dict[str, int]:
        """Replies the run never asked for, per phase: a script that says
        more than the harness wanted to hear is as stale as one that says less."""
        left = {
            phase: len(replies) - self._pos.get(phase, 0)
            for phase, replies in self._replies.items()
        }
        return {phase: n for phase, n in left.items() if n > 0}

    async def complete(self, request: ModelRequest) -> ModelResponse:
        phase = phase_of(request, CURRENT_STREAM.get())
        replies = self._replies.get(phase, [])
        i = self._pos.get(phase, 0)
        if i >= len(replies):
            default = nothing_to_compute(request, None) if phase == COMPUTE else None
            if default is not None:
                return default
            raise ScriptExhausted(f"script has no reply {i} for phase {phase!r}")
        self._pos[phase] = i + 1
        reply = replies[i]
        if "text" in reply:
            content: list[dict] = [{"type": "text", "text": reply["text"]}]
            stop_reason = "end_turn"
        else:
            content = [
                {"type": "tool_use", "id": f"tu_{phase}_{i}", "name": reply["tool"],
                 "input": reply["input"]}
            ]
            stop_reason = "tool_use"
        return ModelResponse(
            id=f"msg_{phase}_{i}",
            model=request.model,
            content=content,
            stop_reason=stop_reason,
            usage=Usage(input_tokens=100, output_tokens=50),
        )
