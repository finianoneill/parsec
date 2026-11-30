"""Deterministic scripted adapter for tests: returns canned responses in order.

A script says what the model does in the phases a test is about. The
compute step (loop.compute) is a phase most scripts are not about, so a
scripted model answers it "nothing to compute" by default: when the harness
asks for submit_computations and the next scripted reply is not one, the
adapter gives an empty one and leaves the script where it was. A test that
IS about the compute step scripts its own submit_computations reply, and
gets it. Without this, adding the phase would have meant inserting the same
empty reply into every script that records a number.
"""

from __future__ import annotations

from parsec.models.gateway import ModelRequest, ModelResponse, Usage

COMPUTE_TOOL = "submit_computations"


def nothing_to_compute(request: ModelRequest, scripted: object) -> ModelResponse | None:
    """The default reply to a compute-step request, or None when this is not
    one, or when the script has its own reply to it next."""
    if (request.tool_choice or {}).get("name") != COMPUTE_TOOL:
        return None
    if isinstance(scripted, ModelResponse) and any(
        block.get("name") == COMPUTE_TOOL for block in scripted.tool_uses
    ):
        return None
    return ModelResponse(
        id="msg_fake_nothing_to_compute",
        model=request.model,
        content=[
            {"type": "tool_use", "id": "tu_nothing_to_compute", "name": COMPUTE_TOOL,
             "input": {"computations": []}}
        ],
        stop_reason="tool_use",
        usage=Usage(),  # costs nothing: budgets in existing scripts are unmoved
    )


class FakeAdapter:
    def __init__(self, responses: list[ModelResponse]):
        self._responses = list(responses)
        self._i = 0

    async def complete(self, request: ModelRequest) -> ModelResponse:
        upcoming = self._responses[self._i] if self._i < len(self._responses) else None
        default = nothing_to_compute(request, upcoming)
        if default is not None:
            return default
        if self._i >= len(self._responses):
            raise IndexError(f"FakeAdapter exhausted after {self._i} calls")
        resp = self._responses[self._i]
        self._i += 1
        return resp


class StreamFakeAdapter:
    """Scripted PER STREAM (M11): each stream consumes its own response list,
    keyed off the current-stream contextvar — so concurrent subagents get
    deterministic scripts whatever the arrival interleaving (exactly how the
    replay adapter serves a parallel recording). A script entry that is an
    Exception instance is raised instead of returned, to script a subagent
    dying mid-wave."""

    def __init__(self, scripts: dict[str, list[ModelResponse | Exception]]):
        self._scripts = {stream: list(entries) for stream, entries in scripts.items()}
        self._pos: dict[str, int] = {}

    async def complete(self, request: ModelRequest) -> ModelResponse:
        from parsec.store.event_log import CURRENT_STREAM

        stream = CURRENT_STREAM.get()
        entries = self._scripts.get(stream, [])
        i = self._pos.get(stream, 0)
        default = nothing_to_compute(request, entries[i] if i < len(entries) else None)
        if default is not None:
            return default
        if i >= len(entries):
            raise IndexError(f"StreamFakeAdapter exhausted for stream {stream!r} after {i} calls")
        self._pos[stream] = i + 1
        entry = entries[i]
        if isinstance(entry, Exception):
            raise entry
        return entry


def scripted_response(
    content: list[dict],
    stop_reason: str = "end_turn",
    model: str = "fake-model",
    input_tokens: int = 100,
    output_tokens: int = 50,
    call_id: str | None = None,
    index: int = 0,
) -> ModelResponse:
    return ModelResponse(
        id=call_id or f"msg_fake_{index}",
        model=model,
        content=content,
        stop_reason=stop_reason,
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
    )
