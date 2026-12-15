"""Budget, turn, wall-clock and headroom gates for OrchestratorLoop (G7)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from parsec.config import MIN_SUBAGENT_TURNS
from parsec.errors import BudgetExceeded, HaltRequested

if TYPE_CHECKING:
    from parsec.loop.agent import OrchestratorLoop


@dataclass(frozen=True)
class WaveAllowance:
    """Per-subagent budget slice, snapshotted at the dispatch boundary — a
    deterministic point — so in-flight gates never read interleaving-
    dependent global totals (M11)."""

    usd: float
    tokens: float


def cap_reason(exc: BudgetExceeded) -> str:
    """Human-readable name for the tripped cap; the limit, not the live
    spend, so the string replays identically."""
    if exc.category == "usd":
        return f"USD budget (${exc.cap:.2f}) exhausted"
    if exc.category == "tokens":
        return f"token budget ({int(exc.cap)}) exhausted"
    if exc.category == "wall_seconds":
        return f"wall-clock budget ({int(exc.cap)}s) exhausted"
    return f"{exc.category} budget exhausted"


def wave_allowance(loop: OrchestratorLoop, n: int) -> WaveAllowance:
    """Split the remaining budget across the wave. Snapshotted at the
    dispatch boundary, where ledger totals are still deterministic."""
    sid = loop.config.session_id
    b = loop.config.budgets
    remaining_usd = max(0.0, b.max_usd - loop.ledger.spent_usd(sid))
    remaining_tokens = max(0.0, b.max_total_tokens - loop.ledger.spent_tokens(sid))
    return WaveAllowance(usd=remaining_usd / n, tokens=remaining_tokens / n)


def fair_turn_cap(loop: OrchestratorLoop, remaining_sqs: int) -> int:
    """Per-subagent turn cap: the effort cap, shrunk to a fair share of
    the remaining global turn budget (one turn reserved for the writer).
    Without this, early subagents run to their full cap and starve the
    tail of the plan into "blocked before dispatch". Snapshotted at the
    dispatch boundary, like the wave allowance."""
    remaining_turns = loop.config.budgets.max_turns - loop._turns_held_back - loop.turns
    share = max(1, remaining_turns // max(1, remaining_sqs))
    return min(loop.effort_limits.max_turns_per_subagent, share)


def subagent_gate(
    loop: OrchestratorLoop,
    stream: str,
    allowance: WaveAllowance | None,
    subagent_turns: int,
    turn_cap: int,
) -> str | None:
    """The tripped cap's name, or None to keep going. Sequential: the v1
    global gate. Parallel: stream-local spend vs the wave allowance only —
    a concurrent gate must not read totals that depend on sibling
    interleaving (T8), or replay diverges. turn_cap is the fair-share
    slice of the effort limit, fixed at the dispatch boundary."""
    if allowance is None:
        if loop._gate():
            return loop.gate_reason or "budget exhausted"
        if subagent_turns >= turn_cap:
            return f"subagent turn cap ({turn_cap}) reached"
        return None
    if loop.halt_requested:
        raise HaltRequested()
    if subagent_turns >= turn_cap:
        return f"subagent turn cap ({turn_cap}) reached"
    spend = loop.gateway.stream_spend.get(stream, {})
    if spend.get("usd", 0.0) >= allowance.usd:
        return "wave USD allowance exhausted"
    if spend.get("tokens", 0.0) >= allowance.tokens:
        return "wave token allowance exhausted"
    return None


def coverage_headroom(loop: OrchestratorLoop) -> bool:
    """True while enough budget remains to be worth a coverage retry:
    the headroom fraction of BOTH usd and token budgets, plus turns for
    one useful subagent and the rewrite. Clock-free — wall time never
    participates — so the decision replays byte-identically."""
    sid = loop.config.session_id
    b = loop.config.budgets
    keep = b.coverage_gap_headroom
    if loop.ledger.spent_usd(sid) > b.max_usd * (1.0 - keep):
        return False
    if loop.ledger.spent_tokens(sid) > b.max_total_tokens * (1.0 - keep):
        return False
    return b.max_turns - loop._turns_held_back - loop.turns >= MIN_SUBAGENT_TURNS + 1


def research_gate(loop: OrchestratorLoop) -> bool:
    """Research-side stop gate (§3 priority order). True = stop dispatching,
    with the tripped cap named in loop.gate_reason — "budget exhausted"
    without saying WHICH budget makes runs undiagnosable.

    Gate slots for the gap-fill milestone: coverage-completeness stop and
    saturation (no new premise clusters in the last K waves)."""
    if loop.halt_requested:
        raise HaltRequested()
    sid = loop.config.session_id
    elapsed = loop.clock.monotonic() - loop._start_mono
    try:
        loop.ledger.check_caps(sid, loop.config.budgets, elapsed)
    except BudgetExceeded as exc:
        if exc.category == "usd" and exc.spent >= loop.config.budgets.max_usd * 1.25:
            raise  # hard breach: not even a writer call is affordable
        loop.gate_reason = cap_reason(exc)
        return True
    if loop.turns >= loop.config.budgets.max_turns - loop._turns_held_back:
        loop.gate_reason = f"turn budget ({loop.config.budgets.max_turns}) exhausted"
        return True
    # Writer wall reserve (M15.8): stop research while the writer still
    # has time. The reason names the limit, not the live elapsed, so the
    # coverage row it lands in reads identically on replay.
    reserve = loop.config.budgets.writer_wall_reserve
    cap = loop.config.budgets.max_wall_seconds
    if reserve > 0 and elapsed >= cap * (1.0 - reserve):
        loop.gate_reason = (
            f"wall-clock reserve for the writer reached "
            f"({int(reserve * 100)}% of {cap}s held back)"
        )
        return True
    loop.gate_reason = None
    return False


def wall_budget(loop: OrchestratorLoop) -> tuple[float, float]:
    """(elapsed_s, cap_s) for the gateway's in-call deadline. Research
    calls get the budget itself; once the writer gate has run, writer and
    repair calls get the same 1.25x grace the usd cap gives them."""
    cap = loop.config.budgets.max_wall_seconds * (1.25 if loop._wall_grace else 1.0)
    return loop.clock.monotonic() - loop._start_mono, cap


def writer_gate(loop: OrchestratorLoop) -> None:
    """The writer/repair calls run inside the 1.25x usd grace; only a hard
    breach halts them (the forced answer must be writable, §3 rule 1)."""
    if loop.halt_requested:
        raise HaltRequested()
    loop._wall_grace = True
    usd = loop.ledger.spent_usd(loop.config.session_id)
    if usd >= loop.config.budgets.max_usd * 1.25:
        raise BudgetExceeded("usd", usd, loop.config.budgets.max_usd)
