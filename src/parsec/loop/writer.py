"""Writer phase, citation repair, appendix and halt fallback (G7)."""

from __future__ import annotations

import json
from collections import Counter
from typing import TYPE_CHECKING

from parsec.errors import BudgetExceeded, ModelCallFailed, ModelErrorKind
from parsec.gateway.gateway import WALL_CLOCK_KIND
from parsec.loop import compaction, prompts
from parsec.loop.citations import CitationCheck, check_citations, mark_unverified
from parsec.models.gateway import ModelResponse
from parsec.verify.credence import CredenceReport, render_tier
from parsec.verify.dating import describe_interval, parse_interval, stated_dates
from parsec.verify.omission import OmissionReport

if TYPE_CHECKING:
    from parsec.loop.agent import OrchestratorLoop

MAX_REPAIR_ROUNDS = 1
WRITER_TEXT_CAPS: dict[int, int | None] = {0: None, 1: 300, 2: 120}


async def writer_phase(loop: OrchestratorLoop) -> tuple[str, list[dict]]:
    """One fresh-context call: query + premises/findings + gaps in,
    cited answer out (§6.5). Refuses to run over open coverage items."""
    sid = loop.config.session_id
    if loop.coverage.open_items(sid):
        raise RuntimeError("writer invoked with open coverage items")  # harness bug guard
    # Fold order, not created_seq: under concurrency the global creation
    # order varies with interleaving; the fold order is journaled (M11).
    premises = loop._ordered_rows(1, loop._writer_premises)
    findings = loop._ordered_rows(2, loop._writer_findings)
    sources = loop._premise_sources(sid)
    unresolved = [
        (r["sq_id"], r["question"], f"{r['status']}: {r['reason'] or 'no reason recorded'}")
        for r in loop.coverage.all(sid)
        if r["status"] in ("blocked", "dropped", "partial")
    ]
    # Pre-writer credence pass (§6.5): the writer receives computed
    # confidence tiers and applies the hedging register — it never
    # invents the tier.
    credence = loop._compute_credences()
    confidence = {
        row["node_id"]: loop._annotation(credence, row["node_id"])
        for rows in (premises, findings)
        for row in rows
        if row["node_id"] in credence.nodes
    }
    loop._writer_view = (
        premises, findings, sources, unresolved, confidence, premise_frames(loop)
    )
    messages: list[dict] = [writer_head(loop)]
    # Proactive degradation (Phase 2): the writer prompt is rebuilt whole
    # from the DAG, so "too big" is knowable before asking — clip
    # evidence lines until the estimate fits (or level 2, the floor).
    while (
        loop._writer_level < 2
        and writer_estimate(loop, messages) > loop.config.max_context_tokens
    ):
        before = writer_estimate(loop, messages)
        loop._writer_level += 1
        messages = [writer_head(loop)]
        loop._journal_compaction(
            "harness", "proactive", "writer_clip", 0,
            before, writer_estimate(loop, messages), level=loop._writer_level,
        )
    messages = loop._drain_steering(messages)
    resp, messages = await writer_complete(loop, messages)
    loop.turns += 1
    if resp.stop_reason == "max_tokens":
        messages.append({"role": "assistant", "content": resp.content})
        messages.append({"role": "user", "content": prompts.TRUNCATED_NUDGE})
        resp, messages = await writer_complete(loop, messages)
        loop.turns += 1
    loop._latest_draft = resp.text
    return resp.text, messages


def writer_head(loop: OrchestratorLoop) -> dict:
    """The writer's base user message, rebuilt at the current reduction
    level. Levels clip evidence TEXT only — node IDs, sources,
    confidence tiers, and coverage gaps are never dropped, so the
    citation universe is unchanged (degrade, don't die)."""
    if loop._writer_view is None:  # harness bug guard
        raise RuntimeError("writer head requested before the writer view was built")
    premises, findings, sources, unresolved, confidence, frames = loop._writer_view
    return {
        "role": "user",
        "content": prompts.writer_user_prompt(
            loop.config.query, premises, findings, sources, unresolved, confidence,
            frames=frames,
            max_text_chars=WRITER_TEXT_CAPS[loop._writer_level],
        ),
    }


def premise_frames(loop: OrchestratorLoop) -> dict[str, str]:
    """recency >= 2: per premise, the time it is evidence for (when not
    the present) and the dates its spans state for it — what the writer
    needs to keep figures from different periods apart. Empty for
    sessions that record neither, so their prompts are unchanged."""
    if not loop.dated:
        return {}
    sid = loop.config.session_id
    dates: dict[str, list[dict]] = {}
    for e in loop.dag.edges_for_session(sid):
        if e["edge_type"] == "extracts":
            dates.setdefault(e["src_node_id"], []).append(json.loads(e["payload_json"] or "{}"))
    frames: dict[str, str] = {}
    for row in loop.dag.nodes_for_session(sid, tier=1):
        notes: list[str] = []
        target = parse_interval(json.loads(row["payload_json"]).get("target_time"))
        if target is not None:
            notes.append(f"time frame: {describe_interval(target)}")
        stated = stated_dates(dates.get(row["node_id"], []))
        if stated:
            notes.append("observed: " + ", ".join(describe_interval(iv) for iv in stated))
        if notes:
            frames[row["node_id"]] = "; ".join(notes)
    return frames


def writer_estimate(loop: OrchestratorLoop, messages: list[dict]) -> int:
    # Fresh context each writer round — no prior-usage anchor to floor it.
    return (
        len(prompts.writer_system(loop.config)) + compaction.context_chars(messages)
    ) // compaction.CHARS_PER_TOKEN


async def writer_complete(
    loop: OrchestratorLoop, messages: list[dict]
) -> tuple[ModelResponse, list[dict]]:
    """Every writer-phase model call goes through here: budget-gated,
    with overflow degradation. On context_overflow the head is rebuilt
    at the next clip level (the tail — steering, nudges, repair rounds —
    is preserved) and the turn retries; past level 2 the failure
    propagates and the run halts as before. Returns (resp, messages)
    because degradation rewrites the head."""
    while True:
        loop._writer_gate()
        try:
            resp = await loop.gateway.complete(
                prompts.build_writer_request(loop.config, list(messages))
            )
            return resp, messages
        except ModelCallFailed as exc:
            if exc.kind == WALL_CLOCK_KIND:
                # Out of time even inside the grace: the wall-clock analogue
                # of a hard usd breach — halt with the best-effort answer.
                cap = loop.config.budgets.max_wall_seconds
                raise BudgetExceeded("wall_seconds", cap * 1.25, cap) from exc
            if exc.error_kind != ModelErrorKind.CONTEXT_OVERFLOW or loop._writer_level >= 2:
                raise
            before = writer_estimate(loop, messages)
            loop._writer_level += 1
            messages = [writer_head(loop), *messages[1:]]
            loop._journal_compaction(
                "harness", "overflow", "writer_clip", 0,
                before, writer_estimate(loop, messages), level=loop._writer_level,
            )


async def cite_check_with_repair(
    loop: OrchestratorLoop, answer: str, writer_messages: list[dict]
) -> tuple[str, CitationCheck]:
    sid = loop.config.session_id
    structure = loop.config.structure_lines_narrative

    def run_check(text: str) -> CitationCheck:
        return check_citations(
            text, sid, loop.dag,
            structure_lines_narrative=structure, sentence_check=loop.sentence_check,
            final_answer=loop.short_answer,
        )

    def remember(text: str, result: CitationCheck) -> None:
        # What a budget halt falls back to (_best_effort_answer). With the
        # sentence check on it is the MARKED draft: a repair call that
        # trips a budget gate never returns, and the reader must still be
        # shown which sentences failed. The unmarked text stays the one
        # sent back to the writer.
        loop._latest_draft = mark_unverified(text, result) if loop.sentence_check else text
        loop._latest_problems = list(result.problems)

    check = run_check(answer)
    remember(answer, check)
    rounds = 0
    while not check.ok and rounds < MAX_REPAIR_ROUNDS:
        rounds += 1
        problems = "\n".join(f"- {p}" for p in check.problems)
        writer_messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
        writer_messages.append(
            {
                "role": "user",
                "content": prompts.repair_template(loop.config).format(problems=problems),
            }
        )
        resp, writer_messages = await writer_complete(loop, writer_messages)
        loop.turns += 1
        answer = resp.text
        check = run_check(answer)
        remember(answer, check)
    if loop.sentence_check and not check.ok:
        # Repair is exhausted. The answer still ships (as partial), but the
        # reader is shown exactly which sentences could not be defended.
        # Offsets in `check` refer to the unmarked text, which is all the
        # callers use them for; the marked text is what gets emitted.
        answer = mark_unverified(answer, check)
    return answer, check


def build_appendix(
    loop: OrchestratorLoop,
    credence: CredenceReport,
    omissions: OmissionReport,
    failed_primary: list[dict] | None = None,
    check: CitationCheck | None = None,
) -> str:
    """Mechanical appendix (harness-built, deterministic): a one-line
    confidence tally over all claims (§10.3 — tiers, never raw numbers),
    itemizing only the claims that carry a real warning — restating every
    high-confidence claim verbatim drowned the signal the block exists
    to surface — and the consulted-but-unused list (§6 stage 4)."""
    sid = loop.config.session_id
    # A bare "---" reads as a markdown rule, and downstream readers (and
    # judges) have mistaken this block for part of the answer — the
    # boundary must say what it is.
    lines = [
        "",
        "--- end of answer ---",
        "Harness appendix — machine-generated metadata about the answer above; not part of the answer.",
        "",
        "Confidence (computed by the harness):",
    ]
    claims = [
        row
        for row in loop.dag.nodes_for_session(sid, tier=4)
        if not json.loads(row["payload_json"]).get("narrative")
    ]
    if not claims:
        lines.append("- no supported claims were made")
    else:
        tally = Counter(
            loop._annotation(credence, row["node_id"]) for row in claims
        )
        summary = " · ".join(f"{n} {label}" for label, n in tally.most_common())
        plural = "s" if len(claims) != 1 else ""
        lines.append(f"- {len(claims)} claim{plural}: {summary}")
    flagged = set(credence.flagged_claims)
    for row in claims:
        nid = row["node_id"]
        nc = credence.nodes[nid]
        worth_itemizing = (
            nid in flagged
            or render_tier(nc.credence) != "high"  # true tier, not the single-source cap
            or nc.conflicted
            or bool(nc.superseded_by)
            or nc.stale
            or nc.undated
        )
        if not worth_itemizing:
            continue
        text = json.loads(row["payload_json"])["text"]
        lines.append(f"- \"{text}\" — {loop._annotation(credence, nid)} confidence")
    if loop.sentence_check and check is not None:
        # Every sentence the harness could not defend, and how many it
        # did not try to (narrative sentences carry no evidence by rule).
        if check.failing:
            lines += [
                "",
                "Unverified sentences (marked [unverified] above; the citation check "
                "failed and repair did not fix it):",
            ]
            for index in sorted(check.failing):
                lines.append(f"- \"{check.segments[index].text}\"")
                lines += [f"  - {problem}" for problem in check.failing[index]]
        narrative = sum(1 for s in check.segments if s.narrative and not s.structure)
        if narrative:
            plural = "s" if narrative != 1 else ""
            lines += [
                "",
                f"Narrative sentence{plural} (uncited by design; no figures or "
                f"quotations): {narrative}",
            ]
    if failed_primary:
        lines += ["", "Primary sources that could not be read (high-tier fetches yielding no citable text):"]
        lines += [f"- {f['url']} — {f['note']}" for f in failed_primary]
    if omissions.unused_documents:
        lines += ["", "Consulted but unused (fetched, but no recorded evidence reached the answer):"]
        lines += [
            f"- {d['url']}" + (f" — {d['note']}" if d.get("note") else "")
            for d in omissions.unused_documents
        ]
    if omissions.uncited_premises:
        lines += ["", "Recorded but uncited premises:"]
        lines += [f"- {p['text']}" for p in omissions.uncited_premises]
    return "\n".join(lines)


def low_confidence_lines(loop: OrchestratorLoop, credence: CredenceReport) -> list[str]:
    sid = loop.config.session_id
    by_id = {row["node_id"]: row for row in loop.dag.nodes_for_session(sid, tier=4)}
    out = []
    for nid in credence.flagged_claims:
        text = json.loads(by_id[nid]["payload_json"])["text"] if nid in by_id else nid
        out.append(f"{loop._annotation(credence, nid)}: {text}")
    return out


def best_effort_answer(loop: OrchestratorLoop, exc: BudgetExceeded) -> str:
    if loop.config.halt_keeps_draft and loop._latest_draft:
        # The writer already produced a report; what the budget cut was a
        # repair or rewrite round. Ship the draft, say what is unresolved.
        lines = [
            f"PARTIAL — budget exhausted ({exc.category}) after a draft was written; "
            "this is the latest draft, not a verified report.",
            f"Query: {loop.config.query}",
        ]
        if loop._latest_problems:
            lines.append(f"{len(loop._latest_problems)} citation problem(s) left unresolved:")
            lines += [f"- {p}" for p in loop._latest_problems]
        lines += ["", loop._latest_draft]
        return "\n".join(lines)
    premises = loop.dag.nodes_for_session(loop.config.session_id, tier=1)
    lines = [
        f"PARTIAL — budget exhausted ({exc.category}) before an answer could be written.",
        f"Query: {loop.config.query}",
        "Premises recorded before halt:" if premises else "No premises were recorded before halt.",
    ]
    for row in premises:
        lines.append(f"- {json.loads(row['payload_json'])['text']}")
    return "\n".join(lines)
