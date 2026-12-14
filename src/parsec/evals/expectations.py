"""Scoring a session's graph against a case's exact gold (`expect`).

Three mechanical measurements, each a pure function of the stored graph and
the case, so the same code scores a run that just happened (ingestion tier)
and a graph recorded long ago (re-scoring tier):

  premise_separation  did intake keep different facts apart, and end with
                      the number of premises it should have?
  credence_error      how far are the credences from the exact values the
                      case expects? (mean absolute error; lower is better)
  verdict_match       did the harness reach the verdicts it should have:
                      the violations `parsec verify` reports, the sentences
                      marked unverified, the premises in conflict, the
                      claims flagged below the stakes threshold?

Like every eval metric, these grade with TODAY's checks whatever the
session recorded: credence and verification are recomputed here under
CURRENT_BEHAVIOUR, never read back from the session.
"""

from __future__ import annotations

import json
import sqlite3

from parsec.config import CURRENT_BEHAVIOUR, RunConfig, behaviour_level
from parsec.evals.case import Expectations
from parsec.store.blobs import BlobStore
from parsec.verify.credence import CredenceReport, compute_credences, credence_settings
from parsec.verify.structural import verify_session

TIER_OF = {"premise": 1, "finding": 2, "claim": 4}
# Credences are compared after rounding to this many places: expected values
# are written to six, and float noise below that is not a difference.
PLACES = 6


def current_config(conn: sqlite3.Connection, session_id: str) -> RunConfig:
    """The session's own config (its reference time, source tiers and
    thresholds) under today's behaviour versions."""
    row = conn.execute(
        "SELECT config_json FROM sessions WHERE session_id=?", (session_id,)
    ).fetchone()
    stored = RunConfig.model_validate(json.loads(row["config_json"]))
    return stored.model_copy(update=CURRENT_BEHAVIOUR)


def rescore(conn: sqlite3.Connection, session_id: str) -> CredenceReport:
    """Credence over the stored graph under today's rules. Nothing is
    written back: a recorded graph must not move because it was measured."""
    settings = credence_settings(current_config(conn, session_id))
    return compute_credences(conn, session_id, **settings, persist=False)


def _nodes(conn: sqlite3.Connection, session_id: str, tier: int) -> list[tuple[str, dict]]:
    return [
        (row["node_id"], json.loads(row["payload_json"]))
        for row in conn.execute(
            "SELECT node_id, payload_json FROM nodes WHERE session_id=? AND tier=? "
            "ORDER BY node_id",
            (session_id, tier),
        )
    ]


def score_premise_separation(
    conn: sqlite3.Connection, session_id: str, expect: Expectations
) -> tuple[float | None, dict]:
    premises = _nodes(conn, session_id, 1)
    by_text: dict[str, set[str]] = {}
    for node_id, payload in premises:
        by_text.setdefault(payload["text"], set()).add(node_id)
    checks: list[bool] = []
    merged: list[list[str]] = []
    for first, second in expect.distinct_premises:
        # Two premises, never one: both texts recorded, as different nodes.
        # A merge leaves only the first text in the graph.
        apart = bool(by_text.get(first)) and bool(by_text.get(second)) and first != second
        checks.append(apart)
        if not apart:
            merged.append([first, second])
    if expect.premises is not None:
        checks.append(len(premises) == expect.premises)
    if not checks:
        return None, {}
    return sum(checks) / len(checks), {
        "premises_recorded": len(premises),
        "premises_expected": expect.premises,
        "premise_pairs_merged": merged,
    }


def score_credence_error(
    conn: sqlite3.Connection, session_id: str, expect: Expectations
) -> tuple[float | None, dict]:
    if not expect.credences:
        return None, {}
    report = rescore(conn, session_id)
    errors: list[float] = []
    off: list[dict] = []
    for item in expect.credences:
        matches = [
            node_id
            for node_id, payload in _nodes(conn, session_id, TIER_OF[item.kind])
            if payload["text"] == item.text
            and (item.kind != "premise" or payload.get("target_time") == item.target_time)
            and node_id in report.nodes
        ]
        if not matches:
            # Not in the graph at all: as wrong as a credence can be.
            errors.append(1.0)
            off.append({"kind": item.kind, "text": item.text, "expected": item.credence,
                        "actual": None})
            continue
        actual = [round(report.nodes[node_id].credence, PLACES) for node_id in matches]
        error = max(abs(value - item.credence) for value in actual)
        errors.append(round(error, PLACES))
        if error > 10**-PLACES:
            off.append({"kind": item.kind, "text": item.text, "expected": item.credence,
                        "actual": actual[0] if len(actual) == 1 else actual})
    return round(sum(errors) / len(errors), PLACES), {
        "credences_checked": len(errors),
        "credences_off": off,
    }


def score_verdicts(
    conn: sqlite3.Connection,
    blobs: BlobStore,
    session_id: str,
    expect: Expectations,
    status: str | None,
) -> tuple[float | None, dict]:
    """status is the run's status, or None when no run happened (the
    re-scoring tier): the status check is then not applicable."""
    wanted = expect.verdicts
    actual: dict[str, object] = {}
    if wanted.status is not None and status is not None:
        actual["status"] = status
    if wanted.violations is not None:
        report = verify_session(
            conn, blobs, session_id, sentence_check=True, derivations=2, recency=2,
            quantities=behaviour_level(CURRENT_BEHAVIOUR["quantities"]),
        )
        actual["violations"] = sorted({v.check for v in report.violations})
    if wanted.unverified is not None:
        actual["unverified"] = sorted(
            payload["text"] for _, payload in _nodes(conn, session_id, 4)
            if payload.get("unverified")
        )
    if wanted.conflicted is not None or wanted.flagged is not None:
        credence = rescore(conn, session_id)
        if wanted.conflicted is not None:
            actual["conflicted"] = sorted(
                payload["text"] for node_id, payload in _nodes(conn, session_id, 1)
                if node_id in credence.nodes and credence.nodes[node_id].conflicted
            )
        if wanted.flagged is not None:
            texts = dict(_nodes(conn, session_id, 4))
            actual["flagged"] = sorted(texts[n]["text"] for n in credence.flagged_claims)
    if not actual:
        return None, {}
    expected = {
        key: sorted(value) if isinstance(value, list) else value
        for key, value in wanted.model_dump(exclude_none=True).items()
        if key in actual
    }
    wrong = {
        key: {"expected": expected[key], "actual": actual[key]}
        for key in actual
        if actual[key] != expected[key]
    }
    return (len(actual) - len(wrong)) / len(actual), {
        "verdicts_checked": len(actual),
        "verdicts_wrong": wrong,
    }
