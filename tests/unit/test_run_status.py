"""Which coverage rows decide `done`, and how the footer names a shortfall."""

from __future__ import annotations

import pytest

from parsec.loop.status import is_planned, shortfall, unanswered_subquestions


def row(sq_id: str, status: str, reason: str | None = None) -> dict:
    return {"sq_id": sq_id, "status": status, "reason": reason}


def test_only_planned_subquestions_count():
    assert is_planned("sq-1") and is_planned("sq-12")
    assert not is_planned("sq-gap-1") and not is_planned("sq-cov-2")


@pytest.mark.parametrize("status", ["partial", "blocked", "dropped", "open"])
def test_any_status_but_answered_is_unanswered(status):
    rows = [row("sq-1", "answered"), row("sq-2", status, "why")]
    assert [r["sq_id"] for r in unanswered_subquestions(rows)] == ["sq-2"]


def test_follow_up_rows_never_make_a_run_unanswered():
    """A gap-fill that found no corroboration, and a retry that failed after
    another retry recovered the row, leave the planned rows answered."""
    rows = [
        row("sq-1", "answered", "recovered by sq-cov-2"),
        row("sq-cov-1", "partial", "subagent turn cap (4) reached before submit_report"),
        row("sq-cov-2", "answered"),
        row("sq-gap-1", "blocked", "no corroborating source found"),
    ]
    assert unanswered_subquestions(rows) == []
    assert shortfall(rows) is None


def test_a_failed_retry_leaves_its_planned_row_unanswered():
    rows = [row("sq-1", "partial", "primary source unreadable: https://x"), row("sq-cov-1", "partial")]
    assert [r["sq_id"] for r in unanswered_subquestions(rows)] == ["sq-1"]


@pytest.mark.parametrize(
    ("status", "reason", "cause"),
    [
        ("partial", "subagent turn cap (10) reached before submit_report", "turn cap"),
        ("blocked", "turn budget (40) exhausted before dispatch", "turn budget"),
        ("blocked", "USD budget ($0.50) exhausted before dispatch", "budget"),
        ("partial", "token budget (200000) exhausted before submit_report", "budget"),
        ("partial", "wave USD allowance exhausted before submit_report", "budget"),
        ("blocked", "wall-clock budget (300s) exhausted before dispatch", "wall clock"),
        ("blocked", "wall-clock reserve for the writer reached (20% of 300s held back) before dispatch",
         "wall clock"),
        ("blocked", "declined at cost gate before dispatch", "declined at cost gate"),
        ("partial", "primary source unreadable: https://example.gov/a.pdf", "primary source unreadable"),
        ("partial", "model call failed: overloaded", "subagent failed"),
        ("partial", "subagent ended without calling submit_report", "no report"),
        ("partial", None, "reported partial"),
        ("blocked", "no search results for the query", "reported blocked"),
    ],
)
def test_each_recorded_reason_has_a_short_name(status, reason, cause):
    assert shortfall([row("sq-1", status, reason)]) == cause


def test_the_commonest_cause_is_named_and_ties_go_to_the_first():
    cap = "subagent turn cap (10) reached before submit_report"
    rows = [row("sq-1", "blocked", "no sources"), row("sq-2", "partial", cap), row("sq-3", "partial", cap)]
    assert shortfall(rows) == "turn cap"
    assert shortfall(rows[:2]) == "reported blocked"
