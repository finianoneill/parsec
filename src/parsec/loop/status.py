"""What a finished run's status means, and why a run fell short of `done`.

`done` used to mean "every sentence of the report passed its checks and
research was not cut short by a budget". A run whose subagents all ran out
of turns met both conditions and reported `done` with nothing answered.
From run_status 1, `done` also requires every PLANNED subquestion to have
ended `answered`.

Planned means the subquestions the brief set out to answer. Two kinds of
coverage row are the harness's own follow-ups and do not count:

  sq-gap-N  a gap-fill subagent sent to corroborate or refute one weak
            premise. Finding nothing is an honest outcome, and it is
            already reflected in that premise's credence.
  sq-cov-N  a retry of a planned subquestion. When the retry answers it,
            the planned row itself is marked answered; when it does not,
            the planned row is still unanswered and that row counts.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from typing import Any, Protocol

FOLLOW_UP_PREFIXES = ("sq-gap-", "sq-cov-")


class CoverageRow(Protocol):
    """A coverage-ledger row, read by column name: sq_id, status, reason.
    Both a sqlite3.Row and a plain dict are one."""

    def __getitem__(self, key: str, /) -> Any: ...

# Coverage reasons are sentences written for the ledger. The run footer has
# room for a few words, so each known cause gets a short name. Order
# matters: "turn cap" and "turn budget" are different limits.
_CAUSES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"subagent turn cap"), "turn cap"),
    (re.compile(r"turn budget"), "turn budget"),
    (re.compile(r"wall-clock"), "wall clock"),
    (re.compile(r"USD budget|token budget|allowance|budget exhausted"), "budget"),
    (re.compile(r"cost gate"), "declined at cost gate"),
    (re.compile(r"primary source unreadable"), "primary source unreadable"),
    (re.compile(r"model call failed|subagent failed"), "subagent failed"),
    (re.compile(r"without calling submit_report|no report submitted"), "no report"),
)


def is_planned(sq_id: str) -> bool:
    return not sq_id.startswith(FOLLOW_UP_PREFIXES)


def unanswered_subquestions[R: CoverageRow](rows: Iterable[R]) -> list[R]:
    """The planned coverage rows that did not end `answered`, in the order
    given."""
    return [row for row in rows if is_planned(row["sq_id"]) and row["status"] != "answered"]


def _cause(row: CoverageRow) -> str:
    reason = row["reason"] or ""
    for pattern, name in _CAUSES:
        if pattern.search(reason):
            return name
    # The subagent's own verdict: it submitted a report saying so.
    return f"reported {row['status']}"


def shortfall(rows: Iterable[CoverageRow]) -> str | None:
    """The most common cause among the unanswered planned subquestions, in
    a few words ("turn cap"), or None when every one was answered. Ties go
    to the cause met first."""
    causes = Counter(_cause(row) for row in unanswered_subquestions(rows))
    return causes.most_common(1)[0][0] if causes else None
