"""Signed decimal quantities for premise comparison, with original text offsets."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from itertools import pairwise

from parsec.ids import SPAN_ID_RE

# SIGNED_NUMBER_RE and the two masks below are shared with the frozen WS0
# sentence checker. Do not change them.
# A minus following a word, digit, dot or closing bracket is a hyphen or
# range separator ("COVID-19", "10-20"), not part of a negative number.
_SIGNED_NUMBER = (
    r"(?<![\w.])(?:(?<![\w.)\]])([-\u2212])(?=\d))?"
    r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
)
SIGNED_NUMBER_RE = re.compile(_SIGNED_NUMBER + r"(?!\w)")
# Quantity intake lets a unit follow a number ("$3.9B", "2.5kg"). The WS0
# ending above makes the regex backtrack to the integer part of "3.9B" and
# drop the fractional digits. This ending blocks that backtracking.
_QUANTITY_RE = re.compile(_SIGNED_NUMBER + r"(?![\d_]|\.\d)")
LEADING_MARKUP_RE = re.compile(r"^\s*(?:#{1,6}\s+|[-*+]\s+|\d{1,3}[.)]\s+)+")
SUBQUESTION_ID_RE = re.compile(r"\bsq-(?:gap-|cov-)?\d+\b")
_RANGE_DASHES = {"-", "–", "—", "−"}


@dataclass(frozen=True)
class Quantity:
    raw: str
    start: int
    end: int
    value: Decimal
    is_range_bound: bool


def _blank(match: re.Match[str]) -> str:
    """Mask an address or list marker without shifting the remaining offsets."""
    return " " * len(match[0])


def parse_quantities(text: str) -> list[Quantity]:
    """Parse asserted numbers in order. Offsets are half-open character indices."""
    masked = "".join(LEADING_MARKUP_RE.sub(_blank, line) for line in text.splitlines(True))
    masked = SUBQUESTION_ID_RE.sub(_blank, SPAN_ID_RE.sub(_blank, masked))
    matches = list(_QUANTITY_RE.finditer(masked))
    bounds: set[int] = set()
    for i, (left, right) in enumerate(pairwise(matches)):
        if text[left.end():right.start()].strip() in _RANGE_DASHES:
            bounds.update((i, i + 1))
    return [
        Quantity(
            raw=m[0], start=m.start(), end=m.end(),
            value=Decimal(m[0].replace(",", "").replace("−", "-")),
            is_range_bound=i in bounds,
        )
        for i, m in enumerate(matches)
    ]


def _canonical(value: Decimal) -> str:
    # Decimal.normalize() rounds to the active context's precision. A long
    # figure must retain every significant digit, even past that precision.
    if not value:
        return "0"
    plain = format(value, "f")
    return plain.rstrip("0").rstrip(".") if "." in plain else plain


def canonical_values(text: str) -> set[str]:
    return {_canonical(q.value) for q in parse_quantities(text)}
