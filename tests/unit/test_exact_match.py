"""The exact-match scorer is a port of GAIA's published `question_scorer`.
These cases were worked through the upstream source: same pair, same
verdict, quirks included."""

from __future__ import annotations

import pytest

from parsec.evals.exact_match import exact_match


@pytest.mark.parametrize(
    ("answer", "expected", "verdict"),
    [
        # number: the gold parses as a float; "$", "%" and "," are removed from the answer
        ("17", "17", True),
        ("17.0", "17", True),
        ("17,000", "17000", True),
        ("$1,234.50", "1234.5", True),
        ("42%", "42", True),
        ("18", "17", False),
        ("17 thousand hours", "17", False),   # not a number: scores as infinity
        ("seventeen", "17", False),
        (None, "17", False),
        # string: whitespace and punctuation removed, case folded
        ("Eliud Kipchoge", "eliud kipchoge", True),
        ("sea gull", "Seagull", True),
        ("St. Petersburg", "St Petersburg", True),
        ("Kipchoge", "Eliud Kipchoge", False),
        (None, "none", True),                  # upstream turns no answer into "None"
        # list: the gold has "," or ";"; elements compared in order
        ("a, b, c", "a,b,c", True),
        ("A; B", "a, b", True),
        ("b, a", "a, b", False),               # order counts
        ("a, b", "a, b, c", False),            # so does length
        ("1, 2.0, 3", "1, 2, 3", True),        # numeric elements as numbers
        ("$5, 10%", "5, 10", True),
        ("a, b.", "a, b", False),              # list elements keep their punctuation
        ("Kipchoge, Eliud", "Eliud Kipchoge", False),  # the gold is a string, not a list
    ],
)
def test_verdicts_match_the_upstream_scorer(answer, expected, verdict):
    assert exact_match(answer, expected) is verdict


def test_upstream_quirks_are_kept():
    # an unparseable answer is infinity, and so is a gold of "inf"
    assert exact_match("no idea", "inf") is True
    # float() decides what a number is
    assert exact_match("1000", "1e3") is True
    assert exact_match("nan", "nan") is False
    # punctuation is ASCII only: a curly apostrophe survives
    assert exact_match("O’Neill", "O'Neill") is False
