"""Signed quantities at the boundary between evidence and a premise."""

from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from parsec.verify.containment import (
    canonical_number,
    check_containment,
    check_premise_verbatim,
    check_sentence,
    number_set,
)
from parsec.verify.propositions import dup_tokens, near_duplicate
from parsec.verify.quantities import canonical_values, parse_quantities


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("-5, 5, −5", {"-5", "5"}),
        ("3,260.5 and 3,260.9", {"3260.5", "3260.9"}),
        ("12,400 and 12400.00", {"12400"}),
        ("-0.00, 0 and −0", {"0"}),
        ("COVID-19", {"19"}),
        ("- 12 and -7", {"12", "-7"}),
        ("1. A 12.5% share\n  2) A -1.5% change", {"12.5", "-1.5"}),
        ("doc:0123456789ab#140-312 [sq-2] sq-gap-3 sq-cov-4", set()),
        ("## 1. Finding from sq-2, net −1,000,000.250", {"-1000000.25"}),
        ("$3.9B, 1.5x, 2.5kg, -12.5M and 10am", {"3.9", "1.5", "2.5", "-12.5", "10"}),
        ("v2.0, 1.5.2 and x_3", set()),
    ],
)
def test_asserted_values(text, expected):
    assert canonical_values(text) == expected


def test_unit_suffix_keeps_fractional_digits():
    assert check_containment("Revenue is $3.9B", ["Revenue is $3.5B"], level=1)
    assert not check_containment("Revenue is $3.9B", ["Revenue was 3.9B"], level=1)
    # Legacy extraction reads both figures as 3; replay keeps that.
    assert not check_containment("Revenue is $3.9B", ["Revenue is $3.5B"], level=0)
    # The frozen WS0 sentence checker keeps its own extraction.
    assert check_sentence("Revenue is $3.9B", ["Revenue is $3.5B"]) == []


@pytest.mark.parametrize("dash", ["-", "–", "—", "−", " - "])
def test_range_offsets_and_values(dash):
    text = f"1. Café sq-5 doc:0123456789ab#140-312\r\n2. Range 10{dash}20, change −3,260.50."
    quantities = parse_quantities(text)
    assert [q.raw for q in quantities] == ["10", "20", "−3,260.50"]
    assert [q.value for q in quantities] == [10, 20, Decimal("-3260.50")]
    assert [q.is_range_bound for q in quantities] == [True, True, False]
    assert all(text[q.start:q.end] == q.raw for q in quantities)


def test_negative_bounds_keep_their_signs():
    low, high = parse_quantities("−10–-5")
    assert low.is_range_bound and high.is_range_bound
    assert (low.value, high.value) == (-10, -5)


def test_values_do_not_round_to_the_decimal_context():
    digits = "123456789012345678901234567890"
    assert canonical_values(f"{digits}.1 and {digits}.2") == {digits + ".1", digits + ".2"}


@pytest.mark.parametrize(("claim", "source"), [("-5", "5"), ("5", "−5"), ("3,260.9", "3,260.5")])
def test_sentence_and_premise_checks_agree_on_mismatches(claim, source):
    assert check_sentence(claim, [source])
    assert check_premise_verbatim(claim, [source], level=1)
    assert check_containment(claim, [source], level=1)
    assert not check_containment(claim, [source], level=0)


def test_legacy_rejections_preserve_order_and_repetitions():
    problems = check_containment("9, 4 and 9", ["1"])
    assert [p.split("'")[1] for p in problems] == ["9", "4", "9"]


def _same(a, b, level):
    entry = {"text": b, "tokens": dup_tokens(b), "numbers": number_set(b, 1)}
    return near_duplicate(a, dup_tokens(a), entry, level=level, quantities_level=1)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_duplicate_check_respects_signs_and_fractional_parts(level):
    assert not _same("Result -5", "Result 5", level)
    assert not _same("Result 3,260.5", "Result 3,260.9", level)
    assert _same("Result -5", "Result −5", level)
    assert not _same("Moved from -5 to 5", "Moved from 5 to -5", level)


figures = st.decimals(min_value=-(10**15), max_value=10**15, places=5)


@given(figures)
def test_canonicalisation_is_idempotent(value):
    token = format(value, ",f").replace("-", "−")
    canonical = canonical_number(token)
    assert canonical_values(token) == canonical_values(canonical) == {canonical}
    assert Decimal(canonical) == value


@given(figures, figures, st.integers(min_value=1, max_value=3))
def test_comparison_is_symmetric(left, right, level):
    a, b = f"Change {left:,f}", f"Change {right:,f}"
    assert _same(a, b, level) == _same(b, a, level) == (left == right)
