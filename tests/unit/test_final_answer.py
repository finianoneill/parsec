"""The checks behind a short answer's FINAL ANSWER line (loop.final_answer),
and how the citation check segments and judges that line."""

from __future__ import annotations

import pytest

from parsec.loop import final_answer as short
from parsec.loop.citations import final_answer_of, segment_answer

RECORD = "Eliud Kipchoge set the marathon world record of 2:01:09 in Berlin."


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("FINAL ANSWER: 17", "17"),
        ("final answer:   Eliud Kipchoge  ", "Eliud Kipchoge"),
        ("FINAL ANSWER: 17.", "17"),            # a sentence habit, not part of the value
        ("FINAL ANSWER: 3.5", "3.5"),
        ("FINAL ANSWER: Washington, D.C.", "Washington, D.C."),
        ("FINAL ANSWER:", ""),
    ],
)
def test_the_value_is_what_follows_the_prefix(text, value):
    assert short.value_of(text) == value


def test_a_number_is_checked_by_value():
    assert short.check_value("356400", ["The Moon's minimum perigee is 356,400 km."]) == []
    problems = short.check_value("18", ["It would take about 17 thousand hours."])
    assert len(problems) == 1 and "'18'" in problems[0]


def test_every_word_of_a_name_must_be_in_the_cited_evidence():
    assert short.check_value("Eliud Kipchoge", [RECORD]) == []
    # order, case and punctuation do not count
    assert short.check_value("KIPCHOGE, Eliud", [RECORD]) == []
    # a shared first name is not a match: containment is all words, not most
    problems = short.check_value("Eliud Kiptum", [RECORD])
    assert len(problems) == 1 and "'kiptum' does not appear" in problems[0]


def test_words_may_come_from_any_of_the_cited_texts():
    assert short.check_value("Berlin, Germany", [RECORD, "Berlin is the capital of Germany."]) == []
    assert short.uncontained_words("Berlin, Germany", [RECORD]) == ["germany"]


def test_a_unit_beside_a_number_is_a_word_like_any_other():
    assert short.check_value("17 hours", ["It would take about 17 thousand hours."]) == []
    assert short.check_value("17 days", ["It would take about 17 thousand hours."]) != []


def test_an_empty_value_is_a_problem():
    assert short.check_value("", [RECORD]) == ["the line gives no value"]


@pytest.mark.parametrize("value", ["yes", "No", "YES."])
def test_yes_and_no_are_cited_only(value):
    """No evidence text contains them, so there is nothing to match."""
    assert short.check_value(value, [RECORD]) == []
    assert short.support_of(value) == short.CITED_ONLY


def test_anything_else_is_verified_or_nothing():
    assert short.support_of("17") == short.VERIFIED
    assert short.support_of("yes, in Berlin") == short.VERIFIED  # not a bare yes: words are checked
    assert short.check_value("yes, in Paris", [RECORD]) != []


def test_only_the_last_line_is_a_final_answer_line_and_it_is_one_segment():
    answer = (
        "He ran it in that city. [premise:aaaaaaaaaaaaaaaa]\n"
        "FINAL ANSWER: St. Petersburg [premise:aaaaaaaaaaaaaaaa]\n"
    )
    plain = segment_answer(answer)
    assert not any(seg.final_answer for seg in plain)  # off unless asked for
    segments = segment_answer(answer, final_answer_line=True)
    assert [seg.final_answer for seg in segments] == [False, True]
    last = segments[-1]
    assert last.text == "FINAL ANSWER: St. Petersburg" and last.refs == ["premise:aaaaaaaaaaaaaaaa"]
    assert not last.narrative
    # as prose, the same line is cut in two at the abbreviation
    assert len(segment_answer("FINAL ANSWER: St. Petersburg [premise:aaaaaaaaaaaaaaaa]")) == 2

    not_last = segment_answer(
        "FINAL ANSWER: 17 [premise:aaaaaaaaaaaaaaaa]\nMore prose. [narrative]",
        final_answer_line=True,
    )
    assert not any(seg.final_answer for seg in not_last)


def test_an_abstention_is_a_final_answer_line_with_no_value_to_return():
    from parsec.loop.citations import CitationCheck

    segments = segment_answer("FINAL ANSWER: unknown [narrative]", final_answer_line=True)
    assert segments[0].final_answer and segments[0].narrative
    assert short.is_abstention(short.value_of(segments[0].text))
    assert final_answer_of(CitationCheck(segments=segments)) is None


def test_unknown_is_never_a_value_even_when_a_cited_premise_contains_the_word():
    """A premise saying "The author is unknown." would let the word pass
    containment. It is still the writer declining, not a verified answer."""
    from parsec.loop.citations import CitationCheck

    segments = segment_answer(
        "FINAL ANSWER: unknown [premise:aaaaaaaaaaaaaaaa]", final_answer_line=True
    )
    assert segments[0].final_answer and segments[0].refs
    assert final_answer_of(CitationCheck(segments=segments)) is None
