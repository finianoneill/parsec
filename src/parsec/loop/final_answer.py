"""Short answers (G12): one value, held to the same evidence as a sentence.

A report answers a question in prose. Some questions want a value — a
number, a name, a date — and a benchmark that scores by exact match can do
nothing with prose. With `answer_format: short` the writer ends its report
with one last line:

    FINAL ANSWER: 17 [finding:ab12cd34ef56ab78]

and the harness returns the value on its own (`RunResult.final_answer`),
but only when the line stands up:

  - it cites at least one premise or finding recorded this session;
  - every number in the value appears, by value, in what it cites — the
    sentence check, unchanged;
  - every word in the value appears in what it cites. All of them, not
    most: an overlap threshold would accept "Eliud Kiptum" on evidence
    about Eliud Kipchoge. Order and punctuation do not count, so "Kipchoge,
    Eliud" stands on "Eliud Kipchoge".

"yes" and "no" are the exception: no evidence text contains them. They are
accepted on a valid citation alone and reported as `cited-only`, so a
reader can tell a checked value from one that is merely attributed.

A line that fails goes back to the writer with the rest of the citation
problems. If it still fails there is no final answer and the run is
`partial`. The harness never guesses one.

The writer can also decline: `FINAL ANSWER: unknown [narrative]`. That is
not a failure — nothing is sent back and nothing is marked — but it is not
an answer either, so the run is `partial`. "unknown" is reserved for this:
it is never returned as a value, even on a line that cites a premise
containing the word.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from parsec.verify.containment import check_sentence

PREFIX = "FINAL ANSWER:"
_LINE_RE = re.compile(r"^\s*FINAL ANSWER:", re.IGNORECASE)
_PREFIX_RE = re.compile(r"^\s*FINAL ANSWER:\s*", re.IGNORECASE)
_WORD_RE = re.compile(r"\w+")

# How a returned value was checked.
Support = Literal["verified", "cited-only"]
VERIFIED: Support = "verified"      # its numbers and words are all in the cited evidence
CITED_ONLY: Support = "cited-only"  # yes / no: carries a valid citation, nothing more to match

# Values no evidence text can contain.
_CITED_ONLY_VALUES = frozenset({"yes", "no"})
# What the writer puts when the evidence does not establish an answer.
ABSTAIN = "unknown"

MISSING = (
    f"the answer must end with a line of the form '{PREFIX} <value> [finding:<id>]' "
    f"(or '{PREFIX} {ABSTAIN} [narrative]' if the evidence does not establish one)"
)


@dataclass(frozen=True)
class FinalAnswer:
    value: str
    support: Support


def is_final_answer_line(line: str) -> bool:
    return bool(_LINE_RE.match(line))


def value_of(text: str) -> str:
    """The value on a FINAL ANSWER line whose citation tags are already
    removed: everything after the prefix, without a trailing full stop."""
    value = _PREFIX_RE.sub("", text, count=1).strip()
    # "17." is a sentence habit; "U.S." and "3.5" are not touched by this.
    if value.endswith(".") and not re.search(r"\b\w\.\w\.$", value):
        value = value[:-1].rstrip()
    return value


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _words(text: str) -> list[str]:
    """Word tokens, case and width folded. Numbers are left to the sentence
    check, which compares them by value."""
    return [w for w in _WORD_RE.findall(_fold(text)) if not w.isdigit()]


def is_cited_only(value: str) -> bool:
    return _fold(value).strip(" .!") in _CITED_ONLY_VALUES


def is_abstention(value: str) -> bool:
    return _fold(value).strip(" .!") == ABSTAIN


def support_of(value: str) -> Support:
    return CITED_ONLY if is_cited_only(value) else VERIFIED


def uncontained_words(value: str, cited_texts: list[str]) -> list[str]:
    """Words of `value` (as folded) that appear in none of the cited texts."""
    available = {w for text in cited_texts for w in _words(text)}
    missing: list[str] = []
    for word in _words(value):
        if word not in available and word not in missing:
            missing.append(word)
    return missing


def check_value(value: str, cited_texts: list[str]) -> list[str]:
    """Problems with a final-answer value against the texts of what its line
    cites (empty = it stands). The caller has already established that the
    line cites something recorded."""
    if not value:
        return ["the line gives no value"]
    if is_cited_only(value):
        return []
    problems = check_sentence(value, cited_texts)
    missing = uncontained_words(value, cited_texts)
    if missing:
        problems.append(
            f"{', '.join(repr(w) for w in missing)} "
            f"{'does' if len(missing) == 1 else 'do'} not appear in the cited evidence "
            "(give the value in the evidence's own words)"
        )
    return problems
