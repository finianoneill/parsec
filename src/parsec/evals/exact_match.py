"""Exact-match scoring of a short answer against a gold answer.

A port of the GAIA benchmark's published scorer (`question_scorer` in
scorer.py of the gaia-benchmark leaderboard), so a parsec `exact_match`
means what a GAIA score means. The gold answer picks the comparison:

  number  the gold parses as a float: the answer, with "$", "%" and ","
          removed, must parse to the same float
  list    the gold contains "," or ";": both are split on those, must have
          the same length, and are compared element by element — as
          numbers where the gold element is one, otherwise as strings
          with whitespace removed and case folded (punctuation KEPT)
  string  otherwise: whitespace and punctuation removed, case folded

Kept as upstream has them, quirks included, because the point is the same
verdict on the same pair:
  - an answer that does not parse as a number scores as infinity, so it
    equals a gold of "inf" and nothing else;
  - `float()` decides what a number is, so "1e3", "nan" and " 17 " are
    numbers (and a gold of "nan" can never be matched);
  - punctuation means ASCII `string.punctuation`; a curly quote survives.
Upstream prints its branch and warns on a list-length mismatch; this does
neither.
"""

from __future__ import annotations

import re
import string

_PUNCTUATION = str.maketrans("", "", string.punctuation)


def _is_float(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def normalize_number(text: str) -> float:
    for char in ("$", "%", ","):
        text = text.replace(char, "")
    try:
        return float(text)
    except ValueError:
        return float("inf")


def normalize_string(text: str, remove_punctuation: bool = True) -> str:
    # All whitespace goes: "sea gull" is "seagull".
    folded = re.sub(r"\s", "", text).lower()
    return folded.translate(_PUNCTUATION) if remove_punctuation else folded


def split_list(text: str) -> list[str]:
    return re.split(r"[,;]", text)


def exact_match(answer: str | None, expected: str) -> bool:
    """True when `answer` is the gold `expected` under GAIA's rules. No
    answer is the string "None", as upstream has it."""
    if answer is None:
        answer = "None"
    if _is_float(expected):
        return normalize_number(answer) == float(expected)
    if "," in expected or ";" in expected:
        gold, given = split_list(expected), split_list(answer)
        if len(gold) != len(given):
            return False
        return all(
            normalize_number(have) == float(want)
            if _is_float(want)
            else normalize_string(have, False) == normalize_string(want, False)
            for have, want in zip(given, gold, strict=True)
        )
    return normalize_string(answer) == normalize_string(expected)
