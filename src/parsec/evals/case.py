"""Eval cases: a frozen corpus + a query + gold expectations (§11 M5).

A case is a self-contained directory:

    <case_dir>/
      case.json      — case_id, query, must_find list, optional budgets,
                       optional expected_answer (a short-answer case)
      queries.json   — search fixtures for the stubbed search provider
      pages/         — harness tier only: the raw pages of the case's fake
                       web, and manifest.json mapping each URL to its file
      script.json    — harness tier only: what the scripted model says, per
                       phase (parsec.evals.scripted)
      data/
        parsec.db    — recorded corpus: documents, cache index, spans
        blobs/       — content-addressed raw bytes + extracted text
      corpus/        — the same corpus as text (JSONL tables + blobs), the
                       form a case is committed in: `data/` is binary and
                       gitignored. `parsec eval export-case` writes it,
                       `import-case` rebuilds `data/` from it, and a case
                       with only `corpus/` runs as-is.

Eval runs never touch the case in place: the corpus is copied to a scratch
directory (SQLite's file-copy forkability, §8) and executed in replay cache
mode, so a case is a permanently frozen, replayable world.

must_find entries are matched against the run's non-narrative claim texts,
case-insensitive substring by default; prefix an entry with "re:" for a
regex.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CASE_FILE = "case.json"
FIXTURES_FILE = "queries.json"
DATA_DIR = "data"
CORPUS_DIR = "corpus"
PAGES_DIR = "pages"
PAGES_MANIFEST = "manifest.json"
SCRIPT_FILE = "script.json"

# How a case can be run (see parsec.evals.harness):
#   harness  keyless and deterministic: a scripted model over the case's own
#            pages (A1), and re-scoring of its recorded graph (A2)
#   live     a real model over the frozen corpus (tier B)
Tier = Literal["harness", "live"]


class Nugget(BaseModel):
    """One binary gold rubric item (TREC-style nugget). `patterns` is the
    mechanical matcher tier: substrings or "re:" regexes matched against the
    run's claim texts. `contradiction_patterns` catch a report asserting the
    OPPOSITE of the gold key point (matched claims count as contradicted,
    which is worse than missing)."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)  # the key point, human-legible
    weight: Literal["vital", "okay"] = "vital"
    patterns: list[str] = Field(min_length=1)
    contradiction_patterns: list[str] = Field(default_factory=list)


class ExpectedCredence(BaseModel):
    """The credence one node must score, exactly. The node is named by its
    text: ids are content-derived, so the text is the stable handle."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["premise", "finding", "claim"]
    text: str = Field(min_length=1)
    credence: float = Field(ge=0.0, le=1.0)
    # premise only: the time frame it is evidence for, as stored ("2019-01-01/
    # 2019-12-31"); None is "now". The same sentence recorded under two
    # subquestions with different time frames is two premises.
    target_time: str | None = None


class ExpectedVerdicts(BaseModel):
    """What the harness must conclude about the run. Each field that is set
    is one check, and a list is compared as a whole set: a verdict that
    appears unasked-for is as wrong as one that is missing."""

    model_config = ConfigDict(extra="forbid")

    status: str | None = None             # the run's status (ingestion tier only)
    violations: list[str] | None = None   # `parsec verify` check names that fire
    unverified: list[str] | None = None   # report sentences marked [unverified]
    conflicted: list[str] | None = None   # premise texts in a declared conflict
    flagged: list[str] | None = None      # claim texts below the stakes threshold


class Expectations(BaseModel):
    """A case's exact gold for the mechanical harness metrics."""

    model_config = ConfigDict(extra="forbid")

    # premise_separation: how many premises intake must end up with, and
    # pairs of premise texts that must be two premises, never one.
    premises: int | None = Field(default=None, ge=0)
    distinct_premises: list[tuple[str, str]] = Field(default_factory=list)
    # credence_error
    credences: list[ExpectedCredence] = Field(default_factory=list)
    # verdict_match
    verdicts: ExpectedVerdicts = Field(default_factory=ExpectedVerdicts)


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    # Strict legacy tier (kept): plain substring/"re:" matchers.
    must_find: list[str] = Field(default_factory=list)
    # Nugget tier: weighted binary rubric items with contradiction checks.
    nuggets: list[Nugget] = Field(default_factory=list)
    # Hard-negative bookkeeping: URLs verified to support the gold answer vs.
    # deliberately-planted distractors. Drives trajectory metrics.
    gold_docs: list[str] = Field(default_factory=list)
    distractor_docs: list[str] = Field(default_factory=list)
    max_turns: int = 20
    # Gap-fill rounds during eval runs; default 0 so a case's expected call
    # sequence stays fixed. Raise per case to eval the gap-fill loop itself.
    max_gap_rounds: int = 0
    # The reference time for "now" in this case's runs (ISO date or
    # timestamp). A frozen corpus needs a frozen "now": without one, each run
    # measures evidence age against the day it happens to execute, and the
    # same case scores differently next month.
    as_of: str | None = None
    # The gold short answer. A case that has one runs with answer_format
    # "short" and is scored by `exact_match` (GAIA's rules, evals.exact_match).
    expected_answer: str | None = None
    # Which tiers the case can run in. A case made from a recorded session
    # (`eval make-case`) has a corpus and nothing to script a model with.
    tiers: list[Tier] = Field(default=["live"], min_length=1)
    # Exact gold for premise_separation, credence_error and verdict_match.
    expect: Expectations | None = None
    # Truth labels for report claims, by claim text: true or false, set
    # independently of the nugget patterns (a substring can match a negated
    # sentence). The label source for held-out calibration.
    claim_labels: dict[str, bool] = Field(default_factory=dict)
    # Calibration hygiene: a held-out case, and every case sharing its
    # source_family, is never used to fit a threshold or a penalty.
    holdout: bool = False
    source_family: str = ""
    notes: str = ""


def load_case(case_dir: Path) -> EvalCase:
    return EvalCase.model_validate_json((case_dir / CASE_FILE).read_text(encoding="utf-8"))


def save_case(case_dir: Path, case: EvalCase) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / CASE_FILE).write_text(
        json.dumps(case.model_dump(), indent=2) + "\n", encoding="utf-8"
    )


def discover_cases(root: Path) -> list[Path]:
    """Every direct or nested subdirectory containing a case.json, sorted."""
    return sorted(p.parent for p in root.rglob(CASE_FILE))


def copy_corpus(case_dir: Path, workdir: Path) -> Path:
    """Fork the frozen corpus into a scratch data dir: by file copy when the
    case has a built `data/`, else by importing its committed text corpus."""
    dest = workdir / DATA_DIR
    # A data/ with no database is a leftover (a failed import, a bare blob
    # dir), not a built corpus: fall through to the committed text form.
    if (case_dir / DATA_DIR / "parsec.db").is_file():
        shutil.copytree(case_dir / DATA_DIR, dest)
    elif (case_dir / CORPUS_DIR).is_dir():
        from parsec.store.portable import import_corpus

        import_corpus(case_dir / CORPUS_DIR, dest)
    else:
        raise FileNotFoundError(f"case {case_dir} has neither {DATA_DIR}/ nor {CORPUS_DIR}/")
    return dest


def make_case_from_session(
    source_data_dir: Path,
    fixtures_path: Path,
    case_dir: Path,
    case_id: str,
    query: str,
    must_find: list[str] | None = None,
    *,
    session_id: str | None = None,
    include_parents: bool = False,
) -> EvalCase:
    """Snapshot one recorded session and its referenced records/blobs into a
    new frozen case (`corpus/` text format, never copying unrelated sessions)."""
    from parsec.store.portable import export_session_corpus, list_session_ids

    if (case_dir / CASE_FILE).exists():
        raise FileExistsError(f"case already exists: {case_dir}")
    if (case_dir / DATA_DIR / "parsec.db").exists():
        # copy_corpus prefers a built data/ over corpus/, so an eval would
        # run against that database instead of the scoped session.
        raise FileExistsError(
            f"{case_dir / DATA_DIR} already holds a database; it would override "
            f"the scoped {CORPUS_DIR}/ — choose an empty destination"
        )

    if session_id is None:
        sessions = list_session_ids(source_data_dir)
        if len(sessions) != 1:
            raise ValueError(
                f"session_id is required when {source_data_dir} holds {len(sessions)} sessions"
            )
        target_session = sessions[0]
    else:
        target_session = session_id

    created_dir = not case_dir.exists()
    case_dir.mkdir(parents=True, exist_ok=True)
    # Paths this attempt may create; on failure only those are removed, so a
    # retry into an existing destination is not blocked by a half-made case.
    preexisting = {
        path: path.exists()
        for path in (case_dir / CORPUS_DIR, case_dir / FIXTURES_FILE, case_dir / CASE_FILE)
    }
    try:
        export_session_corpus(
            source_data_dir,
            [target_session],
            case_dir / CORPUS_DIR,
            include_parents=include_parents,
        )
        shutil.copy(fixtures_path, case_dir / FIXTURES_FILE)
        case = EvalCase(case_id=case_id, query=query, must_find=must_find or [])
        save_case(case_dir, case)
    except BaseException:
        if created_dir:
            shutil.rmtree(case_dir, ignore_errors=True)
        else:
            for path, existed in preexisting.items():
                if existed or not path.exists():
                    continue
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)
        raise
    return case
