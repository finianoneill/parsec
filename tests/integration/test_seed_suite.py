"""The committed seed suite (evals/cases/) and the keyless harness tier.

What is pinned here:
  - the suite runs from a checkout with no model adapter and no network;
  - every case scores exactly what it expects, bar the shortfalls named in
    KNOWN_SHORTFALLS, which are real gaps the suite exists to measure;
  - the generated files are what evals/build_cases.py generates, and each
    recorded corpus is in canonical export form;
  - the ingestion tier notices the bug class it is there for.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest
from rich.text import Text

import parsec.cli as cli
import parsec.config as config_module
from parsec.config import RealClock
from parsec.evals.case import CORPUS_DIR, discover_cases, load_case
from parsec.evals.harness import run_harness_cases
from parsec.store.portable import export_corpus, import_corpus

REPO = Path(__file__).resolve().parents[2]
CASES = REPO / "evals" / "cases"
CASE_DIRS = discover_cases(CASES)
CASE_IDS = [d.name for d in CASE_DIRS]

# Where the harness is known to fall short of a case's gold, per result and
# metric. A value that gets BETTER must be removed from here: the test fails
# on any difference, in either direction.
KNOWN_SHORTFALLS: dict[str, dict[str, float]] = {
    # G6: a blog retelling of a wire story in different words is not
    # clustered with it, so it is counted as a second independent source
    # (0.76 where one story is worth 0.60). The flag check fails with it.
    "syn-natural-derivative@a1": {"credence_error": 0.16, "verdict_match": 0.8},
    "syn-natural-derivative@a2": {"credence_error": 0.16, "verdict_match": 0.75},
}
PERFECT = {"premise_separation": 1.0, "credence_error": 0.0, "verdict_match": 1.0,
           "exact_match": 1.0}


def _builder():
    spec = importlib.util.spec_from_file_location("build_cases", REPO / "evals" / "build_cases.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through it
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def builder():
    return _builder()


@pytest.fixture(scope="module")
def harness_run(tmp_path_factory) -> dict:
    """`parsec eval run evals/cases --tier harness`, once, with every way
    of reaching a model or the network taken away."""
    out = tmp_path_factory.mktemp("harness") / "results.json"

    def no_adapter(config):
        raise AssertionError("the harness tier built a model adapter")

    patch = pytest.MonkeyPatch()
    patch.setattr(cli, "make_adapter", no_adapter)
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "BRAVE_API_KEY", "SERPER_API_KEY"):
        patch.delenv(key, raising=False)
    try:
        code = cli.main(["eval", "run", str(CASES), "--tier", "harness", "--out", str(out)])
    finally:
        patch.undo()
    payload = json.loads(out.read_text(encoding="utf-8"))
    return {"code": code, "payload": payload,
            "results": {r["case_id"]: r for r in payload["results"]}}


def test_the_suite_is_the_twenty_six_cases_the_builder_defines(builder):
    assert len(CASE_IDS) == 26
    assert sorted(CASE_IDS) == sorted(case.case_id for case in builder.build_all())
    for case_dir in CASE_DIRS:
        case = load_case(case_dir)
        assert case.case_id == case_dir.name
        assert case.tiers == ["harness", "live"] and case.expect is not None
        assert case.source_family and "synthetic" in case.notes
        assert case.claim_labels, f"{case.case_id} labels no claim"


def test_generated_files_are_what_the_builder_generates(builder):
    """case.json, script.json, queries.json and pages/ are output. Edit
    evals/build_cases.py and re-run it; a hand edit, or a harness change
    that moves an id, shows up here."""
    stale = {case.case_id: builder.stale_files(case) for case in builder.build_all()}
    assert {name: files for name, files in stale.items() if files} == {}


def test_hold_outs_cover_whole_source_families():
    """A family is held out entirely or not at all: fitting on one case of
    a family and testing on another would leak the family's sources."""
    held: dict[str, set[bool]] = {}
    for case_dir in CASE_DIRS:
        case = load_case(case_dir)
        held.setdefault(case.source_family, set()).add(case.holdout)
    assert {family for family, flags in held.items() if len(flags) > 1} == set()
    assert any(True in flags for flags in held.values())
    assert any(False in flags for flags in held.values())


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_recorded_corpus_is_in_canonical_export_form(case_id, tmp_path):
    """Frozen like the recordings under tests/fixtures/recordings: checked
    for form, never regenerated."""
    corpus = CASES / case_id / CORPUS_DIR
    import_corpus(corpus, tmp_path / "data")
    export_corpus(tmp_path / "data", tmp_path / "again")

    def files(root: Path) -> dict[str, bytes]:
        return {
            str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
        }

    assert files(tmp_path / "again") == files(corpus)


def test_the_harness_tier_runs_keyless_and_every_case_reports(harness_run):
    assert harness_run["code"] == cli.EXIT_OK
    results = harness_run["results"]
    assert sorted(results) == sorted(f"{c}@{tier}" for c in CASE_IDS for tier in ("a1", "a2"))
    assert [r["case_id"] for r in results.values() if r["error"]] == []
    declared = {m["name"]: m["direction"] for m in harness_run["payload"]["metrics"]}
    assert declared["credence_error"] == "lower"
    for name in ("premise_separation", "verdict_match", "exact_match", "citation_faithfulness"):
        assert declared[name] == "higher"


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_case_scores_what_it_expects(case_id, harness_run):
    case = load_case(CASES / case_id)
    for tier in ("a1", "a2"):
        name = f"{case_id}@{tier}"
        scores = harness_run["results"][name]["scores"]
        measured = {metric: scores.get(metric) for metric in PERFECT}
        expected: dict[str, float | None] = {**PERFECT, **KNOWN_SHORTFALLS.get(name, {})}
        if case.expected_answer is None or tier == "a2":
            expected["exact_match"] = None      # no gold answer, or nothing was run
        if tier == "a2":
            expected["premise_separation"] = None  # a recorded graph's premises are fixed
        assert measured == expected, (name, scores.get("credences_off"), scores.get("verdicts_wrong"))
    assert case.expect is not None
    assert harness_run["results"][f"{case_id}@a1"]["status"] == case.expect.verdicts.status
    assert harness_run["results"][f"{case_id}@a2"]["status"] == "rescored"


def test_late_fact_script_has_no_failed_tools(harness_run):
    # The scripted worker would still submit its canned fact if read_span failed.
    result = harness_run["results"]["e4-late-fact@a1"]
    assert result["trajectory"]["tool_errors"] == 0


def test_every_labeled_claim_is_a_claim_the_scripted_report_makes(harness_run, tmp_path):
    """Labels are keyed by claim text, so a label nothing matches is dead."""
    for case_id in CASE_IDS:
        case = load_case(CASES / case_id)
        data_dir = tmp_path / case_id
        import_corpus(CASES / case_id / CORPUS_DIR, data_dir)
        from parsec.db.connection import open_db

        conn = open_db(data_dir / "parsec.db")
        claims = {
            json.loads(r[0])["text"]
            for r in conn.execute("SELECT payload_json FROM nodes WHERE tier=4")
        }
        conn.close()
        assert set(case.claim_labels) <= claims, case_id


def _run_one(case_id: str, workdir: Path) -> dict:
    run = asyncio.run(run_harness_cases([CASES / case_id], workdir, RealClock()))
    return {r.case_id: r for r in run.results}


def test_the_ingestion_tier_catches_a_merged_premise(tmp_path, monkeypatch):
    """What A1 is for. Put intake back on the level-2 matcher and "is safe"
    merges with "is not safe": one premise where the case expects two. The
    scripted run cannot finish (its report cites a premise that no longer
    exists), and what it left in the graph says why. The recorded graph
    (A2) cannot see it — its premises were fixed when it was recorded."""
    monkeypatch.setitem(config_module.CURRENT_BEHAVIOUR, "claim_credence", 2)
    results = _run_one("g1-negation", tmp_path)
    ingested = results["g1-negation@a1"]
    assert ingested.status == "error" and "ScriptExhausted" in (ingested.error or "")
    assert ingested.scores.premise_separation == 0.0
    assert ingested.scores.premises_recorded == 1
    assert len(ingested.scores.premise_pairs_merged) == 1
    rescored = results["g1-negation@a2"]
    assert rescored.error is None and rescored.scores.get("premise_separation") is None
    assert rescored.scores.credence_error == 0.0


def test_the_rescoring_tier_catches_a_scoring_change(tmp_path, monkeypatch):
    """What A2 is for. Score the frozen graph with the legacy claim rule
    (noisy-OR over cited refs) and the same-span claim reads 0.84 again."""
    monkeypatch.setitem(config_module.CURRENT_BEHAVIOUR, "claim_credence", 1)
    scores = _run_one("ws1-same-span", tmp_path)["ws1-same-span@a2"].scores
    assert scores.credence_error == pytest.approx(0.08)  # one of three credences off by 0.24
    assert scores.credences_off[0]["actual"] == pytest.approx(0.84)


def test_a_script_the_run_does_not_finish_is_an_error(tmp_path):
    """A reply the harness never asked for means it skipped a call the case
    was written around."""
    case_dir = tmp_path / "cases" / "ws1-same-span"
    shutil.copytree(CASES / "ws1-same-span", case_dir)
    script = json.loads((case_dir / "script.json").read_text(encoding="utf-8"))
    script["writer"].append({"text": "A repair nobody asked for. [narrative]"})
    (case_dir / "script.json").write_text(json.dumps(script), encoding="utf-8")
    result = _run_one_dir(case_dir, tmp_path / "work")["ws1-same-span@a1"]
    assert result.error == "script replies never requested: writer (1)"


def _plain(out: str) -> str:
    """Console output as one line of plain text. Under FORCE_COLOR rich
    colours each wrapped line separately, so escape codes land between the
    words on either side of a wrap, and where it wraps depends on the length
    of the temp path in the message."""
    return " ".join(Text.from_ansi(out).plain.split())


def _run_one_dir(case_dir: Path, workdir: Path) -> dict:
    run = asyncio.run(run_harness_cases([case_dir], workdir, RealClock()))
    return {r.case_id: r for r in run.results}


def test_tiers_select_which_cases_run(tmp_path, capsys):
    """A case made from a recording is live-only: the harness tier skips it,
    and says so when nothing is left to run."""
    case_dir = tmp_path / "cases" / "live-only"
    shutil.copytree(CASES / "ws1-same-span", case_dir)
    stored = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    stored["tiers"] = ["live"]
    (case_dir / "case.json").write_text(json.dumps(stored), encoding="utf-8")
    code = cli.main(
        ["eval", "run", str(tmp_path / "cases"), "--tier", "harness",
         "--out", str(tmp_path / "out.json")]
    )
    assert code == cli.EXIT_USAGE and not (tmp_path / "out.json").exists()
    assert "runs in the harness tier" in _plain(capsys.readouterr().out)
