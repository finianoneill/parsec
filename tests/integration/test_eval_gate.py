"""G3 acceptance: the CI gate (`eval compare --strict --allow-added` over two
harness-tier runs) fails a change that breaks one metric on one case, fails
one that removes a case, and passes one that adds a case.

Each "PR" here is a harness run over a small copy of evals/cases, compared
with a baseline run as the eval-harness CI job compares base with head."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

import parsec.cli as cli
import parsec.config as config_module

REPO = Path(__file__).resolve().parents[2]
CASES = REPO / "evals" / "cases"
# Three cases, enough for a single-case break to be invisible to the
# statistical verdict (n >= 2) and for removal/addition to leave the rest.
SUBSET = ("ws1-same-span", "num-sum", "conflict-census")


def _harness(case_ids: tuple[str, ...], root: Path) -> Path:
    cases = root / "cases"
    for case_id in case_ids:
        shutil.copytree(CASES / case_id, cases / case_id)
    out = root / "results.json"
    code = cli.main(["eval", "run", str(cases), "--tier", "harness", "--out", str(out)])
    assert code == cli.EXIT_OK
    return out


@pytest.fixture(scope="module")
def base(tmp_path_factory) -> Path:
    return _harness(SUBSET, tmp_path_factory.mktemp("base"))


def _compare(base: Path, head: Path, capsys) -> tuple[int, dict]:
    capsys.readouterr()
    code = cli.main(
        ["eval", "compare", str(base), str(head), "--strict", "--allow-added", "--json"]
    )
    return code, json.loads(capsys.readouterr().out)


def test_an_unchanged_harness_passes(base, tmp_path, capsys):
    code, payload = _compare(base, _harness(SUBSET, tmp_path), capsys)
    assert code == cli.EXIT_OK and payload["ok"]


def test_breaking_one_metric_on_one_case_fails(base, tmp_path, capsys, monkeypatch):
    """The legacy claim rule moves one credence in ws1-same-span's recorded
    graph: one case, one metric. The paired CI cannot see it; strict does."""
    monkeypatch.setitem(config_module.CURRENT_BEHAVIOUR, "claim_credence", 1)
    code, payload = _compare(base, _harness(SUBSET, tmp_path), capsys)
    assert code == cli.EXIT_PARTIAL and not payload["ok"]
    failures = {(d["case_id"], d["axis"]) for d in payload["strict_failures"]}
    assert failures and {case for case, _ in failures} <= {"ws1-same-span@a1", "ws1-same-span@a2"}
    assert ("ws1-same-span@a2", "credence_error") in failures
    assert payload["coverage_problems"] == [] and payload["newly_errored"] == []
    assert not any(v["verdict"] == "regressed" for v in payload["verdicts"])


def test_removing_a_case_fails(base, tmp_path, capsys):
    code, payload = _compare(base, _harness(SUBSET[:-1], tmp_path), capsys)
    assert code == cli.EXIT_PARTIAL and not payload["ok"]
    assert any("conflict-census" in p for p in payload["coverage_problems"])


def test_adding_a_case_passes(base, tmp_path, capsys):
    code, payload = _compare(base, _harness((*SUBSET, "vol-mayor"), tmp_path), capsys)
    assert code == cli.EXIT_OK and payload["ok"], payload["coverage_problems"]
