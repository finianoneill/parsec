"""answer_format "short" end to end (G12): the writer ends with a FINAL
ANSWER line, and the harness returns its value only when the line stands
up against what it cites. The question is the first GAIA run's (see
tests/regression/test_first_gaia_run.py): expected answer 17."""

from __future__ import annotations

import asyncio
import json
import re

import httpx

import parsec.cli as cli
from parsec.config import RealClock
from parsec.evals.case import load_case, make_case_from_session, save_case
from parsec.evals.runner import run_cases
from parsec.loop import prompts
from parsec.loop.citations import UNVERIFIED_TAG
from parsec.replay import run_replay
from parsec.store.blobs import BlobStore
from tests.regression.test_first_gaia_run import (
    COMPUTED,
    KIPCHOGE_CHAIN,
    KIPCHOGE_QUERY,
    MARATHON,
    P_RECORD,
    PERIGEE,
    RECORD,
    URL_MOON,
    URL_RACE,
    URL_RECORD,
    Script,
    ask,  # noqa: F401  (the fixture)
    call,
    record,
    say,
)

PAGES = {URL_MOON: PERIGEE, URL_RACE: MARATHON, URL_RECORD: RECORD}
SHORT = ("--answer-format", "short", "--max-turns-per-subagent", "6")
HOLDER = f"The marathon world record is held by Eliud Kipchoge. [{P_RECORD}]"


def hours(final_line: str):
    """A writer reply: the supporting sentence, then `final_line` with
    {f} filled in as the computed finding's id."""

    def reply(request):
        f = _finding(request)
        return say(
            f"At that pace the run would take about 17 thousand hours. [{f}]\n"
            + final_line.format(f=f)
        )

    return reply


def _finding(request) -> str:
    """The id of the computed finding, read off the writer's own prompt."""
    return re.findall(r"\[(finding:[0-9a-f]+)\]", json.dumps(request.messages))[0]


def _script(*writer_replies) -> Script:
    return Script(
        {
            "orchestrator": [
                call(
                    "submit_subquestions", effort="standard",
                    subquestions=["How far is the Moon, and how long is a marathon?",
                                  "What is Eliud Kipchoge's marathon world record time?"],
                ),
                call("submit_computations",
                     computations=[{"text": COMPUTED, "operation": KIPCHOGE_CHAIN}]),
                *writer_replies,
            ],
            "sq-1": [
                call("fetch", url=URL_MOON), record(PERIGEE),
                call("fetch", url=URL_RACE), record(MARATHON),
                call("submit_report", status="answered"),
            ],
            "sq-2": [
                call("fetch", url=URL_RECORD), record(RECORD),
                call("submit_report", status="answered"),
            ],
        }
    )


def _run(ask, *writer_replies, flags=SHORT) -> tuple[dict, Script]:  # noqa: F811
    script = _script(*writer_replies)
    return ask(KIPCHOGE_QUERY, PAGES, script, *flags), script


def _emitted(run: dict) -> dict:
    row = run["conn"].execute(
        "SELECT payload_json FROM events WHERE event_type='answer_emitted'"
    ).fetchone()
    return json.loads(row[0])


def _writer_calls(script: Script) -> int:
    return len(script.requests["orchestrator"]) - 2  # less the decomposer and the compute step


def test_a_computed_number_is_returned_as_the_final_answer(ask, tmp_path, capsys):  # noqa: F811
    run, script = _run(ask, hours("FINAL ANSWER: 17 [{f}]"))
    result = run["result"]
    assert result["final_answer"] == "17" and result["final_answer_support"] == "verified"
    assert result["status"] == "done" and run["code"] == cli.EXIT_OK
    assert result["unresolved"] == [] and UNVERIFIED_TAG not in result["answer"]
    assert _writer_calls(script) == 1
    emitted = _emitted(run)
    assert (emitted["final_answer"], emitted["final_answer_support"]) == ("17", "verified")

    # the writer was told the form; nobody else's prompt changed
    writer = script.requests["orchestrator"][-1]
    assert prompts.WRITER_SHORT_ANSWER_RULES in writer.system[0]["text"]
    assert "FINAL ANSWER" not in script.requests["sq-1"][0].system[0]["text"]

    # the line is a claim in the graph like any other sentence, marked as the answer
    claims = [
        json.loads(r[0]) for r in run["conn"].execute("SELECT payload_json FROM nodes WHERE tier=4")
    ]
    final = [c for c in claims if c.get("final_answer")]
    assert [c["text"] for c in final] == ["FINAL ANSWER: 17"] and len(final[0]["refs"]) == 1

    data_dir = tmp_path / "data"
    assert cli.main(["verify", "s-gaia", "--data-dir", str(data_dir), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["violations"] == []
    replay = asyncio.run(run_replay(run["conn"], BlobStore(data_dir / "blobs"), RealClock(), "s-gaia"))
    assert replay.verified, replay.first_divergence
    assert (replay.result.final_answer, replay.result.status) == ("17", "done")


def test_a_number_the_cited_evidence_does_not_state_is_not_an_answer(ask):  # noqa: F811
    """18 where the finding says 17: sent back once, and when it comes back
    the same there is no final answer. The report still ships, marked."""
    wrong = hours("FINAL ANSWER: 18 [{f}]")
    run, script = _run(ask, wrong, wrong)
    result = run["result"]
    assert result["final_answer"] == "" and result["final_answer_support"] is None
    assert result["status"] == "partial" and run["code"] == cli.EXIT_PARTIAL
    assert len(result["unresolved"]) == 1 and "final answer '18'" in result["unresolved"][0]
    last_line = result["answer"].split("\n--- end of answer ---")[0].splitlines()[-1]
    assert last_line.startswith("FINAL ANSWER: 18") and last_line.endswith(UNVERIFIED_TAG)
    # the repair request named the problem
    repair = script.requests["orchestrator"][-1].messages[-1]["content"]
    assert "final answer '18'" in json.dumps(repair) and "'18' does not appear" in json.dumps(repair)


def test_a_wrong_final_answer_can_be_repaired(ask):  # noqa: F811
    run, script = _run(ask, hours("FINAL ANSWER: 18 [{f}]"), hours("FINAL ANSWER: 17 [{f}]"))
    assert run["result"]["final_answer"] == "17" and run["result"]["status"] == "done"
    assert _writer_calls(script) == 2


def test_a_name_must_be_in_the_evidence_word_for_word(ask):  # noqa: F811
    run, _ = _run(ask, say(f"{HOLDER}\nFINAL ANSWER: Kipchoge, Eliud [{P_RECORD}]"))
    assert run["result"]["final_answer"] == "Kipchoge, Eliud"
    assert run["result"]["final_answer_support"] == "verified"
    assert run["result"]["status"] == "done"


def test_a_name_that_shares_only_a_first_name_is_refused(ask):  # noqa: F811
    wrong = say(f"{HOLDER}\nFINAL ANSWER: Eliud Kiptum [{P_RECORD}]")
    run, _ = _run(ask, wrong, wrong)
    assert run["result"]["final_answer"] == "" and run["result"]["status"] == "partial"
    assert "'kiptum' does not appear" in run["result"]["unresolved"][0]


def test_yes_is_accepted_on_its_citation_and_marked_cited_only(ask):  # noqa: F811
    run, _ = _run(ask, say(f"{HOLDER}\nFINAL ANSWER: yes [{P_RECORD}]"))
    assert run["result"]["final_answer"] == "yes"
    assert run["result"]["final_answer_support"] == "cited-only"
    assert run["result"]["status"] == "done"


def test_a_final_answer_that_cites_nothing_is_refused(ask):  # noqa: F811
    reply = say(f"{HOLDER}\nFINAL ANSWER: 17")
    run, script = _run(ask, reply, reply)
    assert run["result"]["final_answer"] == "" and run["result"]["status"] == "partial"
    assert "final answer '17' cites nothing" in run["result"]["unresolved"][0]
    assert _writer_calls(script) == 2


def test_an_unknown_citation_on_the_final_line_is_refused(ask):  # noqa: F811
    reply = say(f"{HOLDER}\nFINAL ANSWER: yes [premise:0000000000000000]")
    run, _ = _run(ask, reply, reply)
    assert run["result"]["final_answer"] == "" and run["result"]["status"] == "partial"
    assert "unknown premise/finding id" in run["result"]["unresolved"][0]


def test_the_writer_can_say_the_evidence_does_not_establish_an_answer(ask):  # noqa: F811
    """An abstention is not a citation problem — nothing is sent back for
    repair — but a short-answer run with no answer is not `done`."""
    run, script = _run(ask, say(f"{HOLDER}\nFINAL ANSWER: unknown [narrative]"))
    result = run["result"]
    assert result["final_answer"] == "" and result["unresolved"] == []
    assert result["status"] == "partial" and run["code"] == cli.EXIT_PARTIAL
    assert _writer_calls(script) == 1
    assert UNVERIFIED_TAG not in result["answer"]


def test_a_cited_unknown_is_still_an_abstention(ask):  # noqa: F811
    """Citing a premise does not turn "unknown" into an answer, and it is
    not sent back for repair as a value the evidence fails to contain."""
    run, script = _run(ask, say(f"{HOLDER}\nFINAL ANSWER: unknown [{P_RECORD}]"))
    result = run["result"]
    assert result["final_answer"] == "" and result["final_answer_support"] is None
    assert result["unresolved"] == [] and result["status"] == "partial"
    assert _writer_calls(script) == 1


def test_a_short_answer_with_no_final_line_is_sent_back(ask):  # noqa: F811
    run, script = _run(ask, say(HOLDER), hours("FINAL ANSWER: 17 [{f}]"))
    assert run["result"]["final_answer"] == "17" and run["result"]["status"] == "done"
    repair = json.dumps(script.requests["orchestrator"][-1].messages[-1]["content"])
    assert "must end with a line of the form 'FINAL ANSWER:" in repair


def test_a_report_run_is_untouched(ask):  # noqa: F811
    """The default format: no rule in the prompt, no key in the event, and a
    line that happens to say FINAL ANSWER is prose like any other."""
    run, script = _run(
        ask, hours("FINAL ANSWER: 17 [{f}]"), flags=("--max-turns-per-subagent", "6")
    )
    assert run["result"]["final_answer"] == "" and run["result"]["final_answer_support"] is None
    assert run["result"]["status"] == "done"
    assert "final_answer" not in _emitted(run)
    assert "FINAL ANSWER" not in script.requests["orchestrator"][-1].system[0]["text"]
    stored = json.loads(
        run["conn"].execute("SELECT config_json FROM sessions").fetchone()["config_json"]
    )
    assert stored["answer_format"] == "report"
    assert not any(
        "final_answer" in r[0] for r in run["conn"].execute("SELECT payload_json FROM nodes")
    )


def test_the_terminal_ends_with_the_value_alone(tmp_path, monkeypatch, capsys):
    script = _script(hours("FINAL ANSWER: 17 [{f}]"))

    def handler(request: httpx.Request) -> httpx.Response:
        page = PAGES.get(str(request.url))
        if page is None:
            return httpx.Response(404, text="not found")
        return httpx.Response(200, text=page, headers={"content-type": "text/plain"})

    monkeypatch.setattr(cli, "adapter_factory", lambda config: script)
    monkeypatch.setattr(cli, "fetch_transport", httpx.MockTransport(handler))
    fixtures = tmp_path / "queries.json"
    fixtures.write_text("{}")
    code = cli.main(
        [
            "ask", KIPCHOGE_QUERY, "--session-id", "s-term", "--adapter", "fake",
            "--model", "fake-model", "--cache-mode", "record",
            "--data-dir", str(tmp_path / "data"),
            "--search-provider", "fixture", "--search-fixtures", str(fixtures),
            "--max-turns", "30", "--max-gap-rounds", "0", "--max-coverage-gap-rounds", "0",
            *SHORT,
        ]
    )
    out = capsys.readouterr().out
    assert code == cli.EXIT_OK
    assert out.rstrip("\n").splitlines()[-1] == "17"
    assert "no final answer" not in out


def test_an_eval_case_with_a_gold_answer_runs_short_and_scores_exact_match(ask, tmp_path):  # noqa: F811
    run, _ = _run(ask, hours("FINAL ANSWER: 17 [{f}]"))
    run["conn"].close()
    fixtures = tmp_path / "queries.json"
    case_dir = tmp_path / "case"
    make_case_from_session(tmp_path / "data", fixtures, case_dir, "kipchoge", KIPCHOGE_QUERY)
    save_case(case_dir, load_case(case_dir).model_copy(update={"expected_answer": "17"}))

    def score(final_line: str, label: str) -> dict:
        # the same reply twice: a refused line is sent back once
        replies = [hours(final_line), hours(final_line)]
        evaluated = asyncio.run(
            run_cases(
                [case_dir], tmp_path / label, lambda config: _script(*replies),
                RealClock(), "fake-model", label=label,
            )
        )
        return evaluated.to_payload()

    right = score("FINAL ANSWER: 17 [{f}]", "right")
    assert {"name": "exact_match", "tier": "mechanical", "direction": "higher"} in right["metrics"]
    result = right["results"][0]
    assert result["error"] is None and result["status"] == "done"
    assert result["scores"]["exact_match"] == 1.0
    assert (result["scores"]["final_answer"], result["scores"]["expected_answer"]) == ("17", "17")

    # an answer the harness would not stand behind is not a match, whatever it says
    wrong = score("FINAL ANSWER: 17 [premise:0000000000000000]", "uncited")
    assert wrong["results"][0]["error"] is None and wrong["results"][0]["status"] == "partial"
    assert wrong["results"][0]["scores"]["exact_match"] == 0.0
    assert wrong["results"][0]["scores"]["final_answer"] == ""
