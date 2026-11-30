"""Recorder for the 0.2.1 frozen recording (`v021/`).

    python tests/fixtures/recordings/record_fixtures_v021.py <out_dir>

Same contract as record_fixtures_v020.py, one release later: the committed
recording was made by the 0.2.1 source tree, and it exists so that every
LATER release proves it still replays what 0.2.1 recorded. Do not re-run it
against newer code — a new release gets a new recording beside this one.

One scripted, keyless, offline session through everything 0.2.1 added:
  - claim_credence 3: "rose 12 percent" and "fell 12 percent", one changed
    word apart, stay two premises, and the subagent declares the conflict
    between them
  - subagent_submit 1: a subagent still gathering with one turn left is
    warned, then made to submit; its forced report keeps the valid finding
    and drops the one citing a premise it did not record
  - compute_step 1: revenue and headcount are recorded under different
    subquestions; the compute step's first chain is wrong and comes back
    with what the harness computed, the second is verified
  - run_status 1: every sentence of the report passes its checks, and the
    run still ends `partial`, because one planned subquestion did
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx

import parsec.cli as cli
from parsec import ids
from parsec.gateway.fake_adapter import StreamFakeAdapter, scripted_response
from parsec.models.report import Chain
from parsec.retrieval.span_indexer import index_spans
from parsec.verify.computations import VERIFIED, chain_premise_ids

URL_FILING = "https://filings.example.gov/alder/2025"
URL_WIRE = "https://news.example.org/alder"
URL_REPORT = "https://filings.example.gov/alder/2024"
URL_STAFF = "https://jobs.example.org/alder"
URL_MISSING = "https://jobs.example.org/alder/2025"  # 404: the headcount nobody published
PAGE_ROSE = "Revenue at Alder Corp rose 12 percent in fiscal 2025 compared with 2024."
PAGE_FELL = "Revenue at Alder Corp fell 12 percent in fiscal 2025 compared with 2024."
PAGE_REVENUE = "Alder Corp reported revenue of 450 million dollars in fiscal 2024."
PAGE_STAFF = "Alder Corp had 1,500 employees at the end of fiscal 2024."
SESSION = "frozen-v021"
NO_HEADCOUNT = "no source found for Alder Corp's fiscal 2025 headcount"

_n = 0


def call(name: str, **tool_input: object) -> object:
    global _n
    _n += 1
    block = {"type": "tool_use", "id": f"tu_{_n}", "name": name, "input": tool_input}
    return scripted_response([block], stop_reason="tool_use", index=_n)


def say(text: str) -> object:
    global _n
    _n += 1
    return scripted_response([{"type": "text", "text": text}], stop_reason="end_turn", index=_n)


def span_of(page: str) -> str:
    start, end = index_spans(page)[0]
    return ids.span_id(ids.doc_hash(page.encode()), start, end)


def stated(page: str) -> dict:
    """A premise that states a one-sentence page verbatim."""
    return {"text": page, "span_refs": [span_of(page)]}


def premise_of(page: str) -> str:
    return ids.node_id("Premise", {**stated(page), "claim_class": "stable"})


def record() -> None:
    p_rose, p_fell = premise_of(PAGE_ROSE), premise_of(PAGE_FELL)
    p_revenue, p_staff = premise_of(PAGE_REVENUE), premise_of(PAGE_STAFF)

    per_employee = "Alder Corp's fiscal 2024 revenue comes to 300,000 dollars per employee."

    def chain(output: str) -> dict:
        # 450 million dollars over 1,500 employees
        return {
            "op": "chain",
            "steps": [
                {"op": "product",
                 "operands": [{"premise_id": p_revenue, "value": "450"}, {"scale": "1000000"}]},
                {"op": "ratio",
                 "operands": [{"step": 0}, {"premise_id": p_staff, "value": "1,500"}]},
            ],
            "precision": "1",
            "output": output,
        }

    # The id the harness gives the verified chain, as loop.compute builds it.
    operation = Chain.model_validate(chain("300000")).model_dump(exclude_none=True)
    f_per_employee = ids.node_id(
        "Finding",
        {"text": per_employee, "premise_ids": chain_premise_ids(operation),
         "edge_type": "computes", "operation": operation, "status": VERIFIED},
    )

    answer = (
        "## Alder Corp: revenue in fiscal 2025, and revenue per employee\n"
        f"One source says revenue at Alder Corp rose 12 percent in fiscal 2025. [{p_rose}]\n"
        f"Another says it fell 12 percent in fiscal 2025. [{p_fell}]\n"
        "The two sources contradict each other, so the direction is not established. [narrative]\n"
        f"Alder Corp reported revenue of 450 million dollars in fiscal 2024. [{p_revenue}]\n"
        f"It had 1,500 employees at the end of fiscal 2024. [{p_staff}]\n"
        f"That comes to 300,000 dollars of revenue per employee. [{f_per_employee}]\n"
        "A later headcount was not found. [narrative]"
    )

    scripts = {
        "orchestrator": [
            call("submit_subquestions",
                 scope="Alder Corp's revenue direction in fiscal 2025 and its revenue per employee.",
                 effort="deep",  # standard plans two subquestions at most
                 subquestions=["did revenue at alder corp rise or fall in fiscal 2025",
                               "what revenue did alder corp report in fiscal 2024",
                               "how many employees did alder corp have in fiscal 2024 and 2025"],
                 target_times=["now", "now", "now"]),
            # the compute step: a slipped decimal place, sent back once
            call("submit_computations",
                 computations=[{"text": per_employee.replace("300,000", "30,000"),
                                "operation": chain("30000")}]),
            call("submit_computations",
                 computations=[{"text": per_employee, "operation": chain("300000")}]),
            say(answer),
        ],
        "sq-1": [
            call("fetch", url=URL_FILING),
            call("fetch", url=URL_WIRE),
            # one changed word: two premises at claim_credence 3, one before it
            call("record_premises", premises=[stated(PAGE_ROSE), stated(PAGE_FELL)]),
            call("submit_report", status="answered",
                 conflicts=[{"a": p_rose, "b": p_fell, "note": "opposite directions"}],
                 summary="Two sources disagree on the direction."),
        ],
        "sq-2": [
            call("fetch", url=URL_REPORT),
            call("record_premises", premises=[stated(PAGE_REVENUE)]),
            call("submit_report", status="answered", summary="Revenue as reported."),
        ],
        "sq-3": [
            call("fetch", url=URL_STAFF),
            call("record_premises", premises=[stated(PAGE_STAFF)]),
            call("fetch", url=URL_MISSING),
            call("fetch", url=URL_MISSING),  # warned: 2 turns left, and still gathering
            # the reserved turn. The second finding cites sq-2's premise: dropped
            call("submit_report", status="partial", dead_ends=[NO_HEADCOUNT],
                 findings=[
                     {"text": PAGE_STAFF, "premise_ids": [p_staff], "edge_type": "deduces"},
                     {"text": PAGE_REVENUE, "premise_ids": [p_revenue], "edge_type": "deduces"},
                 ]),
        ],
    }
    pages = {URL_FILING: PAGE_ROSE, URL_WIRE: PAGE_FELL, URL_REPORT: PAGE_REVENUE,
             URL_STAFF: PAGE_STAFF}

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) in pages:
            return httpx.Response(
                200, text=pages[str(request.url)], headers={"content-type": "text/plain"}
            )
        return httpx.Response(404, text="not found")  # includes every robots.txt

    Path("queries.json").write_text("{}\n", encoding="utf-8")
    cli.adapter_factory = lambda config: StreamFakeAdapter(scripts)
    cli.fetch_transport = httpx.MockTransport(handler)
    code = cli.main(
        [
            "ask",
            "did alder corp's revenue rise or fall in fiscal 2025, and what is its revenue "
            "per employee",
            "--session-id", SESSION, "--adapter", "fake", "--model", "fake-model",
            "--cache-mode", "record",
            # relative paths: replay re-reads the search fixtures from the recorded path
            "--data-dir", "data", "--search-provider", "fixture",
            "--search-fixtures", "queries.json",
            "--max-turns", "30", "--max-turns-per-subagent", "5",
            "--max-gap-rounds", "0", "--max-coverage-gap-rounds", "0", "--json",
        ]
    )
    assert code == cli.EXIT_PARTIAL, code


def main(out_dir: Path) -> None:
    workdir = out_dir.resolve() / "v021"
    workdir.mkdir(parents=True)
    home = Path.cwd()
    os.chdir(workdir)
    try:
        record()
    finally:
        os.chdir(home)
    (workdir / "sessions.json").write_text(
        json.dumps({"sessions": [SESSION], "status": {SESSION: "partial"}}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
