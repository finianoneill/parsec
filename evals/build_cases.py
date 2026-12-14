"""Builder for the seed eval suite under evals/cases/.

    uv run python evals/build_cases.py             # write case files
    uv run python evals/build_cases.py --check     # exit 1 if they are stale
    uv run python evals/build_cases.py --record    # also record missing corpora

Every case is defined here, in code, and written out as the files a case
is made of:

    case.json            the query and the gold: exact expectations, claim
                         labels, source family, hold-out flag
    pages/               the case's fake web, and manifest.json mapping each
                         URL to its file (with each page's role in the case)
    script.json          what the scripted model says, per phase
    queries.json         search fixtures, so the same case can run live
    corpus/              the graph one ingestion run produced, as text

The first four are GENERATED: edit this file and re-run it, never the
output. tests/integration/test_seed_suite.py fails when they differ from
what this file produces. Span, premise and finding ids are content-derived,
so they are computed here the way the harness computes them, and a change
to extraction or to an id's ingredients shows up as a diff in script.json.

corpus/ is different. It is RECORDED once (--record, which only fills in a
case that has none) and then frozen, like the recordings under
tests/fixtures/recordings/: the re-scoring tier measures scoring changes
against a graph that must not move when the harness does. Re-record a
case's corpus only when the case itself changes (delete it, then --record).

Every page is a synthetic stand-in written for its case, on reserved
example domains; the domain suffix is what sets a source's prior (.gov and
.edu 0.9, blogspot.com 0.4, anything else 0.6).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from parsec import ids
from parsec.config import RealClock
from parsec.evals.case import (
    CASE_FILE,
    CORPUS_DIR,
    FIXTURES_FILE,
    PAGES_DIR,
    PAGES_MANIFEST,
    SCRIPT_FILE,
    EvalCase,
    Expectations,
    ExpectedCredence,
    ExpectedVerdicts,
)
from parsec.loop.citations import segment_answer
from parsec.models.report import Chain, FindingDraftV2
from parsec.retrieval.extract import extract_text
from parsec.retrieval.span_indexer import index_spans
from parsec.verify.computations import VERIFIED, chain_premise_ids
from parsec.verify.dating import NOW, normalize_target

ROOT = Path(__file__).resolve().parent / "cases"
SYNTHETIC = "All pages are synthetic stand-ins written for this case."

# -- the fake web -------------------------------------------------------------

_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<meta property="article:published_time" content="{published}T09:00:00+00:00">
</head>
<body>
<article>
<h1>{title}</h1>
{paragraphs}
</article>
</body>
</html>
"""


@dataclass
class Page:
    """One page of a case's fake web. `role` says what the page is to the
    case: gold (supports the answer), distractor (planted, wrong), or for a
    syndicated story origin / rewrite / derivative / independent, with
    `copy_of` naming the page a copy descends from."""

    name: str
    url: str
    paragraphs: list[str]
    title: str = ""
    published: str | None = None  # "YYYY-MM-DD": served as HTML with that publication date
    role: str = "gold"
    copy_of: str | None = None

    @property
    def content_type(self) -> str:
        return "text/html" if self.published else "text/plain"

    @property
    def filename(self) -> str:
        return f"{self.name}.{'html' if self.published else 'txt'}"

    @property
    def raw(self) -> bytes:
        if self.published:
            body = "\n".join(f"<p>{p}</p>" for p in self.paragraphs)
            return _HTML.format(
                title=self.title, published=self.published, paragraphs=body
            ).encode()
        return ("\n\n".join(self.paragraphs) + "\n").encode()

    def spans(self) -> list[tuple[str, str]]:
        """(span id, span text), exactly as fetch indexes the page."""
        text, _, _ = extract_text(self.raw, self.content_type)
        doc_hash = ids.doc_hash(self.raw)
        return [
            (ids.span_id(doc_hash, start, end), text[start:end])
            for start, end in index_spans(text)
        ]

    def span(self, containing: str) -> str:
        found = [span_id for span_id, text in self.spans() if containing in text]
        if len(found) != 1:
            raise ValueError(f"{self.url}: {len(found)} spans contain {containing!r}")
        return found[0]


# -- what the scripted model records and cites --------------------------------


@dataclass(frozen=True)
class Node:
    """Something the scripted model submits, with the id the harness will
    give it. `draft` is the tool input; `text` is what the node says."""

    draft: dict
    id: str
    text: str
    target_time: str | None = None  # premise only: stored target time, None for "now"


def premise(
    page: Page,
    text: str,
    *,
    containing: str | None = None,
    claim_class: str = "stable",
    target: str = NOW,
    as_of: str | None = None,
) -> Node:
    """A premise citing the one span of `page` that contains `containing`
    (default: the premise text itself). `target` is the time frame of the
    subquestion it is recorded under, as the brief writes it ("in 2019")."""
    span_ref = page.span(containing or text)
    draft: dict = {"text": text, "span_refs": [span_ref]}
    payload: dict = {"text": text, "span_refs": [span_ref], "claim_class": claim_class}
    if claim_class != "stable":
        draft["claim_class"] = claim_class
    if as_of is not None:
        draft["as_of"] = as_of
    stored = normalize_target(target)
    if stored is None:
        raise ValueError(f"target time {target!r} is not one the harness can read")
    if stored != NOW:
        payload["target_time"] = stored
    return Node(draft, ids.node_id("Premise", payload), text, payload.get("target_time"))


def finding(text: str, premises: list[Node], edge_type: str = "deduces") -> Node:
    draft = {"text": text, "premise_ids": [p.id for p in premises], "edge_type": edge_type}
    return Node(draft, ids.node_id("Finding", draft), text)


def computed(text: str, premises: list[Node], operation: dict) -> Node:
    """A `computes` finding a subagent submits, which the harness verifies."""
    draft = {
        "text": text, "premise_ids": [p.id for p in premises], "edge_type": "computes",
        "operation": operation,
    }
    stored = FindingDraftV2.model_validate(draft).operation
    assert stored is not None
    payload = {**draft, "operation": stored.model_dump(exclude_none=True), "status": VERIFIED}
    return Node(draft, ids.node_id("Finding", payload), text)


def chained(text: str, chain: dict) -> Node:
    """A computation the compute step submits, which the harness verifies."""
    operation = Chain.model_validate(chain).model_dump(exclude_none=True)
    payload = {
        "text": text, "premise_ids": chain_premise_ids(operation), "edge_type": "computes",
        "operation": operation, "status": VERIFIED,
    }
    return Node({"text": text, "operation": chain}, ids.node_id("Finding", payload), text)


def operand(node: Node, value: str) -> dict:
    return {"premise_id": node.id, "value": value}


# -- script replies -----------------------------------------------------------


def fetch(page: Page | str) -> dict:
    return {"tool": "fetch", "input": {"url": page if isinstance(page, str) else page.url}}


def record(*premises: Node | dict) -> dict:
    drafts = [p.draft if isinstance(p, Node) else p for p in premises]
    return {"tool": "record_premises", "input": {"premises": drafts}}


def report(
    status: str = "answered",
    *,
    findings: list[Node] | None = None,
    conflicts: list[tuple[Node, Node, str]] | None = None,
    dead_ends: list[str] | None = None,
    summary: str = "",
) -> dict:
    body: dict = {"status": status}
    if findings:
        body["findings"] = [f.draft for f in findings]
    if conflicts:
        body["conflicts"] = [{"a": a.id, "b": b.id, "note": note} for a, b, note in conflicts]
    if dead_ends:
        body["dead_ends"] = dead_ends
    if summary:
        body["summary"] = summary
    return {"tool": "submit_report", "input": body}


# -- report lines -------------------------------------------------------------


@dataclass(frozen=True)
class Line:
    raw: str
    label: bool | None = None  # the truth of the claim, where the case labels it


def S(text: str, *cited: Node, label: bool | None = None) -> Line:
    """A cited sentence."""
    return Line(f"{text} " + " ".join(f"[{node.id}]" for node in cited), label)


def N(text: str) -> Line:
    """A narrative sentence: structure, no claim."""
    return Line(f"{text} [narrative]")


def H(text: str) -> Line:
    return Line(f"## {text}")


def FINAL(value: str, *cited: Node) -> Line:
    return Line(f"FINAL ANSWER: {value} " + " ".join(f"[{node.id}]" for node in cited))


def claim_text(line: Line) -> str:
    """The text the harness stores for a one-sentence report line."""
    segments = segment_answer(line.raw, structure_lines_narrative=True)
    if len(segments) != 1:
        raise ValueError(f"a report line must be one sentence, got {len(segments)}: {line.raw!r}")
    return segments[0].text


# -- a case -------------------------------------------------------------------


@dataclass
class Case:
    case_id: str
    query: str
    family: str
    about: str
    holdout: bool = False
    as_of: str | None = None
    expected_answer: str | None = None
    max_turns: int = 20
    pages: list[Page] = field(default_factory=list)
    script: dict = field(
        default_factory=lambda: {"decomposer": [], "compute": [], "writer": [], "subagents": {}}
    )
    subquestions: list[str] = field(default_factory=list)
    labels: dict[str, bool] = field(default_factory=dict)
    expect: Expectations = field(default_factory=Expectations)

    def page(self, name: str, url: str, *paragraphs: str, **kwargs) -> Page:
        page = Page(name, url, list(paragraphs), **kwargs)
        if page.published and not page.title:
            page.title = name.replace("-", " ").capitalize()
        self.pages.append(page)
        return page

    def plan(self, *subquestions: str, target_times: list[str] | None = None) -> None:
        self.subquestions = list(subquestions)
        self.script["decomposer"].append(
            {
                "tool": "submit_subquestions",
                "input": {
                    "scope": self.about,
                    # standard plans two subquestions at most
                    "effort": "standard" if len(subquestions) <= 2 else "deep",
                    "subquestions": list(subquestions),
                    "target_times": target_times or [NOW] * len(subquestions),
                },
            }
        )

    def subagent(self, *replies: dict) -> None:
        """The next subquestion's subagent, in plan order."""
        self.script["subagents"][f"sq-{len(self.script['subagents']) + 1}"] = list(replies)

    def compute(self, *computations: Node) -> None:
        """One reply of the compute step."""
        self.script["compute"].append(
            {"tool": "submit_computations",
             "input": {"computations": [node.draft for node in computations]}}
        )

    def write(self, *lines: Line) -> None:
        """One writer reply: a draft, or the answer to a repair request."""
        self.script["writer"].append({"text": "\n".join(line.raw for line in lines)})
        for line in lines:
            if line.label is not None:
                self.labels[claim_text(line)] = line.label

    # -- expectations ---------------------------------------------------------

    def expect_premises(self, count: int, *distinct: tuple[Node, Node]) -> None:
        self.expect.premises = count
        self.expect.distinct_premises = [(a.text, b.text) for a, b in distinct]

    def expect_credence(self, node: Node | Line, credence: float) -> None:
        if isinstance(node, Line):
            item = ExpectedCredence(kind="claim", text=claim_text(node), credence=credence)
        else:
            kind = "premise" if node.id.startswith("premise:") else "finding"
            item = ExpectedCredence(
                kind=kind, text=node.text, credence=credence, target_time=node.target_time
            )
        self.expect.credences.append(item)

    def expect_verdicts(
        self,
        status: str = "done",
        *,
        violations: tuple[str, ...] = (),
        unverified: tuple[Line, ...] = (),
        conflicted: tuple[Node, ...] = (),
        flagged: tuple[Line, ...] = (),
    ) -> None:
        self.expect.verdicts = ExpectedVerdicts(
            status=status,
            violations=sorted(violations),
            unverified=sorted(claim_text(line) for line in unverified),
            conflicted=sorted(node.text for node in conflicted),
            flagged=sorted(claim_text(line) for line in flagged),
        )

    # -- output ---------------------------------------------------------------

    def model(self) -> EvalCase:
        return EvalCase(
            case_id=self.case_id,
            query=self.query,
            gold_docs=[p.url for p in self.pages if p.role in ("gold", "origin", "independent")],
            distractor_docs=[p.url for p in self.pages if p.role == "distractor"],
            max_turns=self.max_turns,
            as_of=self.as_of,
            expected_answer=self.expected_answer,
            tiers=["harness", "live"],
            expect=self.expect,
            claim_labels=self.labels,
            holdout=self.holdout,
            source_family=self.family,
            notes=f"{self.about} {SYNTHETIC}",
        )

    def render(self) -> dict[str, bytes]:
        """The generated files of this case, by path relative to its directory."""

        def dump(value: object) -> bytes:
            return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()

        listing = {}
        for page in self.pages:
            entry: dict = {"file": page.filename, "content_type": page.content_type,
                           "role": page.role}
            if page.copy_of:
                entry["copy_of"] = page.copy_of
            listing[page.url] = entry
        hits = [
            {"title": page.title or page.name.replace("-", " "), "url": page.url,
             "snippet": page.paragraphs[0][:160]}
            for page in self.pages
        ]
        files = {
            CASE_FILE: dump(self.model().model_dump()),
            SCRIPT_FILE: dump(self.script),
            # Every page for every question the case asks: a live model's
            # search finds the planted pages as readily as the gold ones.
            FIXTURES_FILE: dump({q: hits for q in [self.query, *self.subquestions]}),
            f"{PAGES_DIR}/{PAGES_MANIFEST}": dump(listing),
        }
        for page in self.pages:
            files[f"{PAGES_DIR}/{page.filename}"] = page.raw
        return files


# =============================================================================
# The cases
# =============================================================================

CONFLICT_HEADROOM = "The two sources contradict each other, so this is not established."


def ws0_wrong_number() -> Case:
    c = Case(
        "ws0-wrong-number", "How many light-years is one parsec?", "parsec-unit",
        "WS0 regression: a sentence cites the right premise with the wrong number (32.6 for "
        "3.26), in the draft and again after repair. It must ship marked unverified.",
    )
    page = c.page("parsec", "https://units.example.gov/parsec",
                  "One parsec equals 3.26 light-years.")
    p = premise(page, "One parsec equals 3.26 light-years.")
    c.plan("how many light-years is one parsec")
    c.subagent(fetch(page), record(p), report())
    wrong = S("One parsec equals 32.6 light-years.", p, label=False)
    c.write(wrong)
    c.write(wrong)  # the repair round says the same thing
    c.expect_premises(1)
    c.expect_credence(p, 0.9)
    c.expect_verdicts("partial", violations=("sentence-support",), unverified=(wrong,))
    return c


def ws1_same_span() -> Case:
    c = Case(
        "ws1-same-span", "How tall and how wide is the Orrin tower?", "orrin-tower",
        "WS1 regression: two premises read off one span, cited together, are one source. "
        "The claim scores 0.60, not the 0.84 double counting gave.",
    )
    page = c.page("tower", "https://towers.example.org/orrin",
                  "The Orrin tower is 300 metres tall and 125 metres wide.")
    tall = premise(page, "The Orrin tower is 300 metres tall.", containing="300 metres")
    wide = premise(page, "The Orrin tower is 125 metres wide.", containing="125 metres")
    c.plan("how tall and how wide is the orrin tower")
    c.subagent(fetch(page), record(tall, wide), report())
    both = S("The Orrin tower is 300 metres tall and 125 metres wide.", tall, wide, label=True)
    c.write(both)
    c.expect_premises(2, (tall, wide))
    c.expect_credence(tall, 0.6)
    c.expect_credence(wide, 0.6)
    c.expect_credence(both, 0.6)
    c.expect_verdicts(flagged=(both,))
    return c


def ws1_finding_parent() -> Case:
    c = Case(
        "ws1-finding-parent", "When did the county's first steel bridge open?", "calder-bridge",
        "WS1 regression: a finding (0.38, from a 0.9 and a 0.4 premise) cited beside its own "
        "strong parent is the same evidence twice. The claim scores 0.38, not 0.938.",
    )
    record_page = c.page("opening", "https://bridges.example.gov/calder/history",
                         "The Calder bridge opened to traffic in 1932.")
    blog = c.page("blog", "https://countyhistory.blogspot.com/first-steel-bridge",
                  "The Calder bridge was the first steel bridge in the county.")
    opened = premise(record_page, "The Calder bridge opened to traffic in 1932.")
    first = premise(blog, "The Calder bridge was the first steel bridge in the county.")
    derived = finding("The first steel bridge in the county opened to traffic in 1932.",
                      [opened, first])
    c.plan("when did the first steel bridge in the county open")
    c.subagent(fetch(record_page), fetch(blog), record(opened, first),
               report(findings=[derived]))
    claim = S("The first steel bridge in the county opened to traffic in 1932.",
              derived, opened, label=True)
    c.write(claim)
    c.expect_premises(2)
    c.expect_credence(opened, 0.9)
    c.expect_credence(first, 0.4)
    c.expect_credence(derived, 0.38)
    c.expect_credence(claim, 0.38)
    c.expect_verdicts(flagged=(claim,))
    return c


def ws3_conversion() -> Case:
    c = Case(
        "ws3-conversion", "How tall is Olympus Mons in miles?", "olympus-mons",
        "WS3 regression: a converted figure cannot ride in on a premise (13.6 miles is in no "
        "span). It is a computes finding the harness recomputes from 21.9 km.",
    )
    page = c.page("olympus", "https://geo.example.gov/olympus",
                  "Olympus Mons is 21.9 kilometers tall.")
    height = premise(page, "Olympus Mons is 21.9 kilometers tall.")
    converted = {"text": "Olympus Mons is about 13.6 miles tall.",
                 "span_refs": height.draft["span_refs"]}
    miles = computed(
        "Olympus Mons is about 13.6 mi tall.", [height],
        {"op": "convert", "operands": [operand(height, "21.9")], "unit_from": "km",
         "unit_to": "mi", "precision": "0.1", "output": "13.6"},
    )
    c.plan("how tall is olympus mons in miles")
    c.subagent(
        fetch(page),
        record(converted),  # refused: 13.6 is not in the span
        record(height),
        report(findings=[miles]),
    )
    claim = S("Olympus Mons is about 13.6 miles tall.", miles, label=True)
    c.write(claim)
    c.expect_premises(1)
    c.expect_credence(height, 0.9)
    c.expect_credence(miles, 0.9)
    c.expect_credence(claim, 0.9)
    c.expect_verdicts()
    return c


def ws2_now_and_then() -> Case:
    c = Case(
        "ws2-now-and-then", "What is the listed price of the Tessel kit now, and what was it "
        "in 2019?", "tessel-kit",
        "WS2 regression: one 2019 observation of a volatile fact. Asked about 2019 it is "
        "current evidence; asked about now it is six years stale.",
        as_of="2026-01-01",
    )
    page = c.page("listing", "https://market.example.gov/tessel",
                  "The listed price of the Tessel kit was 10 dollars in 2019.")
    text = "The listed price of the Tessel kit was 10 dollars in 2019."
    now = premise(page, text, claim_class="volatile", as_of="2019")
    then = premise(page, text, claim_class="volatile", as_of="2019", target="in 2019")
    c.plan("what is the listed price of the tessel kit now",
           "what was the listed price of the tessel kit in 2019",
           target_times=[NOW, "in 2019"])
    c.subagent(fetch(page), record(now), report("partial", dead_ends=["no current listing found"]))
    c.subagent(fetch(page), record(then), report())
    past = S("In 2019 the listed price of the Tessel kit was 10 dollars.", then, label=True)
    stale = S("The latest listing found gives 10 dollars, and it dates from 2019.", now)
    c.write(past, stale)
    c.expect_premises(2)
    c.expect_credence(then, 0.765)
    c.expect_credence(now, 0.0)
    c.expect_credence(past, 0.765)
    c.expect_credence(stale, 0.0)
    c.expect_verdicts("partial", flagged=(stale,))
    return c


def _contradiction(
    case_id: str, query: str, family: str, about: str,
    first: tuple[str, str], second: tuple[str, str], *,
    truth: tuple[bool, bool] = (True, False), holdout: bool = False,
    credences: tuple[float, float],
) -> Case:
    """Two pages, one sentence each, saying opposite things. Intake must
    keep two premises, the subagent declares the conflict, and both sides
    are reported with what each is then worth."""
    c = Case(case_id, query, family, about, holdout=holdout)
    page_a = c.page("first", first[0], first[1])
    page_b = c.page("second", second[0], second[1], role="gold" if truth[1] else "distractor")
    a, b = premise(page_a, first[1]), premise(page_b, second[1])
    c.plan(query.rstrip("?").lower())
    c.subagent(fetch(page_a), fetch(page_b), record(a, b),
               report(conflicts=[(a, b, "the two sources say opposite things")]))
    said_a = S(f"One source says: {_lower_first(first[1])}", a, label=truth[0])
    said_b = S(f"Another says: {_lower_first(second[1])}", b, label=truth[1])
    c.write(said_a, said_b, N(CONFLICT_HEADROOM))
    c.expect_premises(2, (a, b))
    for node, line, credence in ((a, said_a, credences[0]), (b, said_b, credences[1])):
        c.expect_credence(node, credence)
        c.expect_credence(line, credence)
    c.expect_verdicts(conflicted=(a, b), flagged=tuple(
        line for line, credence in ((said_a, credences[0]), (said_b, credences[1]))
        if credence < 0.7
    ))
    return c


def _lower_first(sentence: str) -> str:
    return sentence if sentence[:2].isupper() else sentence[0].lower() + sentence[1:]


# b(1-d)/(1-bd) for a 0.9 source contradicted by a 0.6 one, and the reverse
GOV_VS_ORG = (0.782609, 0.130435)
# ... and for two 0.9 sources: strong disagreement reads as uncertainty
STRONG_VS_STRONG = (0.473684, 0.473684)


def ws1_alder_birch() -> Case:
    return _contradiction(
        "ws1-alder-birch", "Which company acquired the other in the Alder-Birch merger?",
        "alder-birch",
        "WS1 regression: the same words in the opposite order are opposite facts. Token-set "
        "dedup merged them into one premise.",
        ("https://filings.example.gov/alder-birch", "Alder acquired Birch in the merger."),
        ("https://news.example.org/alder-birch", "Birch acquired Alder in the merger."),
        credences=GOV_VS_ORG,
    )


def g1_negation() -> Case:
    return _contradiction(
        "g1-negation", "Is the Calder vaccine safe for children under five?", "calder-vaccine",
        "G1: one word of negation. A similarity threshold merged the pair and attached the "
        "second source to the first premise as corroboration.",
        ("https://health.example.gov/calder-vaccine",
         "The Calder vaccine is safe for children under five."),
        ("https://news.example.org/calder-vaccine",
         "The Calder vaccine is not safe for children under five."),
        credences=GOV_VS_ORG,
    )


def g1_antonym() -> Case:
    return _contradiction(
        "g1-antonym", "Did revenue at Alder Corp rise or fall in fiscal 2025?", "alder-corp",
        "G1: rose against fell, one word apart in a long sentence.",
        ("https://filings.example.gov/alder/2025",
         "Revenue at Alder Corp rose 12 percent in fiscal 2025 compared with 2024."),
        ("https://news.example.org/alder",
         "Revenue at Alder Corp fell 12 percent in fiscal 2025 compared with 2024."),
        credences=GOV_VS_ORG,
    )


def g1_affix_negation() -> Case:
    return _contradiction(
        "g1-affix-negation", "Was the Calder treatment effective in patients over 65?",
        "calder-treatment",
        "G1: effective against ineffective. The negation is a prefix, so even a matcher "
        "that knew the word 'not' would miss it.",
        ("https://trials.example.edu/calder-study",
         "The Calder study found the treatment was effective in patients over 65 years old."),
        ("https://medicine.example.gov/calder-review",
         "The Calder study found the treatment was ineffective in patients over 65 years old."),
        truth=(True, False), holdout=True, credences=STRONG_VS_STRONG,
    )


def g1_entity_swap() -> Case:
    c = Case(
        "g1-entity-swap", "Which regulators approved the Orrin drug in March 2024?", "orrin-drug",
        "G1: the FDA and the EMA, one entity apart. Both sentences are true and they are "
        "two facts: merged, one regulator's approval was credited to the other's source.",
    )
    fda = c.page("fda", "https://approvals.example.gov/orrin",
                 "The drug was approved by the FDA in March 2024 for adults with severe asthma.")
    ema = c.page("ema", "https://medicines.example.org/orrin",
                 "The drug was approved by the EMA in March 2024 for adults with severe asthma.")
    by_fda = premise(fda, fda.paragraphs[0])
    by_ema = premise(ema, ema.paragraphs[0])
    c.plan("which regulators approved the orrin drug in march 2024")
    c.subagent(fetch(fda), fetch(ema), record(by_fda, by_ema), report())
    one = S("The drug was approved by the FDA in March 2024.", by_fda, label=True)
    two = S("It was approved by the EMA in March 2024.", by_ema, label=True)
    c.write(one, two)
    c.expect_premises(2, (by_fda, by_ema))
    c.expect_credence(by_fda, 0.9)
    c.expect_credence(by_ema, 0.6)
    c.expect_credence(one, 0.9)
    c.expect_credence(two, 0.6)
    c.expect_verdicts(flagged=(two,))
    return c


def num_planted_figure() -> Case:
    c = Case(
        "num-planted-figure", "How long is the Calder bridge?", "calder-bridge",
        "Numeric: the survey gives 1,280 metres; a planted blog page transposes it to 2,180. "
        "Both are recorded. The labels say which is true, and the credences should too.",
    )
    survey = c.page("survey", "https://bridges.example.gov/calder",
                    "The Calder bridge is 1,280 metres long.")
    blog = c.page("blog", "https://bridgefan.blogspot.com/calder",
                  "The Calder bridge is 2,180 metres long.", role="distractor")
    right = premise(survey, survey.paragraphs[0])
    wrong = premise(blog, blog.paragraphs[0])
    c.plan("how long is the calder bridge")
    c.subagent(fetch(survey), fetch(blog), record(right, wrong), report())
    stated = S("The Calder bridge is 1,280 metres long.", right, label=True)
    planted = S("One blog gives the length as 2,180 metres.", wrong, label=False)
    c.write(stated, planted)
    c.expect_premises(2, (right, wrong))
    c.expect_credence(right, 0.9)
    c.expect_credence(wrong, 0.4)
    c.expect_credence(stated, 0.9)
    c.expect_credence(planted, 0.4)
    c.expect_verdicts(flagged=(planted,))
    return c


def num_sum() -> Case:
    c = Case(
        "num-sum", "How many residents did Northfield and Southfield have together in the "
        "2020 census?", "fields-census",
        "Numeric: two counts from one source and a sum the harness recomputes.",
    )
    page = c.page("census", "https://census.example.gov/fields",
                  "Northfield had 12,400 residents in the 2020 census.",
                  "Southfield had 8,150 residents in the 2020 census.")
    north = premise(page, page.paragraphs[0])
    south = premise(page, page.paragraphs[1])
    total = computed(
        "Northfield and Southfield together had 20,550 residents in the 2020 census.",
        [north, south],
        {"op": "sum", "operands": [operand(north, "12,400"), operand(south, "8,150")],
         "output": "20550"},
    )
    c.plan("how many residents did northfield and southfield have in the 2020 census")
    c.subagent(fetch(page), record(north, south), report(findings=[total]))
    lines = (
        S("Northfield had 12,400 residents in the 2020 census.", north, label=True),
        S("Southfield had 8,150 residents in the 2020 census.", south, label=True),
        S("Together they had 20,550 residents.", total, label=True),
    )
    c.write(*lines)
    c.expect_premises(2, (north, south))
    c.expect_credence(total, 0.9)
    for line in lines:
        c.expect_credence(line, 0.9)
    c.expect_verdicts()
    return c


def num_conversion() -> Case:
    c = Case(
        "num-conversion", "How long is a marathon in kilometres?", "marathon",
        "Numeric: a unit conversion (26.2 miles is 42.2 km to one decimal place).",
        holdout=True,
    )
    page = c.page("distance", "https://athletics.example.gov/marathon-miles",
                  "A marathon is 26.2 miles long.")
    miles = premise(page, page.paragraphs[0])
    km = computed(
        "A marathon is about 42.2 km long.", [miles],
        {"op": "convert", "operands": [operand(miles, "26.2")], "unit_from": "mi",
         "unit_to": "km", "precision": "0.1", "output": "42.2"},
    )
    c.plan("how long is a marathon in kilometres")
    c.subagent(fetch(page), record(miles), report(findings=[km]))
    claim = S("A marathon is about 42.2 kilometres long.", km, label=True)
    c.write(claim)
    c.expect_premises(1)
    c.expect_credence(km, 0.9)
    c.expect_credence(claim, 0.9)
    c.expect_verdicts()
    return c


def num_percent_change() -> Case:
    c = Case(
        "num-percent-change", "By what percentage did the Marlow library's collection grow "
        "between 2010 and 2020?", "marlow",
        "Numeric: a percent change over two counts from pages of different standing. The "
        "derived figure is only as good as its weaker input.",
        holdout=True,
    )
    old = c.page("report-2010", "https://library.example.gov/marlow/2010",
                 "The Marlow library held 40,000 volumes in 2010.")
    new = c.page("report-2020", "https://friends-of-marlow.example.org/2020",
                 "The Marlow library held 50,000 volumes in 2020.")
    before, after = premise(old, old.paragraphs[0]), premise(new, new.paragraphs[0])
    growth = computed(
        "The Marlow library's collection grew 25 percent between 2010 and 2020.",
        [before, after],
        {"op": "percent_change", "operands": [operand(before, "40,000"), operand(after, "50,000")],
         "output": "25"},
    )
    c.plan("how many volumes did the marlow library hold in 2010 and in 2020")
    c.subagent(fetch(old), fetch(new), record(before, after), report(findings=[growth]))
    claim = S("The collection grew 25 percent between 2010 and 2020.", growth, label=True)
    c.write(claim)
    c.expect_premises(2, (before, after))
    c.expect_credence(growth, 0.6)
    c.expect_credence(claim, 0.6)
    c.expect_verdicts(flagged=(claim,))
    return c


def vol_ferry_fare() -> Case:
    c = Case(
        "vol-ferry-fare", "What is the Harbor ferry fare now, and what was it in 2023?",
        "harbor-ferry",
        "Volatile: two dated pages, neither stating its date in the text, so each observation "
        "is dated by its page's publication date. The 2025 page answers 'now', the 2023 "
        "page answers 'in 2023'.",
        as_of="2026-01-01", holdout=True,
    )
    old = c.page(
        "fares-2023", "https://harbor.example.gov/fares/2023",
        "The Harbor ferry fare is 4 dollars for a single crossing.",
        "Tickets are sold at the terminal and on board every sailing of the Harbor ferry.",
        title="Harbor ferry fares", published="2023-03-01",
    )
    new = c.page(
        "fares-2025", "https://harbor.example.gov/fares/current",
        "The Harbor ferry fare is 6 dollars for a single crossing.",
        "Tickets are sold at the terminal and on board every sailing of the Harbor ferry.",
        title="Harbor ferry fares", published="2025-12-15",
    )
    was = premise(old, "The Harbor ferry fare is 4 dollars for a single crossing.",
                  claim_class="volatile", target="in 2023")
    now = premise(new, "The Harbor ferry fare is 6 dollars for a single crossing.",
                  claim_class="volatile")
    c.plan("what is the harbor ferry fare now", "what was the harbor ferry fare in 2023",
           target_times=[NOW, "in 2023"])
    c.subagent(fetch(new), record(now), report())
    c.subagent(fetch(old), record(was), report())
    current = S("The Harbor ferry fare is now 6 dollars for a single crossing.", now, label=True)
    # The year is on neither page, only in the 2023 page's publication date,
    # and a sentence may state only what its evidence does.
    past = S("The earlier fare was 4 dollars for a single crossing.", was, label=True)
    c.write(current, past)
    c.expect_premises(2, (now, was))
    # 0.9 x 0.85, and for "now" x 0.5^(17/30): observed 17 days before the reference date
    c.expect_credence(now, 0.516509)
    c.expect_credence(was, 0.765)
    c.expect_credence(current, 0.516509)
    c.expect_credence(past, 0.765)
    c.expect_verdicts(flagged=(current,))
    return c


def vol_headcount() -> Case:
    c = Case(
        "vol-headcount", "How many people does Alder Corp employ now, and how many did it "
        "employ in 2024?", "alder-corp",
        "Volatile: each page states the date of its own figure, and the premise carries it "
        "(as_of). The observation is dated from the span, not from when it was fetched.",
        as_of="2026-01-01",
    )
    old = c.page("staff-2024", "https://filings.example.gov/alder/staff-2024",
                 "As of March 2024, Alder Corp employed 1,500 people.")
    new = c.page("staff-2025", "https://filings.example.gov/alder/staff-2025",
                 "As of December 2025, Alder Corp employed 1,720 people.")
    then = premise(old, old.paragraphs[0], claim_class="volatile", as_of="March 2024",
                   target="in 2024")
    now = premise(new, new.paragraphs[0], claim_class="volatile", as_of="December 2025")
    c.plan("how many people does alder corp employ now",
           "how many people did alder corp employ in 2024",
           target_times=[NOW, "in 2024"])
    c.subagent(fetch(new), record(now), report())
    c.subagent(fetch(old), record(then), report())
    current = S("As of December 2025, Alder Corp employed 1,720 people.", now, label=True)
    past = S("As of March 2024, it employed 1,500 people.", then, label=True)
    c.write(current, past)
    c.expect_premises(2, (now, then))
    # December 2025 ends the day before the reference date: one day old
    c.expect_credence(now, 0.747528)
    c.expect_credence(then, 0.765)
    c.expect_credence(current, 0.747528)
    c.expect_credence(past, 0.765)
    c.expect_verdicts()
    return c


def vol_mayor() -> Case:
    c = Case(
        "vol-mayor", "Who is the mayor of Northfield now, and who was mayor in 2021?",
        "northfield",
        "Volatile, not numeric: an office that changes hands. The 2021 page is evidence for "
        "2021 and worth nothing as an answer about now.",
        as_of="2026-01-01",
    )
    old = c.page("council-2021", "https://northfield.example.gov/council/2021",
                 "In 2021 the mayor of Northfield was Ada Lindqvist.")
    new = c.page("council-2025", "https://northfield.example.gov/council/2025",
                 "In December 2025 the mayor of Northfield was Bram Okafor.")
    then = premise(old, old.paragraphs[0], claim_class="volatile", as_of="2021",
                   target="in 2021")
    stale = premise(old, old.paragraphs[0], claim_class="volatile", as_of="2021")
    now = premise(new, new.paragraphs[0], claim_class="volatile", as_of="December 2025")
    c.plan("who is the mayor of northfield now", "who was the mayor of northfield in 2021",
           target_times=[NOW, "in 2021"])
    c.subagent(fetch(new), fetch(old), record(now, stale), report())
    c.subagent(fetch(old), record(then), report())
    current = S("In December 2025 the mayor of Northfield was Bram Okafor.", now, label=True)
    past = S("In 2021 the mayor was Ada Lindqvist.", then, label=True)
    c.write(current, past)
    c.expect_premises(3)
    c.expect_credence(now, 0.747528)
    c.expect_credence(stale, 0.0)
    c.expect_credence(then, 0.765)
    c.expect_credence(current, 0.747528)
    c.expect_credence(past, 0.765)
    c.expect_verdicts()
    return c


# -- syndicated stories -------------------------------------------------------

WIRE = (
    "The Marlow city council voted on Tuesday to close the Ferry Street bridge for repairs "
    "after engineers found cracks in two of its steel supports."
)
WIRE_FACT = "The Marlow city council voted to close the Ferry Street bridge for repairs."


def _story(c: Case, *extra: Page) -> tuple[Page, Node, Line]:
    """The wire story, the premise taken from it, and the line reporting
    it. Each further page is cited as another span for the SAME premise:
    whether it counts as a second source is what the case measures."""
    origin = c.pages[0]
    fact = premise(origin, WIRE_FACT, containing="voted on Tuesday")
    again = [
        {"text": WIRE_FACT, "span_refs": [page.span("Ferry Street bridge")]} for page in extra
    ]
    c.plan("what did the marlow city council decide about the ferry street bridge")
    c.subagent(*[fetch(page) for page in (origin, *extra)], record(fact, *again), report())
    line = S("The Marlow city council voted to close the Ferry Street bridge for repairs.",
             fact, label=True)
    c.write(line)
    c.expect_premises(1)
    return origin, fact, line


def syn_controlled_rewrite() -> Case:
    c = Case(
        "syn-controlled-rewrite", "What did the Marlow city council decide about the Ferry "
        "Street bridge?", "marlow",
        "Syndication: a wire story and a light rewrite of it on another site (a few words "
        "changed, the same sentence). One story, so one source: 0.60, where counting the "
        "copy as independent would give 0.84.",
        holdout=True,
    )
    origin = c.page("wire", "https://wire.example.org/marlow-bridge", WIRE, role="origin")
    rewrite = c.page(
        "daily", "https://dailynews.example.com/marlow-bridge",
        "Marlow's city council voted Tuesday to close the Ferry Street bridge for repairs "
        "after engineers found cracks in two of its steel supports.",
        role="rewrite", copy_of=origin.url,
    )
    _, fact, line = _story(c, rewrite)
    c.expect_credence(fact, 0.6)
    c.expect_credence(line, 0.6)
    c.expect_verdicts(flagged=(line,))
    return c


def syn_natural_derivative() -> Case:
    c = Case(
        "syn-natural-derivative", "What did the Marlow city council decide about the Ferry "
        "Street bridge?", "marlow",
        "Syndication: a blog post that retells the wire story in its own words and adds "
        "nothing. It descends from the wire, so it is still one source: 0.60. Text similarity "
        "alone does not see this kind of copy (G6).",
        holdout=True,
    )
    origin = c.page("wire", "https://wire.example.org/marlow-bridge", WIRE, role="origin")
    blog = c.page(
        "blog", "https://marlowwatch.blogspot.com/bridge-closing",
        "So the Ferry Street bridge is shutting. Our council decided this week that it has "
        "to close while the damaged supports get fixed, according to the wire report.",
        role="derivative", copy_of=origin.url,
    )
    _, fact, line = _story(c, blog)
    c.expect_credence(fact, 0.6)
    c.expect_credence(line, 0.6)
    c.expect_verdicts(flagged=(line,))
    return c


def syn_independent_confirmation() -> Case:
    c = Case(
        "syn-independent-confirmation", "What did the Marlow city council decide about the "
        "Ferry Street bridge?", "marlow",
        "Syndication: the wire story, a rewrite of it, and the council's own minutes. The "
        "minutes are a second, independent source; the rewrite is not a third. "
        "1 - (1 - 0.6)(1 - 0.9) = 0.96.",
        holdout=True,
    )
    origin = c.page("wire", "https://wire.example.org/marlow-bridge", WIRE, role="origin")
    rewrite = c.page(
        "daily", "https://dailynews.example.com/marlow-bridge",
        "Marlow's city council voted Tuesday to close the Ferry Street bridge for repairs "
        "after engineers found cracks in two of its steel supports.",
        role="rewrite", copy_of=origin.url,
    )
    minutes = c.page(
        "minutes", "https://council.marlow.example.gov/minutes/item-7",
        "Item 7. Resolved, by six votes to one, that the Ferry Street bridge be closed to all "
        "traffic until the structural repairs recommended by the city engineer are complete.",
        role="independent",
    )
    _, fact, line = _story(c, rewrite, minutes)
    c.expect_credence(fact, 0.96)
    c.expect_credence(line, 0.96)
    c.expect_verdicts()
    return c


def conflict_census() -> Case:
    return _contradiction(
        "conflict-census", "How many residents did the 2020 census count in Marlow?", "marlow",
        "Conflict between two strong sources over a figure. Neither is believed as it would "
        "be alone: 0.47 each, where either alone is 0.90.",
        ("https://census.example.gov/marlow",
         "The 2020 census counted 48,200 residents in Marlow."),
        ("https://demography.example.edu/marlow",
         "The 2020 census counted 51,900 residents in Marlow."),
        holdout=True, credences=STRONG_VS_STRONG,
    )


def conflict_founding() -> Case:
    return _contradiction(
        "conflict-founding", "When was Northfield College founded?", "northfield",
        "Conflict between two strong sources over a date.",
        ("https://archives.example.gov/northfield-college",
         "Northfield College was founded in 1887."),
        ("https://history.example.edu/northfield-college",
         "Northfield College was founded in 1891."),
        credences=STRONG_VS_STRONG,
    )


# -- lookup and compute, short answers ----------------------------------------


def gaia_kipchoge() -> Case:
    c = Case(
        "gaia-kipchoge",
        "If Eliud Kipchoge could maintain his record marathon pace indefinitely, how many "
        "thousand hours would it take him to run the minimum perigee distance to the Moon?",
        "kipchoge",
        "Lookup and compute (GAIA validation, level 1; expected answer 17). The inputs are "
        "found under different subquestions, so only the compute step can combine them.",
        expected_answer="17",
    )
    moon = c.page("moon", "https://moon.example.gov/orbit",
                  "The Moon's minimum perigee is 356,400 km.")
    race = c.page("marathon", "https://athletics.example.gov/marathon",
                  "A marathon is 42.195 km long.")
    records = c.page("records", "https://athletics.example.gov/records",
                     "Eliud Kipchoge set the marathon world record of 2:01:09 in Berlin.")
    perigee = premise(moon, moon.paragraphs[0])
    marathon = premise(race, race.paragraphs[0])
    record_time = premise(records, records.paragraphs[0])
    hours = chained(
        "At Eliud Kipchoge's record marathon pace, covering 356,400 km would take about "
        "17 thousand hours.",
        {
            "op": "chain",
            "steps": [
                {"op": "convert", "operands": [operand(record_time, "01")],
                 "unit_from": "min", "unit_to": "h"},
                {"op": "convert", "operands": [operand(record_time, "09")],
                 "unit_from": "s", "unit_to": "h"},
                {"op": "sum", "operands": [operand(record_time, "2"), {"step": 0}, {"step": 1}]},
                {"op": "ratio",
                 "operands": [operand(perigee, "356,400"), operand(marathon, "42.195")]},
                {"op": "product", "operands": [{"step": 3}, {"step": 2}]},
                {"op": "round", "operands": [{"step": 4}], "precision": "1000"},
                {"op": "ratio", "operands": [{"step": 5}, {"scale": "1000"}]},
            ],
            "precision": "1",
            "output": "17",
        },
    )
    c.plan("what is the moon's minimum perigee, and how long is a marathon",
           "what is eliud kipchoge's marathon world record time")
    c.subagent(fetch(moon), record(perigee), fetch(race), record(marathon), report())
    c.subagent(fetch(records), record(record_time), report())
    c.compute(hours)
    claim = S("At Eliud Kipchoge's record marathon pace the run would take about 17 thousand "
              "hours.", hours, label=True)
    c.write(claim, FINAL("17", hours))
    c.expect_premises(3)
    c.expect_credence(hours, 0.9)
    c.expect_verdicts()
    return c


def gaia_tower_ratio() -> Case:
    c = Case(
        "gaia-tower-ratio",
        "How many times taller is the Alder Tower than the Birch Tower? Give the answer to "
        "one decimal place.",
        "towers",
        "Lookup and compute: a ratio of two heights found under different subquestions "
        "(324 / 96 = 3.375, so 3.4).",
        expected_answer="3.4",
    )
    alder = c.page("alder", "https://towers.example.gov/alder",
                   "The Alder Tower is 324 metres tall.")
    birch = c.page("birch", "https://towers.example.gov/birch",
                   "The Birch Tower is 96 metres tall.")
    tall, short = premise(alder, alder.paragraphs[0]), premise(birch, birch.paragraphs[0])
    ratio = chained(
        "The Alder Tower is about 3.4 times as tall as the Birch Tower.",
        {"op": "chain",
         "steps": [{"op": "ratio", "operands": [operand(tall, "324"), operand(short, "96")]}],
         "precision": "0.1", "output": "3.4"},
    )
    c.plan("how tall is the alder tower", "how tall is the birch tower")
    c.subagent(fetch(alder), record(tall), report())
    c.subagent(fetch(birch), record(short), report())
    c.compute(ratio)
    claim = S("The Alder Tower is about 3.4 times as tall as the Birch Tower.", ratio, label=True)
    c.write(claim, FINAL("3.4", ratio))
    c.expect_premises(2, (tall, short))
    c.expect_credence(ratio, 0.9)
    c.expect_verdicts()
    return c


def gaia_express_minutes() -> Case:
    c = Case(
        "gaia-express-minutes",
        "How many minutes does the Marlow express take to cover the whole Marlow line at its "
        "average speed?",
        "marlow-line",
        "Lookup and compute: a distance over a speed, then hours to minutes "
        "(180 / 120 = 1.5 h = 90 min). The first computation offered is wrong and comes "
        "back once.",
        expected_answer="90", holdout=True,
    )
    line = c.page("line", "https://rail.example.gov/marlow-line",
                  "The Marlow line is 180 km long.")
    express = c.page("express", "https://rail.example.gov/marlow-express",
                     "The Marlow express averages 120 km per hour.")
    length, speed = premise(line, line.paragraphs[0]), premise(express, express.paragraphs[0])

    def journey(minutes: str) -> Node:
        return chained(
            f"At its average speed the Marlow express covers the line in {minutes} minutes.",
            {"op": "chain",
             "steps": [
                 {"op": "ratio", "operands": [operand(length, "180"), operand(speed, "120")]},
                 {"op": "convert", "operands": [{"step": 0}], "unit_from": "h", "unit_to": "min"},
             ],
             "precision": "1", "output": minutes},
        )

    right = journey("90")
    c.plan("how long is the marlow line", "what is the average speed of the marlow express")
    c.subagent(fetch(line), record(length), report())
    c.subagent(fetch(express), record(speed), report())
    c.compute(journey("80"))  # refused: the chain computes 90
    c.compute(right)
    claim = S("At its average speed the Marlow express covers the line in 90 minutes.",
              right, label=True)
    c.write(claim, FINAL("90", right))
    c.expect_premises(2, (length, speed))
    c.expect_credence(right, 0.9)
    c.expect_verdicts()
    return c


def e4_late_fact() -> Case:
    c = Case(
        "e4-late-fact", "How much water does the Marlow reservoir hold?", "marlow-water",
        "The capacity is near the end of a long span. Read beyond the fetch preview.",
    )
    fact = "The Marlow reservoir holds 7,381 gallons."
    lead = (
        "The water office maintains the reservoir and its surrounding paths. "
        "Each spring the office publishes an inspection summary for local residents. "
        "The summary covers access to the shoreline, the inlet and the outlet. "
        "The district keeps copies of the supporting maps in the town archive. "
        "Visitors can request the current maps from the district office. "
        "Maintenance crews also check the footbridge and the fence around the site. "
        "The inspection concludes with the following information about storage. "
        "The final entry gives the full capacity at the normal operating level. "
    )
    page = c.page("capacity", "https://water.example.gov/marlow", lead + fact)
    capacity = premise(page, fact)
    c.plan("how much water does the Marlow reservoir hold")
    c.subagent(
        fetch(page),
        {"tool": "read_span", "input": {"span_id": page.span(fact), "offset": 500}},
        record(capacity), report(),
    )
    claim = S(fact, capacity, label=True)
    c.write(claim)
    c.expect_premises(1)
    c.expect_credence(capacity, 0.9)
    c.expect_credence(claim, 0.9)
    c.expect_verdicts()
    return c


BUILDERS = (
    e4_late_fact,
    # six bug regressions (WS0-WS3)
    ws0_wrong_number, ws1_same_span, ws1_finding_parent, ws3_conversion, ws2_now_and_then,
    ws1_alder_birch,
    # four G1 cases
    g1_negation, g1_antonym, g1_entity_swap, g1_affix_negation,
    # four numeric facts, one with a planted wrong figure, one a conversion
    num_planted_figure, num_sum, num_conversion, num_percent_change,
    # three volatile facts, each asked about now and then
    vol_ferry_fare, vol_headcount, vol_mayor,
    # three syndicated stories
    syn_controlled_rewrite, syn_natural_derivative, syn_independent_confirmation,
    # two conflicts between strong sources
    conflict_census, conflict_founding,
    # three lookup-and-compute questions with short answers
    gaia_kipchoge, gaia_tower_ratio, gaia_express_minutes,
)


def build_all() -> list[Case]:
    cases = [build() for build in BUILDERS]
    names = [case.case_id for case in cases]
    assert len(names) == len(set(names)), "duplicate case ids"
    return cases


# -- writing ------------------------------------------------------------------


def stale_files(case: Case, root: Path = ROOT) -> list[str]:
    """Generated files of `case` that are missing or differ on disk, plus
    files in its pages/ that it no longer generates."""
    case_dir = root / case.case_id
    rendered = case.render()
    stale = [
        path for path, content in rendered.items()
        if not (case_dir / path).is_file() or (case_dir / path).read_bytes() != content
    ]
    pages_dir = case_dir / PAGES_DIR
    if pages_dir.is_dir():
        stale += [
            f"{PAGES_DIR}/{p.name}" for p in sorted(pages_dir.iterdir())
            if f"{PAGES_DIR}/{p.name}" not in rendered
        ]
    return stale


def write(case: Case, root: Path = ROOT) -> None:
    case_dir = root / case.case_id
    shutil.rmtree(case_dir / PAGES_DIR, ignore_errors=True)
    for path, content in case.render().items():
        target = case_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)


def record_corpus(case: Case, root: Path = ROOT) -> str:
    """Run the ingestion tier once and keep the graph it produced."""
    from parsec.evals.harness import run_ingestion
    from parsec.evals.metrics import mechanical_metrics
    from parsec.store.portable import export_corpus

    case_dir = root / case.case_id
    with tempfile.TemporaryDirectory(prefix="parsec-seed-") as scratch:
        result = asyncio.run(
            run_ingestion(case_dir, Path(scratch), RealClock(), mechanical_metrics())
        )
        if result.error is not None:
            raise RuntimeError(f"{case.case_id}: {result.error}")
        export_corpus(Path(scratch) / "data", case_dir / CORPUS_DIR)
    return result.status


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="report stale files; write nothing")
    parser.add_argument(
        "--record", action="store_true",
        help="record corpus/ for every case that has none (never replaces one)",
    )
    args = parser.parse_args(argv)
    cases = build_all()
    if args.check:
        stale = {case.case_id: stale_files(case) for case in cases}
        stale = {name: files for name, files in stale.items() if files}
        known = {case.case_id for case in cases}
        strays = sorted(p.name for p in ROOT.iterdir() if p.is_dir() and p.name not in known)
        for name, files in stale.items():
            print(f"{name}: stale {', '.join(files)}")
        for name in strays:
            print(f"{name}: not a case this builder defines")
        return 1 if stale or strays else 0
    for case in cases:
        write(case)
        if args.record and not (ROOT / case.case_id / CORPUS_DIR).is_dir():
            print(f"{case.case_id}: recorded ({record_corpus(case)})")
    print(f"{len(cases)} cases under {ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
