# Parsec implementation brief for trustworthy research runs

**Revised 13 December 2026** after a second review. Supplements [IMPLEMENTATION_BRIEF.md](IMPLEMENTATION_BRIEF.md) and replaces its open items (section 6, G4–G8, and the `claim_credence` 4 follow-up) with the single order in section 3. The settled decisions in that brief's section 8 still hold, except where section 2 of this brief changes one explicitly.

**Baseline.** `main` at `1380612`: G2 and G3 are merged, and the E10 comparator fixes were folded into G3 (PR #63), so PR 1 below is done. The step-by-step implementation of PRs 2–10 is in [RESEARCH_HARNESS_PR_PLAN.md](RESEARCH_HARNESS_PR_PLAN.md), which also corrects three statements made here (its section 4).

## 1. Summary

Parsec's evidence graph, narrow tool boundary, separate writer and frozen recordings are sound, and they stay. The gaps are places where a run that looks successful can mislead the user. The worst is that **agents cannot read most of the evidence they fetch** (E4). Fix that and the other answer-correctness defects before adding agent autonomy or large infrastructure.

Both reviews agree on the following:

- The first draft of this brief proposed too much. Crash recovery, a budget reservation service, a shared runtime builder and adaptive planning are deferred until measurements justify them (section 6).
- Replay defects get narrow fixes first. The original redesigns (sealed runs, wave-level staging) are fallbacks.
- The writer's 1.25× allowance stays, but the code must keep to it, and the user must see it.
- G11's definition of `done` stays. A stricter one is a new, versioned behaviour level.
- G2 works as intended: it tests ingestion and scoring, not research. Measuring research quality needs a separate suite (section 4, PR 8).
- The first draft's 6.5/10 score is withdrawn. It was an equal-weight engineering grade and should not drive priorities.

### Findings and who verified them

Each finding is an existence proof that the failure can happen, not an estimate of how often. "Code" means the cause was confirmed by reading the source or calling it directly. "Repro" means the failure was reproduced end to end.

| ID | Finding | Verified |
|---|---|---|
| E1 | An empty writer draft, or a report where every factual sentence is tagged `[narrative]`, ends `done` with zero claims checked | Consistent with the code: the sentence check only constrains narrative sentences that carry numbers or quotes |
| E2 | Signs and grouped decimals are lost. `_NUMBER_RE` (`verify/containment.py`) has no sign, so `-12,400` reads as `12400`. It stops at the comma group, so `3,260.5` and `3,260.9` both read as `3260` | Code, via `extract_numbers` |
| E3 | A sentence that swaps subject and object, or is negated, passes with its original citation, and both scores stay at 1.0 | Consistent with the code: containment compares numbers and quotes only |
| E4 | Spans are up to 1,600 characters, and the indexer merges chunks until they reach 400 (`span_indexer.MAX_CHARS`/`MIN_CHARS`; a document's last span can be shorter). `fetch` and `search_within` show only the first 200 characters of each, and no tool reads more. Premises about later text are recorded from text the agent never saw. The seed suite cannot detect this, because all of its spans are 168 characters or shorter | Code |
| E5 | A later search that updates the shared search cache makes an earlier session's replay diverge | Repro (external), regression test |
| E6 | Reversing the completion order of parallel workers changes premise IDs and breaks replay | Repro (external), regression test |
| E7 | Judging a finished session breaks its replay projection, although the answer bytes are identical | Repro (external), regression test |
| E8 | `make_case_from_session` copies the whole data directory, so unrelated sessions and blobs end up in exports | Code (`shutil.copytree`) |
| E9 | With limits of 6 turns and $0.0075, one writer repair produced 7 turns and $0.0105 (40% over), and the run ended `done`. The documented allowance is 25% | Repro (external, twice). Code shows the 1.25× allowance is deliberate; the overrun beyond it is not |
| E10 | `--strict --allow-added` accepts a new case that errors, a metric relabelled advisory in the newer run, a duplicate case ID that hides a drop, and a drop under 1e-6 (deltas are rounded to 6 decimals) | Repro, all four, on `1f4a8e2` |

The external regression tests for E5–E7 are not in the repo yet. Their PRs start by committing them as `xfail(strict=True)` in `tests/regression/test_known_defects.py`, following the 0.2.1 convention.

## 2. Decisions

| Question | Decision |
|---|---|
| What does `done` promise? | G11 stands: every planned subquestion answered. A stricter rule (evidence-backed rows and a substantive report, section 4, PR 6) becomes a new behaviour level for new sessions, and old sessions replay under their recorded level. When a check fails, the status line names it |
| The 1.25× writer allowance | Kept, so a report is still written when the budget is nearly spent. It becomes a visible `RunConfig` field (default 1.25, recorded per session and stripped from the replay projection; not a `Budgets` field, which the original brief's rule 12 forbids), it is enforced before each call so the cap holds, and any use of it is shown in the status line and JSON |
| What can be exported? | The selected session and the rows it references. Including other sessions requires an explicit flag |
| When does evidence raise confidence? | Only when it supports the same proposition and comes from an independent origin. Calibrated ranges stay hidden until a held-out validation supports them (G5) |
| Replay defects | A narrow fix with a regression test first. Escalate to the original redesign only if the narrow fix fails its tests |

## 3. PR sequence

| # | PR | Gate |
|---|---|---|
| 1 | **G3, plus the comparator fixes (E10)** | The three G3 acceptance tests pass, and E10's four cases fail with reasons a machine can read |
| 2 | **Readable spans (E4)** | A fact stored at character 560 of a 593-character span can be read and recorded |
| 3 | **Signed and decimal quantities (E2)** | `-5` ≠ `5`; `3,260.5` ≠ `3,260.9`; `10–20` stays a range |
| 4 | **Export scope (E8)** | No unrelated session's data appears in the exported bytes |
| 5 | **Budget enforcement (E9)** | The 7th turn is never dispatched, and spend stays within the allowance |
| 6 | **Evidence-backed completion (E1) and claim checks (E3)**, behind a new behaviour level | E1 cannot end `done`. Neither E3 example earns full support |
| 7 | **`claim_credence` 4**: intake records contradictions between subquestions | rose/fell from two subagents is linked by a `contradicts` edge and discounted |
| 8 | **Research eval suite** (pilot) | Disabling search measurably hurts the discovery tasks |
| 9 | **Replay fixes E5, E6, E7**, one PR each, in any gap between PRs 2–8 | Each regression test passes. The frozen recordings replay unchanged |
| 10 | **G4–G8**, with independence and calibration folded into G5 and G6 | As in the original brief |

PRs 2–5 are independent of one another and can land in any order. PR 2 comes first because every later measurement of research quality depends on it.

## 4. Work packages

### PR 1 · Fix the G3 comparator gaps (E10)

`evals/regression.py`, `tests/unit/test_comparator.py`, `.github/workflows/ci.yml`.

- Validate both payloads before building lookups. Reject duplicate case IDs, duplicate metric names, unknown directions and non-finite scores, and name the reason.
- Take each metric's tier from the **base** run's manifest. A metric that is mechanical in the base and advisory in the head is reported as a tier change and fails under `--strict`.
- Under `--allow-added`, a new case passes only if it has no error.
- Compute `worse` from the unrounded scores. Round only for display.
- CI: if the head run fails or writes no output, the job fails, even on a bootstrap PR. Upload the results file even when the job fails.

### PR 2 · Let agents read the evidence they fetch (E4)

`tools/` (new `read_span.py`), `tools/fetch.py`, `tools/search_within.py`, the subagent tool set.

- A new `read_span(span_id, offset=0, length)` tool returns span text from an offset, with a hard length cap, a `next_offset` and an explicit end marker. It accepts only spans from documents visible to the calling stream, the rule `search_within` uses. `record_premises` does not check this today (it accepts any span ID in the corpus), so it gets the same rule at this level.
- `search_within` previews centre on the matched text, not the start of the span.
- The tool schemas and the subagent prompt change, so this is a new behaviour level (`span_reading` 1) with pinned prompt hashes. At level 0, the old tool set and previews stay byte-identical.
- Add a seed case whose answer sits past character 500 of a long span. The A1 tier then exercises the read.

Deferred from the first draft: separating content identity from observation identity, scope checks on redirects, and an enforced offline mode. This PR still corrects README line 136, which calls `--search-fixtures` "fully offline": the fixtures replace search results only, and fetching pages still goes to the network.

### PR 3 · Read signed and decimal quantities correctly (E2)

`verify/containment.py`, plus every caller of `extract_numbers` and `canonical_number`.

- One versioned parser returns the sign, the exact `Decimal` value and the raw token. It handles grouped decimals and the Unicode minus, and tells a range dash from a minus.
- Intake, deduplication, the sentence check and short answers all go through it. A change of sign blocks a premise merge.
- New sessions get it through a behaviour level. Frozen recordings must still replay byte-identically.
- Tests: the gate cases above, percent vs percentage points, valid thousands separators, and property tests for symmetry.

Deferred: full unit, currency and period identity. Add it if the research suite shows wrong answers caused by unit confusion.

### PR 4 · Scope case creation and export (E8)

`evals/case.py::make_case_from_session`, `store/portable.py`.

- Replace the directory copy with a walk that starts from the session's rows and follows references to events, ledger, coverage, graph nodes and edges, documents, spans and blobs. Write the result into a fresh database in a temporary directory, and publish it atomically.
- `eval export-case` checks the scope of cases made by the old path and refuses an unscoped one unless `--full-archive` is given.
- Tests: the E8 marker never appears in the exported bytes; a document shared by two sessions is exported once; an interrupted export leaves the destination unchanged; a scoped case imports and replays in an empty directory.

### PR 5 · Keep the budget within the documented allowance (E9)

`loop/agent.py`, `gateway/pricing.py`.

- Before every model call, writer repairs included, check `settled + worst-case cost of the next call <= cap × allowance`. Estimate the worst case from the request's input tokens and `max_tokens` at the effective price. If no repair fits, return the marked draft with `partial` and the reason.
- A writer repair counts against the turn cap. If none can run, the run ends `partial` with the reason rather than going over the cap.
- A run that used the allowance can still be `done`, but `--json` reports `budget_allowance_used` and the status line shows it.
- Behaviour-levelled. Old sessions replay under the old accounting.

Deferred: a shared reservation service, fixed-point accounting across concurrent calls, and separate budgets for analysis work.

### PR 6 · Evidence-backed completion and claim checks (E1, E3)

`loop/status.py`, `loop/citations.py`, `verify/containment.py`, `evals/support.py`. New behaviour level (`run_status` 2).

- An empty or headings-only draft goes through the existing single repair, then ends `partial`.
- A narrative sentence that makes a factual assertion with no number or quote is labelled unverified in the output, and its row counts as unrepresented. The level-1 rule (numbers and quotes must cite) still applies.
- A planned row is answered at level 2 only if at least one final claim cites evidence from that row's own stream, or from a recorded carry-over or recovery.
- For E3, the claim-support check compares subject, polarity and value against the cited span for directly extracted facts. An explicit mismatch goes back for repair. An unclear paraphrase stays uncertain and is shown, not failed. Classifier-only results remain advisory, as T9 requires.
- Report structural completion (`done`) and semantic support as separate fields.

Ship the completion half first if the claim-support half proves large. They have separate acceptance tests.

### PR 7 · `claim_credence` 4

As specified in the original brief (section 4, G1 follow-up). Contradictions can currently be declared only between premises one subagent recorded (`_fold_in`, `loop/agent.py`), so intake must record `contradicts` edges itself when a premise from another subquestion has the same subject and the opposite polarity or value. Use PR 3's parser to compare the values.

### PR 8 · Research eval suite (pilot)

`evals/research/` (separate from the G2 seed suite), `evals/metrics.py`.

The 25 A1 runs make no searches, by design. This suite measures research:

| Tasks | What varies | What is measured |
|---|---|---|
| 6 discovery | Unknown URLs, query variants, plausible distractors | Gold URL recall, relevant passage shown, redundant searches |
| 6 evidence | Long spans, tables, signed quantities, syndicated and conflicting sources | Correct extraction, source independence |
| 6 dependent | A first finding determines the next lookup | Intermediate facts, final exact match |

- Use a frozen corpus with deterministic search ranking, so runs compare directly. Populate the gold before running any model.
- Use scripted controls to check the metrics themselves: a disabled search tool must lower discovery, a removed fact must lower recall, a reversed claim must lose support.
- Live trials (three per task) wait for G4's suite-wide cost cap and need a spending limit you approve separately.
- Open-report tasks and blinded synthesis scoring come later.

### PR 9 · Focused replay fixes (E5, E6, E7)

Each PR starts by committing the external regression test as a strict xfail.

- **E5.** Replay reads each search's results from the session's own record of that call, matched by stream and call ordinal, and never from the shared cache row. Record what's needed for that at search time. The frozen recordings must still replay.
- **E6.** A premise ID must not depend on which worker finishes first. Narrow fix: within a wave, deduplicate against the evidence committed before the wave plus the worker's own writes, then resolve duplicates between workers at the join, in plan order. Old sessions keep the join behaviour they recorded with.
- **E7.** Replay compares the projection up to and including `SESSION_FINISHED`. Judge events after it are an analysis record, so they are allowed and listed in the replay output, and any other later event is still an error.

Fallbacks, if a narrow fix fails its test: the sealed-run design and the wave-level staging design from the first draft (07 and 08).

### PR 10 · G4–G8

Unchanged from the original brief, section 6, with these additions:

- **G4.** Nightly live evals get a suite-wide `--max-usd` cap that counts every repetition and the judge. Skipped cases mark the comparison incomplete. Run them only from trusted branches.
- **G5 and G6** take in independence and calibration. The retelling in `syn-natural-derivative` must count once (0.60, not 0.76), and an independent source must still add support. An unrelated span must not raise credence. Fit calibration only on independently adjudicated labels, held out by `source_family`. Publish inconclusive results as inconclusive.
- **G7** gets the runtime-builder extraction only where it falls out of splitting `agent.py`.
- **G8** stays separate from correctness changes.

## 5. Rules for every change

- Each fix lands with its reproduction first, as a strict xfail.
- Visible behaviour changes go through `LEGACY_BEHAVIOUR`/`CURRENT_BEHAVIOUR` with a `RunConfig` field. New prompt bytes get pinned hashes. Never edit frozen prompt text, tool schemas or wire models.
- All six frozen recordings (`demo`, `full`, `parallel`, `refresh`, `v020`, `v021`) replay byte-identically after every PR, and the G2 A2 graphs stay frozen. A deliberate score change names the case, updates its `expect` in a reviewed change, and records the before and after.
- Tests that read console output compare plain text (`Text.from_ansi(...).plain`), because CI runs with colour forced on and off.
- Run `eval compare --strict --allow-added` against the PR base on every PR (the G3 job does this).

## 6. Deferred until measurements justify them

| Item | Why deferred | What would bring it back |
|---|---|---|
| Checkpointing and crash recovery | Little value for a single-user CLI | Users losing long runs to crashes |
| Budget reservation service | PR 5's check before each call covers the reported overrun | Overruns from concurrent calls |
| Shared runtime builder | Part of G7, not a correctness fix | G7 itself |
| Adaptive replanning | The baseline (PR 8) must show a gap first | Dependent tasks failing because the plan was fixed in advance |
| OCR, file inputs, extra providers, connectors | No measured need yet | Research-suite failures traced to missing evidence types |
| Full observation-identity model and offline mode | PR 2 and PR 9 cover the reported defects | Replay or provenance failures beyond E5–E7 |

## 7. Release checklist

```sh
uv run --locked ruff check src tests
uv run --locked mypy
uv run --locked pytest -ra
uv run --locked parsec eval run evals/cases --tier harness --out head.json
uv run --locked parsec eval compare base.json head.json --strict --allow-added
```

Generate `base.json` with the base commit's own code and cases. Before a release, also run the suite with colour forced on and off, check that old databases import and replay, and update the README and `docs/` contracts for status, budget and export.
