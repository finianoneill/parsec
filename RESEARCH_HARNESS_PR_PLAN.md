# Parsec research-harness PR plan

**13 December 2026.** This is the step-by-step implementation plan for [RESEARCH_HARNESS_IMPLEMENTATION_BRIEF.md](RESEARCH_HARNESS_IMPLEMENTATION_BRIEF.md). Read the brief first: it says *why*, and this plan says *how*, PR by PR.

**Baseline.** `main` at `1380612` (G3 merged, version `0.2.2.dev0`). PR 1 of the brief (G3 and the E10 comparator fixes) is done. This plan starts at PR 2.

Line numbers below are as of `1380612` and will drift. Function and class names are the stable reference.

---

## 0. How to work

Every PR follows these rules. They come from the two briefs and from failures already seen in this repo's CI.

1. **Branch first.** Branch from an up-to-date `main` as `feature/<short-name>`. Never commit to `main`. Check the branch before each commit: the owner merges PRs and switches branches between sessions.
2. **Reproduce first.** The first commit adds the defect's test to `tests/regression/test_known_defects.py` (or a focused new test module), asserting the *correct* behaviour and marked `@pytest.mark.xfail(strict=True, reason="<ID>")`. The fix commit removes the marker. A strict xfail that starts passing fails the suite, so a fix can't land by accident or leave its marker behind.
3. **Behaviour versions.** Any change to prompts, tool schemas, the events a run journals, node IDs or answer bytes goes behind a behaviour key:
   - Add the key to `LEGACY_BEHAVIOUR` (value `0`, or the current level) and to `CURRENT_BEHAVIOUR` in `src/parsec/config.py`, with a matching `RunConfig` field. During development the new value is a string such as `"1-dev"`. The release PR (section 3, PR 8) turns it into an integer.
   - Branch in code with `behaviour_level(self.config.<key>)`. `test_behaviour_versions.py` enforces that the key sets match.
   - Keys in `LEGACY_BEHAVIOUR` are stripped from replay projections automatically, through `BEHAVIOUR_FIELDS`.
   - Never add fields to `Budgets`. It is nested, it is not stripped, and a new field would break every old recording. Any other new `RunConfig` field needs an explicit `config.pop(...)` in `_strip_volatile` (`src/parsec/store/event_log.py`).
4. **Prompts and schemas.** Never edit frozen prompt text, tool schemas or wire models. Add new constants and select them by level. Pin new hashes in `tests/unit/test_prompt_golden.py`: add the new pieces to the `-dev` golden set. `test_every_prompt_piece_is_pinned` checks the key set exactly.
5. **Recordings.** All **six** frozen recordings (`tests/fixtures/recordings/{demo,full,parallel,refresh,v020,v021}`) must replay byte-identically after every PR (`tests/integration/test_frozen_recordings.py`). The G2 seed-suite A2 graphs (`evals/cases/*/corpus/`) are frozen too. Never regenerate them to clear a failure.
6. **Seed suite.** `tests/integration/test_seed_suite.py` pins every case's exact scores (`KNOWN_SHORTFALLS`, `PERFECT`). A deliberate score change updates the case's `expect` through `evals/build_cases.py`, never by hand-editing `case.json`, and the PR description shows the before and after values.
7. **Console output in tests.** Compare plain text: `" ".join(Text.from_ansi(out).plain.split())`. CI runs with `FORCE_COLOR=1` and with `NO_COLOR=1`. Rich wraps long lines differently depending on the temp path, and highlights numbers, so escape codes end up inside asserted strings.
8. **New loop code goes in new modules**, not in `loop/agent.py` (2,127 lines). Precedents are `loop/compute.py`, `loop/turns.py` and `loop/status.py`.
9. **Before pushing,** run all of these, and paste the results in the PR description:
   ```sh
   uv run --locked ruff check src tests
   uv run --locked mypy
   FORCE_COLOR=1 uv run --locked pytest -q </dev/null
   NO_COLOR=1   uv run --locked pytest -q </dev/null
   uv run --locked parsec eval run evals/cases --tier harness --out head.json
   ```
   CI also runs `eval compare base.json head.json --strict --allow-added` against the PR base. That comparison fails on any per-case score drop, so plan expectation changes deliberately.
10. **One concern per PR.** Docs (`docs/*.md`, `README.md`) and the `CHANGELOG.md` "Unreleased" entry land in the same PR as the code. End commit messages with the attribution line the owner specifies.

---

## 1. Sequence

| # | Branch | Gap | Behaviour key | Depends on |
|---|---|---|---|---|
| 2 | `feature/read-span` | E4 | `span_reading` 1 | — |
| 3 | `feature/quantities` | E2 | `quantities` 1 | — |
| 4 | `feature/scoped-export` | E8 | none (export format stays 1) | — |
| 5 | `feature/budget-enforcement` | E9 | `budget_enforcement` 1 | — |
| 6a | `feature/evidence-backed-done` | E1 | `run_status` 2 | — |
| 6b | `feature/claim-check` | E3 | `claim_check` 1 | 3 (uses the quantity parser) |
| 7 | `feature/cross-sq-contradictions` | `claim_credence` 4 | `claim_credence` 4 | 3 |
| 8 | `release/v0.3.0` | Release | Turns `-dev` values into integers | 2–7 |
| 9a | `feature/replay-search-pins` | E5 | none (replay-only) | — |
| 9b | `feature/replay-judge-boundary` | E7 | none (replay-only) | — |
| 9c | `feature/parallel-intake` | E6 | `parallel_intake` 1 | — |
| 10 | `feature/research-suite` | Research eval pilot | none | 2, 3 |
| 11 | `feature/g4-nightly-evals` | G4 | none | 10 |
| 12 | `feature/g6-source-independence` | G6 | `claim_credence` 5 if adopted | 10 |
| 13 | `feature/g5-calibration` | G5 | none | 12 |
| 14 | `feature/g7-*` (several) | G7 | none | gate in place |
| 15 | `chore/g8-*` (two) | G8 | none | after 0.3.0 ships |

PRs 2, 3, 4, 5 and 6a are independent and can be done in any order. Do PR 2 first: every later measurement of research quality depends on it. PRs 9a and 9b are small and can fill gaps between the others. 9c is larger and goes after the release.

---

## 2. The PRs

### PR 2 · Let agents read the evidence they fetch (E4)

**What's wrong today:**
- `tools/fetch.py` shows each span as `text[:PREVIEW_CHARS]` with `PREVIEW_CHARS = 200`.
- `tools/search_within.py` (around line 145) also shows `[:200]` from the start of the span, not around the match.
- Spans are built by `retrieval/span_indexer.py`: paragraphs are merged until they reach `MIN_CHARS = 400` and cut at `MAX_CHARS = 1600`. So most of each span is never shown.
- No tool reads more of a span.
- `RecordPremisesTool.run` (`tools/record_premises.py`, around line 360) checks only `self.spans.get(ref)`, a lookup across the whole corpus. Nothing checks that the stream ever saw the span. (The brief's statement that it does is wrong; this PR adds the check.)

**Steps:**

1. **xfail test.** In `tests/regression/test_known_defects.py`, add `test_e4_text_late_in_a_span_can_be_read_and_recorded`.
   - Use a scripted subagent and a mock-transport page with one 593-character paragraph whose unique fact sits after character 560.
   - The subagent calls `fetch`, then `read_span(span_id, offset=500)`, then `record_premises` quoting the late fact.
   - Assert the read result contains the fact and the premise is recorded.
   - Add a second xfail: at the new level, `record_premises` rejects a span ID from a document the stream cannot see.
2. **Behaviour key.** Add `span_reading` (legacy 0, current `"1-dev"`) to `config.py` with the `RunConfig` field.
3. **`ReadSpanTool`** in a new `tools/read_span.py`:
   - Input: `span_id: str`, `offset: int = 0`, `length: int = 800`, with `length` capped at 1200.
   - Output: `[span_id offset–end of total] <text>` followed by `next_offset: N`, or the marker `(end of span)`.
   - Visibility: the span's `doc_hash` must be in `visible_doc_hashes(ctx)`, the same function `search_within` uses (`tools/search_within.py` around line 55: the stream's own fetches plus streams that completed before it started). Otherwise return an error that names the rule.
   - Journal the full text through the existing `ToolRegistry._record` path, so replay is byte-stable.
4. **Register the tool by level, in every entry point.** There is no central subagent registry. The tool list is built separately in five places:
   - `cli.py` (around 507–515)
   - `replay.py` (around 88–96)
   - `fork.py` (around 99–107)
   - `refresh.py` (around 315–323)
   - `evals/runner.py` (around 242–247)

   Add one helper, `tools.subagent_tools(config, provider) -> list[Tool]`, that includes `ReadSpanTool` only at `span_reading >= 1`, and call it from all five. Replay and fork must pass the *recorded* config so old sessions get the old tool set.
5. **Centred previews.** In `search_within`, at level 1, centre the 200-character preview on the first matched query term (BM25 tokens `[a-zA-Z0-9]+`), with `…` on whichever sides were clipped. At level 0, keep the old `[:200]` bytes exactly.
6. **Fetch output hint.** At level 1, add a new constant line to the fetch output: `Previews show the first 200 characters; use read_span to read a span in full.` Select it by level. Don't edit the old output.
7. **Visibility at intake.** At level 1, `record_premises` rejects a `span_ref` whose `doc_hash` is not in `visible_doc_hashes(ctx)`, with an error that names the rule. The level-0 path is unchanged.
8. **Subagent prompt.** Add one sentence to the subagent system prompt through a new versioned constant, selected in `prompts.subagent_system` the way `_SUBAGENT_SUBMIT_RULE` is (around `loop/prompts.py:239` and `:308–317`): "Read a span in full with read_span before recording a premise from text you have not seen."
9. **Goldens.**
   - In `tests/unit/test_prompt_golden.py`, `_tool_schemas` (around line 129) hard-codes the four tools. Make it level-aware, so `tool:read_span` and the changed `req:subagent:*` hashes appear only in the current `-dev` set.
   - The 0.1.0, 0.2.0 and 0.2.1 sets must stay identical.
10. **Seed case.**
    - Add `e4-late-fact` to `evals/build_cases.py`: one long-paragraph page, with a script that fetches, calls `read_span`, records the late fact, and submits.
    - Regenerate the generated files. Record its `corpus/` once.
    - Update the case-count assertion `test_the_suite_is_the_twenty_five_cases_the_builder_defines`, and the README and `docs/evals.md` counts.
    - The A1 phase-keyed script must include the `read_span` reply.
11. **README.** Fix line 136. It calls `--search-fixtures` "fully offline", but fixtures replace search only; fetch still goes to the network on a cache miss (`retrieval/fetcher.py`, `Fetcher.fetch`). Say that, and show the replay-mode command for a genuinely offline run.

**Tests:**
- Unit tests for `ReadSpanTool`: offsets, the end marker, the length cap, an unknown span, an invisible document, offsets past the end.
- Centred-preview tests.
- A level-0 byte-identity test for the `search_within` and `fetch` outputs.
- `record_premises` visibility tests.

**Acceptance:**
- E4's test passes.
- The six recordings replay byte-identically.
- The seed suite passes with 26 cases.
- The prompt goldens for older releases are unchanged.

**Pitfalls:**
- Tool output text is hashed into replay blobs. Any change at level 0 breaks old recordings.
- `ToolRegistry` sorts tools by name, so `read_span` lands between `fetch` and `record_premises` in the schema list. That's fine, but it is why the `req:subagent:*` hashes change.

### PR 3 · Read signed and decimal quantities correctly (E2)

**What's wrong today:**
- `_NUMBER_RE` in `verify/containment.py` (line 21) has no sign, and it stops at a comma group:
  - `-12,400` reads as `'12400'`;
  - `3,260.5` and `3,260.9` both read as `'3260'`.
- `extract_numbers` feeds intake containment and dedup.
- `_DUP_TOKEN_RE = [a-z0-9]+` in `verify/propositions.py` drops signs, so `-5` and `5` give equal tokens *and* equal number sets, and `near_duplicate` merges them at every level.
- The sentence-level parser (`_SENTENCE_NUMBER_RE`, `canonical_number`, `sentence_numbers`) already handles signs and decimals. Two parsers disagree.

**Steps:**

1. **xfail tests.**
   - `test_e2_signed_figure_is_not_contained_in_unsigned` (intake rejects a premise saying `-12,400` cited to a span saying `12,400`).
   - `test_e2_grouped_decimals_differ` (`3,260.5` vs `3,260.9` are not near-duplicates).
   - `test_e2_negative_and_positive_are_not_merged`.
2. **Behaviour key.** Add `quantities` (legacy 0, current `"1-dev"`).
3. **New module `verify/quantities.py`.**
   - `Quantity(raw, start, end, value: Decimal, is_range_bound: bool)`.
   - `parse_quantities(text) -> list[Quantity]`. Rules:
     - The sign comes from `-` or `−` (U+2212) only when it directly precedes a digit and is not between two digits or letters. So `10–20`, `10-20` and `COVID-19` are not negative.
     - A range dash between two numbers marks both as range bounds.
     - Comma groups may have a decimal part: `3,260.5` → `3260.5`.
     - Exclude span IDs (reuse the existing span-ID stripping), `sq-` IDs and list markers (reuse `_LEADING_MARKUP_RE`).
   - `canonical_values(text) -> set[str]` returns canonical `Decimal` strings, the same canonical form as `canonical_number`.
4. **Route callers through one function, selected by level.**
   - Add `number_set(text, level)` in `containment.py`: level 0 returns `extract_numbers(text)` (frozen, unchanged); level 1 returns `quantities.canonical_values(text)`.
   - Update every caller to pass the session's `quantities` level:
     - `tools/record_premises.py`: the `_session_premises` dedup set (around 177), the new premise's `known` entry (around 450), `check_containment` for intake (around 378) and `_corroborate` (around 278);
     - `verify/propositions.py` `near_duplicate` (around 126 and 130): add a `quantities_level: int = 0` parameter;
     - `verify/structural.py` `_check_containment` (around 470 and 478), so `parsec verify` rechecks stored sessions under their own level.
   - `check_containment` and `check_premise_verbatim` get a `level` parameter, defaulting to 0.
   - The sentence check (`check_sentence`, `sentence_numbers`) already handles signs. Leave it, but add tests showing that `-5` vs `5` fails there.
5. **No behaviour change at level 0.** The existing unit tests in `test_containment.py` and `test_propositions.py` must pass unchanged.

**Tests:**
- The gate cases: `-5`≠`5`, `3,260.5`≠`3,260.9`, `10–20` stays two range bounds, `COVID-19` is not `-19`, the Unicode minus, valid thousands separators (`12,400` = `12400`).
- Hypothesis property tests: canonicalisation is idempotent, and comparison is symmetric.
- An intake test: a premise saying `-12,400` cited to `12,400` is rejected at level 1 and accepted at level 0 (pinning the old behaviour).

**Acceptance:** the E2 tests pass, the six recordings replay unchanged, and the seed suite scores unchanged. If a seed case's score moves, investigate before changing the expectation.

**Deferred:** units, currency, and percent vs percentage points. Add them only if the research suite (PR 10) shows wrong answers caused by unit confusion.

### PR 4 · Scope case creation and export to one session (E8)

**What's wrong today:**
- `evals/case.py` `make_case_from_session` (around 188–204) runs `shutil.copytree(source_data_dir, case_dir/"data")`: every session and every blob.
- The CLI's `_eval_make_case` (`cli.py`, around 1536) only uses `session_id` to read the query.
- `store/portable.py` `export_corpus` exports every row of every table in `PORTABLE_TABLES`, and every blob under `blobs/`.
- In the schema, `documents`, `cache_index`, `spans`, `search_cache` and `robots_cache` are shared across sessions and have no `session_id`. Sessions reach documents, spans and blobs only through IDs inside JSON payloads; there is no foreign-key path.

**Steps:**

1. **xfail test** `test_e8_case_contains_only_its_session`.
   - Record session A, add an unrelated session B whose query, document text and blob contain a unique marker, then `eval make-case A` and `eval export-case`.
   - Assert the marker appears nowhere in the exported bytes: grep every file under `corpus/`.
2. **Reference walker** in a new module `store/scope.py`. `session_closure(conn, blobs, session_ids) -> Closure` collects:
   - rows from the session-keyed tables (`sessions`, `events`, `nodes`, `edges`, `coverage`, `notebook`, `ledger`) for those sessions;
   - document hashes from `FETCH_PERFORMED` event payloads (`doc_hash`) and from SourceSpan node payloads; then the `documents`, `cache_index` and `spans` rows for those hashes;
   - blob SHAs:
     - `sessions.answer_blob`;
     - `documents.raw_blob` and `text_blob`;
     - every string value matching `^[0-9a-f]{64}$`, at any depth, in the session's event and node payloads, that exists in the blob store (covers `response_blob`, `full_blob` and any later key);
   - `search_cache` rows whose `(provider, normalize_query(query))` matches a `search_broad` tool call in the session's `TOOL_CALL` events;
   - `robots_cache` rows for the domains of the included documents.
   - Parent sessions (refresh and fork): check the `sessions` columns for a parent reference. If one exists, the closure lists the parents in `Closure.parents` but includes them only when asked.
3. **Scoped export.** Add `export_session_corpus(data_dir, session_ids, corpus_dir, *, include_parents=False, force=False)` to `store/portable.py`. It reuses the existing writer (staging directory, atomic rename, canonical encoding, `FORMAT_VERSION = 1`, manifest), filtered by the closure. Add `"scope": {"sessions": [...]}` to the manifest. Import ignores unknown manifest keys, or must be made to.
4. **`make_case_from_session` writes `corpus/` directly**, through the scoped export, instead of copying `data/`. `copy_corpus` already falls back to `import_corpus` when `data/` is missing (`evals/case.py`, around 171–185), so runs work unchanged. Pass `session_id` explicitly from `_eval_make_case`.
5. **`eval export-case`** on a case that still has an old `data/` directory: if `data/` holds more than one session, refuse with a message, unless `--full-archive` (a new flag) is given.
6. **Preview.** `eval make-case --dry-run` prints the session IDs, row counts per table, blob count, hosts and whether replay is possible. Nothing is written.

**Tests:**
- The E8 marker test.
- A document shared by two sessions is exported once and only with a session that uses it.
- A refresh chain: without the flag the parent is listed and excluded; with it, included.
- An interrupted export (monkeypatch a failure mid-staging) leaves the destination unchanged.
- A scoped case imports into an empty directory and `run_replay` matches.
- The existing `tests/integration/test_portable_corpus.py` tests stay green: byte-stable export, every table exported or declared derived.
- The make-case users in `test_m5_exit.py`, `test_m8_exit.py` and `test_short_answers.py` still pass.

**Acceptance:** E8's test passes, the scoped case replays, and full-archive export is unchanged.

### PR 5 · Keep budgets within the documented allowance (E9)

**What's wrong today:**
- Turns:
  - Only `_gate()` (`loop/agent.py`, around 2041) checks the turn cap, and it holds back exactly one turn for the writer (`_turns_held_back`, around 309).
  - `_writer_phase` (around 1516) and `_cite_check_with_repair` (around 1993) increment `self.turns` without checking the cap.
  - So a run limited to 6 turns can make 7 when the writer repairs, and the max-tokens continuation (around 1567) can make more.
- Spend:
  - `_writer_gate` (around 2083) raises only when the *settled* spend reaches `max_usd * 1.25`, and nothing estimates a call's cost before sending it (`gateway/pricing.py` has only `compute_cost` from actual usage).
  - So spend just under the allowance passes the gate, the repair settles above it, and the reported repro ends 40% over.
- Status: the decision at around `agent.py:495–500` never considers overruns, so the run ends `done`.

**Steps:**

1. **xfail tests** in a new module `tests/regression/test_budget_enforcement.py`:
   - `test_e9_writer_repair_cannot_exceed_the_turn_cap`: `max_turns=6`, and a scripted writer whose first draft fails the sentence check. Assert `turns <= 6` and that the repair is skipped with a recorded reason.
   - `test_e9_spend_stays_within_the_allowance`: `max_usd=0.0075`, with scripted usage and prices that make the repair's worst case exceed 1.25×. Assert the spend never passes `max_usd × allowance` and the status is not `done`.
2. **Behaviour key.** Add `budget_enforcement` (legacy 0, current `"1-dev"`).
3. **The allowance as a visible setting.**
   - `RunConfig.writer_allowance: float = 1.25`. Not a `Budgets` field (rule 3).
   - Pop it in `_strip_volatile`.
   - Add `--writer-allowance` to `ask`, `fork` and `refresh`.
   - At level 0 the code keeps using the literal 1.25.
4. **Pre-call estimate.**
   - Add `estimate_max_cost(model, input_tokens, max_tokens, prices) -> Decimal` to `gateway/pricing.py`. It uses the input price × input tokens plus the output price × `max_tokens`, at the effective price (including any cache-write price).
   - Input tokens come from the request: reuse `_writer_estimate` (around `agent.py:1615`, chars per token) or the adapter's token counter if one exists. Err on the high side.
   - Add `budget_check(ledger, config, est) -> str | None` to a new module `loop/budget.py`. It returns a reason when `settled + est > max_usd × allowance` (writer calls) or `> max_usd` (research calls).
5. **Gate the writer calls at level 1.**
   - In `_writer_gate`, `_writer_phase` and `_cite_check_with_repair`, check `self.turns + 1 <= max_turns` and `budget_check(...)` before every writer, continuation and repair call.
   - If the repair can't run, keep the draft and mark the failing sentences unverified through the existing `mark_unverified` path. Record the reason ("writer repair skipped: turn cap" or "…: spend allowance").
   - If even the first writer call can't run, take the existing `BudgetExceeded` → `_best_effort_answer` path.
6. **Status.**
   - At level 1, a run whose repair was skipped for budget is `partial`, with the reason in `unresolved`.
   - A run that went over `max_usd` but stayed within the allowance can still be `done`, but `ANSWER_EMITTED` gains `budget_allowance_used: true`. That changes events, so it goes behind the level.
   - `--json` reports `budget_allowance_used`, and the footer shows `used writer allowance ($X of $Y cap)`.
7. **Research side.** At level 1, `_gate()` also uses `budget_check` with the next subagent call's estimate. This keeps the research phase from spending the writer's reserve.

**Tests:**
- The E9 tests.
- One expensive next call that is refused before it is sent.
- An unknown model, where the estimate falls back to the most expensive known price and the reason is labelled "estimate".
- Turn cap 1 and 2 edge cases.
- Level 0 unchanged: the existing `tests/unit/test_agent_gates.py`, `test_cost_gate.py`, `test_wall_deadline.py` and `test_halt.py` stay green.

**Acceptance:** the turn count never exceeds `max_turns` at level 1, and spend never exceeds `max_usd × writer_allowance` by more than the estimate's error, which the test pins at zero with scripted usage.

**Deferred:** the reservation service for concurrent calls, and analysis budgets.

### PR 6a · Completion must be backed by evidence (E1)

**What's wrong today:**
- The status decision (`loop/agent.py`, around 495–500) is `done` iff `not partial and check.ok and vreport.ok and not unanswered and answered`.
- An empty draft gives `segment_answer("") == []`. That makes `check.ok`, `claims = 0` and `vreport.ok` all pass, so the run is `done`.
- A report where every sentence is `[narrative]` has zero claims, and passes the same way.
- `_writer_phase` doesn't check for an empty response.
- The eval metrics `citation_faithfulness` and `claim_support` return `None` for zero claims, so evals don't see it either.

**Steps:**

1. **xfail tests** on the `num-sum` seed case's pages and script: (a) a writer reply of empty text; (b) a reply where every sentence is tagged `[narrative]`. Both must end `partial` at the new level.
2. **Behaviour level.** `run_status` 2 (current `"2-dev"`).
3. **Representation map.** Add `represented_rows(conn, session_id, claims, coverage) -> dict[sq_id, list[claim_id]]` to `loop/status.py`.
   - A planned row is represented when at least one non-narrative claim cites, directly or through findings, a premise or finding that came from that row's stream.
   - Stream ownership comes from:
     - Finding nodes added in `_fold_in`, which know their `sq_id`;
     - premise nodes through the stream of their `NODE_ADDED` event, and of any `extracts` corroboration edge from another stream;
     - computed findings from the compute step, which cover the rows of their leaf premises.
   - Recovered rows (`sq-cov-*`, `sq-gap-*`) count for the row they were written back to (G11 decision 2).
4. **Status at level 2**, computed in `loop/status.py` and called from `agent.run`. `done` additionally requires:
   - `claim_count >= 1`;
   - every planned answered row represented;
   - and the existing conditions.
   Otherwise the run is `partial`, and `ANSWER_EMITTED` gains `unrepresented: [sq_id…]`.
5. **Empty or layout-only drafts.**
   - At level 2, a draft with no non-structure segments goes through the existing single repair, with a new repair-template constant: "Your report contained no sentences…". The repair runs only if budget allows (PR 5's check, if merged; otherwise the existing gate).
   - If it is still empty, the run is `partial` with reason `empty report`.
   - Check the draft *before* `_build_appendix` adds its "no supported claims" line.
6. **Reporting.**
   - `cli.format_coverage` appends `· 2 rows unrepresented`.
   - `--json` carries `unrepresented`.
   - The README status definition is updated, and the changelog notes that `refresh` and `watch` will report `partial` more often.
7. **Evals.** A zero-claim report scores `citation_faithfulness = 0.0` (not `None`) when the case expects claims (`expect` has a claim count). Gate this on the case declaring a claim count, so other cases don't change.

**Tests:**
- The two E1 cases.
- A good citation plus a narrative-only row (partial).
- Carried evidence (a premise corroborated from a sibling stream counts for both).
- A recovered row, a short computed answer covering its inputs, and the `cited-only` yes/no answers (G12 decision 5), which stay done.
- The seed suite must still score `num-sum` as `done`.

**Acceptance:** E1 can't end `done`. The six recordings replay, and old sessions keep their recorded status.

**The approval gate** (brief 03, last paragraph) moves to its own PR only if a reproduction shows dispatch without approval. Write that test first. If it passes on `main`, drop the item.

### PR 6b · Check what the writer claimed (E3)

**What's wrong today:**
- `check_sentence` (`verify/containment.py`, around 160) compares numbers and quotes only; its docstring says it doesn't catch swapped entities or wrong directions.
- `MechanicalSupportChecker` (`evals/support.py`, around 42) grades by content-word *set* overlap, so word order and polarity don't count.
- The only polarity check is `_has_negation` parity in `verify/nli.py` (`LexicalGroundedChecker`, around 69 and 123), and that runs only for premises, as an advisory.
- No role-order check exists anywhere.

**Steps:**

1. **xfail tests** on the `num-sum` pages: (a) a claim that attributes Northfield's count to Southfield, citing the Northfield premise; (b) a negated true sentence keeping its citation. Neither may earn full support or pass as a verified claim at the new level.
2. **Behaviour key.** Add `claim_check` (legacy 0, current `"1-dev"`).
3. **New module `verify/claim_check.py`.** `check_claim(claim_text, cited_texts) -> ClaimCheck(verdict: "consistent" | "mismatch" | "uncertain", reason)`, purely deterministic:
   - **Polarity:** the negator parity of the claim must equal that of the best-matching cited text. Reuse the negator list from `verify/nli.py` and extend it with the affix forms from the G1 test set (`in-`, `un-`, `non-` against a small reviewed lexicon).
   - **Value:** use PR 3's `parse_quantities`. Every quantity in the claim must equal one in the cited text, or be the recomputed output of a cited `computes` finding.
   - **Roles:** take the capitalised multi-word names in the claim and the cited text (a deterministic regex, no model). If both name the same two entities in the opposite order around the same verb token, the verdict is `mismatch`. If the names differ (a different subject), it is `mismatch` only when the cited text names exactly one entity of that kind and the claim names a different one. Otherwise `uncertain`.
   - Anything the rules can't decide is `uncertain`, never `mismatch`.
4. **Writer path at level 1.**
   - In `loop/citations.py` `check_citations`, add a problem for each `mismatch`, so it goes through the existing single repair. If it persists, it is marked unverified.
   - `uncertain` claims are listed in the appendix under "not mechanically checked", and never fail.
   - T9 holds: no classifier output gates anything.
5. **Separate the scores.**
   - Add a mechanical metric `claim_consistency` in `evals/metrics.py`: the fraction of claims that are not `mismatch`, direction higher.
   - Keep `claim_support` unchanged as the legacy series.
   - Report structural completion (`done`) and semantic support separately in `--json`: `claims_mismatched` and `claims_uncertain`.
6. **Measure before gating.** Build a labelled test set, `tests/fixtures/claim_check_pairs.json`, of at least 60 pairs: role swaps, changed dates, negations, valid paraphrases, two facts in one span, multi-input arithmetic.
   - A test asserts zero false `mismatch` verdicts on the valid paraphrases.
   - Report the false-accept rate in the PR description.

**Acceptance:** neither E3 example earns full consistency, there are no false mismatches on the paraphrase set, and the seed suite is unchanged except for the new metric. The new metric enters through `--allow-added`.

### PR 7 · `claim_credence` 4: contradictions across subquestions

**What's wrong today:**
- A `contradicts` edge comes only from a subagent's `submission.conflicts` (`_fold_in`, `loop/agent.py` around 1474).
- `_extract_submission` (around 1315–1332) and `loop/turns.py` (around 100–108) reject conflicts naming premises the subagent didn't record.
- Intake (`tools/record_premises.py`, `run`) adds a non-matching premise without comparing it to premises from other streams.
- So rose/fell recorded by two subagents are never linked.

**Steps:**

1. **xfail test.** Two scripted subagents on different subquestions record "Exports rose in 2023" and "Exports fell in 2023" from different documents. Assert a `contradicts` edge between them, and that the claim citing either is discounted (`conflicted=True`, credence below the undiscounted value).
2. **Behaviour level.** `claim_credence` 4 (current `"4-dev"`).
3. **New module `verify/contradiction.py`.** `contradicts(a_text, b_text, quantities_level) -> str | None` returns the reason, or `None`. Rules, applied to content-token sequences (`verify/propositions.py` `content_tokens`):
   - **Polarity:** the sequences are identical after removing negators, and the negator parity differs.
   - **Antonym:** the sequences are identical except for exactly one position, where the two tokens form a pair in a reviewed closed list (`rose/fell`, `increased/decreased`, `rise/fall`, `above/below`, `higher/lower`, `more/less`, `won/lost`, `gained/lost`, `before/after`). Keep the list in the module and pin it with a test.
   - **Value:** the sequences are identical with numbers removed, and the quantity sets differ (PR 3's parser).
   - Anything else is `None`. This must never fire on G1's merge-equivalent variants (case, punctuation, articles).
4. **Intake hook.** In `record_premises.run`, at level 4, after the dedup miss and before adding the new premise (around 420–445):
   - Compare it against `known` premises whose `NODE_ADDED` stream differs from the current stream.
   - For each match, add a `contradicts` edge with actor `harness` and payload `{"note": reason, "source": "intake"}`, journaled in the current stream.
   - Same-stream pairs stay the subagent's job.
5. **Credence.** No change. `compute_credences` already discounts `contradicts` pairs (`verify/credence.py`, `_resolve_conflicts`, including supersession for mutable dated facts).
6. **Order sensitivity.** Whichever premise is recorded second creates the edge, but the edge ID hashes `src|dst|type`. Normalise the pair (sorted node IDs) so the edge ID is the same either way. Under parallel workers, which stream journals the edge still depends on timing (that is E6, fixed in PR 9c). Note this in the PR.

**Tests:**
- rose/fell across subquestions gets an edge; the same pair within one stream gets no intake edge.
- A value conflict gets an edge; article and case variants never do.
- A dated mutable pair is superseded, not discounted.
- The G1 `DIFFERENT_FACTS` set: each pair gets an edge or no edge, as expected (decide per pair in the test).

**Acceptance:** the seed cases `conflict-census` and `conflict-founding` are unchanged, or deliberately updated with before and after values. A new seed case, `g1-rose-fell-split`, records the pair from two subquestions.

### PR 8 · Release 0.3.0

1. Turn the `-dev` values into integers: `span_reading` 1, `quantities` 1, `budget_enforcement` 1, `run_status` 2, `claim_check` 1, `claim_credence` 4.
2. Add `V0_3_0` and `GOLDEN_V0_3_0` to `tests/unit/test_prompt_golden.py`, including `tool:read_span`, the new subagent rule, the empty-report repair constant and `req:*`. Update the assertion that `CURRENT_BEHAVIOUR` equals the newest pinned release.
3. Record `tests/fixtures/recordings/v030/` with a new `record_fixtures_v030.py`. It must include:
   - a `read_span` call;
   - a signed figure;
   - a writer repair skipped for budget;
   - an unrepresented row ending `partial`;
   - an intake `contradicts` edge.

   Update the `NAMES` assertion in `test_frozen_recordings.py` from six to seven.
4. Update the changelog. Bump `pyproject.toml` and `src/parsec/__init__.py` to `0.3.0`, and tag `v0.3.0` after the merge.

### PR 9a · Replay reads each search from the session's own record (E5)

**What's wrong today:**
- `search_cache` has `PRIMARY KEY (provider, query_norm)` (`db/schema.sql`, around 115): one row for the whole database.
- `CachedSearchProvider.search` (`retrieval/providers.py`, around 148–174) reads that row in REPLAY mode, and in RECORD mode overwrites it with `INSERT OR REPLACE`.
- Each session already journals its own hits: `TOOL_RESULT.full_blob` is a content-addressed blob of `{"query", "hits"}` (`tools/base.py` `_record`). But replay (`replay.py`, around 93–95) doesn't use it.
- The frozen recordings all use the `fixture` provider, so CI never exercised this path.

**Steps:**

1. **xfail test** in `tests/integration/test_replay_search_pins.py`: commit the external reviewer's E5 test.
   - Record session A with a cached provider (mock HTTP, like `tests/integration/test_m7_exit.py`).
   - Replay it (passes).
   - Record session B with the same query but a different result title.
   - Replay A again. It must still pass.
2. **Search pins**, copying the fetch pattern (`Fetcher.pin`, `retrieval/fetcher.py` around 104–119; `replay.py` around 116–125):
   - Add `CachedSearchProvider.pin(stream, query_norm, hits)`, a per-(stream, query) deque.
   - In REPLAY mode, consume a pin when one exists; otherwise fall back to the shared row, so pre-change behaviour is preserved for sessions with no recorded blob.
   - In `run_replay`, walk the original's `TOOL_CALL`/`TOOL_RESULT` events for `search_broad`, load `full_blob`, and pin its `hits` for that stream in order.
3. **Fork.** `fork.py` pins only the searches in the recorded prefix.
4. **No behaviour key.** Recording is unchanged and replay output is identical whenever the cache wasn't mutated. Confirm the six recordings and `test_m7_exit.py` pass.

**Acceptance:** the E5 test passes, and a repeated identical query with different live results replays each call with its own hits.

### PR 9b · Judging a finished run doesn't break its replay (E7)

**What's wrong today:**
- `verify/judge_pass.py` `judge_pass` (around 55–118) appends `JUDGE_SCORED` events after `SESSION_FINISHED`. It also runs a direct `UPDATE edges SET payload_json`, which is not journaled.
- `run_replay` compares the whole-log projection (`replay.py`, around 156–158), so a judged session's replay always fails `projections_match`.

**Steps:**

1. **xfail test.** Commit the external reviewer's E7 test: replay `ws1-finding-parent`, run a scripted judge pass (`tests/unit/test_judge_pass.py` shows how to script it), replay again, and assert `projections_match`.
2. **Projection boundary.** Add `EventLog.projection(session_id, *, through_finish: bool = False)`. With `True`, each stream's events after that session's `SESSION_FINISHED` are cut.
   - `SESSION_FINISHED` is in the orchestrator stream.
   - Other streams can't legitimately emit after it. Assert that, and report any such event as a divergence.
3. **Post-run events.**
   - In `run_replay`, compare with `through_finish=True`.
   - Then list the original's post-finish events. Allow only `JUDGE_SCORED` (an explicit allow-list constant) and report them as `post_run_annotations: N`. Any other post-finish event type fails replay as an unexpected mutation.
4. **Judge edge payloads.** Journal the edge `judge_score` merge as part of `JUDGE_SCORED` (it already carries `score`). Leave the `UPDATE` in place, and make sure nothing in replay reads edges as part of the comparison. If something does, compare edges with `judge_score` stripped.

**Acceptance:**
- The E7 test passes.
- An unexpected post-finish event still fails replay.
- The six recordings are unchanged (none was judged).

### PR 9c · Premise IDs don't depend on which worker finishes first (E6)

**What's wrong today:**
- Premise IDs are content hashes (`ids.node_id`), and `DagStore.add_node` uses `INSERT OR IGNORE`.
- During a parallel wave, `record_premises` deduplicates against `_session_premises(sid)`, which reads *all* premises in the session, including those a still-running sibling just recorded.
- So the second worker to record a paraphrase gets "already recorded … cite this ID", and its tool text, later prompts and `NODE_ADDED` stream all depend on timing.
- Replay scripts only the join order (`SUBAGENT_JOINED`), not intake interleaving.

**Steps:**

1. **xfail test.** Commit the external reviewer's E6 test: two parallel workers record one shared fact (a level-3 duplicate) from different documents, the first fetch is delayed 40 ms, and replay runs under the reversed completion order. Use a controlled barrier, not a sleep, so the test doesn't depend on machine speed.
2. **Behaviour key.** Add `parallel_intake` (legacy 0, current `"1-dev"`). It goes into the next release after 0.3.0.
3. **Wave snapshot at level 1.**
   - When `_run_parallel` (`loop/agent.py`, around 884) starts a wave, record the set of premise node IDs committed so far (`wave_base`).
   - In `record_premises`, at level 1, deduplicate only against premises in `wave_base`, plus premises added by the *current stream*.
   - A sibling's in-flight premises are invisible, so each worker records its own node, even when two are near-duplicates.
4. **Merge at the join.**
   - After the wave, in join order (already deterministic and scripted on replay), for each pair of premises from *different* streams in the wave that are near-duplicates under the session's dedup level: keep the earlier-in-plan-order premise as canonical, and add an `equivalent` edge (a new edge type, actor `harness`) from the other to it.
   - Credence treats `equivalent` premises as one fact with the union of their spans, the same as `_corroborate` does today. Implement that in `verify/credence.py` by collapsing `equivalent` groups before scoring.
   - Don't rewrite node IDs. That keeps every journaled tool output valid.
5. **Old sessions.** Level 0 keeps the shared-view deduplication. Note in the docs that level-0 parallel sessions can diverge on replay if they are re-run with different timing. That's the existing defect, kept for compatibility.

**Tests:**
- E6 under both completion orders.
- Identical spans, complementary spans, conflicting statements (with PR 7, the pair gets a `contradicts` edge, not `equivalent`), a failed worker and a cancelled wave.
- One, two and five workers.
- Each fact is counted once in credence.

**Acceptance:** E6 replays under reversed order, and the `parallel` frozen recording still replays (it is level 0).

### PR 10 · Research eval suite (pilot)

The 25 G2 seed cases make no searches by design. They test ingestion and scoring. This suite measures research.

**Steps:**

1. **Layout:** `evals/research/cases/<id>/{case.json, pages/, queries.json}` and `evals/research/build.py`, kept separate from `evals/cases/`, so the G3 gate's seed suite is untouched.
2. **A deterministic corpus search provider.**
   - `CorpusSearchProvider` in `retrieval/providers.py` (name `corpus`) ranks the case's `pages/` with BM25, reusing `tools/search_within.bm25_rank`, with ties broken on URL.
   - Pages are served by `httpx.MockTransport`, as A1 does (`evals/harness.py`).
   - The same inputs always give the same ranking.
3. **Eighteen tasks** in three groups, written with gold *before* any model run:

   | Group | Tasks | What varies |
   |---|---|---|
   | Discovery | 6 | Gold page reachable only through a query variant; plausible distractors |
   | Evidence | 6 | Late facts in long spans (needs PR 2), tables, signed quantities (PR 3), syndicated copies, conflicting sources |
   | Dependent | 6 | A first finding determines the next query or calculation |

   Each task's `case.json` fills in `must_find`, weighted nuggets with contradiction patterns, `expected_answer` where it applies, gold spans, `source_family` and `holdout`.
4. **Metrics** in `evals/metrics.py`, each mechanical with a declared direction:
   - `gold_url_recall`;
   - `relevant_passage_shown`, from the trajectory: did a gold span's relevant offset range reach the model;
   - `redundant_searches` (lower is better);
   - `intermediate_fact_recall` (dependent tasks).
5. **Scripted controls**, as `tests/integration/test_research_suite.py`. These prove the metrics move. They don't measure Parsec:
   - a script that never searches scores 0 on `gold_url_recall`;
   - removing a required fact lowers nugget recall;
   - a reversed claim loses `claim_consistency` (PR 6b);
   - a correct abstention on an unanswerable task earns credit.
6. **CLI.** `parsec eval run evals/research/cases --tier live` works with the corpus provider. No scheduled runs yet: they wait for PR 11's spend cap.
7. **Docs.** Add a `docs/evals.md` section. Say plainly that no baseline exists until live runs are approved.

**Acceptance:** the scripted controls pass, the suite builds from a clean clone, and the G3 gate is unaffected.

### PR 11 · G4: nightly live evals with a suite-wide spend cap

1. **`eval run --max-usd X`:** a suite-wide cap across cases, repetitions (`--runs`) and the judge.
   - Track spend from each case's ledger totals.
   - Before starting a case, estimate its worst case as the case budget's `max_usd × writer_allowance`. If that won't fit, skip the case.
   - Results carry `status: "skipped"` and `skip_reason`.
   - The comparator treats a skipped case as missing (a coverage problem). That's already true for absent cases; add a test for explicit skips.
2. **`.github/workflows/eval-live.yml`:**
   - Triggers: a nightly `schedule`, plus `pull_request: types: [labeled]` for the label `run-evals`, restricted to branches in this repository (`if: github.event.pull_request.head.repo.full_name == github.repository`).
   - Never `pull_request_target`.
   - `persist-credentials: false` on checkout.
   - Secrets only in this workflow.
   - Write the paired comparison against the last nightly artifact to `$GITHUB_STEP_SUMMARY`.
   - Not a required check.
3. **Spend:** the default cap is something the owner approves. Put a placeholder in the workflow and ask in the PR description.

### PR 12 · G6: source independence

1. **A measurement script, `evals/independence.py`.** It scores clustering on the `syn-*` seed cases plus new controls:
   - an unrelated second span;
   - a strongly worded contradiction;
   - two outlets relying on one primary document;
   - two independent measurements.

   It compares `verify/syndication.cluster_spans`, a masked-skeleton fingerprint (numbers and names masked, then shingled) and an entity-novelty test, and reports false merges and false splits per method.
2. **Commit `evals/reports/source-independence.md`** with the numbers and the decision.
3. **If a method is adopted,** it becomes `claim_credence` 5 in a following PR. Acceptance:
   - `syn-natural-derivative` scores 0.60 (remove its `KNOWN_SHORTFALLS` entry);
   - the independent source still adds support;
   - an unrelated span can't raise credence.

### PR 13 · G5: calibration on held-out families

1. **`parsec calibrate`** gains `--train/--holdout` partitioning by `source_family`. All repetitions of a task stay in one partition.
2. **Labels:**
   - fit only on `claim_labels` (independently set, exact claim text from scripted tier-A reports);
   - never on `_harvest_labels` (`evals/runner.py`, around 290): those come from the mechanical support grade and aren't independent;
   - report the number of unmatched labels.
3. **Report:**
   - raw and calibrated Brier, smooth ECE, label counts, and a family-bootstrap interval on the held-out split;
   - commit it to `evals/reports/calibration.md`;
   - with around 25 cases the interval will be wide, so say so.
   - Suppress user-facing calibrated ranges when the held-out count is below a stated minimum.

### PR 14 · G7: break up `agent.py` and `cli.py`

Do this only once the gate has been green for several PRs. Each extraction is its own PR, a pure move with no behaviour change. The gate and the six recordings prove it.

1. `loop/writer.py`: `_writer_phase`, `_writer_complete`, `_cite_check_with_repair`, `_build_appendix`.
2. `loop/waves.py`: `_run_parallel`, `_subagent_task`, `_fold_in`.
3. `loop/gates.py`: `_gate`, `_writer_gate`, `_fair_turn_cap`, `_coverage_headroom` (merge with PR 5's `loop/budget.py`).
4. `runtime.py`: one builder for the registry, provider, fetcher and adapter, replacing the five copies in `cli.py`, `replay.py`, `fork.py`, `refresh.py` and `evals/runner.py`. PR 2's `subagent_tools` helper is its first piece.
5. `cli/` package: split `cli.py` (1,717 lines) by command group (`ask`, `eval`, `session`, `calibrate`).

### PR 15 · G8: tooling (two PRs, after 0.3.0 ships)

1. **Generics ratchet.** Enable `disallow_any_generics` for the strict packages and fix the bare generics. The `pyproject.toml` comment says 54; the original brief counted 94. Recount first, and update the comment.
2. **`ruff format`.**
   - One formatting-only PR, with `.git-blame-ignore-revs` listing its commit.
   - Run the full suite: the golden-hash tests show whether any prompt literal changed. If one did, exclude that file or line from formatting rather than changing its hash.
   - Add `ruff format --check` to the lint job.

---

## 3. Deferred, with what would bring each back

| Item | Bring it back when |
|---|---|
| Checkpointing and crash recovery | Users lose long runs to crashes |
| Budget reservation service | Concurrent calls overrun after PR 5 |
| Adaptive replanning | Research-suite dependent tasks fail because the plan was fixed in advance |
| OCR, file inputs, extra providers, connectors | Research-suite failures trace to missing evidence types |
| Full observation-identity model and an enforced offline mode | Provenance or replay failures beyond E5–E7 |
| Units, currency and percentage points in quantities | Research-suite wrong answers trace to unit confusion |
| Sealed-run and wave-staging redesigns | PR 9b or 9c's narrow fix fails its tests |

## 4. Corrections to the brief this plan relies on

- There are **six** frozen recordings, not five (`demo`, `full`, `parallel`, `refresh`, `v020`, `v021`).
- `record_premises` does **not** check that a span was shown to the stream. It accepts any span ID in the corpus. PR 2 adds the check, using the same visibility rule as `search_within`.
- E1's all-narrative case is handled by requiring each answered row to be *represented* by a cited claim (PR 6a, deterministic). It is not handled by detecting factual narrative sentences, which would need a classifier.
