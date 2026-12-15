# Changelog

## Unreleased

### Added

- **Reading past a preview.** Workers can use `read_span` to page through
  exact source text. `search_within` shows the first matching term in context.
  Both tools and `record_premises` require a successful fetch by the worker
  or by a worker that finished before it started. Older sessions keep their
  original tools, previews and intake rules on replay.
- **Short answers.** `parsec ask --answer-format short` is for a question whose
  answer is one value. The writer ends its report with a line
  `FINAL ANSWER: <value> [finding:…]`, and the harness returns the value on its
  own — `final_answer` in `--json`, the last line on a terminal — only if the
  line stands up: it cites a premise or finding recorded in the session, every
  number in the value is in what it cites, and so is every word. All of the
  words, not most of them, so "Eliud Kiptum" is refused on evidence about Eliud
  Kipchoge while "Kipchoge, Eliud" is accepted. A line that fails goes back to
  the writer once with the other citation problems. If it still fails,
  `final_answer` is empty and the run ends `partial`. The writer can also
  decline with `FINAL ANSWER: unknown [narrative]`: nothing is sent back or
  marked, and the run likewise ends `partial` with no final answer.

  "yes" and "no" appear in no evidence text, so they are accepted on a valid
  citation alone and reported as `cited-only` (`final_answer_support` in
  `--json`).

  The default format, `report`, sends the same prompt bytes as before; sessions
  recorded earlier replay unchanged.
- **A committed eval suite that runs without a model.** `evals/cases/` holds 26
  cases — a fact beyond the fetch preview, the 0.2.0 bug regressions, one-word differences between facts,
  numeric facts with a planted wrong figure, dated volatile facts, syndicated
  stories, conflicts between strong sources, and three lookup-and-compute
  questions — and `parsec eval run evals/cases --tier harness` runs them from
  a clean clone with no network and no keys. Each case is measured twice:
  its own pages put through extraction, intake, computation and dating with a
  scripted model (`@a1`), and its recorded graph re-scored under today's
  rules (`@a2`).
- Three mechanical eval metrics over a case's exact gold (`expect` in
  `case.json`): `premise_separation`, `credence_error` (lower is better) and
  `verdict_match`. Cases can also carry `claim_labels`, a `source_family`, a
  `holdout` flag and the `tiers` they run in.
- **Eval cases can carry a gold short answer** (`expected_answer` in
  `case.json`). Such a case runs with the short answer format and is scored by
  a new mechanical metric, `exact_match`: a port of the GAIA benchmark's
  published scorer (number, list and string comparisons), 1 or 0. A run with
  no final answer scores 0. Results files gain the `exact_match` axis; it is
  empty for cases without a gold answer.
- **An eval gate in CI.** `parsec eval compare` gains `--strict`, which fails
  on any per-case mechanical score that moved the wrong way, however little,
  and on a case that errors only in the newer run; and `--allow-added`, which
  lets cases, metrics and scores the newer run adds through while anything it
  dropped still fails. Strict compares scores unrounded, and fails a case the
  newer run adds if it errors. In every mode, `eval compare` refuses results
  files with duplicate case IDs or metrics, unknown directions or non-finite
  scores, and takes each metric's tier from the baseline, so the newer run
  cannot stop a metric gating by relabelling it advisory. A new CI job,
  `eval-harness`, runs the harness tier on each pull request's head and base
  commit and compares them with both flags. It needs no keys, fails when the
  head run writes no results, and keeps both results files as an artifact.

### Fixed

- **Web-facing fetcher, `robots.txt` and tool-timeout hardening.** Live fetches
  and `robots.txt` lookups now validate schemes, hostnames and resolved IPs on
  the initial URL and on every redirect hop (capped at 5), blocking loopback,
  private, link-local/metadata (`169.254.169.254`) and local targets before any
  request is sent. Responses stream under a 10 MiB page cap (500 KiB truncation
  for `robots.txt`) and a single total request timeout rather than per-read
  timeouts. Transient `5xx` and `429` responses are no longer written to the
  fetch cache. Per RFC 9309, `5xx` or unreachable `robots.txt` responses are
  treated as full disallow and left uncached. Live tool calls are now bounded
  by the session's remaining wall-clock budget (replays stay clock-free).
- **Scoped case creation and export.** `parsec eval make-case <session>` now
  walks only the selected session's referenced rows and blobs and writes a
  portable `corpus/` directly instead of copying the entire `data/` directory,
  so unrelated sessions, documents, caches and blobs never leak into an eval
  case. Pass `--include-parents` to pull in referenced refresh/fork parent
  sessions and `--dry-run` to preview sessions, row counts, blobs, hosts and
  replayability without writing. `parsec eval export-case` refuses an unscoped
  `data/` directory holding more than one session unless `--full-archive` is
  given. Only declared `*_blob` fields count as blob references, cache rows
  come from the session's own fetches, and the preview reports a missing
  answer or a search-cache entry since replaced by another run as not
  replayable. A failed `--force` export keeps the previous corpus.
- **Signed numbers and grouped decimals.** New sessions reject a premise
  that cites `12,400` for `-12,400`, `3,260.5` for `3,260.9` or `$3.5B` for
  `$3.9B`. Intake keeps
  opposite changes separate and accepts equivalent values such as
  `−3,260.50` and `-3260.5`. Replay and verification retain each session’s
  original rules. Use `parsec verify <session> --rescore-with current` to
  apply the new checks to older evidence.

## 0.2.1 — 2026-11-29

### Fixed

- **Nothing could compute a figure once research ended.** A derived figure
  entered the graph only through a subagent's report, and a subagent may only
  compute from premises it recorded itself. A question whose inputs were found
  under different subquestions had no one who could combine them, and the
  writer — who may state no number the evidence does not carry — could only
  say the arithmetic had not been done. Before each writer pass the
  orchestrator now makes one call that sees the question and the recorded
  premises that state a number, and may answer with computations. Each is a
  chain of exact steps over numbers premises state, earlier steps' results,
  and powers of ten; the harness recomputes it, sends a wrong one back once
  with what it computed, and drops whatever still fails. What holds is a
  verified `computes` finding the writer can cite. The step is skipped when no
  premise states a number. (`compute_step` 1)

  One turn of `--max-turns` is now held back for this step as well as for the
  writer, so research has one turn fewer at the same setting.
- **A subagent that ran out of turns lost its report.** Every model call
  counts against a subagent's turn cap and nothing kept one back for
  `submit_report`, so a subagent that spent its turns gathering ended "turn cap
  reached before submit_report": its premises survived, its findings,
  computations, declared conflicts and dead ends did not. The nudge on the
  final turn asked for `record_premises` and `submit_report` together, which
  cannot work — a report cannot cite premises recorded in the same response.
  The last turn is now reserved: a warning with two turns left, then a final
  turn on which `submit_report` is the only tool the subagent can call. A
  forced report that breaks a rule keeps everything in it that does not, and
  says what was dropped. A `partial` subquestion now records why, where it
  used to record nothing. (`subagent_submit` 1)
- **A run could report `done` with nothing answered.** `done` meant every
  sentence passed its checks and no budget cut research short; subquestions
  that ended `partial` or `blocked` (a subagent out of turns, an unreadable
  primary source, no sources found) did not count. `done` now also requires
  every planned subquestion to have ended `answered`, after gap-fill and
  coverage retries. The harness's own follow-up rows (`sq-gap-*`, `sq-cov-*`)
  do not count against it. The footer names the commonest cause:
  `partial · coverage 0/3 answered (turn cap)`. (`run_status` 1)

  Scripts that read the exit code will see 3 where they saw 0 for such runs,
  and `parsec refresh` and `parsec watch`, which treat any run that is not
  `done` as a material change, will report one more often.
- **Intake merged premises that said different things.** Two premises were
  treated as one fact when their words overlapped by 80%, so one changed word
  in a sentence of any length passed: "is safe" merged with "is not safe",
  "rose 12 percent" with "fell 12 percent", "approved by the FDA" with
  "approved by the EMA", and a swapped subject and object once the sentence was
  long enough. The second source's text was then attached to the first premise
  as corroboration, raising its credence on evidence that said the opposite,
  and no conflict could be recorded because only one premise existed. Two
  premises are now the same fact only when they state the same numbers and
  their words are identical, in order, apart from articles, case and
  punctuation. A genuine paraphrase is kept as a separate premise, which
  under-counts corroboration: the safe direction. (`claim_credence` 3)

### Added

- Computations can multiply (`product`), and can be chained: a step may take
  an earlier step's result or a power-of-ten scale, with results carried
  exactly and rounded only by a `round` step. `parsec verify` recomputes a
  stored chain from the stored premises.
- A frozen recording made by 0.2.1, replayed on every run beside the earlier
  ones, and golden hashes of this release's prompt and tool-schema bytes.

## 0.2.0 — the correctness release

Every sentence and number parsec shows a reader can now be defended
mechanically. Four defects stood between that promise and the code; each fix
ships behind its own behaviour version, so sessions recorded by 0.1.0 replay
byte-identically and are verified under the rules they were recorded with.

### Fixed

- **A sentence could cite the right premise with the wrong number** and pass
  the citation check, `parsec verify` and replay. Every number and quotation in
  a report sentence must now appear in what the sentence cites. Failures go back
  to the writer once; a sentence that still fails ships marked `[unverified]`
  and the run ends `partial`. (`sentence_check` 1)
- **Claims scored above their evidence.** Citing two premises from one span, or
  a finding beside its own parent, was counted as independent corroboration
  (0.60 scored 0.84; 0.38 scored 0.938). A claim is now exactly as credible as
  the weakest distinct fact it cites. Intake no longer merges short premises
  that differ only in word order; longer ones, and premises one word apart,
  were still merged until 0.2.1. (`claim_credence` 2)
- **Any `transform_note` exempted every number in a premise.** Premises are now
  verbatim. A derived figure is a `computes` finding — convert, sum, diff,
  ratio, percent change, round — recomputed by the harness in exact decimal
  arithmetic from numbers its premises state. One the harness cannot recompute
  is recorded as an unverified derivation: always flagged, never evidence. A
  finding's own numbers must come from its premises. (`derivations` 2)
- **Old evidence looked fresh.** Decay was keyed on fetch time and on a
  premise's newest source. Each observation is now dated (a date the premise
  gives and its span states, else the publication date, else unknown) and
  decayed by its distance from the time the subquestion asks about. "Now" is
  the session's recorded reference time. (`recency` 2)

### Added

- `parsec verify --rescore-with current`: apply today's checks to an older
  session without modifying it. New checks: `sentence-support`,
  `finding-support`, `computation`, `observation-date`.
- `parsec eval export-case` / `import-case`: a case's corpus as text (JSONL
  tables and blobs), so cases and recordings can be committed and still replay.
- Eval cases can fix their reference time (`as_of` in `case.json`).
- Keyless CI: lint and type-check at pinned versions; the suite on Python 3.12
  and 3.13 in random order, with terminal colour on and off.
- Frozen recordings from 0.1.0 and 0.2.0, replayed on every run, and golden
  hashes of each release's prompt and tool-schema bytes.

### Changed

- The eval comparator reads each metric's direction and fails a comparison
  when a case, a metric or a mechanical score is missing from either run.
- `parsec verify` is read-only: it no longer rewrites a session's stored
  credences.
- `parsec diff` re-scores two sessions recorded under different behaviour
  versions under the newer one, and says so.
- The README states what is mechanically checked (numbers and quotations) and
  what is not (meaning — covered only by the advisory NLI tier).

### Limits

- The sentence check does not catch a wrong direction ("rose" for "fell") or a
  swapped entity.
- Nothing here makes confidence *calibrated*. That needs independently
  labelled claims from held-out cases, which is not in this release.
- The undated-observation penalties and the order-aware matcher's threshold are
  placeholders, not fitted values.

## 0.1.0 — milestone log

### Milestones

All seven milestones of the original architecture brief are complete — **M0–M5 was the v1 definition of done; M6 is polish.**

<details>
<summary>Full milestone log (M0–M6)</summary>

- [x] **M0 — Skeleton**: SQLite schema (sessions, event log, documents/cache, spans, DAG, ledger), content-addressed blob store, Pydantic models (§4 schema rules enforced at construction), model gateway with cost capture, event-log replay test.
- [x] **M1 — Single-agent loop**: explicit state machine with budget/turn/wall-clock gates, tool layer (`search_broad` stub + live cached `fetch`), span-addressed ingestion, fetch cache record/replay modes, citation checking with one repair round-trip, CLI. *Exit test: one query → cited answer, every claim resolving to a cached span, replayed byte-identically with zero HTTP calls.*
- [x] **M2 — Evidence DAG + structural verification**: facts enter the DAG only via the harness-validated `record_premises` tool (numbers/quotes must match spans exactly or carry a transform note); the writer phase is a context firewall citing `[premise:<id>]` per sentence; stage-1 structural verification runs at the end of every session and on demand via `parsec verify`. *Exit test: corrupt a cached span after the run → `parsec verify` mechanically flags both the corruption and the dependent claim, by ID, no model involved.*
- [x] **M3 — Fan-out**: schema-validated decomposition with deterministic fallback, coverage ledger with the writer precondition, per-subquestion subagents as the only consumers of raw documents (structural recursion ban), `submit_report` contract producing tier-2 Findings, append-only notebook. Subagents run sequentially in v1 so event order — and byte-identical replay — stays deterministic. *Exit test: multi-part question → ledger fully resolved or explicitly blocked; orchestrator calls provably contain no raw document content.*
- [x] **M4 — Credence + omission**: source-tier priors (per-run overridable), corroboration via independent URL-domain clusters with noisy-OR, flat volatile penalty (clock-free by design), min-path × edge-penalty propagation persisted onto nodes; the writer applies a computed hedging register; bottom-up omission detection surfaces consulted-but-unused sources in a harness-built appendix. *Exit tests: a planted blog-tier source → downstream claim flagged and hedged; a planted ignored source → listed in the appendix.*
- [x] **M5 — Eval harness**: frozen self-contained cases, replay-mode execution, 3-axis scoring (mechanical citation faithfulness, mechanical coverage vs. gold, advisory judged synthesis via a different model family), and the regression runner that makes any harness change measurable. **v1 definition of done reached.**
- [x] **M6 — Polish**: deterministic compaction ladder (evict → reset, evidence carried forward), mid-run steering with replay re-injection, `parsec fork --at-call N` (head provably rejoins history, then diverges live), advisory judge pass over derivation edges, bounded gap-fill loop (`sq-gap-N` targets the weakest premise verbatim), live progress view.

</details>

### Roadmap (v2)

**All six v2 milestones are complete** — M7–M10 was the v2 definition of done; M11–M12 were the high-value stretch (the research-backed v2 plan behind them is preserved in git history):

- [x] **M7 — Live retrieval**: SearXNG/Brave/Serper adapters behind the extended provider protocol with TTL-bounded provider caches (T11: provider responses are borrowed data, the self-fetch archive is permanent); trafilatura main-content extraction with markdown output and stdlib fallback; `search_within` hybrid search over the fetched corpus (BM25 + cached deterministic embeddings + reciprocal-rank fusion; originally SQLite FTS5 over the whole table — see M15.9 for why BM25 now runs in-process over the stream's visible spans); politeness 2.0 — robots.txt respected per agent group, HTTP 402 and RSL `License:` terms surfaced as typed cached fetch outcomes (never circumvented), identity-honest UA with contact info. *Exit test green: a live-provider query end-to-end, replayed byte-identically with zero live calls; blocked and licensed URLs surface as typed outcomes that also replay.*
- [x] **M8 — Evals 2.0**: gold is now weighted binary nugget rubrics (vital/okay) with **contradiction patterns** — a report asserting the opposite of the gold scores worse than silence; cases carry verified `gold_docs` and planted `distractor_docs` (hard negatives); a new **claim-support axis** grades every claim against the verbatim spans behind it from the frozen cache (deterministic mechanical checker behind a `SupportChecker` seam — the grounded-NLI implementation slots in at M9); **trajectory metrics** (gold-fetch fraction, distractor fraction, redundant searches, repeated calls, tokens/$) ride along in results; and the regression runner does **paired-difference statistics** — per-axis three-state verdicts (improved/regressed/inconclusive) from mean paired deltas with 95% CIs, epsilon fallback for single cases, `--runs N` per-case means. *Exit test green: a lucky retriever that fetched only the planted distractor keeps perfect claim support (its bad source does say 90°) but is caught by the nugget contradiction check and zero gold-fetch fraction; compare flags exactly `nugget_recall` as regressed with n=2 and a correct CI; comparing a run against itself reads all-inconclusive.*
- [x] **M9 — Verification depth**: **grounded-NLI premise support** behind a two-tier local seam — a deterministic lexical checker always on (advisory NOTE back to the subagent at `record_premises` time, recorded stage-2 advisories in `parsec verify`) with span-level unsupported-term flags, plus HHEM-2.1-Open as opt-in escalation (`parsec[nli]` extra, `--nli-checker hhem`); per T9 the NLI tier is advisory and never sole-gates — exact-match containment stays the floor. **Claimify-style ambiguity-refusal lints**: a premise with a bare pronoun subject, an unnamed "the study"-class referent, vague degree words with no quantity or quote, or multiple sentences is *rejected at record time with the reason*, not recorded vaguely. **Mechanical temporal validator**: time expressions on premises (or their spans) become date intervals, and ordering findings on `temporal` edges are checked by conservative interval constraints — a definite contradiction is a real violation that condemns dependent claims, an undecidable finding is surfaced as an advisory, never guessed. **Dual-perspective gap-fill**: the targeted subagent now hunts the weak claim AND its negation, so conflicts feed `contradicts` edges instead of surfacing by accident. The eval claim-support axis can grade with the grounded tier (`eval run --support-checker grounded`) over the unchanged exact-match floor. *Exit test green: a paraphrased-but-unsupported premise that passes exact-match containment is caught by the NLI tier at record time and in verification; an ordering claim contradicted by evidence timestamps is mechanically flagged along with the claim resting on it; "The study showed benefits." is refused at record time with the reason.*
- [x] **M10 — Credence 2.0 + calibration**: **syndication-aware corroboration** — independence is judged by *content*, not URL domain: spans cluster by deterministic embedding similarity (union-find over the same hashed-n-gram embedder `search_within` uses), so a wire story republished across outlets corroborates once; **conflict-aware aggregation** — `contradicts` edges finally participate in propagation: opposing support becomes disbelief and credence renormalizes as `b(1−d)/(1−b·d)`, degrading to plain noisy-OR when unopposed and landing two strong disagreeing sources near "genuinely uncertain" (strictly lower than either alone — v1 could not express this); **mutability classes + supersession** — premises carry FreshQA-style `stable`/`slow`/`volatile` classes with clock-free age decay (evidence age is measured against the newest recorded evidence timestamp, so replay stays byte-identical), and on a mutable claim newer contradicting evidence *supersedes* the older fact — marked and discounted, never averaged into the newer one; **learned source reliability** — opt-in truth-discovery iteration (`--learned-reliability`) adjusts tier priors from agreement patterns in the session's own graph, leave-one-out so a domain never vouches for itself, hard-capped at ±0.1 around the prior and provenance-stamped; **`parsec calibrate`** — evals now harvest mechanically-labeled (credence, outcome) pairs per claim, the CLI fits Platt scaling (fixed-iteration Newton, no dependencies; Platt over isotonic per sample-efficiency evidence) and reports Brier, kernel-smoothed ECE, and a risk-coverage curve; the fitted ranges freeze into `RunConfig` so tiers render with quantified ranges ("high (72–96%)") and per-claim uncertainty provenance ("conflicting sources" / "possibly stale" / "superseded") — replay-identically. *Exit test green: two syndicated copies of one wire story corroborate no more than one does; two strong disagreeing sources yield lower credence than either alone; calibration on ≥200 labeled claims measurably improves Brier vs. the uncalibrated heuristic; superseded stale facts render as superseded, not averaged.*
- [x] **M11 — Deterministic parallelism**: the Temporal pattern lands — parallel subagents are allowed because concurrency is *recorded*, not forbidden (T8). **Per-subagent event streams**: every event carries a `(stream_id, stream_idx)` coordinate assigned from a contextvar that asyncio tasks inherit, so a concurrent subagent's model calls, tool events, DAG writes, and debits land in its own internally-sequential stream without touching a single call site; the replay adapter keys model calls by (stream, per-stream call index) instead of global arrival order. **Recorded join order**: subagents run in waves of ≤5 (`ask --parallel N`); the one genuinely nondeterministic cross-stream fact — completion order — is journaled as `SUBAGENT_JOINED` events, and results are folded into shared state (findings, coverage, notebook, the writer's input order) only at join time; on replay a deterministic scheduler applies the *recorded* order, so a replay whose tasks finish in a different order still reproduces the projection byte-for-byte, which now compares per-stream plus join order. **Per-stream budget attribution**: in-flight gates read only their own stream's spend against a wave allowance snapshotted at the (deterministic) dispatch boundary — never live global totals that vary with sibling interleaving. **Failure semantics**: adapter failures are journaled (`LLM_FAILED`) and raised as a typed `ModelCallFailed`, so a subagent dying mid-wave resolves its coverage row as blocked-with-reason, the wave survives, and the failure itself replays identically. Parallelism is research-only (the writer stays single, gap-fill stays one targeted subagent); sequential mode remains the default and permanent fallback, and is what `fork --at-call` requires. *Exit test green: a 3-subagent concurrent run — with a deliberately slowed subagent so join order ≠ dispatch order — replays byte-identically per-stream and in the recorded join order with zero live calls; a subagent killed mid-wave leaves a blocked-with-reason coverage row and a byte-identically replayable session; a starved wave stops every subagent on its own stream-local allowance, deterministically.*
- [x] **M12 — Orchestration polish**: **research-brief scoping phase** (WS-F.1) — the decomposer now produces a persisted brief (scope, effort estimate, subquestions) journaled as a `RESEARCH_BRIEF` event and rendered into the notebook; with `--brief-gate` the brief becomes an approvable gate: the loop blocks for a steering message, "approve" dispatches, anything else is an edit fed back to the decomposer as an append-only transcript extension — and because approvals and edits are recorded steering events (gate-tagged, turn-indexed), a gated session replays byte-identically, which products treating steering as untracked UI state cannot do. **DAG-slice context reconstruction** (WS-F.2) — compaction rung 2 lands: instead of the once-planned model-written squeeze, an overflowing subagent context is rebuilt as a fresh workspace re-rendered from the evidence DAG (its premises with span refs and source URLs, by ID) plus the session notebook — a deterministic function of the log, better and cheaper; bare reset remains rung 3 for when even the workspace exceeds the budget. **Effort-scaled dispatch** (WS-F.4) — the brief's effort estimate becomes harness-enforced caps: quick = one subagent, ≤3 calls, no gap-fill; standard = small fan-out; deep = the full configured budgets; effort can only clamp below the user's caps, never raise them, and an absent estimate never clamps. **KV-cache prefix audit** (WS-F.3) — shipped as a regression test: per stream and per phase, system+tools must be byte-stable and message lists append-only, with recorded compaction points the only sanctioned prefix break; the brief's scope rides in each subagent's *first* user message so prefixes stay cache-stable. *Exit test green: a long subagent run under a tight context budget reconstructs its workspace from the DAG (rung 2, not bare reset) and completes with identical evidence and an identical answer to the unreconstructed control, then replays byte-identically; brief-gate edit + approval are recorded steering events that replay; effort "quick" provably clamps a 2-subquestion brief to one dispatched subagent.*

### Hardening (M13)

A source-level review of AWS's [Strands Agents SDK](https://github.com/strands-agents/sdk-python) produced a borrow list of production mechanisms, adopted parsec-style — ideas, never the framework (T7) — in six phases, each shipped with the old recordings still replaying byte-identically:

- [x] **M13 — Harness hardening (the Strands review)**: **graceful abort** — Ctrl-C halts at the next gate, journals `USER_ABORT`, and finishes the session row as `halted_user` (a second Ctrl-C force-quits); rows can no longer rot as `running`. **Durable per-stream costs** — ledger debits carry their event stream, so per-subquestion spend survives the process (`sessions show` renders it) and usd rows keep their input/output/cache breakdown. **Version stamping** — sessions record the parsec that produced them; `replay`/`fork` warn on mismatch. **Harness-owned retries** — a model-error taxonomy (throttled / overloaded / context_overflow / transient / fatal) with bounded jitter-free backoff journaled per attempt as `LLM_RETRY` events (the SDK's invisible retries drop to 0); the replay adapter serves recorded failed attempts before a call's final outcome, so a throttled-and-recovered run replays its exact retry sequence — and a transient 429 on the writer no longer kills a finished run. **Token-aware, reactive compaction** — the ladder triggers on an estimate that counts system + tool schemas and is floored by the previous response's recorded usage; a real API overflow escalates one rung per occurrence and retries the turn; the writer degrades by clipping evidence text (IDs and provenance never dropped) instead of dying. **One structured-output contract** — pydantic-validated per-field repair for the brief (one journaled repair round with pinned `tool_choice` before any fallback), `submit_report` (correctives name the offending field or premise), and both judges (validated prose-JSON, one corrective retry). **Full-prefix prompt caching** — `--cache-strategy full` (the new-run default) adds breakpoints on the tool-schema array and a rolling marker on the final message block; placement is recorded per session, so pre-change recordings keep their wire shape. **The gate primitive** — the brief gate's replay-safe pattern generalized to any approval point; first new consumer is `--cost-gate`, a mid-run spend checkpoint that wraps up gracefully when declined. *Exit tests green throughout: every phase verified against all prior-era recordings replaying byte-identically.*

### Diachronic research (M14)

A recorded session is one frozen observation of a moving world, and almost no research question worth a deep run is static. M14 makes claims durable across *time*, exploiting two properties the substrate already had: node IDs are content-derived (the same premise recorded twice hashes to the same ID across sessions), and the archive keeps every byte version of every URL. All three phases are shipped:

- [x] **M14.1 — `parsec diff <a> <b>`**: mechanical claim-level diff of two recorded sessions of the same question — no model, no network: a pure function of the two stored evidence graphs and each session's recorded config (T4), read-only over both. Claim identity is a ladder (T9: exact tiers are the floor, the fuzzy tier is advisory): content-derived node ID (same sentence *and* same evidence — cross-session identity by construction), then normalized text (same sentence, evidence may have moved), then hashed-n-gram cosine for a lightly reworded claim — always labeled `fuzzy` with its similarity, never silently treated as exact. Matched claims classify as held / strengthened / weakened / **superseded** (its support in the later run rests on a premise newer evidence replaced — the M10 supersession machinery finally fed genuinely time-separated data); unmatched remainders as retracted / new. Every change carries drivers naming the premise-level evidence delta that caused it (premises gained, lost, moved tier, or superseded), and document deltas ride along free off the content-addressed archive: same URL serving different bytes reads as *changed*, by hash. Credence deltas are recomputed per side under each session's own recorded config, with a loud flag when credence-relevant config differs (so a delta is never silently config skew). Exits 3 when material claim-level changes exist, so it scripts like `eval compare`. *Exit tests green: the same recorded demo run diffs against itself as all-held with exit 0; the same claim re-sourced from a blog instead of census.gov reads weakened with the responsible premise named tier-to-tier; newer contradicting evidence on a volatile premise reads superseded at claim level; a reworded claim matches fuzzy with its similarity reported; diffing writes nothing.*
- [x] **M14.2 — `parsec refresh <session>`**: re-run a persisted query as a new session seeded by the prior brief and coverage ledger — no re-planning: the parent's recorded scope, effort, and subquestions are reused verbatim (zero decomposition calls), and mutability classes govern what gets re-researched. An answered subquestion whose evidence is all `stable` **carries forward**: its premises, findings, and source spans are re-recorded into the new session, where content-derived node IDs preserve cross-session identity — the closing diff matches them by id. Anything volatile or slow (the world may have moved), anything left partial/blocked/dropped, or everything under `--all`, re-researches **live**: the refresh fetches in record mode, so cached bytes never stand in for the web it exists to re-observe. The parent's replay survives that on purpose — replay and fork now *pin* fetches to the doc hashes the session's own events recorded, instead of the shared per-URL cache row the refresh advances. The refreshed session is itself a first-class recording: `refresh_of`/`--all` freeze into its config, the seed is a pure function of the immutable parent, and it replays byte-identically (T4). The run ends by emitting `parsec diff parent refreshed` — exit 3 on material change, so it scripts. Gates are stripped (the brief was approved in the parent; refresh runs headless — what M14.3's scheduler needs). *Exit tests green: a stable subquestion carries forward with identical node IDs and no dispatch while a volatile one re-researches against changed bytes, the run's only orchestrator model call is the writer, and both the refreshed session AND the parent still replay byte-identically after the re-fetch; `--all` provably re-dispatches everything.*
- [x] **M14.3 — `parsec watch <session>`**: scheduled refresh that reports only material diffs — and mechanically labels the prior run's claims as `(credence, outcome)` pairs, turning `parsec calibrate` into a flywheel: time is the oracle research otherwise lacks (T2). A watch is a **chain of refreshes**: each round refreshes the *newest* session in the chain (so stable evidence keeps carrying forward and the diff reads "what changed since the last look"), sleeps `--every 6h` between rounds, and stops at `--rounds N` or Ctrl-C; without `--every` it runs one round and exits, which is what a cron entry wants. **Material-only reporting**: a quiet round is one dim line (or a JSON line carrying counts and `diff: null`); a material round renders the full claim-level diff; exit 3 if any round was material. **Mechanical outcome labels**: the prior observation's claims are scored by what time did to them — held / strengthened / weakened read as *held* (1: the claim still stands, whatever its credence did), superseded reads as *overturned* (0: newer evidence replaced its support), retracted reads as overturned only when the refresh finished `done` (full coverage, so absence is a finding) and is skipped as ambiguous when it was partial; `new` claims have nothing prior to score. Each label pairs the claim's credence *as the prior run recorded it* with the outcome, appended to `<data-dir>/watch-labels.json` in the `{credence, label}` shape `parsec calibrate` already reads — a standing watch grades its own past predictions without a human in the loop. The watch is orchestration, not a recording: every round is a first-class refresh session that replays on its own (T4); the labels file is its durable output. *Exit tests green: two scheduled rounds chain off the newest session with exactly one schedule sleep between them; a refresh that drops a claim reports as material with the retraction while an identical follow-up is quiet with its diff withheld; the parent's claims label held/overturned with their recorded credences and the file round-trips through `parsec calibrate`'s reader; the chain's tail replays byte-identically; the CLI emits one JSON line per round plus a summary and exits 3.*

### Evals 3.0 (M15)

A review of Google's [Agent Platform agent-evaluation framework](https://docs.cloud.google.com/gemini-enterprise-agent-platform/optimize/evaluation/agent-evaluation) (November 2026) produced a second borrow list, adopted the M13 way — ideas, never the service (T7). Google's loop is *define cases → run inference → record traces → compute metrics → analyze → optimize*; parsec was already ahead on the middle (mechanical verification, byte-identical replay, paired statistics, calibration) and behind on the ends: nothing turned a low score into a named cause, and nothing authored cases. Explicitly **not** borrowed: LLM-judge-first scoring (the structural claim→span check is strictly stronger than an autorated "hallucination" metric) and automatic prompt optimization (prompts are the rippable layer and the case count is small enough that an optimizer would overfit; a prompt overlay flag gives A/B testing for free).

- [x] **M15.1 — The metric seam**: every eval axis is a `Metric` (`name`, `tier`, async `score(ctx)`), built-ins register by name (`eval run --metrics a,b` selects a subset), results files carry a `metrics` manifest with tiers, and `eval compare` discovers its axes from the union of both manifests instead of a hardcoded tuple (pre-M15 files fall back to the original five). Only `mechanical` axes can flip a comparison to regressed; an `advisory` axis reports its verdict and is listed separately — the synthesis judge now provably never gates. *Exit tests green: the default set scored through one context reads like the old bundle with tiers in the manifest; an advisory regression leaves `ok` true and names the axis as advisory; an axis present in only one manifest is compared without error; legacy results without a manifest still compare.*
- [x] **M15.2 — The loss taxonomy**: `diagnose_losses` walks the event log and the evidence DAG back from every missed gold item, every gold document, every claim, every coverage row, and every harness incident, assigning one pattern from a fixed ladder (retrieval < extraction < writing < verification, plus coverage, harness, and case-authoring buckets) — the parsec analog of Google's loss clusters, assigned mechanically rather than by an autorater, which is why they can gate. Losses ride per case in results files with a per-run histogram; `parsec eval analyze` reads them back by category and case; `eval compare` reports the per-pattern delta next to the axis verdicts. *Exit tests green: a retriever that reads only the planted distractor has every miss localized — both gold pages `doc_not_fetched` (surfaced by search, never fetched), the distractor `distractor_cited`, the gold contradiction named, the unreachable nugget pointing at the unfetched page — while the good run carries zero losses; a gold doc absent from the search fixtures reads as `doc_not_surfaced` with nugget recall still perfect (the loss is about the document, not coverage); a hand-built recording exercises every rung of the ladder, including premise rejections with their reason and a claim whose number its evidence never carried.*

Remaining work from the same review, in priority order — each lands with its measurement (T12):

- [ ] **M15.3 — Declared faults in cases**: a `faults` block in `case.json` (fetch faults by URL pattern — timeout, 503, robots block, 402, empty PDF, after *N* calls; search faults by query pattern; model faults by stream and call index — throttled, overloaded, context overflow) applied by thin wrappers around the fetcher, the search provider, and the adapter inside the eval runner only, so runs stay deterministic and replayable. Resilience metrics through the seam: coverage rows blocked *with a reason* rather than silently partial, repeated calls against a dead URL, report hedging after a fault. This is the eval the M11/M13 failure machinery never got. (Google: environment simulation / tool-call interception.)
- [ ] **M15.4 — Rubric-based synthesis judge**: the advisory judge emits Pass/Fail items with one-sentence rationales instead of one 1–5 score — static items (answers the question, names the gaps the coverage ledger recorded, hedges in proportion to the computed tier, states the conflicts the graph recorded) plus adaptive items derived mechanically from the research brief (one per subquestion); score is the pass rate, verdicts and rationales persist in results so judge drift is diagnosable. Ships with a fixture set of known-good and known-bad reports that benchmarks the judge itself before anyone reads its number (T9). (Google: adaptive rubric autoraters.)
- [ ] **M15.5 — Span-anchored case synthesis**: `parsec eval synthesize <session>` proposes query variants and nuggets from a recorded corpus, with the `record_premises` discipline applied to gold — every proposed nugget must cite a span ID in the frozen corpus and is refused when it fails containment; distractors are planted by perturbing a real span into a synthetic document at a fake URL registered in the fixtures; output is written with `provenance: synthesized` for review before commit. Cases may also carry scripted steering and gate replies so the brief-gate and cost-gate paths get eval coverage. A model-driven simulated user is deliberately out of scope: parsec is not conversational and the scripted form covers its multi-turn surface. (Google: scenario generation + user simulation.)
- [ ] **M15.6 — Score every session, trend by version**: run the gold-free mechanical axes (citation faithfulness, claim support, trajectory cost, verification violation counts) over any recorded `ask` session and persist them; sessions already carry a version stamp, so `parsec eval trend` can show quality and cost per parsec version, and the watch flywheel's labels get the same axes in its summary. (Google: online monitoring / performance trends.)
- [ ] **M15.7 — A committed suite and a nightly**: a starter `evals/cases` suite (the demo recording is already case-shaped — the README's eval commands currently point at a directory that does not exist), a `--prompt-overlay` flag on `eval run` for code-free A/B of prompt changes, and a nightly CI job running the suite at `--runs 3` against a stored main baseline (eval runs are live by design and will not run keyless). (Google: test-case evaluation on a schedule.)
- [x] **M15.8 — Live-run hardening (the first long Opus run)**: a 99-minute wall-clock halt that was 80 minutes of a sleeping laptop surfaced five gaps, all fixed with their tests. **The draft survives a budget halt** — the writer had produced a complete 6,900-token report; the wall clock cut the citation-repair round and the halt path discarded the draft for a premise dump. Now the best-effort answer is the latest draft, marked partial, with its unresolved citation problems listed. **System sleep is journaled on the call it interrupted** — the gateway compares wall-clock and monotonic deltas around every attempt; a gap lands as `suspended_s` on the retry/failure/response event and the activity view says "machine slept 15m00s during the call" instead of "Connection error" (volatile: stripped from projections). `--keep-awake` (or `keep_awake` in config) runs `ask`/`fork`/`refresh`/`watch` under `caffeinate -i` on macOS. **The writer gets a wall reserve** — research stops dispatching at `1 − writer_wall_reserve` (default 20%) of the wall budget with a stable blocked-reason; before, a 600s run researched for 596s and handed the writer the 25% grace alone. **Markdown structure is not a claim** — 18 of the 31 "uncited sentences" that run's repair round was sent were headings and rules, and "## 1. ADK 2.0" had been split into the claims "## 1." and "ADK 2.0"; heading and rule lines are now skipped by the segmenter unless they carry a citation. **The retry ticker says "retrying (attempt 2)"** once the journaled backoff has elapsed instead of "waiting to retry · 36s" with a 2s delay. **The run footer says why coverage fell short** — `done · coverage 0/4 answered` on the session line and each non-answered row's recorded reason on the coverage line ("sq-1 partial — subagent turn cap (9) reached before submit_report"), which the first long run had hidden behind four bare `partial`s; the JSON output carries `coverage_reasons`. Flagged claims are counted as "below the stakes threshold", the vocabulary `verify` already used, instead of "low-confidence", which read as the appendix's *low* tier and contradicted it. The two behaviour changes are per-session flags (`halt_keeps_draft`, `structure_lines_narrative`): new runs get them, and replay and fork pin them off for a recording whose config predates them, so a recorded trajectory still reproduces under today's code. *Exit tests green: a writer draft citing an unknown id whose repair call dies on the wall clock ships the draft with the problem named (and the premise dump under the legacy flag); research that reaches 85% of a 100s wall budget blocks dispatch with the reserve named and the writer still runs; a 15-minute wall-clock jump across a dropped connection lands as `suspended_s` on the retry and nowhere in the projection; the ticker flips to retrying after the backoff; caffeinate is spawned pid-bound and terminated.*
- [x] **M15.9 — `search_within` is a function of what the stream could see**: the same real run replayed byte-identically through its decomposer and diverged at its fourth model call on a `search_within` result. The cause was structural, not a flaky extractor: the spans table is corpus-wide and append-only, so at replay it already held every span the session fetched *later* (and every later session's), and FTS5's rank — corpus-wide term statistics — ordered them differently; a page `sq-2` fetched 300 events later outranked `sq-1`'s own source. The tool had even documented searching "earlier sessions in this corpus", which no replay can reproduce. A stream now searches only its own fetches plus the fetches of streams that **completed before it started** — "the session so far" in sequential mode, and under parallel waves (M11) siblings stay invisible to each other until the next wave, the only interleaving-independent reading (T8). `SUBAGENT_STARTED` is journaled before a subagent's first await, so the set is a pure function of the recording. BM25 moved in-process over that set (sorted query terms, span-id tie-breaks: bit-identical across processes); the FTS5 table stays populated but is no longer consulted. Pre-M15.9 recordings that searched a growing corpus were never replayable and still are not; everything recorded from here on is. *Exit test green: a session whose `sq-1` searches before `sq-2` fetches the page that would outrank its source records only its own span and replays byte-identically — against the previous tool the same test diverges at call 3, the call the real run diverged on.* Known gap: evidence a `refresh` carries forward from its parent is re-recorded without fetch events, so it is not searchable in the refreshed session; a carried-evidence visibility rule is a small follow-up.
- [ ] **Smaller follow-ups**: `eval analyze --session <id>` over any recorded session without gold (the run-level and document-level ladders need no case); an optional advisory model pass that clusters loss *details* into free-text themes (Google's semantic clusters) once the mechanical histogram is in daily use; per-run variance from `--runs N` surfaced in `eval compare` next to the paired CI.
