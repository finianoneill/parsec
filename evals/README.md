# evals

`cases/` is the seed eval suite: 26 cases that run with no model, no network and no keys.

```sh
uv run parsec eval run evals/cases --tier harness --out results.json
```

Each case directory holds:

| File | What it is | How it changes |
| --- | --- | --- |
| `case.json` | The query and the gold: exact expectations, claim labels, source family, hold-out flag | Generated |
| `pages/` | The case's fake web, with `manifest.json` mapping each URL to its file and its role | Generated |
| `script.json` | What the scripted model says, per phase | Generated |
| `queries.json` | Search fixtures, so the case can also run with a live model | Generated |
| `corpus/` | The graph one ingestion run produced, as text | Recorded once, then frozen |

The generated files come from `build_cases.py`. Edit the builder, never the output:

```sh
uv run python evals/build_cases.py            # rewrite the generated files
uv run python evals/build_cases.py --check    # exit 1 if they are stale
uv run python evals/build_cases.py --record   # record corpus/ for a case that has none
```

`corpus/` is what the re-scoring tier measures scoring changes against, so it must not move when the harness does. Re-record a case's corpus only when the case itself changes: delete it, then run `--record`.

See [docs/evals.md](../docs/evals.md) for the tiers and metrics.
