# Changelog

## Unreleased

- **A record's candidates are judged together.** One request shows a left record beside its rule and up
  to 20 of its candidates and asks about each. On 400 held-out records from each of six benchmarks F1 was
  0.012 to 0.043 higher on four and level on two, at about a quarter of the cost and a tenth of the requests
  ([docs/judging-together.md](docs/judging-together.md)). This is the default for identity questions on a
  hosted Jev, in `link` and `dedupe`; `per_call=1` or `--per-call 1` judges every pair alone, as before.
  Rule-style questions and local servers still do.
- The first identity run after upgrading is asked again, probabilities move a little, and an answer is
  reused only for the same record with the same candidates. Runs saved earlier resume pair by pair.
- `settings["per_call"]` and `scores.attrs["per_call"]` record how a run asked; the report and methods
  paragraph say so. `calls` and `cached` count requests, which now hold several pairs.
- `estimate()` returns `requests`; its assumptions name `requests_per_second` and `per_call` in place of
  `pairs_per_second`.
- In a terminal, judging shows the progress line the JevKit tools share: speed, time left, cost so far
  and projected, and how far the budget will reach. Notebooks keep their bar. Needs jevkit-runtime 0.4.5.
- `bench/deepmatcher_pairs.py` runs again: it imported a constant that 0.5.0 removed.

## 0.5.2

- Needs jevkit-runtime 0.4.2, whose client opens and closes the answer store itself: `judge` left a
  SQLite connection for the garbage collector on every call.

## 0.5.1

- Support pandas 3 as well as pandas 2. pandas 3 returns read-only arrays from `.to_numpy()`, so
  `block.window` raised "output array is read-only"; it also infers `str` for text IDs and
  microsecond resolution for dates where pandas 2 inferred `object` and nanoseconds. `window`
  works again, and review snapshots keep the ID column's dtype.
- Candidate pairs with MultiIndex IDs work on pandas 2.0, the oldest version jlink allows; building the
  tuple ID columns raised `AttributeError` there.

## 0.5.0

On `jevkit-runtime` 0.4 ([jevkit-core#14](https://github.com/keltokhy/jevkit-core/issues/14)).

- A positive budget now holds: each request sets its estimated price aside before it goes out, the
  first request goes alone to learn the price, and requests still go out in descending similarity,
  so requests in flight together cannot pass the budget. `budget=` also takes a runtime `Budget`;
  `--budget none` is unlimited on the command line and `JEV_BUDGET` sets its default.
- `estimate()` measures tokens per pair on a sample of the candidates' own records, at the
  provider's list price, instead of assuming 330 tokens at $0.042 (`token_basis: sampled_records`).
- Saved settings include the runtime's record of the run under `settings["run"]`: who answered,
  each question as asked, calls, tokens, cost and the budget.
- The model is pinned to `jev-1.13.0` (`typesafe/jev-1.13` on OpenRouter).
- A System One gateway of your own (`JEV_GATEWAY_URL`, `JEV_GATEWAY_API_KEY`) is offered, as in the
  other JevKit tools.
- The match question is a runtime `Noul`; `scores.attrs["question"]` is its exact text.
- The cache moves to `~/.cache/jev/answers.v3.sqlite`; the first run after upgrading re-asks.

## 0.4.0

- Add `--api gliner`, a local [GLiNER2.5-Decide](https://huggingface.co/fastino/GLiNER2.5-Decide)
  server (`JEV_GLINER_URL`, port 8082). Requires `jevkit-runtime>=0.3.2`.
- Default blocking searches both directions: `block.default_passes` unions the forward top-10
  n-gram pass with a reverse one that keeps each right record's 10 nearest left records. A right
  record crowded out of every left record's ten nearest is now still proposed. This can add up to
  as many pairs again to judge; `blockers=[block.ngrams(..., k=10)]` or `--block ngrams:COLS:10`
  restores the old default. The benchmark figures in the README were run with the forward pass alone.
- `--block ngrams-reverse:COLS:K` adds a reverse n-gram pass from the command line.
- `Result.report()` counts records that blocking paired with nothing, on each side. No threshold
  or rule can link those records.
- Add `Result.resume()` and `jev-link resume RUN LEFT RIGHT`, which judge only a saved run's
  unjudged and failed pairs, with its question, fields, model and candidate pairs, and choose links
  again. The tables must match the saved input fingerprints. Settings sum the calls and cost of
  every session and list each resume under `resumes`. The answer cache already made a repeated
  `link` free for answered pairs; resume skips blocking and does not depend on that cache.

## 0.3.1

- The tool itself is unchanged from 0.3.0; this release brings its README on PyPI up to date.
  README links point to GitHub, so they also work on PyPI.
- Add `docs/benchmarks/local-models-2026-09-22.md` and its frozen JSON, which compare DiffusionGemma,
  Laya and LinkTransformer with Jev on 300-record samples of the benchmarks; the README summarizes it.
- `bench/live.py` takes `--api`, `--model`, `--timeout` and other flags for local runs and will not
  overwrite a result; `bench/local_models.py` puts Jev's saved scores beside each local run, and
  `bench/lt_sample.py` runs LinkTransformer on the same samples in its own environment.

## 0.3.0

- Add `--api diffusiongemma` and `--api laya` for System One servers running on your own machine,
  through `jevkit-runtime` 0.3: chosen only by name, no key needed, and metered at zero API fees
  unless `JEV_PRICE_PER_MTOK` is set. The runtime's `docs/` explain how to run the servers.

## 0.2.0

- Move transport, configuration, the answer cache and metering to the shared `jevkit-runtime` 0.2.
  Answers are keyed by provider, endpoint and model, so an answer from one provider is never reused
  for another; the cache written by earlier versions is reset on first use and re-asked. Saved runs
  from earlier versions still load.

- Keep ordinary identity link settings compatible with main by omitting the implicit identity
  style; saved runs with an explicit identity style remain readable.

- Qualify API estimates with token, price and throughput assumptions and accept a caller-supplied
  `tokens_per_pair`. Label CLI cost/time figures as short-record scenarios; no article calibration is claimed.

- Keep date windows within their declared bounds at fractional-nanosecond and timestamp-range
  boundaries, using directed integer bounds and excluding out-of-range search intervals.

- Validate and capture blocker provenance before judging in both link and dedupe runs, restoring
  the identity link validation order and preventing requests for unsaveable configurations.

- Reject `--save` directories that equal an input or output path, and reserved run members
  that are directories or special files, before blocking or judging.

- Detect UTC awareness from parsed custom date formats in `window`, including `%z` and `%Z`,
  so equivalent aware times compare and aware/naive comparisons are rejected.

- Read saved probabilities at full float precision in `cluster`, preserving exact threshold
  and average-linkage decisions without model calls.

- Preserve full float precision when loading dedupe cluster IDs, including adjacent float IDs.
  Saved version 2 runs keep the existing integer, float and string ID metadata.

- Add `style="rule"` to `Linker`, `jlink.link`, `jlink.judge`, the `link` command (`--style rule`)
  and the Stata and R wrappers. The proposition becomes "Record A and record B satisfy the
  following match rule. <definition>", so a link can be a relation that is not identity. `entity`
  is optional under this style and a definition is required. Settings record the style;
  `report()` names it and `methods()` describes a relation. Identity remains the default, and
  identity and rule answers never share a cache entry.
- Let an `on` item be one-sided: `("text", None)` or `(None, "neighborhood")` in Python, `--on text=`
  or `--on "=neighborhood"` on the command line. Such a field is shown to the judge on that side
  only and enters that side's text for `sim`. Blocking passes and the exact shortcut need paired
  columns and say so. Saved settings, fingerprints, audit samples and review snapshots accept them.
- Add `jlink.block.window`: candidate pairs whose left value minus right value lies within a
  tolerance or a one-sided range, for numbers and for dates and times. It sorts once and uses
  binary search, streams bounded batches under `max_pairs`, composes with `within` and unions
  with other passes. Missing and unreadable values are dropped and counted, never guessed;
  non-ISO dates need `date_format`. Blocking diagnostics record the counts as `dropped_values`.
- Add `--block window:COLUMN:TOLERANCE`, `--block window:LEFT=RIGHT:LOW..HIGH` with `w/d/h/m/s`
  units, `--block within:COLUMNS:RULE`, and `--date-format`. `estimate` reports records a window
  cannot use.
- Add dedupe, linking a table to itself: `jlink.dedupe`, `Linker.dedupe`, `DedupeResult` and the
  `dedupe` command. No record is paired with itself, each unordered pair is proposed and judged
  once with the earlier row as record A, and every record gets a `cluster_id`. `recluster`, the
  `cluster` command and `jlink.cluster` regroup saved scores under another threshold or rule
  without API calls. `save`, `load`, `report()`, `methods()`, `audit_sample` and `evaluate` work
  for dedupe runs; the review page and the Stata and R wrappers do not yet.
- Cluster by average linkage in which a pair that blocking never proposed counts as a non-match,
  so that one wrong pair does not chain two groups together. `unproposed="ignore"` averages over
  judged pairs only and `linkage="components"` joins everything reachable; `split_pairs()` lists
  the high-probability pairs a rule left apart. Both failure modes are measured on synthetic
  scores in `docs/dedupe.md`.
- Add `block.self_candidates`, `pairs_completeness(..., unordered=True)` and one-table
  `Linker.estimate(table)`.
- Add `--save DIR` to `link` and `dedupe`: the run directory that `Result.save()` writes, which
  `review create` and `jlink.load` read. The review workflow was unreachable from the command
  line alone before. Stata's `rundir()` and R's `run_dir =` forward it.
- Settings, `report()` and `methods()` now quote the question exactly as `judge()` sent it;
  `judge()` records it in `scores.attrs["question"]` and is the only place it is built.
