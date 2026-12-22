# Judging a record's candidates together

Blocking proposes several candidates for each left record. Until 0.5 jlink asked Jev about each pair
alone. It now shows the left record once, beside its rule and up to 20 of its candidates, and asks about
each candidate separately. Every pair still gets its own probability, and everything after judging
(resolving, margins, audits, review) is unchanged. The idea is that a near miss is easier
to rule out when the better candidate is in view.

```python
jlink.Linker(..., per_call=20)   # the default for identity questions on a hosted Jev
jlink.Linker(..., per_call=1)    # every pair alone, as before
```

On the command line it is `--per-call N`, for `link`, `dedupe` and `estimate`.

| Setting | Default `per_call` | Why |
|---|---:|---|
| Identity questions on TypeSafe, OpenRouter or a gateway | 20 | Measured below |
| `style="rule"` | 1 | On eight ownership pairs asked backwards ("record B owns record A"), Jev answered 0.02 to 0.07 alone and up to 0.48 together: company blurs direction |
| Local servers | 1 | DiffusionGemma answers all questions of a request jointly, and Laya and GLiNER have short windows; not measured |

An explicit `per_call` overrides the default everywhere.

## Measured, 2026-12-22

The wording and the size were chosen on 600 left records from each dataset. The table is from 400 other
left records of each, end to end: the same ten n-gram candidates per record, the same rule, threshold
0.5, no cache, Jev 1.13 on OpenRouter. The interval is a paired bootstrap over left records.

| Dataset | F1, pairs alone | F1, together | Gain (95% interval) | Cost, alone | Cost, together |
|---|---:|---:|---:|---:|---:|
| Software: Amazon to Google | 0.706 | 0.749 | +0.043 (0.021 to 0.065) | $0.066 | $0.016 |
| Products: Abt to Buy | 0.937 | 0.958 | +0.021 (0.007 to 0.035) | $0.080 | $0.021 |
| People: FEBRL4 | 0.953 | 0.969 | +0.016 (0.007 to 0.027) | $0.079 | $0.023 |
| Firms: NBER to Compustat | 0.750 | 0.762 | +0.012 (-0.004 to 0.031) | $0.059 | $0.012 |
| Products: Walmart to Amazon | 0.885 | 0.887 | +0.001 (-0.020 to 0.024) | $0.077 | $0.022 |
| Publications: DBLP to ACM | 0.997 | 0.997 | 0.000 | $0.076 | $0.022 |

About 4,000 pairs took 20 to 23 seconds alone and about 3 seconds together, with 32 requests in flight.
On three datasets the gain is clear, on the other three it is within noise, and none got worse. Precision
rises on four of the six; recall falls slightly on two (Abt to Buy 0.938 to 0.930, Walmart to Amazon
0.889 to 0.867).

The gain comes from the company, not from the new wording: on the design records of five datasets, the
new wording with one candidate to a request scored from 0.034 below to 0.005 above the old question. Requests of 5, 10, 20 and 30 candidates scored about alike, and so did a random candidate order.

`dedupe` groups an earlier record with its later candidates the same way. On two-table samples stacked
into one table, pairwise F1 after clustering moved from 0.849 to 0.869 (Amazon to Google), 0.921 to
0.944 (Walmart to Amazon), 0.954 to 0.963 (Abt to Buy) and 0.732 to 0.738 (firms), was level on FEBRL4,
and went from 0.996 to 0.995 on DBLP to ACM. One run each.

These are public benchmarks Jev may have met in training. `amazon-google`, `abt-buy`, `dblp-acm` and
`walmart-amazon` here are rebuilt from DeepMatcher's labelled pairs, so the numbers are not comparable
with the README's full-table runs. Reproduce a row for about $0.10:

```sh
uv run --group bench python -m bench.per_call amazon-google --live --budget 0.20
```

## What changes in practice

- **The first run after upgrading is asked again.** The question is new, so cached answers do not apply.
- **An answer depends on the candidates beside it.** The cache therefore reuses it only for the same
  request. Adding a blocking pass re-asks every record whose candidates changed, not only the new pairs.
  `relink`, `recluster` and saved scores are unaffected.
- **Probabilities move a little.** If you chose a threshold or margin by looking at pairs judged alone,
  check it on a new audit sample.
- **Budgets work by request.** Requests go out in the order of their likeliest pair, so when the money
  runs out a record's top candidates have been judged together or not at all.
- **A failed request fails all its pairs.** `resume` asks them again.
- **Saved runs keep their way of asking.** `settings["per_call"]` records it; runs saved before it existed
  resume pair by pair.
- Records too long to share a request within the provider's limits are split over several.
