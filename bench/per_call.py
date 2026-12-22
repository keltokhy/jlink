"""Judging a record's candidates together against judging every pair alone, on records held out of the design.

    uv run --group bench python -m bench.per_call abt-buy                 # offline: records, pairs, estimate
    uv run --group bench python -m bench.per_call abt-buy --live --budget 0.20 --api openrouter

The wording and the size of 20 were chosen on 600 left records of each dataset (seed 0). This scores up
to 400 of the others, end to end: the same n-gram candidates (forward, k=10), the same rule, a threshold
of 0.5, no cache. The interval on the F1 difference is a paired bootstrap over left records.

Abt-Buy, Amazon-Google, DBLP-ACM and Walmart-Amazon are rebuilt from the labelled pairs of DeepMatcher's
train, validation and test files, so their tables are smaller than the originals and a match outside those
files counts as an error, for both methods alike. NBER firms and FEBRL4 come from bench/prepare.py.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
import warnings

import numpy as np
import pandas as pd

import jlink
from bench.data import DATA, ROOT, load_dataset
from bench.deepmatcher_pairs import CONFIG, FIELD
from bench.live import RULES

TABLES = {"abt-buy": "Textual/Abt-Buy", "amazon-google": "Structured/Amazon-Google",
          "dblp-acm": "Structured/DBLP-ACM", "walmart-amazon": "Structured/Walmart-Amazon"}
RULES = RULES | {"walmart-amazon": RULES["abt-buy"]}
DESIGN, HELD_OUT = 600, 400


def rebuilt(name: str):
    """Both tables and the known matches, from every labelled pair in the three DeepMatcher files."""
    source, rows = json.loads(CONFIG.read_text())["source"], []
    for part in ("train", "valid", "test"):
        path = DATA / "_downloads" / "er_magellan" / TABLES[name] / f"{part}.txt"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(source.format(path=TABLES[name]).replace("test.txt", f"{part}.txt"), path)
        rows += [line.split("\t") for line in path.read_text().splitlines()]
    tables, known = [], []
    for side, tag in enumerate("LR"):
        texts = {text: f"{tag}{i}" for i, text in enumerate(dict.fromkeys(row[side] for row in rows))}
        known.append(texts)
        tables.append(pd.DataFrame([dict(FIELD.findall(text)) for text in texts]).fillna("").assign(id=list(texts.values())))
    truth = pd.DataFrame([(known[0][a], known[1][b]) for a, b, label in rows if label == "1"],
                         columns=["left_id", "right_id"]).drop_duplicates()
    return *tables, truth, [c for c in tables[0].columns if c != "id"]


def held_out(name: str):
    if name in TABLES:
        left, right, truth, on = rebuilt(name)
    else:
        left, right, truth, meta = load_dataset(name)
        on = [tuple(item) if isinstance(item, list) else item for item in meta["on"]]
    rest = left[~left["id"].isin(left.sample(min(DESIGN, len(left)), random_state=0)["id"])]
    some = rest.sample(min(HELD_OUT, len(rest)), random_state=7).sort_index()
    pairs = jlink.block.candidates(left, right, on=on, left_id="id", right_id="id",
                                   blockers=[jlink.block.ngrams(*on, k=10)])
    return (some, right, truth[truth["left_id"].isin(some["id"])], on,
            pairs[pairs["left_id"].isin(some["id"])].reset_index(drop=True))


def f1(counts: np.ndarray) -> float:
    correct, wrong, known = counts
    return 2 * correct / (correct + wrong + known)


def per_record(links: pd.DataFrame, truth: pd.DataFrame, ids: list) -> np.ndarray:
    """Correct links, wrong links and known matches of each left record."""
    row, true = {i: n for n, i in enumerate(ids)}, set(zip(truth["left_id"], truth["right_id"]))
    counts = np.zeros((len(ids), 3))
    for pair in zip(links["left_id"], links["right_id"]):
        counts[row[pair[0]], 0 if pair in true else 1] += 1
    for left_id, _ in true:
        counts[row[left_id], 2] += 1
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=[*RULES])
    ap.add_argument("--live", action="store_true", help="call the API; needs --budget")
    ap.add_argument("--budget", type=float, help="dollars, for each of the two runs")
    ap.add_argument("--api")
    ap.add_argument("--model")
    a = ap.parse_args()
    if a.live and not a.budget:
        ap.error("--live needs a positive --budget")
    left, right, truth, on, pairs = held_out(a.dataset)
    rule = RULES[a.dataset]
    report = {"dataset": a.dataset, "left": len(left), "right": len(right), "matches": len(truth), "pairs": len(pairs)}
    if not a.live:
        print(json.dumps(report | {"note": "offline; add --live --budget to judge"}, indent=2))
        return
    counts = {}
    for per_call in (1, 20):
        start = time.perf_counter()
        scores, meter = jlink.judge(pairs, left, right, on=on, entity=rule["entity"], definition=rule["definition"],
                                    left_id="id", right_id="id", api=a.api, model=a.model, budget=a.budget,
                                    cache=False, per_call=per_call, progress=False)
        seconds = time.perf_counter() - start
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            links = jlink.resolve(scores, how=rule["how"], threshold=0.5)
        found = jlink.score_against_truth(links, truth)
        counts[per_call] = per_record(links, truth, list(left["id"]))
        report[f"per_call_{per_call}"] = {k: round(found[k], 4) for k in ("precision", "recall", "f1")} | {
            "requests": meter.calls, "dollars": round(meter.cost, 4), "seconds": round(seconds, 1),
            "unjudged_or_failed": int(scores["p"].isna().sum()), "model": meter.model}
    alone, together = counts.values()
    draw, n = np.random.default_rng(0), len(left)
    gains = [f1(together[rows].sum(0)) - f1(alone[rows].sum(0)) for rows in (draw.integers(0, n, n) for _ in range(2000))]
    report["f1_gain"] = round(f1(together.sum(0)) - f1(alone.sum(0)), 4)
    report["f1_gain_95"] = [round(x, 4) for x in np.percentile(gains, [2.5, 97.5])]
    out = ROOT / "out" / "per_call"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.dataset}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
