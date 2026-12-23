# -*- coding: utf-8 -*-
"""R-161: the next-row test of MS-2026-011 recomputed with a test that has a null (23/12/2026).

The independent review of 22 December found that the reported one-sided bootstrap p is not a
test under a null hypothesis: with an all-zero shuffled control every resampled difference is at
or above zero by construction, so the quantity reported as p is about (1 - rate)^n and not a
tail probability. Recomputed here as a one-sided Fisher exact test of the original count against
the shuffled count, n = 200 positions in each arm, with Holm correction over the nine tests.

The result changes the paper: on UNSW-NB15 the excess survives correction for SmolLM3-3B and
Phi-4-mini-instruct but NOT for Qwen2.5-3B-Instruct, whose adjusted value is 0.105.

    python3 02_code/fisher_holm.py
"""
import os, sys
import pandas as pd
from scipy.stats import fisher_exact

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "03_results", "checks_20261223", "S1_fisher_holm.csv")
N = 200

# model, dataset, exact count on the original order, exact count on the shuffled order
CELLS = [
    ("Qwen2.5-3B-Instruct", "NSL-KDD", 0, 0),
    ("Qwen2.5-3B-Instruct", "UNSW-NB15", 6, 0),
    ("Qwen2.5-3B-Instruct", "CIC-IDS2017", 2, 0),
    ("SmolLM3-3B", "NSL-KDD", 0, 0),
    ("SmolLM3-3B", "UNSW-NB15", 8, 0),
    ("SmolLM3-3B", "CIC-IDS2017", 1, 0),
    ("Phi-4-mini-instruct", "NSL-KDD", 0, 0),
    ("Phi-4-mini-instruct", "UNSW-NB15", 10, 0),
    ("Phi-4-mini-instruct", "CIC-IDS2017", 1, 0),
]


def holm(ps):
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    out, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        out[i] = run
    return out


def run():
    raw = []
    for _, _, a, b in CELLS:
        raw.append(fisher_exact([[a, N - a], [b, N - b]], alternative="greater")[1])
    adj = holm(raw)
    rows = []
    for (model, ds, a, b), p, q in zip(CELLS, raw, adj):
        rows.append({"model": model, "dataset": ds, "n": N,
                     "exact_original": a, "exact_shuffled": b,
                     "rate_original": round(a / N, 3), "rate_shuffled": round(b / N, 3),
                     "p_fisher": round(p, 6), "p_holm": round(q, 4),
                     "below_0_05": bool(q < 0.05)})
    d = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    d.to_csv(OUT, index=False)
    print(d.to_string(index=False))
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(run())
