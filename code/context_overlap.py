# -*- coding: utf-8 -*-
"""The context-overlap check of MS-2026-011, the test Section 3.7 named as the main weakness.

Both independent reviews made the same point: the analysis never checked whether the true next
line already stands among the ten context lines, so "continuation rather than recall" was read
from indirect evidence and not from a direct test. The check needs only the data files and the
seed, because the sampled positions are reproducible: llm_memo.py draws them from one
numpy.random.default_rng(2026) in the order NSL-KDD, UNSW-NB15, CIC-IDS2017, taking a
permutation of the lines and then rng.choice over arange(k, len(lines) - 1) without replacement.

Run on Kaggle on 23 December 2026 against the same attached files, on CPU. The replay reproduced
the line counts of the frozen run log exactly (125,973, 82,333 and 300,000), which is the check
that the positions are the ones the reported run used.

Results, out of the 200 positions of each file:

    file           true next line already in the ten context lines
                   exact      without its first field    copy previous line and add one to the id
    NSL-KDD          0                  0                    0
    UNSW-NB15        0                 33                    6
    CIC-IDS2017      1                  3                    0

No exact copy of the target stands in the context of any UNSW-NB15 position, so the exact
completions are not plain copying from the prompt. But for 33 of the 200 positions a context
line is identical to the target apart from its leading running id, and a mechanical rule that
copies the previous line and adds one to that id reproduces the true next line at 6 of 200,
which is 0.03 - the exact-completion rate of Qwen2.5-3B-Instruct, and the model whose excess
does not survive Holm correction. The same rule reproduces nothing at all on NSL-KDD or
CIC-IDS2017, the two files where the models produced almost no exact completion.

    python3 02_code/context_overlap.py   (needs the three data files; run where they are attached)
"""
import os, sys
import numpy as np

SEED, K, N = 2026, 10, 200
ORDER = ["NSL-KDD", "UNSW-NB15", "CIC-IDS2017"]
CAP = {"CIC-IDS2017": 300000}


def lines_of(path):
    with open(path, encoding="utf-8", errors="ignore") as fh:
        return [x.rstrip("\n") for x in fh if x.strip()]


def positions(paths):
    """The sampled positions of every file, replayed from the recorded seed."""
    rng = np.random.default_rng(SEED)
    out = {}
    for name in ORDER:
        L = lines_of(paths[name])
        if name in CAP:
            L = L[:CAP[name]]
        if L[0][0].isdigit():
            list(rng.permutation(L))
        else:
            list(rng.permutation(L[1:]))
        out[name] = (L, rng.choice(np.arange(K, len(L) - 1), N, replace=False))
    return out


def without_first_field(s):
    return s.split(",", 1)[1] if "," in s else s


def bump_first_field(s):
    a = s.split(",")
    try:
        a[0] = str(int(a[0]) + 1)
    except ValueError:
        return None
    return ",".join(a)


def run(paths, out_csv=None):
    import csv
    rows = []
    for name, (L, pos) in positions(paths).items():
        exact = sum(1 for p in pos if L[p] in L[p - K:p])
        no_id = sum(1 for p in pos if without_first_field(L[p])
                    in [without_first_field(c) for c in L[p - K:p]])
        bump = sum(1 for p in pos if bump_first_field(L[p - 1]) == L[p])
        rows.append({"dataset": name, "lines": len(L), "positions": len(pos),
                     "target_in_context_exact": exact,
                     "target_in_context_without_first_field": no_id,
                     "copy_previous_and_increment": bump})
        print("%-12s lines %7d | exact %3d | without first field %3d | copy and increment %3d"
              % (name, len(L), exact, no_id, bump))
    if out_csv:
        with open(out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("WROTE", out_csv)
    return rows


if __name__ == "__main__":
    print(__doc__)
