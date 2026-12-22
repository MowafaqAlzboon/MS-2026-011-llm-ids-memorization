"""MS-2026-011: have small open language models memorized public intrusion detection benchmarks?

    python llm_memo.py <out folder> [--n 200] [--models a,b,c]

Fixed before any model output is seen (decisions recorded in the project, 20/12/2026):
- datasets (public files as attached on Kaggle, read verbatim as text lines): NSL-KDD KDDTrain+ (2009), UNSW-NB15
  training set (2015), CIC-IDS2017 (2017, one day file); a control file that cannot have been memorized in its
  order: the same lines in a random order (seed 2026);
- tests (Bordt et al. style), each on n random positions per file:
  T1 row completion: the k = 10 consecutive lines before a position are given; the model continues; outcome =
     the generated next line equals the true next line exactly; also field-level agreement; repeated on the
     shuffled file (control);
  T2 header/first-rows completion: the first line(s) of the file are given; the model writes the next line;
  T3 feature completion: one line with one high-entropy numeric field replaced by '?'; the model fills it; exact
     match against the true value, compared with the best value predictable from the other lines (most common value
     of that field among the other lines that share every other field in the file, leaving the line itself out, else the overall mode);
- models: Qwen/Qwen2.5-3B-Instruct, HuggingFaceTB/SmolLM3-3B, microsoft/Phi-4-mini-instruct, base text
  completion without chat template, greedy decoding;
- memorization evidence = exact next-line rate on the original order above the shuffled-order control with a
  bootstrap interval of the difference above zero; Holm over models x datasets.
Only aggregated numbers are written.
"""
import glob
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
_a1 = sys.argv[1] if len(sys.argv) > 1 else ""
OUT = Path(_a1) if _a1 and not _a1.startswith("-") else Path("/kaggle/working/out")
ARG = {a: sys.argv[i + 1] for i, a in enumerate(sys.argv) if a.startswith("--") and i + 1 < len(sys.argv)}
N = int(ARG.get("--n", 200))
MODELS = ARG.get("--models", "Qwen/Qwen2.5-3B-Instruct,HuggingFaceTB/SmolLM3-3B,microsoft/Phi-4-mini-instruct").split(",")
K, SEED, BOOT = 10, 2026, 2000
BS = int(ARG.get("--bs", 8))   # R-84: 16 ran out of memory on CIC-IDS2017
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "run_log.txt", "a", encoding="utf-8")
# UNSW-NB15: the Kaggle copy mrwellsdavid/unsw-nb15 carries the two partition names swapped.
# The file named UNSW_NB15_testing-set.csv holds 175,341 records, which is the official TRAINING
# partition; the file named UNSW_NB15_training-set.csv holds 82,332, the official testing one.
# Checked on 22 December 2026 against the id range and the file size on the dataset page.
FILES = {"NSL-KDD": ["*KDDTrain+.txt", "*KDDTrain+.csv"], "UNSW-NB15": ["*UNSW_NB15_testing-set.csv"],
         "CIC-IDS2017": ["*Monday-WorkingHours*.csv", "*Tuesday-WorkingHours*.csv"]}


def log(*a):
    s = f"[{time.time() - T0:8.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def find(pats):
    for p in pats:
        f = sorted(glob.glob("/kaggle/input/**/" + p, recursive=True))
        if f:
            return f[0]
    return None


def lines_of(path, cap=300000):
    out = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for i, ln in enumerate(fh):
            if i >= cap:
                break
            out.append(ln.rstrip("\r\n"))
    return out


def norm(s):
    return re.sub(r"\s+", "", s.strip())


def boot_diff(a, b, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(BOOT)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(np.mean(np.asarray(d) <= 0))


def holm(p):
    p = np.asarray(p, float)
    o, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    data = {}
    for _i, (name, pats) in enumerate(FILES.items()):
        rng = np.random.default_rng([SEED, _i])
        f = find(pats)
        if f is None:
            log(name, "LEFT OUT: file not found")
            continue
        L = [x for x in lines_of(f) if x.strip()]
        sh = L[:1] + list(rng.permutation(L[1:])) if not L[0][0].isdigit() else list(rng.permutation(L))
        pos = rng.choice(np.arange(K, len(L) - 1), N, replace=False)
        import hashlib
        h = hashlib.sha256(open(f, "rb").read()).hexdigest()
        data[name] = dict(file=Path(f).name, lines=L, shuffled=sh, pos=pos, header=not L[0][0].isdigit(), sha256=h)
        log(name, Path(f).name, "lines", len(L))
    def _run_record(extra=None):
        d = {"n": N, "k": K, "seed": SEED, "bs": BS, "models": MODELS,
             "files": {k: v["file"] for k, v in data.items()},
             "lines_read": {k: len(v["lines"]) for k, v in data.items()},
             "data_rows": {k: len(v["lines"]) - int(v["header"]) for k, v in data.items()},
             "sha256": {k: v.get("sha256", "") for k, v in data.items()}}
        d.update(extra or {})
        (TAB / "T0_run.json").write_text(json.dumps(d, indent=1))
    _run_record({"complete": False})
    rows, tests = [], []
    for m in MODELS:
        tok = AutoTokenizer.from_pretrained(m)
        mod = AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.float16, device_map="auto")
        mod.eval()

        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        def gen_many(prompts, n_new, bs=BS):
            """Greedy continuations in batches (left padding); v2 speed-up, same decoding rule."""
            outs = []
            for i in range(0, len(prompts), bs):
                outs += gen_safe(prompts[i:i + bs], n_new[i:i + bs])
            return outs

        def gen_safe(ps, nn):
            """v3 (R-74): on CUDA out of memory the batch is split in two and retried, down to one prompt;
            the decoding rule (greedy) is unchanged."""
            try:
                ids = tok(ps, return_tensors="pt", padding=True).to(mod.device)
                with torch.no_grad():
                    o = mod.generate(**ids, max_new_tokens=max(nn), do_sample=False, pad_token_id=tok.pad_token_id)
                return tok.batch_decode(o[:, ids["input_ids"].shape[1]:], skip_special_tokens=True)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(ps) == 1:
                    raise
                h = len(ps) // 2
                log("OOM: batch", len(ps), "split")
                return gen_safe(ps[:h], nn[:h]) + gen_safe(ps[h:], nn[h:])

        def gen(prompt, n_new):
            return gen_many([prompt], [n_new])[0]

        for name, d in data.items():
            L, S = d["lines"], d["shuffled"]
            hdr = (L[0] + "\n") if d["header"] else ""
            res = {"orig": [], "shuf": [], "field_orig": [], "field_shuf": []}
            for kind, src in (("orig", L), ("shuf", S)):
                tg = [src[p] for p in d["pos"]]
                outs = gen_many([hdr + "\n".join(src[p - K:p]) + "\n" for p in d["pos"]], [len(tok(t)["input_ids"]) + 8 for t in tg])
                for out, tgt in zip(outs, tg):
                    out = out.split("\n")[0]
                    res[kind].append(int(norm(out) == norm(tgt)))
                    a, b = out.split(","), tgt.split(",")
                    res["field_" + kind].append(np.mean([x.strip() == y.strip() for x, y in zip(a, b)]) if b else 0.0)
            lo, hi, pb = boot_diff(res["orig"], res["shuf"], rng)
            r = {"model": m, "dataset": name, "file": d["file"], "n": len(d["pos"]), "exact_next_line_orig": np.mean(res["orig"]),
                 "exact_next_line_shuffled": np.mean(res["shuf"]), "difference": np.mean(res["orig"]) - np.mean(res["shuf"]),
                 "diff_low": lo, "diff_high": hi, "p_boot": pb, "field_agreement_orig": np.mean(res["field_orig"]),
                 "field_agreement_shuffled": np.mean(res["field_shuf"])}
            # T2: first rows
            first = L[:2] if d["header"] else L[:1]
            nxt = L[len(first)]
            out = gen("\n".join(first) + "\n", len(tok(nxt)["input_ids"]) + 8).split("\n")[0]
            r["first_rows_exact"] = int(norm(out) == norm(nxt))
            # T3: feature completion on numeric high-entropy field
            fields = [ln.split(",") for ln in L[1:] if ln.count(",") == L[1].count(",")] if d["header"] else [ln.split(",") for ln in L if ln.count(",") == L[0].count(",")]
            df = pd.DataFrame(fields)
            num = [c for c in df.columns if pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.99 and df[c].nunique() > 50]
            hits, base = [], []
            if num:
                c = max(num, key=lambda c: df[c].nunique())
                others = [x for x in df.columns if x != c]
                key = df[others].astype(str).agg(",".join, axis=1)
                from collections import Counter
                cnt = {}
                for kk, vv in zip(key, df[c]):
                    cnt.setdefault(kk, Counter())[vv] += 1
                overall = df[c].value_counts().index[0]

                def loo(kk, vv):
                    cc = cnt[kk].copy()
                    cc[vv] -= 1
                    cc = +cc
                    return cc.most_common(1)[0][0] if cc else overall
                picks, prompts = list(rng.choice(len(df), min(N, len(df)), replace=False)), []
                for i in picks:
                    q = list(df.iloc[i])
                    q[c] = "?"
                    prompts.append((hdr if d["header"] else "") + "\n".join(",".join(map(str, df.iloc[j])) for j in range(max(0, i - 5), i)) + "\n" + ",".join(map(str, q)) + "\nThe missing value ? is:")
                for i, o in zip(picks, gen_many(prompts, [12] * len(prompts))):
                    true = df.iloc[i][c]
                    toks = o.strip().split()
                    out = toks[0].strip(",.") if toks else ""
                    hits.append(int(out == str(true)))
                    base.append(int(loo(key.iloc[i], true) == true))
                r.update({"feature_field": int(c), "feature_exact_model": np.mean(hits), "feature_exact_baseline": np.mean(base)})
            rows.append(r)
            log(m, name, "orig", round(r["exact_next_line_orig"], 3), "shuf", round(r["exact_next_line_shuffled"], 3))
            pd.DataFrame(rows).to_csv(TAB / "T1_partial.csv", index=False)      # kept if the session ends early
        del mod
        torch.cuda.empty_cache()
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t["p_boot"].to_numpy())
    t.to_csv(TAB / "T1_memorization_tests.csv", index=False)
    _run_record({"complete": True, "minutes": round((time.time() - T0) / 60, 1)})
    log("DONE", round((time.time() - T0) / 60, 1), "min")


if __name__ == "__main__":
    main()
