# Have Small Open Language Models Memorized Intrusion Detection Benchmarks? A Next-Row Completion Test on NSL-KDD, UNSW-NB15 and CIC-IDS2017

Code and aggregated results of the study **Have Small Open Language Models Memorized Intrusion Detection Benchmarks? A Next-Row Completion Test on NSL-KDD, UNSW-NB15 and CIC-IDS2017** (MS-2026-011).

Author: Maen Alrashdan (ORCID: https://orcid.org/0000-0003-0451-7886), Department of Cybersecurity, Faculty of Information Technology, Jadara University, Jordan (dr.maen@jadara.edu.jo).

## Contents
- `code/` — the analysis code that produced the results.
- `results/tables/` — the frozen result tables reported in the paper (aggregated numbers only; no individual-level records).
- `SHA256SUMS.json` — SHA-256 fingerprint of every file in this repository.

## Data
Public files of NSL-KDD (KDDTrain+.txt), UNSW-NB15 (training set) and CIC-IDS2017 (Monday-WorkingHours, first 300,000 lines), read from their public Kaggle copies. The source data are not redistributed here. Generated rows were not stored; only aggregated rates are reported.

## How the analysis was run
PART 1 — The analysis that ran (Kaggle notebook llm-memo-011, version 3, 20/12/2026, GPU T4 x2, 307.8 minutes; outputs frozen in 03_results/kaggle_v3/sha256.json)

- Code: llm_memo.py (SHA-256 6ace0813…, written by the notebook cell from an embedded copy and printed at start; identical to 02_code/llm_memo.py). Earlier runs are not used: version 1 (one prompt per call, about 11 hours expected) and version 2 (batched, stopped by CUDA out of memory on CIC-IDS2017 after Qwen had finished NSL-KDD and UNSW-NB15; its two partial rows equal those of version 3). Version 3 differs from version 2 only by splitting a batch in two when GPU memory runs out (decoding rule unchanged).
- Data: three public files attached on Kaggle and read verbatim as text lines: NSL-KDD KDDTrain+.txt (125,973 lines, no header), UNSW-NB15 UNSW_NB15_training-set.csv (82,333 lines with header; the first column is a running row id), CIC-IDS2017 Monday-WorkingHours.pcap_ISCX.csv (first 300,000 lines, with header). Control: the same lines in a random order (seed 2026), header kept first.
- Models: Qwen/Qwen2.5-3B-Instruct, HuggingFaceTB/SmolLM3-3B, microsoft/Phi-4-mini-instruct; float16; plain text completion without chat template; greedy decoding; batches of 16 prompts with left padding (split on out-of-memory).
- Tests, each on n = 200 random positions per file (seed 2026):
  T1 next-row completion: the k = 10 lines before a position (plus the header line when the file has one) are given; outcome = the first generated line equals the true next line after removing white space; field agreement = share of comma-separated fields equal at the same place. Repeated at the same positions of the shuffled file. Difference original minus shuffled with a 2,000-resample bootstrap 95% interval and a one-sided bootstrap p (share of resampled differences <= 0); Holm correction over the 9 model x dataset tests. **That p is superseded — see PART 2.** With an all-zero shuffled control every resampled difference is at or above zero by construction, so the quantity is about (1 - rate)^n and not a tail probability under a null. T1_memorization_tests.csv is kept as the record of the run; the values to quote are those of S1_fisher_holm.csv.
  T2 first-rows completion: the first line (or header and first line) is given; outcome = exact next line (one test per file).
  T3 masked-feature completion: the numeric field with the most distinct values (column 5 (dst_bytes) in NSL-KDD, column 14 in CIC-IDS2017, column 0 (the running row id) in UNSW-NB15) is replaced by '?' in one line, after the 5 preceding lines; the first token the model writes is compared with the true value. Baseline: the most common value of that field among other lines sharing every other field (leave-one-out), else the overall mode.
- Results are in 03_results/tables/T1_memorization_tests.csv (all 9 rows, with p_holm) and T0_run.json.

PART 2 — Recomputation and a direct check, 23 December 2026, after two independent reviews

No model was run again. Both tables below are computed from the counts of the PART 1 run.

- `code/fisher_holm.py`, `results/tables/S1_fisher_holm.csv` — the next-row test redone as a one-sided Fisher exact test of the original count against the shuffled count (n = 200 in each arm), with Holm correction over the nine tests. This replaces the bootstrap p of PART 1, which has no null. **It changes the result**: on UNSW-NB15 the excess survives correction for SmolLM3-3B (p_holm 0.0291) and for Phi-4-mini-instruct, but NOT for Qwen2.5-3B-Instruct, whose adjusted value is 0.1053.
- `code/context_overlap.py`, `results/tables/S2_context_overlap.csv` — the check Section 3.7 named as the main weakness and that neither review could find: whether the true next line already stands among the ten context lines. The sampled positions are replayed from the recorded seed, and the replay reproduces the line counts of the frozen run exactly (125,973, 82,333 and 300,000). No exact copy of the target stands in the context of any UNSW-NB15 position, so the completions are not plain copying from the prompt; but for 33 of 200 positions a context line is identical to the target apart from its leading running id, and a mechanical rule that copies the previous line and adds one to that id reproduces the true next line at 6 of 200 — 0.03, the exact-completion rate of Qwen2.5-3B-Instruct. The same rule reproduces nothing on NSL-KDD or CIC-IDS2017.

## License
Code: MIT License. Result tables: CC BY 4.0.

## Citation
Please cite the article (details will be added on publication) and this repository's DOI.
