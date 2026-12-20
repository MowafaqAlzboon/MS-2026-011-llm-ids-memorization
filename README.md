# Have Small Open Language Models Memorized Intrusion Detection Benchmarks? A Next-Row Completion Test on NSL-KDD, UNSW-NB15 and CIC-IDS2017

Code and aggregated results of the study **Have Small Open Language Models Memorized Intrusion Detection Benchmarks? A Next-Row Completion Test on NSL-KDD, UNSW-NB15 and CIC-IDS2017** (MS-2026-011).

Author: Mowafaq Salem Alzboon, Department of Medical Sciences, College of Applied Medical Sciences, Amman Arab University, Jordan (m.alzboon@aau.edu.jo).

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
  T1 next-row completion: the k = 10 lines before a position (plus the header line when the file has one) are given; outcome = the first generated line equals the true next line after removing white space; field agreement = share of comma-separated fields equal at the same place. Repeated at the same positions of the shuffled file. Difference original minus shuffled with a 2,000-resample bootstrap 95% interval and a one-sided bootstrap p (share of resampled differences <= 0); Holm correction over the 9 model x dataset tests.
  T2 first-rows completion: the first line (or header and first line) is given; outcome = exact next line (one test per file).
  T3 masked-feature completion: the numeric field with the most distinct values (column 5 (dst_bytes) in NSL-KDD, column 14 in CIC-IDS2017, column 0 (the running row id) in UNSW-NB15) is replaced by '?' in one line, after the 5 preceding lines; the first token the model writes is compared with the true value. Baseline: the most common value of that field among other lines sharing every other field (leave-one-out), else the overall mode.
- Results are in 03_results/tables/T1_memorization_tests.csv (all 9 rows, with p_holm) and T0_run.json.

## License
Code: MIT License. Result tables: CC BY 4.0.

## Citation
Please cite the article (details will be added on publication) and this repository's DOI.
