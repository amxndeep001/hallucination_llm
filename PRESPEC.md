# Pre-specification: fine-tuning a PRM on PRM800K (written before any training run)

Commit this file (and `git hash-object PRESPEC.md`) BEFORE running anything on Colab. Anything not listed here that is
changed after seeing a ProcessBench number must be reported as a deviation.

## Question
Does a process reward model that we train ourselves on a fully documented, public dataset (PRM800K) match the Skywork-o1-Open-PRM
(training data undisclosed) as (a) an error detector and (b) a first-wrong-step localiser on our 1,300 ProcessBench problems?
It is a transparency/comparability check, not an attempt to beat a state of the art.

## Fixed design (no tuning on ProcessBench)
- Backbone Qwen/Qwen2.5-Math-1.5B-Instruct (record the resolved commit hash in `meta.json`), LoRA r=16, alpha=32, dropout 0.05 on
  q,k,v,o,gate,up,down + one linear head; loss = BCE on the logit at each step-closing "\n" token (1 correct, 0 wrong).
- Data (`prm800k_prepare.py`): PRM800K phase1+phase2 train; step label 1 = rating 0/1, 0 = rating -1; each trajectory cut at its first
  wrong step; duplicates removed.
- Rule D1 (decontamination): drop every PRM800K problem that equals (letters+digits, lower-case) or overlaps (word-5-gram Jaccard >= 0.6)
  ANY of the 3,400 ProcessBench problems in data/processed/pb_*.jsonl. Applied to train, val and test.
- Rule S1 (split): by problem, sha256(seed "0" + problem) -> 5% val, rest train. PRM800K phase*_test (decontaminated, and with no
  problem in train/val) is the held-out PRM800K test.
- Training: at most 2 trajectories per problem, 12,000 trajectories (seed 0), 1 epoch, max 1,024 tokens (longer dropped), micro-batch 4 x accum 4,
  lr 1e-4 (LoRA) / 1e-3 (head), cosine, 3% warm-up, fp16 autocast, neg-weight 1.0, seed 0. One run.
- Checkpoint = the one with the best validation step-level AUROC (decontaminated val). ProcessBench is never used to choose it.

## Evaluation (`prm_eval.py`, `prm_report.py`) on the same 1,300 problems and the same step boundaries as the Skywork scores
Reported for both models with identical code (the report script must first reproduce the Skywork numbers: AUROC 0.855, F1 36.0 / 33.1).
- P1 (primary): pooled AUROC of 1 - mean step score, with a paired bootstrap (2,000, seed 0) of the difference FT - Skywork.
  Verdict: "better" if the 95% interval is entirely > 0; "worse" if entirely < 0; otherwise "comparable (not distinguishable)".
- P2: ProcessBench-protocol F1, rule "first below t", GSM8K-chosen thresholds, mean of the 4 splits (Skywork: 36.0). Descriptive; no interval.
- D (descriptive, no verdict): per-split AUROC; AUROC with 1 - min score; "largest drop" F1; validation and PRM800K-test step AUROC;
  in-domain (MATH) vs out-of-domain (GSM8K, OlympiadBench, Omni-MATH) split.
- Secondary (needs the main repo): replace the Skywork scores by ours in `prm_feature_eval.py --prm ...` and re-run ALL+PRM and (f');
  report the change in AUROC / localisation with the repo's own intervals. Also descriptive.

## What would count as a null or negative result (both are reported)
- Verdict "worse" or "comparable" on P1 is a valid outcome; it is reported as such and the paper's claim stays "Skywork as a black-box reader".
- If the fine-tuned model is better on MATH (in-domain) but not elsewhere, that is stated as domain dependence, not as a win.

## Known limits stated in advance
- PRM800K covers MATH-style problems only (no GSM8K, Olympiad, Omni-MATH style), and was collected by active learning on convincing
  wrong-answer solutions (about 85% of trajectories end in a wrong step), so the training prior differs from ProcessBench.
- Decontamination by exact/near-duplicate text cannot remove same-skill or paraphrased overlap.
- 12k trajectories, 1 epoch, 1 seed on one 1.5B model: no claim about scaling or seed variance.
- The code was smoke-tested only with a tiny random model on CPU; the first real run is the first test with Qwen weights.
