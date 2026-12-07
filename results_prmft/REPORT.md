# PRM fine-tune re-run: does the pipeline still add anything with a stronger PRM?

Rules were fixed before any run in `results_prmft/PRMFT_RULES.md` (commits `2114c77` on `prmft-rerun`, `f4a8169` on
`prmft-rerun-probe`). The only change from the paper pipeline is the PRM step-score file: Skywork is replaced by our PRM
fine-tuned on PRM800K (`prm_ft_steps.jsonl`, md5 `1af5d8b47e403c38a7778b8688d71fd2`, 1,300 ids, the same ids and step
counts as the Skywork file). Same seeds, folds and threshold-selection rules throughout.

**Reproduction check.** I re-ran `prm_feature_eval.py` on the backed-up Skywork file, writing to a scratch folder. Its
three output CSVs are byte-identical to the committed `results/prm_feature_*.csv`, so this environment reproduces the
paper exactly. Every script printed sklearn "overflow / invalid value in matmul" RuntimeWarnings, and the Skywork re-run
printed exactly the same number of them (12,750), so they come from the environment's maths library, not from the new
PRM file.

## Results

Skywork values are the paper's committed numbers in `results/`. Protocol F1 = ProcessBench protocol F1, GSM8K-chosen
thresholds, mean of the 4 splits. The probe is (f') + probe at layer 19, mean pooling: the setting the paper reports.

| PRM | PRM-alone AUROC (raw) | ALL+PRM AUROC [95% CI] | PRM-alone protocol F1 (first below t / largest drop) | ALL+PRM+(f') protocol F1 | (f') + probe protocol F1 | probe gain on invisible first wrong steps, exact match (seed range; seeds with CI > 0) |
|---|---|---|---|---|---|---|
| Skywork (paper) | 0.855 [0.832, 0.875] | 0.916 [0.899, 0.931] | 36.0 / 33.1 | 51.4 | 57.5 | +15.7 [+13.0, +17.9]; 10/10 |
| **Ours (PRM800K fine-tune)** | **0.868** [0.848, 0.887] | **0.923** [0.907, 0.937] | **48.5 / 50.1** | **59.1** | **59.6** | **+0.7** [−2.7, +3.6]; **0/10** |

ALL without PRM is 0.897 [0.877, 0.914] in both runs, as expected.

## Q1: Detection (ALL+PRM AUROC)

- ALL+PRM with our PRM: **0.923 [0.907, 0.937]** (CV logistic, 5-fold × 10 repeats, seed 0).
- Paired change vs ALL+PRM with Skywork (0.916): **+0.007 [−0.001, +0.015]** (paired bootstrap, 2,000 resamples, seed 0).
  The interval includes 0, so our PRM does not make ALL+PRM detection distinguishably better than Skywork does.
- Does stacking still add anything for detection? ALL+PRM minus ALL is +0.026 [+0.017, +0.036] (Skywork: +0.019
  [+0.012, +0.028]). ALL+PRM (0.923) is also above our PRM alone (0.868, raw). I did not compute a paired interval for
  that last gap.

## Q2: Localisation (protocol F1): **"adds something"**

ALL+PRM+(f') with our PRM: **59.1**. Our PRM alone reproduces **48.5** (first below t, t = 0.8366) and **50.1** (largest drop).

| comparison | difference | paired 95% interval | verdict (PRMFT_RULES.md) |
|---|---|---|---|
| ALL+PRM+(f') minus our PRM alone, first below t | **+10.6** | [+7.8, +13.4] | **adds something** |
| ALL+PRM+(f') minus our PRM alone, largest drop | **+9.0** | [+6.1, +11.9] | **adds something** |

None of the scripts outputs this interval, so I computed it with a small separate script,
`results_prmft/prmft_paired_bootstrap.py`. It rebuilds both systems with the repo's own code (same solution ids, same
thresholds, same step rules) and asserts that it reproduces 59.1, 48.5 and 50.1 before bootstrapping. Bootstrap: 2,000
resamples, seed 0, problems resampled within each split so the 4-split mean stays defined; thresholds and step
predictions are held fixed at their full-sample values. Output: `prmft_paired_bootstrap.csv`.

The gap is smaller than with Skywork: 51.4 vs 36.0 / 33.1 was +15.4 / +18.3; it is now +10.6 / +9.0.

## Q3: Probe: **the probe's gain disappears**

`probe_eval.py` (fold seeds 0–9, paired bootstrap 2,000 resamples, seed 0; same intervals as the paper), with our PRM
features in the stack:

| layer 19, mean | (f') exact | (f') + probe exact | gain [seed range]; seeds with CI > 0 |
|---|---|---|---|
| Skywork, pooled | 43.2 | 52.0 | +8.8 [+7.1, +9.9]; 10/10 |
| Skywork, invisible first wrong step | 18.4 | 34.1 | +15.7 [+13.0, +17.9]; 10/10 |
| **Ours, pooled** | 54.0 | 54.6 | **+0.7** [−1.0, +1.5]; **0/10** |
| **Ours, invisible first wrong step** | 40.3 | 41.0 | **+0.7** [−2.7, +3.6]; **0/10** |

- Pre-registered criterion (≥ +4 points on invisible steps, CI > 0 on ≥ 8/10 seeds): **"does NOT meet the criterion" in all
  4 settings** (+1.0, +0.7, +0.4, −0.0 points; 0/10 seeds each). With Skywork, all 4 settings met it.
- Protocol F1 (`probe_validation.py protocol`, fold seed 0): (f') 59.1 → (f') + probe [layer 19, mean] 59.6 (+0.5). Other
  settings: −0.2, +0.0, +1.1. With Skywork it was 51.4 → 57.5 (+6.1). Like the paper's run, this control reports no interval.
- Detection: ALL+PRM+probe minus ALL+PRM = −0.000 [−0.001, +0.001] (Skywork: +0.002 [−0.001, +0.005]).
- Leave-one-split-out transfer (best setting, layer 28 mean): pooled +1.3 [−0.6, +3.1] (Skywork: +11.6 [+8.2, +14.8]).

In plain terms: our PRM alone now localises invisible first wrong steps about as well as Skywork + probe did (40.3% exact
match vs 34.1%), and the hidden-state probe adds nothing distinguishable on top of it.

## Not run

- `transfer_loso.py`: it stops at a check against the committed Skywork file (`transfer_loso.py:161`: "in-distribution
  gsm8k ALL + PRM mean LR 0.970 != committed 0.961"). Getting past it would mean changing logic, so it was skipped (not
  needed for Q1–Q3).
- `order1_length_localisation.py`: not run, as instructed (its `n_tokens` length bins would change).
- `order1_r4_probe_detection.py`: not run. It was not in the task, and its reproduction check against the committed Skywork
  probe result would fail.

## Every edit (worktree copies only; nothing on main, nothing in results/)

`hallu_prmft` (branch `prmft-rerun`):
1. `src/protocol_prm_alone.py:27`: `COMMITTED_STEP_T` 0.5348 → 0.8366 (allowed by the task).
2. `src/final_protocol.py:74`: assert ALL+PRM AUROC `== 0.916` → `== 0.923` (approved during the run).
3. `data/processed/prm_skywork_steps.jsonl` replaced by our file, original kept as `prm_skywork_steps.SKYWORK.bak`
   (Step 2.1; **not committed**).
4. New: `results_prmft/prmft_paired_bootstrap.py` (the separate interval script).

`hallu_prmft_probe` (branch `prmft-rerun-probe`):
1. `src/probe_eval.py:286`: `== 0.916` → `== 0.923` (approved).
2. `src/probe_validation.py:514`: `== 0.916` → `== 0.923` (approved).
3. `src/probe_validation.py:537`: the reference file for the (f') reproduction check changed from `results/final_protocol.csv`
   to `results_prmft/final_protocol.csv`, a copy of this re-run's output (approved). Its log line still prints the
   hardcoded text "reproduces … (mean F1 51.4)"; the check actually compared against 59.1 and passed.
4. `probe_validation.py` has no output flag: its outputs landed in `results/` and were moved to `results_prmft/`, then
   `git checkout -- results/` was run.
5. Same score-file swap as above (not committed); hidden-state `.npz` caches copied locally from the main folder (git-ignored).

Caveat on labels: the output logs and CSV headers still say "Skywork-o1-Open-PRM" and "Skywork Community License",
because that text is hardcoded in the scripts. Every number under `results_prmft/` was computed with our PRM.
