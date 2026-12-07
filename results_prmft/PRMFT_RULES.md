# PRM fine-tune re-run: pre-specified rules

Written and committed before any re-run. PRM score file: `prm_ft_steps.jsonl` (our PRM fine-tuned on PRM800K), substituted for `data/processed/prm_skywork_steps.jsonl`.

- The only change vs the paper pipeline is the PRM score file (Skywork -> ours). Nothing else is tuned; same seeds, folds, thresholds-selection rules.
- Q1 detection: report ALL+PRM AUROC with our PRM (same CV-logistic definition as the paper, 5-fold x 10 repeats, seed 0) and the paired change vs ALL+PRM with Skywork (0.916). Also ALL without PRM stays 0.897 as a reference.
- Q2 localisation: report protocol F1 for ALL+PRM+(f') with our PRM, and for "our PRM alone" (48.5 / 50.1, must reproduce). The pipeline "adds something" if (ALL+PRM+(f') F1) minus (our PRM alone, same step rule) is > 0 with a paired bootstrap 95% interval (2,000 resamples, seed 0) entirely above 0; "adds nothing distinguishable" if the interval includes 0; "hurts" if entirely below 0. Report the numbers even if bad.
- Q3 probe: if a probe script exists, report probe gain in localisation exact match and in the invisible-first-wrong-step stratum, with our PRM features in the stack, same intervals as before.
- Every number is reported, including unfavourable ones; no change of rules after seeing results.
