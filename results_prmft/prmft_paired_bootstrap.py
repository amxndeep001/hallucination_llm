"""PRM fine-tune re-run: paired intervals that the existing scripts do not report (see PRMFT_RULES.md).

Q1  ALL + PRM mean AUROC, our PRM minus Skywork: same CV-logistic definition as src/final_protocol.py (evaluate_set,
    5-fold x 10 repeats, seed 0) on both score files; paired bootstrap with the repo's boot_idx (2,000 resamples, seed 0)
    and paired_delta, i.e. the same resamples for both.
Q2  ProcessBench protocol F1 (GSM8K-chosen thresholds, mean of the 4 splits): ALL + PRM mean + (f') minus our PRM alone,
    for each PRM-alone step rule ("first below t", "largest drop"). Both systems are built exactly as in
    src/final_protocol.py and src/protocol_prm_alone.py (same ids, same thresholds), and scored per problem. Paired
    bootstrap: 2,000 resamples, numpy default_rng(0), problems resampled with replacement within each split (so the
    4-split mean stays defined); thresholds and step predictions are held fixed at their full-sample values.

Run from the worktree root (reads data/processed/prm_skywork_steps.jsonl = our PRM, and the .SKYWORK.bak backup):
  python results_prmft/prmft_paired_bootstrap.py
"""
import csv, json, os, sys, warnings
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
from evaluate_all import SPLITS, load as load_split
from processbench_protocol import gsm8k_threshold, metrics
from prm_feature_eval import first_below, gsm8k_threshold as step_threshold, largest_drop, prm_step_features
from stage7_evaluate import boot_idx, evaluate_set, matrix, paired_delta
from step_features_eval import LP
from step_localisation_seeds import cv_first_rule
import step_localisation_learned as sl
from final_protocol import RULES, SCORES, read_jsonl

P = "data/processed"
OURS, SKY = f"{P}/prm_skywork_steps.jsonl", f"{P}/prm_skywork_steps.SKYWORK.bak"
OUT = "results_prmft/prmft_paired_bootstrap.csv"
N_BOOT, BOOT_SEED = 2000, 0
FP = "(f') (b) + PRM + LP"


def recs_with(prm, lp):
    recs = []
    for sp in SPLITS:
        for r in load_split(sp, "")["recs"]:
            r["prm_mean"] = float(np.mean(prm[r["id"]]))
            r["lp_mean_sol"] = float(np.mean(lp[r["id"]]["lp_mean"]))
            recs.append(r)
    return recs


def per_problem(sols, rule, thr):
    """-> (split, is_erroneous, hit) per problem; hit = flagged with the right step (erroneous) / not flagged (correct)."""
    out = []
    for s in sols:
        fl = s["score"] > thr
        err = s["label"] != -1
        out.append((s["split"], err, bool(fl and s["steps"][rule] == s["label"]) if err else (not fl)))
    return out


def mean_f1(pp, idx_by_split):
    f1s = []
    for sp in SPLITS:
        rows = [pp[i] for i in idx_by_split[sp]]
        e = [h for _, err, h in rows if err]
        c = [h for _, err, h in rows if not err]
        ae, ac = 100 * np.mean(e), 100 * np.mean(c)
        f1s.append(2 * ae * ac / (ae + ac) if ae + ac > 0 else 0.0)
    return float(np.mean(f1s))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    lp = read_jsonl(f"{P}/step_token_logprob.jsonl")
    prm_o = {i: r["step_scores"] for i, r in read_jsonl(OURS).items()}
    prm_s = {i: r["step_scores"] for i, r in read_jsonl(SKY).items()}
    rows = []

    # ---- Q1: detection, paired over the same CV folds and bootstrap resamples
    recs_o, recs_s = recs_with(prm_o, lp), recs_with(prm_s, lp)
    assert [r["id"] for r in recs_o] == [r["id"] for r in recs_s]
    y = np.array([r["label"] != -1 for r in recs_o], dtype=int)
    boots = boot_idx(y)
    f = SCORES["ALL + PRM mean"]
    p_o = evaluate_set(matrix(recs_o, f), y, "LR", boots)["p"]
    p_s = evaluate_set(matrix(recs_s, f), y, "LR", boots)["p"]
    a_o, a_s = roc_auc_score(y, p_o), roc_auc_score(y, p_s)
    assert round(a_o, 3) == 0.923 and round(a_s, 3) == 0.916, (a_o, a_s)
    d, lo, hi = paired_delta(y, p_o, p_s, boots)
    print(f"Q1 ALL + PRM mean AUROC: ours {a_o:.3f}, Skywork {a_s:.3f}; ours minus Skywork {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    rows.append({"question": "Q1", "comparison": "ALL + PRM mean AUROC: our PRM minus Skywork", "metric": "pooled AUROC",
                 "a": round(a_o, 3), "b": round(a_s, 3), "diff": round(d, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})

    # ---- Q2: (f') pipeline with our PRM, exactly as final_protocol.py
    err, _ = sl.load()
    for s in err:
        for row, ft in zip(s["rows"], prm_step_features(prm_o[s["id"]])):
            row.update(ft)
        for j, row in enumerate(s["rows"]):
            row.update({k: lp[s["id"]][k][j] for k in LP})
    steps_fp = cv_first_rule(err, RULES[FP], 0)
    sols_fp = [{"id": r["id"], "split": r["split"], "label": r["label"], "score": float(q), "steps": {FP: steps_fp.get(r["id"])}}
               for r, q in zip(recs_o, p_o)]
    pp_fp = per_problem(sols_fp, FP, gsm8k_threshold(sols_fp, FP))

    # our PRM alone, exactly as protocol_prm_alone.py
    step_t = step_threshold(sl.load()[0], prm_o)
    assert round(step_t, 4) == 0.8366, step_t
    sols_pa = [{"id": r["id"], "split": r["split"], "label": r["label"], "score": 1.0 - float(np.mean(prm_o[r["id"]])),
                "steps": {"first below t": first_below(prm_o[r["id"]], step_t), "largest drop": largest_drop(prm_o[r["id"]])}}
               for r in recs_o]

    full = {sp: [i for i, r in enumerate(recs_o) if r["split"] == sp] for sp in SPLITS}
    f1_fp = mean_f1(pp_fp, full)
    assert round(f1_fp, 1) == 59.1, f1_fp
    rng = np.random.default_rng(BOOT_SEED)
    resamples = []
    while len(resamples) < N_BOOT:
        b = {sp: rng.choice(ix, len(ix), replace=True) for sp, ix in full.items()}
        if all(0 < sum(recs_o[i]["label"] != -1 for i in b[sp]) < len(b[sp]) for sp in SPLITS):
            resamples.append(b)
    for rule, expect in (("first below t", 48.5), ("largest drop", 50.1)):
        pp_pa = per_problem(sols_pa, rule, gsm8k_threshold(sols_pa, rule))
        f1_pa = mean_f1(pp_pa, full)
        assert round(f1_pa, 1) == expect, (rule, f1_pa)
        ds = [mean_f1(pp_fp, b) - mean_f1(pp_pa, b) for b in resamples]
        lo, hi = np.percentile(ds, 2.5), np.percentile(ds, 97.5)
        verdict = "adds something" if lo > 0 else ("hurts" if hi < 0 else "adds nothing distinguishable")
        print(f"Q2 ALL + PRM + (f') {f1_fp:.1f} minus our PRM alone [{rule}] {f1_pa:.1f}: {f1_fp - f1_pa:+.1f} "
              f"[{lo:+.1f}, {hi:+.1f}] -> {verdict}")
        rows.append({"question": "Q2", "comparison": f"ALL + PRM mean + (f') minus our PRM alone ({rule})",
                     "metric": "protocol F1, GSM8K-chosen thresholds, mean of 4 splits", "a": round(f1_fp, 1),
                     "b": round(f1_pa, 1), "diff": round(f1_fp - f1_pa, 1), "ci_low": round(lo, 1), "ci_high": round(hi, 1),
                     "verdict": verdict})

    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["question", "comparison", "metric", "a", "b", "diff", "ci_low", "ci_high", "verdict"])
        w.writeheader()
        w.writerows(rows)
    print(f"-> {OUT}")
