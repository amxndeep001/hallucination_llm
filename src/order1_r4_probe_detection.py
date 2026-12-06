"""Order-1, addition E, rung R4 (white-box): R3 + probe_max vs R3, solution-level detection.

Rule (order1_rules_R4.md, committed before this ran): REPORT ONLY, no pass/fail. The number to report is
AUROC(R3 + probe feature) - AUROC(R3) with a paired 95% bootstrap interval.
feature = max over steps of the leakage-free stacked probe log-odds (layer 19, mean pooling).

The probe is NOT re-implemented: fit_probe / probe_logit / load_hidden are imported from src/probe_eval.py (StandardScaler ->
PCA(64, random_state 0) -> LogisticRegression(C=0.1)), and the nesting copies the committed solution-level block of
probe_eval.py (lines 292-307): inside each of the committed 5-fold x 10 outer folds (RepeatedStratifiedKFold, seed 0),
  * test problems get log-odds from a probe fitted on the erroneous OUTER-TRAINING problems only;
  * outer-training problems get inner out-of-fold log-odds (StratifiedKFold(5, shuffle, random_state = repeat index)
    over the outer-training problems; probe fitted on the erroneous problems of the other inner folds).
So no problem of an outer test fold is ever used to fit a probe whose scores reach that fold's detector.

Check before reporting (must pass): the same per-step log-odds, pooled by MEAN and added to ALL + PRM mean, must reproduce the
committed results/probe.csv row (mid_mean: 0.918) and results/probe_delta.csv row (+0.002) at 3 decimals.

R3 = S7_TEXT + S4 + S3 + prm_mean + S7_LOGIT + LP3, as in order1/PRESPEC.md section E. Detector: StandardScaler +
LogisticRegression(C=1), AUROC of the out-of-fold probabilities averaged over the 10 repeats; paired bootstrap 2,000
resamples of problems (stage7_evaluate.boot_idx, seed 0). Row order and folds = the committed detection evaluation.

Usage (from the repo root):
  python src/order1_r4_probe_detection.py
Writes results_order1/probe_step_logodds.csv (per-step log-odds for every outer fold) and results_order1/r4_probe_detection.csv.
"""
import csv, json, os, sys, warnings
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_all import SPLITS, load as load_split
from probe_eval import fit_probe, load_hidden, probe_logit, read_jsonl
from stage7_evaluate import MODELS, N_REPEATS, N_SPLITS, SEED, boot_idx, matrix, paired_delta
import final_protocol as fp
import step_localisation_learned as sl

P = "data/processed"
OUT = "results_order1"
SETTING = "mid_mean"                                    # layer 19, mean pooling

S4 = ["n_fail", "n_checked", "first_fail_step", "sympy_flag", "n_equations"]
S3 = ["s3_min_support", "s3_first_low_step", "s3_n_low_steps", "s3_mean_support", "s3_n_steps_with_signal",
      "s3_frac_steps_with_signal"]
S7_TEXT = ["majority_share", "agree_with_original", "n_clusters", "semantic_entropy", "no_answer_rate", "n_tokens_mean",
           "truncated_rate"]
S7_LOGIT = ["mean_logprob_mean", "mean_logprob_min", "mean_entropy_mean", "mean_entropy_max"]
LP3 = ["lp_mean_mean", "lp_min_min", "lp_num_mean_mean"]
R3 = S7_TEXT + S4 + S3 + ["prm_mean"] + S7_LOGIT + LP3


def oof_detector(X, y, outer):
    p = np.zeros((N_REPEATS, len(y)))
    for f_i, (tr, te) in enumerate(outer):
        p[f_i // N_SPLITS, te] = MODELS["LR"]().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p.mean(0)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    os.makedirs(OUT, exist_ok=True)
    H = load_hidden(f"{P}/step_hidden_states.npz")[SETTING]
    prm = {i: r["step_scores"] for i, r in read_jsonl(f"{P}/prm_skywork_steps.jsonl").items()}
    lp = read_jsonl(f"{P}/step_token_logprob.jsonl")
    sols, _ = sl.load()
    by_id = {s["id"]: s for s in sols}

    recs = []
    for sp in SPLITS:
        for r in load_split(sp, "")["recs"]:
            r["prm_mean"] = float(np.mean(prm[r["id"]]))
            r["lp_mean_mean"] = float(np.mean(lp[r["id"]]["lp_mean"]))
            r["lp_min_min"] = float(np.min(lp[r["id"]]["lp_min"]))
            r["lp_num_mean_mean"] = float(np.mean(lp[r["id"]]["lp_num_mean"]))
            recs.append(r)
    y = np.array([r["label"] != -1 for r in recs], dtype=int)
    assert len(y) == 1300 and y.sum() == 777
    boots = boot_idx(y)
    outer = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(np.zeros(len(y)), y))

    # per-step log-odds, nested exactly as probe_eval.py lines 292-307; probe_max and probe_mean per outer fold
    f_max = np.zeros((len(outer), len(y)))
    f_mean = np.zeros((len(outer), len(y)))
    log_rows = []
    for f_i, (tr, te) in enumerate(outer):
        r_i = f_i // N_SPLITS
        te_set = set(te)
        err_tr = [by_id[recs[i]["id"]] for i in tr if recs[i]["label"] != -1]
        assert not ({s["id"] for s in err_tr} & {recs[i]["id"] for i in te})
        full = fit_probe(err_tr, range(len(err_tr)), H)
        z_of = {}
        for i in te:
            z_of[i] = ("test", probe_logit(full, H[recs[i]["id"]]))
        for itr, ite in StratifiedKFold(n_splits=5, shuffle=True, random_state=r_i).split(np.zeros(len(tr)), y[tr]):
            e = [by_id[recs[i]["id"]] for i in tr[itr] if recs[i]["label"] != -1]
            clf = fit_probe(e, range(len(e)), H)
            for i in tr[ite]:
                z_of[i] = ("train_inner_oof", probe_logit(clf, H[recs[i]["id"]]))
        assert len(z_of) == len(y)
        for i, (role, z) in z_of.items():
            f_max[f_i, i], f_mean[f_i, i] = z.max(), z.mean()
            for j, v in enumerate(z):
                log_rows.append((recs[i]["id"], j, round(float(v), 6), r_i, f_i % N_SPLITS, role))
        print(f"outer fold {f_i + 1}/{len(outer)}", flush=True)

    with open(f"{OUT}/probe_step_logodds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "step_idx", "logodds", "repeat", "fold", "role"])
        w.writerows(log_rows)

    def oof_with(Xb, feat):
        p = np.zeros((N_REPEATS, len(y)))
        for f_i, (tr, te) in enumerate(outer):
            X = np.column_stack([Xb, feat[f_i]])
            p[f_i // N_SPLITS, te] = MODELS["LR"]().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        return p.mean(0)

    # check: reproduce committed ALL + PRM mean + probe mean (mid_mean)
    Xall = matrix(recs, fp.SCORES["ALL + PRM mean"])
    p_all = oof_detector(Xall, y, outer)
    p_all_mean = oof_with(Xall, f_mean)
    d_chk = paired_delta(y, p_all_mean, p_all, boots)
    chk = (round(roc_auc_score(y, p_all), 3), round(roc_auc_score(y, p_all_mean), 3), round(d_chk[0], 3))
    print(f"CHECK ALL+PRM {chk[0]} (0.916), +probe mean {chk[1]} (0.918), delta {chk[2]:+.3f} (+0.002) "
          f"[{d_chk[1]:+.3f}, {d_chk[2]:+.3f}] (committed [-0.001, +0.005])")
    if chk != (0.916, 0.918, 0.002):
        raise SystemExit("CHECK FAILED: does not reproduce the committed probe solution-level result; stopping")

    # R3 vs R3 + probe_max
    X3 = matrix(recs, R3)
    p3 = oof_detector(X3, y, outer)
    p4 = oof_with(X3, f_max)
    a3, a4 = roc_auc_score(y, p3), roc_auc_score(y, p4)
    ci = lambda p: np.percentile([roc_auc_score(y[i], p[i]) for i in boots], [2.5, 97.5])
    c3, c4 = ci(p3), ci(p4)
    d, lo, hi = paired_delta(y, p4, p3, boots)
    rows = [
        {"method": "R3 (S7_TEXT + S4 + S3 + prm_mean + S7_LOGIT + LP3)", "n_features": len(R3), "auroc": round(a3, 4),
         "ci_low": round(c3[0], 4), "ci_high": round(c3[1], 4), "delta_vs_R3": "", "delta_ci_low": "", "delta_ci_high": ""},
        {"method": "R4 = R3 + probe_max (layer 19, mean pooling)", "n_features": len(R3) + 1, "auroc": round(a4, 4),
         "ci_low": round(c4[0], 4), "ci_high": round(c4[1], 4), "delta_vs_R3": round(d, 4), "delta_ci_low": round(lo, 4),
         "delta_ci_high": round(hi, 4)},
        {"method": "check: ALL + PRM mean + probe mean (committed 0.918, delta +0.002 [-0.001, +0.005])", "n_features": "",
         "auroc": round(roc_auc_score(y, p_all_mean), 4), "ci_low": "", "ci_high": "", "delta_vs_R3": "",
         "delta_ci_low": "", "delta_ci_high": ""},
    ]
    with open(f"{OUT}/r4_probe_detection.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"R3 {a3:.3f} [{c3[0]:.3f}, {c3[1]:.3f}]  R3+probe_max {a4:.3f} [{c4[0]:.3f}, {c4[1]:.3f}]  "
          f"delta {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
