"""Overfitting diagnostics across all three trained model regimes:
  1. ProcessBench main system (1,300 problems: 5-foldx10 CV, Leave-One-Split-Out domain transfer,
     GSM8K-only threshold calibration, inner-OOF vs held-out stacked probe, and zero-shot MR-GSM8K-500).
  2. PRM800K model (200 phase2_train / 100 phase2_test + zero-shot transfer to math_shepherd_test).
  3. Math-Shepherd model (200 math_shepherd_train / 100 math_shepherd_test + zero-shot transfer to prm800k_test).

Five overfitting checks are computed for every regime:
  A. Train (resubstitution) vs Out-of-Fold CV vs Held-Out Test / OOD generalization gaps
     (solution AUROC, exact step localisation, and ProcessBench-protocol F1).
  B. Naive in-sample probe stacking vs proper inner-5-fold OOF probe stacking (quantifies how much
     high-dimensional 1,536-d hidden-state probe memorization is suppressed by inner-OOF stacking).
  C. Label-permutation null test (5-fold OOF AUROC & exact step match under shuffled labels must
     collapse to chance ~0.50, ruling out subtle fold/scaler/PCA/feature leakage).
  D. Threshold calibration overfitting gap (oracle hindsight threshold optimized on test labels
     minus frozen train-calibrated threshold applied unchanged to test).
  E. Learning-curve progression (25%, 50%, 75%, 100% stratified train subsets -> held-out test)
     and L2 regularization C-sweep ({0.01, 0.1, 1.0, 10.0}) stability.

Usage:
  python src/overfitting_diagnostics.py
"""
import argparse, csv, json, os, warnings
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_all import SPLITS as PB_SPLITS, load as load_pb_split
from prm_feature_eval import prm_step_features
from processbench_protocol import best_threshold, gsm8k_threshold, metrics
from stage7_evaluate import ALL, MODELS, matrix
from step_features_eval import LP, VARIANTS
from transfer_loso import fit_steps, loso_folds, predict_steps
import final_protocol as fp
import math_shepherd_data as msd
import math_shepherd_train_eval as mse
import prm800k_data as p8d
import prm800k_train_eval as p8e
import probe_eval as pe
import second_benchmark_data as sbd
import second_benchmark_eval as sbe
import step_localisation_learned as sl

FP = VARIANTS["(f') (b) + PRM + LP"]
ALL_PRM = fp.SCORES["ALL + PRM mean"]
C_GRID = (0.01, 0.1, 1.0, 10.0)
TRAIN_FRACTIONS = (0.25, 0.50, 0.75, 1.00)


def _lr(c=1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))


def _fit_steps_c(sols, idx, feats, c=1.0):
    X, y = [], []
    for i in idx:
        s = sols[i]
        for k in range(s["label"] + 1):
            X.append([s["rows"][k][f] for f in feats])
            y.append(int(k == s["label"]))
    return _lr(c).fit(np.asarray(X, float), np.asarray(y, int))


def _exact_acc(err_sols, pred_map):
    return 100.0 * float(np.mean([pred_map[s["id"]] == s["label"] for s in err_sols]))


def _protocol_f1(recs, scores, step_map, threshold):
    lab = [{"id": r["id"], "label": r["label"]} for r in recs]
    flagged = [float(q) > threshold for q in scores]
    steps = [step_map.get(r["id"]) for r in recs]
    return float(metrics(lab, flagged, steps)[2])


def _oracle_protocol_f1(recs, scores, step_map):
    ps = [{"id": r["id"], "label": r["label"], "score": float(q), "steps": {"r": step_map.get(r["id"])}}
          for r, q in zip(recs, scores)]
    t_oracle = float(best_threshold(ps, "r"))
    return _protocol_f1(recs, scores, step_map, t_oracle), t_oracle


# ------------------------------------------------------------------ 0. Overlap audit
def audit_overlap_integrity():
    """Verify zero exact or Jaccard>=0.8 problem overlap between every train/test pair."""
    pb_texts = list(sbd.our_problems().values())
    sets = {
        "processbench_1300": pb_texts,
        "prm800k_train": [sbd.norm_text(r["problem"]) for r in sbd.read_jsonl(p8d.paths("prm800k_train")["raw"])],
        "prm800k_test": [sbd.norm_text(r["problem"]) for r in sbd.read_jsonl(p8d.paths("prm800k_test")["raw"])],
        "math_shepherd_train": [sbd.norm_text(r["problem"]) for r in sbd.read_jsonl(msd.paths("math_shepherd_train")["raw"])],
        "math_shepherd_test": [sbd.norm_text(r["problem"]) for r in sbd.read_jsonl(msd.paths("math_shepherd_test")["raw"])],
    }
    pairs_to_check = [
        ("prm800k_train", "prm800k_test"),
        ("prm800k_train", "processbench_1300"),
        ("prm800k_test", "processbench_1300"),
        ("math_shepherd_train", "math_shepherd_test"),
        ("math_shepherd_train", "processbench_1300"),
        ("math_shepherd_test", "processbench_1300"),
        ("math_shepherd_train", "prm800k_test"),
        ("prm800k_train", "math_shepherd_test"),
    ]
    out = {}
    for a_name, b_name in pairs_to_check:
        exact, by_len = msd._build_exclusion_index(sets[b_name])
        collisions = sum(1 for t in sets[a_name] if msd._is_excluded(t, exact, by_len))
        out[f"{a_name}__vs__{b_name}"] = collisions
    return out


# ------------------------------------------------------------------ 1. ProcessBench (1,300)
def load_processbench_no_raw_hidden():
    """Load all 1,300 ProcessBench solutions + 777 erroneous step tables + MR-GSM8K-500 OOD test set."""
    prm = {i: r["step_scores"] for i, r in p8e._jsonl_by_id("data/processed/prm_skywork_steps.jsonl").items()}
    lp = p8e._jsonl_by_id("data/processed/step_token_logprob.jsonl")
    recs = []
    for sp in PB_SPLITS:
        for r in load_pb_split(sp, "")["recs"]:
            r["prm_mean"] = float(np.mean(prm[r["id"]]))
            recs.append(r)
    sols, _ = sl.load()
    for s in sols:
        for j, (row, pf) in enumerate(zip(s["rows"], prm_step_features(prm[s["id"]]))):
            row.update({**pf, **{k: lp[s["id"]][k][j] for k in LP}})
    return recs, sols, prm


def load_mr_gsm8k_500_no_hidden():
    pa = sbd.paths("mr_gsm8k_500")
    raw = {r["id"]: r for r in p8e._jsonl_by_id(pa["raw"]).values()}
    pb, s3, s4, s7 = (p8e._jsonl_by_id(pa[k]) for k in ("pb", "s3", "s4", "s7"))
    prm = {i: r["step_scores"] for i, r in p8e._jsonl_by_id(pa["prm"]).items()}
    lp = p8e._jsonl_by_id(pa["lp"])
    n_claims = defaultdict(lambda: defaultdict(int))
    for c in sbd.read_jsonl(pa["claims"]):
        n_claims[c["id"]][c["step"]] += 1
    recs, sols = [], []
    for i, rw in raw.items():
        recs.append(dict(s7[i], split="mr_gsm8k_500", prm_mean=float(np.mean(prm[i]))))
        sols.append({
            "id": i, "split": "mr_gsm8k_500", "label": rw["label"], "n": len(pb[i]["steps"]),
            "rows": sbe.step_rows(s3[i], s4[i], pb[i], n_claims[i], prm[i], lp[i]),
        })
    return recs, sols


def audit_processbench():
    recs, err_sols, _ = load_processbench_no_raw_hidden()
    X = matrix(recs, ALL_PRM)
    y = np.array([r["label"] != -1 for r in recs], dtype=int)

    # A1. Detector: In-sample vs 5x10 Repeated CV vs Leave-One-Split-Out (LOSO)
    full_det = MODELS["LR"]().fit(X, y)
    p_train = full_det.predict_proba(X)[:, 1]
    auroc_train = float(roc_auc_score(y, p_train))

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
    p_oof_sum = np.zeros(len(recs))
    p_oof_cnt = np.zeros(len(recs))
    for tr, te in rskf.split(X, y):
        m = MODELS["LR"]().fit(X[tr], y[tr])
        p_oof_sum[te] += m.predict_proba(X[te])[:, 1]
        p_oof_cnt[te] += 1
    p_cv = p_oof_sum / p_oof_cnt
    auroc_cv = float(roc_auc_score(y, p_cv))

    p_loso = np.zeros(len(recs))
    splits_arr = [r["split"] for r in recs]
    for _, tr, te in loso_folds(splits_arr):
        m = MODELS["LR"]().fit(X[tr], y[tr])
        p_loso[te] = m.predict_proba(X[te])[:, 1]
    auroc_loso = float(roc_auc_score(y, p_loso))

    # A2. Step localiser (f'): In-sample vs 5-fold CV vs LOSO
    all_err_idx = np.arange(len(err_sols))
    full_step = fit_steps(err_sols, all_err_idx, FP)
    pred_step_train = {s["id"]: predict_steps(full_step, s, FP) for s in err_sols}
    loc_train = _exact_acc(err_sols, pred_step_train)

    pred_step_cv = {}
    err_splits = np.array([s["split"] for s in err_sols])
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros(len(err_sols)), err_splits):
        clf = fit_steps(err_sols, tr, FP)
        for i in te:
            pred_step_cv[err_sols[i]["id"]] = predict_steps(clf, err_sols[i], FP)
    loc_cv = _exact_acc(err_sols, pred_step_cv)

    pred_step_loso = {}
    for _, tr, te in loso_folds([s["split"] for s in err_sols]):
        clf = fit_steps(err_sols, tr, FP)
        for i in te:
            pred_step_loso[err_sols[i]["id"]] = predict_steps(clf, err_sols[i], FP)
    loc_loso = _exact_acc(err_sols, pred_step_loso)

    # A3. Stacked probe audit from recorded fold-seed-0 inner-OOF vs held-out test log-odds
    probe_inner, probe_test = defaultdict(dict), defaultdict(dict)
    with open("results_order1/probe_step_logodds.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["repeat"] != "0":
                continue
            sid, k, val = row["id"], int(row["step_idx"]), float(row["logodds"])
            if row["role"] == "test":
                probe_test[sid][k] = val
            elif row["role"] == "train_inner_oof" and row["fold"] == "0":
                probe_inner[sid][k] = val
    # Compare fold-0 inner-OOF probe accuracy on outer-train vs held-out test probe accuracy across all 777
    probe_test_pred = {
        s["id"]: pe.first_error_from_logit(np.array([probe_test[s["id"]][k] for k in range(len(s["rows"]))]))
        for s in err_sols if len(probe_test.get(s["id"], {})) == len(s["rows"])
    }
    probe_inner_sols = [s for s in err_sols if len(probe_inner.get(s["id"], {})) == len(s["rows"])]
    probe_inner_pred = {
        s["id"]: pe.first_error_from_logit(np.array([probe_inner[s["id"]][k] for k in range(len(s["rows"]))]))
        for s in probe_inner_sols
    }
    probe_inner_acc = _exact_acc(probe_inner_sols, probe_inner_pred)
    probe_test_acc = _exact_acc(err_sols, probe_test_pred)

    # A4. Zero-shot OOD transfer to MR-GSM8K (500) + Threshold calibration check
    ps_cv = [{"id": r["id"], "split": r["split"], "label": r["label"], "score": float(q),
              "steps": {"fp": pred_step_cv.get(r["id"])}} for r, q in zip(recs, p_cv)]
    t_gsm8k = float(gsm8k_threshold(ps_cv, "fp"))
    non_gsm_recs = [r for r in recs if r["split"] != "gsm8k"]
    non_gsm_scores = [q for r, q in zip(recs, p_cv) if r["split"] != "gsm8k"]
    f1_non_gsm_frozen = _protocol_f1(non_gsm_recs, non_gsm_scores, pred_step_cv, t_gsm8k)
    f1_non_gsm_oracle, _ = _oracle_protocol_f1(non_gsm_recs, non_gsm_scores, pred_step_cv)

    mr_recs, mr_sols = load_mr_gsm8k_500_no_hidden()
    mr_y = np.array([r["label"] != -1 for r in mr_recs], dtype=int)
    mr_scores = full_det.predict_proba(matrix(mr_recs, ALL_PRM))[:, 1]
    mr_auroc = float(roc_auc_score(mr_y, mr_scores))
    mr_err = [s for s in mr_sols if s["label"] != -1]
    mr_step_pred = {s["id"]: predict_steps(full_step, s, FP) for s in mr_sols}
    mr_loc = _exact_acc(mr_err, mr_step_pred)
    mr_f1_frozen = _protocol_f1(mr_recs, mr_scores, mr_step_pred, t_gsm8k)
    mr_f1_oracle, _ = _oracle_protocol_f1(mr_recs, mr_scores, mr_step_pred)

    # C. Label-permutation null check on ProcessBench (5-fold OOF)
    rng = np.random.default_rng(42)
    y_perm = rng.permutation(y)
    p_perm = np.zeros(len(recs))
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(X, y_perm):
        p_perm[te] = MODELS["LR"]().fit(X[tr], y_perm[tr]).predict_proba(X[te])[:, 1]
    null_auroc = float(roc_auc_score(y_perm, p_perm))

    # E. Regularization sweep (5-fold OOF AUROC & step exact match across C)
    c_sweep = {}
    for c in C_GRID:
        p_c = np.zeros(len(recs))
        for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(X, y):
            p_c[te] = _lr(c).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        st_c = {}
        for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros(len(err_sols)), err_splits):
            clf_c = _fit_steps_c(err_sols, tr, FP, c=c)
            for i in te:
                st_c[err_sols[i]["id"]] = predict_steps(clf_c, err_sols[i], FP)
        c_sweep[str(c)] = {"cv_auroc": round(float(roc_auc_score(y, p_c)), 4),
                           "cv_step_exact": round(_exact_acc(err_sols, st_c), 2)}

    # Learning curve: stratified fractions of ProcessBench train -> zero-shot OOD MR-GSM8K (500)
    lc = {}
    for frac in TRAIN_FRACTIONS:
        if frac == 1.0:
            sub_idx = np.arange(len(recs))
            sub_err = np.arange(len(err_sols))
        else:
            n_sub = max(20, int(round(frac * len(recs))))
            pos_i = np.flatnonzero(y == 1)
            neg_i = np.flatnonzero(y == 0)
            rng_lc = np.random.default_rng(0)
            k_pos = int(round(frac * len(pos_i)))
            k_neg = n_sub - k_pos
            sub_idx = np.concatenate([rng_lc.choice(pos_i, k_pos, replace=False),
                                      rng_lc.choice(neg_i, k_neg, replace=False)])
            sub_err = rng_lc.choice(len(err_sols), max(10, int(round(frac * len(err_sols)))), replace=False)
        m_sub = MODELS["LR"]().fit(X[sub_idx], y[sub_idx])
        s_sub = fit_steps(err_sols, sub_err, FP)
        sc_sub = m_sub.predict_proba(matrix(mr_recs, ALL_PRM))[:, 1]
        pr_sub = {s["id"]: predict_steps(s_sub, s, FP) for s in mr_err}
        lc[str(frac)] = {"n_train": int(len(sub_idx)),
                         "ood_auroc": round(float(roc_auc_score(mr_y, sc_sub)), 4),
                         "ood_step_exact": round(_exact_acc(mr_err, pr_sub), 2)}

    return {
        "regime": "processbench_1300",
        "n_train": len(recs),
        "n_ood_test": len(mr_recs),
        "detector_auroc": {
            "train_insample": round(auroc_train, 4),
            "cv_oof": round(auroc_cv, 4),
            "loso_domain_oof": round(auroc_loso, 4),
            "ood_mr_gsm8k_500": round(mr_auroc, 4),
            "gap_train_minus_cv": round(auroc_train - auroc_cv, 4),
            "gap_train_minus_loso": round(auroc_train - auroc_loso, 4),
            "gap_train_minus_ood": round(auroc_train - mr_auroc, 4),
        },
        "step_fprime_exact": {
            "train_insample": round(loc_train, 2),
            "cv_oof": round(loc_cv, 2),
            "loso_domain_oof": round(loc_loso, 2),
            "ood_mr_gsm8k_500": round(mr_loc, 2),
            "gap_train_minus_cv": round(loc_train - loc_cv, 2),
            "gap_train_minus_loso": round(loc_train - loc_loso, 2),
        },
        "probe_generalization": {
            "outer_train_inner_oof_exact": round(probe_inner_acc, 2),
            "outer_test_exact": round(probe_test_acc, 2),
            "gap_inner_minus_test": round(probe_inner_acc - probe_test_acc, 2),
        },
        "threshold_calibration": {
            "non_gsm8k_f1_frozen_gsm8k_thr": round(f1_non_gsm_frozen, 2),
            "non_gsm8k_f1_oracle_thr": round(f1_non_gsm_oracle, 2),
            "non_gsm8k_oracle_gap": round(f1_non_gsm_oracle - f1_non_gsm_frozen, 2),
            "mr_gsm8k_500_f1_frozen_thr": round(mr_f1_frozen, 2),
            "mr_gsm8k_500_f1_oracle_thr": round(mr_f1_oracle, 2),
            "mr_gsm8k_500_oracle_gap": round(mr_f1_oracle - mr_f1_frozen, 2),
        },
        "permutation_null_oof_auroc": round(null_auroc, 4),
        "regularization_c_sweep": c_sweep,
        "learning_curve": lc,
    }


# ------------------------------------------------------------------ 2 & 3. PRM800K and Math-Shepherd
def audit_ood_benchmark(name):
    """Full overfitting audit for 'prm800k' (200/100) or 'math_shepherd' (200/100)."""
    if name == "prm800k":
        tr_recs, tr_sols, tr_H, tr_prm = p8e.load_split("prm800k_train")
        te_recs, te_sols, te_H, te_prm = p8e.load_split("prm800k_test")
        xr_recs, xr_sols, xr_H, xr_prm = mse.load_split("math_shepherd_test")
        cross_name = "math_shepherd_test"
    elif name == "math_shepherd":
        tr_recs, tr_sols, tr_H, tr_prm = mse.load_split("math_shepherd_train")
        te_recs, te_sols, te_H, te_prm = mse.load_split("math_shepherd_test")
        xr_recs, xr_sols, xr_H, xr_prm = p8e.load_split("prm800k_test")
        cross_name = "prm800k_test"
    else:
        raise ValueError(name)

    models, oof_scores, oof_steps = p8e.train_on_prm800k(tr_recs, tr_sols, tr_H, tr_prm)
    tr_insample_scores, tr_insample_steps = p8e.apply_prm800k_models(models, tr_recs, tr_sols, tr_H, tr_prm)
    te_scores, te_steps = p8e.apply_prm800k_models(models, te_recs, te_sols, te_H, te_prm)
    xr_scores, xr_steps = p8e.apply_prm800k_models(models, xr_recs, xr_sols, xr_H, xr_prm)

    y_tr = np.array([r["label"] != -1 for r in tr_recs], dtype=int)
    y_te = np.array([r["label"] != -1 for r in te_recs], dtype=int)
    y_xr = np.array([r["label"] != -1 for r in xr_recs], dtype=int)
    tr_err = [s for s in tr_sols if s["label"] != -1]
    te_err = [s for s in te_sols if s["label"] != -1]

    # A1. Detector AUROC: Train in-sample vs 5-fold OOF CV vs Held-out Test vs Cross-dataset OOD
    det_train = float(roc_auc_score(y_tr, tr_insample_scores["ALL + PRM"]))
    det_cv = float(roc_auc_score(y_tr, oof_scores["ALL + PRM"]))
    det_test = float(roc_auc_score(y_te, te_scores["ALL + PRM"]))
    det_cross = float(roc_auc_score(y_xr, xr_scores["ALL + PRM"]))

    # A2. Step localisation exact match: (f'), probe alone, and (f') + probe
    fp_train = _exact_acc(tr_err, tr_insample_steps["(f')"])
    fp_cv = _exact_acc(tr_err, oof_steps["(f')"])
    fp_test = _exact_acc(te_err, te_steps["(f')"])

    pr_train = _exact_acc(tr_err, tr_insample_steps["probe alone"])
    pr_cv = _exact_acc(tr_err, oof_steps["probe alone"])
    pr_test = _exact_acc(te_err, te_steps["probe alone"])

    st_train = _exact_acc(tr_err, tr_insample_steps["(f') + probe"])
    st_cv = _exact_acc(tr_err, oof_steps["(f') + probe"])
    st_test = _exact_acc(te_err, te_steps["(f') + probe"])

    # B. Naive in-sample probe stacking vs proper inner-OOF probe stacking
    err_idx = np.arange(len(tr_err))
    full_oof = p8e._oof_probe(tr_err, err_idx, tr_H, seed=0)
    proper_train_work = [
        dict(s, rows=[dict(r, probe=float(z)) for r, z in zip(s["rows"], full_oof[s["id"]])])
        for s in tr_err
    ]
    st_train_proper_oof_inputs = _exact_acc(
        tr_err, {s["id"]: predict_steps(models["stacked"], s, FP + ["probe"]) for s in proper_train_work}
    )
    naive_work = [
        dict(s, rows=[dict(r, probe=float(z)) for r, z in zip(s["rows"], pe.probe_logit(models["probe"], tr_H[s["id"]]))])
        for s in tr_err
    ]
    naive_stacked = fit_steps(naive_work, err_idx, FP + ["probe"])
    naive_probe_coef = float(naive_stacked.named_steps["logisticregression"].coef_[0][-1])
    proper_probe_coef = float(models["stacked"].named_steps["logisticregression"].coef_[0][-1])
    naive_te_pred = {}
    for s in te_err:
        z = pe.probe_logit(models["probe"], te_H[s["id"]])
        w = dict(s, rows=[dict(r, probe=float(v)) for r, v in zip(s["rows"], z)])
        naive_te_pred[s["id"]] = predict_steps(naive_stacked, w, FP + ["probe"])
    naive_te_exact = _exact_acc(te_err, naive_te_pred)

    # C. Label-permutation null check (both detector AUROC and step exact match)
    rng = np.random.default_rng(42)
    y_perm = rng.permutation(y_tr)
    X_tr = matrix(tr_recs, ALL_PRM)
    p_perm = np.zeros(len(tr_recs))
    for itr, ite in StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(X_tr, y_perm):
        p_perm[ite] = MODELS["LR"]().fit(X_tr[itr], y_perm[itr]).predict_proba(X_tr[ite])[:, 1]
    null_auroc = float(roc_auc_score(y_perm, p_perm))

    # Permuted step index null check on erroneous solutions (random label in 0 .. n-1)
    perm_sols = [dict(s, label=int(rng.integers(0, s["n"]))) for s in tr_err]
    perm_pred = {}
    perm_pred_stacked = {}
    for itr, ite in StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(
            np.zeros(len(perm_sols)), np.ones(len(perm_sols), int)):
        clf_p = fit_steps(perm_sols, itr, FP)
        prb_p = p8e._fit_probe(perm_sols, itr, tr_H)
        inner_p = p8e._oof_probe(perm_sols, itr, tr_H, seed=0)
        wk_p = [dict(s, rows=[dict(r) for r in s["rows"]]) for s in perm_sols]
        for idx_tr in itr:
            for r, z in zip(wk_p[idx_tr]["rows"], inner_p[perm_sols[idx_tr]["id"]]):
                r["probe"] = float(z)
        for idx_te in ite:
            z_te = pe.probe_logit(prb_p, tr_H[perm_sols[idx_te]["id"]])
            for r, z in zip(wk_p[idx_te]["rows"], z_te):
                r["probe"] = float(z)
        stk_p = fit_steps(wk_p, itr, FP + ["probe"])
        for i in ite:
            perm_pred[perm_sols[i]["id"]] = predict_steps(clf_p, perm_sols[i], FP)
            perm_pred_stacked[perm_sols[i]["id"]] = predict_steps(stk_p, wk_p[i], FP + ["probe"])
    null_step_exact = _exact_acc(perm_sols, perm_pred)
    null_stacked_step_exact = _exact_acc(perm_sols, perm_pred_stacked)
    chance_step_exact = 100.0 * float(np.mean([1.0 / s["n"] for s in perm_sols]))

    # D. Threshold calibration overfitting gap on held-out test
    t_frozen = models["thresholds"]["all_prm_probe_flag"]
    f1_test_frozen = _protocol_f1(te_recs, te_scores["ALL + PRM"], te_steps["(f') + probe"], t_frozen)
    f1_test_oracle, t_oracle = _oracle_protocol_f1(te_recs, te_scores["ALL + PRM"], te_steps["(f') + probe"])

    # E1. Regularization C-sweep evaluated on held-out test
    X_te = matrix(te_recs, ALL_PRM)
    c_sweep = {}
    for c in C_GRID:
        m_c = _lr(c).fit(X_tr, y_tr)
        s_c = _fit_steps_c(tr_err, err_idx, FP, c=c)
        pr_c = {s["id"]: predict_steps(s_c, s, FP) for s in te_err}
        c_sweep[str(c)] = {
            "test_auroc": round(float(roc_auc_score(y_te, m_c.predict_proba(X_te)[:, 1])), 4),
            "test_fprime_exact": round(_exact_acc(te_err, pr_c), 2),
        }

    # E2. Learning curve (25%, 50%, 75%, 100% of train -> held-out test)
    lc = {}
    pos_i = np.flatnonzero(y_tr == 1)
    neg_i = np.flatnonzero(y_tr == 0)
    for frac in TRAIN_FRACTIONS:
        if frac == 1.0:
            sub_idx = np.arange(len(tr_recs))
            sub_err = err_idx
        else:
            rng_lc = np.random.default_rng(0)
            k_pos = max(10, int(round(frac * len(pos_i))))
            k_neg = max(10, int(round(frac * len(neg_i))))
            sub_idx = np.concatenate([rng_lc.choice(pos_i, k_pos, replace=False),
                                      rng_lc.choice(neg_i, k_neg, replace=False)])
            sub_err = rng_lc.choice(len(tr_err), max(10, int(round(frac * len(tr_err)))), replace=False)
        m_sub = MODELS["LR"]().fit(X_tr[sub_idx], y_tr[sub_idx])
        s_sub = fit_steps(tr_err, sub_err, FP)
        pr_sub = {s["id"]: predict_steps(s_sub, s, FP) for s in te_err}
        lc[str(frac)] = {
            "n_train": int(len(sub_idx)),
            "test_auroc": round(float(roc_auc_score(y_te, m_sub.predict_proba(X_te)[:, 1])), 4),
            "test_fprime_exact": round(_exact_acc(te_err, pr_sub), 2),
        }

    return {
        "regime": name,
        "n_train": len(tr_recs),
        "n_test": len(te_recs),
        "detector_auroc": {
            "train_insample": round(det_train, 4),
            "cv_oof": round(det_cv, 4),
            "heldout_test": round(det_test, 4),
            f"cross_{cross_name}": round(det_cross, 4),
            "gap_train_minus_cv": round(det_train - det_cv, 4),
            "gap_train_minus_test": round(det_train - det_test, 4),
            "gap_cv_minus_test": round(det_cv - det_test, 4),
        },
        "step_fprime_exact": {
            "train_insample": round(fp_train, 2),
            "cv_oof": round(fp_cv, 2),
            "heldout_test": round(fp_test, 2),
            "gap_train_minus_cv": round(fp_train - fp_cv, 2),
            "gap_train_minus_test": round(fp_train - fp_test, 2),
        },
        "probe_and_stacking": {
            "probe_alone_train_insample": round(pr_train, 2),
            "probe_alone_cv_oof": round(pr_cv, 2),
            "probe_alone_heldout_test": round(pr_test, 2),
            "stacked_fprime_probe_train_resub_full_probe": round(st_train, 2),
            "stacked_fprime_probe_train_proper_oof_inputs": round(st_train_proper_oof_inputs, 2),
            "stacked_fprime_probe_cv_oof": round(st_cv, 2),
            "stacked_fprime_probe_heldout_test": round(st_test, 2),
            "stacked_gap_proper_train_minus_test": round(st_train_proper_oof_inputs - st_test, 2),
            "stacked_gap_cv_minus_test": round(st_cv - st_test, 2),
            "naive_insample_probe_weight": round(naive_probe_coef, 4),
            "proper_inner_oof_probe_weight": round(proper_probe_coef, 4),
            "naive_stacked_heldout_test_exact": round(naive_te_exact, 2),
        },
        "threshold_calibration": {
            "frozen_train_oof_threshold": round(t_frozen, 4),
            "oracle_test_threshold": round(t_oracle, 4),
            "heldout_test_f1_frozen": round(f1_test_frozen, 2),
            "heldout_test_f1_oracle": round(f1_test_oracle, 2),
            "oracle_minus_frozen_f1_gap": round(f1_test_oracle - f1_test_frozen, 2),
        },
        "permutation_null": {
            "oof_auroc": round(null_auroc, 4),
            "oof_step_exact": round(null_step_exact, 2),
            "oof_pca64_stacked_step_exact": round(null_stacked_step_exact, 2),
            "expected_chance_step_exact": round(chance_step_exact, 2),
        },
        "regularization_c_sweep": c_sweep,
        "learning_curve": lc,
    }


def run_all():
    warnings.filterwarnings("ignore")
    return {
        "overlap_integrity": audit_overlap_integrity(),
        "processbench_1300": audit_processbench(),
        "prm800k": audit_ood_benchmark("prm800k"),
        "math_shepherd": audit_ood_benchmark("math_shepherd"),
    }


def _flatten_rows(report):
    rows = []
    for pair, cnt in report["overlap_integrity"].items():
        rows.append({"regime": "overlap_audit", "section": "zero_leakage", "metric": pair, "value": cnt})
    for key in ("processbench_1300", "prm800k", "math_shepherd"):
        reg = report[key]
        for sec, val in reg.items():
            if sec in ("regime",):
                continue
            if isinstance(val, dict):
                for k2, v2 in val.items():
                    if isinstance(v2, dict):
                        for k3, v3 in v2.items():
                            rows.append({"regime": key, "section": f"{sec}.{k2}", "metric": k3, "value": v3})
                    else:
                        rows.append({"regime": key, "section": sec, "metric": k2, "value": v2})
            else:
                rows.append({"regime": key, "section": "meta", "metric": sec, "value": val})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-out", default="results/overfitting_diagnostics.csv")
    ap.add_argument("--json-out", default="results/overfitting_summary.json")
    ap.add_argument("--log-out", default="results/logs/overfitting_diagnostics.txt")
    a = ap.parse_args()

    report = run_all()
    rows = _flatten_rows(report)

    os.makedirs(os.path.dirname(a.csv_out) or ".", exist_ok=True)
    with open(a.csv_out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["regime", "section", "metric", "value"])
        w.writeheader()
        w.writerows(rows)

    os.makedirs(os.path.dirname(a.json_out) or ".", exist_ok=True)
    with open(a.json_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = ["# Overfitting Diagnostics Across ProcessBench (1,300), PRM800K (200/100), and Math-Shepherd (200/100)\n"]
    lines.append("## 0. Zero-Leakage Overlap Audit (Exact + Near-Duplicate Jaccard >= 0.8)")
    for pair, cnt in report["overlap_integrity"].items():
        lines.append(f"  - {pair}: {cnt} collisions")

    pb = report["processbench_1300"]
    lines.append("\n## 1. ProcessBench Main System (n=1,300; OOD MR-GSM8K n=500)")
    lines.append(f"  - Detector AUROC (ALL + PRM): train={pb['detector_auroc']['train_insample']:.4f}, "
                 f"CV={pb['detector_auroc']['cv_oof']:.4f}, LOSO={pb['detector_auroc']['loso_domain_oof']:.4f}, "
                 f"OOD MR-GSM8K={pb['detector_auroc']['ood_mr_gsm8k_500']:.4f} "
                 f"(train-CV gap={pb['detector_auroc']['gap_train_minus_cv']:+.4f})")
    lines.append(f"  - Step (f') exact %: train={pb['step_fprime_exact']['train_insample']:.1f}%, "
                 f"CV={pb['step_fprime_exact']['cv_oof']:.1f}%, LOSO={pb['step_fprime_exact']['loso_domain_oof']:.1f}%, "
                 f"OOD MR-GSM8K={pb['step_fprime_exact']['ood_mr_gsm8k_500']:.1f}% "
                 f"(train-CV gap={pb['step_fprime_exact']['gap_train_minus_cv']:+.1f} pts)")
    lines.append(f"  - Probe [L19, mean] exact %: inner-OOF train={pb['probe_generalization']['outer_train_inner_oof_exact']:.1f}%, "
                 f"held-out test={pb['probe_generalization']['outer_test_exact']:.1f}% "
                 f"(gap={pb['probe_generalization']['gap_inner_minus_test']:+.1f} pts)")
    lines.append(f"  - Threshold calibration F1 gap (oracle - frozen GSM8K thr): "
                 f"non-GSM8K={pb['threshold_calibration']['non_gsm8k_oracle_gap']:+.1f} pts, "
                 f"MR-GSM8K-500={pb['threshold_calibration']['mr_gsm8k_500_oracle_gap']:+.1f} pts")
    lines.append(f"  - Label-permutation null OOF AUROC: {pb['permutation_null_oof_auroc']:.4f} (expected ~0.50)")

    for key, title in (("prm800k", "2. PRM800K Model (200 train / 100 test)"),
                       ("math_shepherd", "3. Math-Shepherd Model (200 train / 100 test)")):
        r = report[key]
        d, sf, ps, tc, pn = (r["detector_auroc"], r["step_fprime_exact"], r["probe_and_stacking"],
                             r["threshold_calibration"], r["permutation_null"])
        lines.append(f"\n## {title}")
        lines.append(f"  - Detector AUROC (ALL + PRM): train={d['train_insample']:.4f}, CV={d['cv_oof']:.4f}, "
                     f"held-out test={d['heldout_test']:.4f} "
                     f"(train-CV gap={d['gap_train_minus_cv']:+.4f}, train-test gap={d['gap_train_minus_test']:+.4f})")
        lines.append(f"  - Step (f') exact %: train={sf['train_insample']:.1f}%, CV={sf['cv_oof']:.1f}%, "
                     f"held-out test={sf['heldout_test']:.1f}% (train-test gap={sf['gap_train_minus_test']:+.1f} pts)")
        lines.append(f"  - Probe alone exact %: train={ps['probe_alone_train_insample']:.1f}% -> "
                     f"CV={ps['probe_alone_cv_oof']:.1f}% -> test={ps['probe_alone_heldout_test']:.1f}%")
        lines.append(f"  - Stacked (f') + probe exact %: proper-train={ps['stacked_fprime_probe_train_proper_oof_inputs']:.1f}% -> "
                     f"CV={ps['stacked_fprime_probe_cv_oof']:.1f}% -> test={ps['stacked_fprime_probe_heldout_test']:.1f}% "
                     f"vs naive-stacked test={ps['naive_stacked_heldout_test_exact']:.1f}% "
                     f"(probe weight damped from naive {ps['naive_insample_probe_weight']:.3f} to inner-OOF {ps['proper_inner_oof_probe_weight']:.3f})")
        lines.append(f"  - Threshold calibration F1: frozen={tc['heldout_test_f1_frozen']:.1f} vs "
                     f"oracle={tc['heldout_test_f1_oracle']:.1f} (oracle gap={tc['oracle_minus_frozen_f1_gap']:+.1f} pts)")
        lines.append(f"  - Permutation null: OOF AUROC={pn['oof_auroc']:.4f}, "
                     f"OOF step exact={pn['oof_step_exact']:.1f}% (chance={pn['expected_chance_step_exact']:.1f}%)")
        lines.append(f"  - Learning curve (test AUROC across 25/50/75/100% train): "
                     + ", ".join(f"{k}:{v['test_auroc']:.3f}" for k, v in r["learning_curve"].items()))

    text = "\n".join(lines) + "\n"
    print(text, flush=True)
    os.makedirs(os.path.dirname(a.log_out) or ".", exist_ok=True)
    with open(a.log_out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"-> {a.csv_out}\n-> {a.json_out}\n-> {a.log_out}", flush=True)


if __name__ == "__main__":
    main()
