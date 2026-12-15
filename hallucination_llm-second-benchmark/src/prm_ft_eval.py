"""Evaluate contamination-controlled PRM800K LoRA fine-tuned PRM (data/processed/prm_ft_steps.jsonl)
on all 1,300 ProcessBench problems and audit its training log (results/prm_ft_meta.json,
results/logs/prm_ft_train_log.jsonl).

Compares:
  1. No PRM baseline: ALL (Stage 4 + 7)
  2. Contamination-controlled PRM800K-LoRA-FT (Qwen2.5-Math-1.5B-Instruct LoRA r=16, alpha=32, 11,955 PRM800K trajectories,
     zero ProcessBench overlap): PRM-FT mean only, ALL + PRM-FT mean, (b) + PRM-FT, (f'_PRM-FT), (f'_PRM-FT) + Probe [L19m]
  3. Undisclosed-corpus open PRM: Skywork-o1-Open-PRM-Qwen-2.5-1.5B

Writes results/prm_ft_processbench.csv and results/logs/prm_ft_processbench.txt.
"""
import csv, json, os, warnings
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from error_analysis import step_signals
from evaluate_all import SPLITS, load as load_pb_split
from prm_feature_eval import first_below, prm_step_features
from processbench_protocol import gsm8k_threshold, metrics
from stage7_evaluate import ALL, MODELS, boot_idx, evaluate_set, matrix, paired_delta
from step_features_eval import LP, VARIANTS
from transfer_loso import fit_steps, loso_folds, predict_steps
import step_localisation_learned as sl

B_FEATS = VARIANTS["(b)"]
B_PRM_FEATS = VARIANTS["(b) + PRM"]
FP_FEATS = VARIANTS["(f') (b) + PRM + LP"]


def _read_jsonl_map(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in (json.loads(l) for l in f if l.strip())}


def audit_training_artifacts(meta_path="results/prm_ft_meta.json", log_path="results/logs/prm_ft_train_log.jsonl"):
    meta = json.load(open(meta_path, encoding="utf-8"))
    rows = [json.loads(l) for l in open(log_path, encoding="utf-8") if l.strip()]
    eval_rows = [r for r in rows if "val_step_auroc" in r]
    train_rows = [r for r in rows if "loss" in r]
    step_aurocs = [r["val_step_auroc"] for r in eval_rows]
    monotonic = all(b >= a - 1e-12 for a, b in zip(step_aurocs, step_aurocs[1:]))
    return {
        "base_model": meta["base"],
        "lora_r": meta["args"]["lora_r"],
        "lora_alpha": meta["args"]["lora_alpha"],
        "lr": meta["args"]["lr"],
        "head_lr": meta["args"]["head_lr"],
        "effective_batch_size": meta["args"]["micro_bs"] * meta["args"]["accum"],
        "epochs": meta["args"]["epochs"],
        "n_train": meta["n_train"],
        "n_val": meta["n_val"],
        "total_steps": meta["total_steps"],
        "elapsed_min": train_rows[-1]["elapsed_min"],
        "checkpoints": [
            {
                "step": r["step"],
                "val_step_auroc": round(r["val_step_auroc"], 4),
                "val_traj_auroc": round(r["val_traj_auroc"], 4),
                "val_first_wrong_exact_05_pct": round(100.0 * r["val_first_wrong_exact@0.5"], 2),
            }
            for r in eval_rows
        ],
        "monotonic_val_step_auroc": monotonic,
        "best_val_step_auroc": round(meta["best_val_step_auroc"], 4),
        "final_val_traj_auroc": round(eval_rows[-1]["val_traj_auroc"], 4),
        "peak_exact_05_pct": round(100.0 * max(r["val_first_wrong_exact@0.5"] for r in eval_rows), 2),
        "final_exact_05_pct": round(100.0 * eval_rows[-1]["val_first_wrong_exact@0.5"], 2),
    }


def evaluate_prm_on_processbench(prm_path, tag):
    prm = {i: r["step_scores"] for i, r in _read_jsonl_map(prm_path).items()}
    lp = _read_jsonl_map("data/processed/step_token_logprob.jsonl")
    recs = []
    for sp in SPLITS:
        for r in load_pb_split(sp, "")["recs"]:
            r = dict(r, prm_mean=float(np.mean(prm[r["id"]])))
            recs.append(r)

    y = np.asarray([int(r["label"] != -1) for r in recs])
    boots = boot_idx(y)

    # 1. Pooled 5x10 CV Detection AUROC
    X_all = matrix(recs, ALL)
    X_ap = matrix(recs, ALL + ["prm_mean"])
    ev_all = evaluate_set(X_all, y, "LR", boots)
    ev_ap = evaluate_set(X_ap, y, "LR", boots)
    p_all, p_ap = ev_all["p"], ev_ap["p"]
    p_prm_only = np.asarray([1.0 - r["prm_mean"] for r in recs])

    def auc_ci(p):
        pt = float(roc_auc_score(y, p))
        bs = [roc_auc_score(y[idx], p[idx]) for idx in boots]
        return round(pt, 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)

    prm_auc = auc_ci(p_prm_only)
    all_auc = auc_ci(p_all)
    ap_auc = auc_ci(p_ap)
    d_ap = paired_delta(y, p_ap, p_all, boots)

    # Hard subset (final_answer_correct is True)
    hard_mask = np.asarray([r["final_answer_correct"] is True for r in recs])
    yh = y[hard_mask]
    bh = boot_idx(yh)
    ev_ap_hard = evaluate_set(X_ap[hard_mask], yh, "LR", bh)
    ph = ev_ap_hard["p"]
    hard_bs = [roc_auc_score(yh[idx], ph[idx]) for idx in bh]
    hard_auc = (round(float(roc_auc_score(yh, ph)), 4),
                round(float(np.percentile(hard_bs, 2.5)), 4),
                round(float(np.percentile(hard_bs, 97.5)), 4))

    # LOSO detection AUROC
    p_loso = np.zeros(len(y))
    for _, tr, te in loso_folds([r["split"] for r in recs]):
        p_loso[te] = MODELS["LR"]().fit(X_ap[tr], y[tr]).predict_proba(X_ap[te])[:, 1]
    loso_auc = auc_ci(p_loso)

    # Per-split AUROC (from pooled OOF probabilities & within-split CV)
    per_split_auc = {}
    for sp in SPLITS:
        m_sp = np.asarray([r["split"] == sp for r in recs])
        ys = y[m_sp]
        bs = boot_idx(ys)
        ev_sp = evaluate_set(X_ap[m_sp], ys, "LR", bs)
        ps = ev_sp["p"]
        per_split_auc[sp] = round(float(roc_auc_score(ys, ps)), 4)

    # 2. Step-level localisation across 777 erroneous solutions (10 seeds 0..9 + fold-seed-0 protocol)
    sols, _ = sl.load()
    s3_all, s4_all = {}, {}
    for sp in SPLITS:
        s3_all.update(_read_jsonl_map(f"data/processed/s3_{sp}.jsonl"))
        s4_all.update(_read_jsonl_map(f"data/processed/s4_{sp}.jsonl"))
    for s in sols:
        sid = s["id"]
        assert len(prm[sid]) == len(s["rows"]), sid
        key, sym = step_signals(s3_all[sid]["steps"][s["label"]], s4_all[sid]["sympy"]["steps"][s["label"]])
        s["invisible"] = (not key) and (not sym)
        for j, (row, pf) in enumerate(zip(s["rows"], prm_step_features(prm[sid]))):
            row.update({**pf, **{k: lp[sid][k][j] for k in LP}})

    # Load pre-computed 10-seed inner-OOF / outer-test L19 probe log-odds
    probe_by_rep_fold = defaultdict(lambda: defaultdict(dict))
    with open("results_order1/probe_step_logodds.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (int(row["repeat"]), int(row["fold"]), row["role"])
            probe_by_rep_fold[key][row["id"]][int(row["step_idx"])] = float(row["logodds"])

    splits_err = np.asarray([s["split"] for s in sols])
    seed_exact = {k: [] for k in ("(b) + PRM", "(f')", "(f') + Probe [L19m]")}
    seed_w1 = {k: [] for k in ("(b) + PRM", "(f')", "(f') + Probe [L19m]")}
    seed_inv = {k: [] for k in ("(b) + PRM", "(f')", "(f') + Probe [L19m]")}
    seed0_preds = {k: {} for k in ("(b) + PRM", "(f')", "(f') + Probe [L19m]")}

    # Note: probe_step_logodds.csv stores outer folds over all 1,300 solutions (repeat 0..9).
    # For seed-0 protocol & 10-repeat stacked localisation using probe_step_logodds.csv:
    from sklearn.model_selection import RepeatedStratifiedKFold
    outer_1300 = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0).split(np.zeros(len(y)), y))
    sol_by_id = {s["id"]: s for s in sols}

    for rep in range(10):
        # Standard 5-fold stratified by split over 777 erroneous solutions for surface+PRM+LP variants
        pred_bprm, pred_fp = {}, {}
        for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=rep).split(np.zeros(len(sols)), splits_err):
            cb = fit_steps(sols, tr, B_PRM_FEATS)
            cf = fit_steps(sols, tr, FP_FEATS)
            for i in te:
                pred_bprm[sols[i]["id"]] = predict_steps(cb, sols[i], B_PRM_FEATS)
                pred_fp[sols[i]["id"]] = predict_steps(cf, sols[i], FP_FEATS)
        seed_exact["(b) + PRM"].append(100.0 * np.mean([pred_bprm[s["id"]] == s["label"] for s in sols]))
        seed_w1["(b) + PRM"].append(100.0 * np.mean([abs(pred_bprm[s["id"]] - s["label"]) <= 1 for s in sols]))
        seed_inv["(b) + PRM"].append(100.0 * np.mean([pred_bprm[s["id"]] == s["label"] for s in sols if s["invisible"]]))
        seed_exact["(f')"].append(100.0 * np.mean([pred_fp[s["id"]] == s["label"] for s in sols]))
        seed_w1["(f')"].append(100.0 * np.mean([abs(pred_fp[s["id"]] - s["label"]) <= 1 for s in sols]))
        seed_inv["(f')"].append(100.0 * np.mean([pred_fp[s["id"]] == s["label"] for s in sols if s["invisible"]]))
        if rep == 0:
            seed0_preds["(b) + PRM"] = pred_bprm
            seed0_preds["(f')"] = pred_fp

        # Stacked (f') + Probe [L19m] across the 5 outer folds of repeat `rep`
        pred_stk = {}
        for fold in range(5):
            tr_1300, te_1300 = outer_1300[rep * 5 + fold]
            in_map = probe_by_rep_fold[(rep, fold, "train_inner_oof")]
            te_map = probe_by_rep_fold[(rep, fold, "test")]
            tr_work = []
            for idx_i in tr_1300:
                sid = recs[idx_i]["id"]
                if sid in sol_by_id:
                    s = sol_by_id[sid]
                    tr_work.append(dict(s, rows=[dict(r, probe=in_map[sid][k]) for k, r in enumerate(s["rows"])]))
            clf_stk = fit_steps(tr_work, np.arange(len(tr_work)), FP_FEATS + ["probe"])
            for idx_i in te_1300:
                sid = recs[idx_i]["id"]
                if sid in sol_by_id:
                    s = sol_by_id[sid]
                    w_te = dict(s, rows=[dict(r, probe=te_map[sid][k]) for k, r in enumerate(s["rows"])])
                    pred_stk[sid] = predict_steps(clf_stk, w_te, FP_FEATS + ["probe"])
        seed_exact["(f') + Probe [L19m]"].append(100.0 * np.mean([pred_stk[s["id"]] == s["label"] for s in sols]))
        seed_w1["(f') + Probe [L19m]"].append(100.0 * np.mean([abs(pred_stk[s["id"]] - s["label"]) <= 1 for s in sols]))
        seed_inv["(f') + Probe [L19m]"].append(100.0 * np.mean([pred_stk[s["id"]] == s["label"] for s in sols if s["invisible"]]))
        if rep == 0:
            seed0_preds["(f') + Probe [L19m]"] = pred_stk

    # PRM-alone step rule (GSM8K-chosen step threshold) + Protocol F1
    gsm_err = [s for s in sols if s["split"] == "gsm8k"]
    cands_t = sorted({x for s in gsm_err for x in prm[s["id"]]} | {1.01})
    t_step = max(cands_t, key=lambda t: np.mean([first_below(prm[s["id"]], t) == s["label"] for s in gsm_err]))
    prm_alone_steps = {r["id"]: first_below(prm[r["id"]], t_step) for r in recs}
    prm_alone_exact = 100.0 * float(np.mean([prm_alone_steps[s["id"]] == s["label"] for s in sols]))

    def eval_proto(scores_vec, step_map):
        ps = [{"id": r["id"], "split": r["split"], "label": r["label"], "score": float(q),
               "steps": {"r": step_map.get(r["id"])}} for r, q in zip(recs, scores_vec)]
        t_flag = gsm8k_threshold(ps, "r")
        by_sp = {}
        for sp in SPLITS:
            sub = [x for x in ps if x["split"] == sp]
            by_sp[sp] = round(float(metrics(sub, [x["score"] > t_flag for x in sub], [x["steps"]["r"] for x in sub])[2]), 2)
        pooled_ae, pooled_ac, pooled_f1 = metrics(ps, [x["score"] > t_flag for x in ps], [x["steps"]["r"] for x in ps])
        return {
            "t_flag": round(float(t_flag), 4),
            "per_split_f1": by_sp,
            "mean_f1": round(float(np.mean(list(by_sp.values()))), 2),
            "pooled_f1": round(float(pooled_f1), 2),
            "pooled_acc_err": round(float(pooled_ae), 2),
            "pooled_acc_corr": round(float(pooled_ac), 2),
        }

    return {
        "tag": tag,
        "detection": {
            "PRM_mean_only": prm_auc,
            "ALL_no_prm": all_auc,
            "ALL_plus_PRM": ap_auc,
            "delta_ALL_plus_PRM_minus_ALL": tuple(round(float(x), 4) for x in d_ap),
            "hard_subset_ALL_plus_PRM": hard_auc,
            "loso_ALL_plus_PRM": loso_auc,
            "per_split_ALL_plus_PRM": per_split_auc,
        },
        "localisation_10seed_mean": {
            "PRM_alone_exact": round(prm_alone_exact, 2),
            "(b)_plus_PRM": {
                "exact": round(float(np.mean(seed_exact["(b) + PRM"])), 2),
                "within_one": round(float(np.mean(seed_w1["(b) + PRM"])), 2),
                "invisible_exact": round(float(np.mean(seed_inv["(b) + PRM"])), 2),
            },
            "(f')": {
                "exact": round(float(np.mean(seed_exact["(f')"])), 2),
                "within_one": round(float(np.mean(seed_w1["(f')"])), 2),
                "invisible_exact": round(float(np.mean(seed_inv["(f')"])), 2),
            },
            "(f')_plus_Probe_L19m": {
                "exact": round(float(np.mean(seed_exact["(f') + Probe [L19m]"])), 2),
                "within_one": round(float(np.mean(seed_w1["(f') + Probe [L19m]"])), 2),
                "invisible_exact": round(float(np.mean(seed_inv["(f') + Probe [L19m]"])), 2),
            },
        },
        "protocol_gsm8k_threshold": {
            "PRM_alone": eval_proto(p_prm_only, prm_alone_steps),
            "ALL_plus_PRM_fprime": eval_proto(p_ap, seed0_preds["(f')"]),
            "ALL_plus_PRM_fprime_probe": eval_proto(p_ap, seed0_preds["(f') + Probe [L19m]"]),
        },
    }


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    os.makedirs("results/logs", exist_ok=True)
    ft_train_audit = audit_training_artifacts()
    ft_pb = evaluate_prm_on_processbench("data/processed/prm_ft_steps.jsonl", "PRM800K-LoRA-FT (1.5B)")
    sky_pb = evaluate_prm_on_processbench("data/processed/prm_skywork_steps.jsonl", "Skywork-o1-Open-PRM (1.5B)")

    report = {
        "lora_training_audit": ft_train_audit,
        "processbench_1300_prm_ft": ft_pb,
        "processbench_1300_skywork_reference": sky_pb,
    }
    with open("results/prm_ft_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    rows = []
    for key, obj in [("prm800k_lora_ft", ft_pb), ("skywork_open_prm", sky_pb)]:
        d = obj["detection"]
        rows.append({"prm": key, "section": "detection", "metric": "prm_only_auroc", "value": d["PRM_mean_only"][0],
                     "ci_low": d["PRM_mean_only"][1], "ci_high": d["PRM_mean_only"][2]})
        rows.append({"prm": key, "section": "detection", "metric": "all_plus_prm_auroc", "value": d["ALL_plus_PRM"][0],
                     "ci_low": d["ALL_plus_PRM"][1], "ci_high": d["ALL_plus_PRM"][2]})
        rows.append({"prm": key, "section": "detection", "metric": "delta_vs_all", "value": d["delta_ALL_plus_PRM_minus_ALL"][0],
                     "ci_low": d["delta_ALL_plus_PRM_minus_ALL"][1], "ci_high": d["delta_ALL_plus_PRM_minus_ALL"][2]})
        rows.append({"prm": key, "section": "detection", "metric": "hard_subset_auroc", "value": d["hard_subset_ALL_plus_PRM"][0],
                     "ci_low": d["hard_subset_ALL_plus_PRM"][1], "ci_high": d["hard_subset_ALL_plus_PRM"][2]})
        rows.append({"prm": key, "section": "detection", "metric": "loso_auroc", "value": d["loso_ALL_plus_PRM"][0],
                     "ci_low": d["loso_ALL_plus_PRM"][1], "ci_high": d["loso_ALL_plus_PRM"][2]})
        loc = obj["localisation_10seed_mean"]
        for mname in ("(b)_plus_PRM", "(f')", "(f')_plus_Probe_L19m"):
            for k2, v2 in loc[mname].items():
                rows.append({"prm": key, "section": f"localisation.{mname}", "metric": k2, "value": v2, "ci_low": "", "ci_high": ""})
        prot = obj["protocol_gsm8k_threshold"]
        for pname in ("PRM_alone", "ALL_plus_PRM_fprime", "ALL_plus_PRM_fprime_probe"):
            rows.append({"prm": key, "section": f"protocol.{pname}", "metric": "mean_f1", "value": prot[pname]["mean_f1"], "ci_low": "", "ci_high": ""})
            rows.append({"prm": key, "section": f"protocol.{pname}", "metric": "pooled_f1", "value": prot[pname]["pooled_f1"], "ci_low": "", "ci_high": ""})

    with open("results/prm_ft_processbench.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["prm", "section", "metric", "value", "ci_low", "ci_high"])
        w.writeheader()
        w.writerows(rows)

    txt = json.dumps(report, indent=2)
    with open("results/logs/prm_ft_processbench.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)
