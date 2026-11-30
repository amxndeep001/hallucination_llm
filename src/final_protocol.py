"""Final system in the ProcessBench protocol, with the PRM and log-prob signals.

Error scores (pooled out-of-fold LR over all 1,300 problems, 5-fold x 10 repeats, seed 0, as processbench_protocol.py):
  ALL                        AUROC 0.897 (reproduced)
  ALL + PRM mean             AUROC 0.916 (reproduced; prm_feature_eval.py)
  ALL + PRM mean + LP mean   ALL + PRM mean + the solution mean of the per-step lp_mean (step_token_logprob.py)
Step rules (first-error rule, held out, fold seed 0, over the erroneous solutions):
  (b)                        position + Stage 3 + SymPy + step type + claims
  (b) + PRM                  + prm_score, prm_drop
  (f') (b) + PRM + LP        + lp_mean, lp_min, lp_num_mean, lp_delta
Protocol (processbench_protocol.py, reused unchanged): flag a solution if score > threshold; a flagged erroneous
solution counts only if the predicted step is the true first wrong step. Threshold maximising F1 chosen on GSM8K only
and applied to every split; the per-split threshold is reported as an upper bound.

Usage:
  python src/final_protocol.py [--out results/final_protocol.csv] [--log results/logs/final_protocol.txt]
"""
import argparse, csv, json, os, warnings
import numpy as np
from sklearn.metrics import roc_auc_score
from evaluate_all import SPLITS, load as load_split
from processbench_protocol import best_threshold, gsm8k_threshold, metrics
from prm_feature_eval import PRM, prm_step_features
from prm_step_scores import REPO as PRM_REPO, REV as PRM_REV
from stage7_evaluate import ALL, boot_idx, evaluate_set, matrix, paired_delta
from step_features_eval import LP
from step_localisation_seeds import cv_first_rule
import step_localisation_learned as sl

P = "data/processed"
BASE = sl.VARIANTS["(b) position + Stage 3 + SymPy + type"]
RULES = {"(b)": BASE, "(b) + PRM": BASE + PRM, "(f') (b) + PRM + LP": BASE + PRM + LP}
SCORES = {"ALL": ALL, "ALL + PRM mean": ALL + ["prm_mean"], "ALL + PRM mean + LP mean": ALL + ["prm_mean", "lp_mean_sol"]}
COMBOS = [("ALL", "(b)"), ("ALL + PRM mean", "(b)"), ("ALL + PRM mean", "(b) + PRM"), ("ALL + PRM mean", "(f') (b) + PRM + LP"),
          ("ALL + PRM mean + LP mean", "(b)"), ("ALL + PRM mean + LP mean", "(b) + PRM"),
          ("ALL + PRM mean + LP mean", "(f') (b) + PRM + LP")]
CAVEATS = [
    "CAVEAT: our 1,300-problem sample of ProcessBench (GSM8K 400, MATH / OlympiadBench / Omni-MATH 300 each, seed 0), "
    "not the full 3,400-problem benchmark.",
    "CAVEAT: supervised in-distribution: the error score and the step localiser are trained by cross-validation on "
    "ProcessBench labels of the other folds; published zero-shot PRMs never see ProcessBench labels.",
    f"CAVEAT: the PRM is {PRM_REPO}, revision {PRM_REV}, under the Skywork Community License; its training data is not "
    "disclosed, so overlap with these GSM8K / MATH test problems cannot be ruled out.",
    "CAVEAT: per-split threshold rows are an upper bound (they pick the threshold with that split's own labels).",
]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f) if r}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/final_protocol.csv")
    ap.add_argument("--log", default="results/logs/final_protocol.txt")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    prm = {i: r["step_scores"] for i, r in read_jsonl(f"{P}/prm_skywork_steps.jsonl").items()}
    lp = read_jsonl(f"{P}/step_token_logprob.jsonl")
    recs = []
    for sp in SPLITS:
        for r in load_split(sp, "")["recs"]:
            r["prm_mean"] = float(np.mean(prm[r["id"]]))
            r["lp_mean_sol"] = float(np.mean(lp[r["id"]]["lp_mean"]))
            recs.append(r)
    y = np.array([r["label"] != -1 for r in recs], dtype=int)
    boots = boot_idx(y)
    p, auc = {}, {}
    for name, feats in SCORES.items():
        res = evaluate_set(matrix(recs, feats), y, "LR", boots)
        p[name], auc[name] = res["p"], (roc_auc_score(y, res["p"]), res["ci_low"], res["ci_high"])
    assert round(auc["ALL"][0], 3) == 0.897, auc["ALL"]
    assert round(auc["ALL + PRM mean"][0], 3) == 0.916, auc["ALL + PRM mean"]
    d, lo, hi = paired_delta(y, p["ALL + PRM mean + LP mean"], p["ALL + PRM mean"], boots)

    err, _ = sl.load()
    for s in err:
        for row, f in zip(s["rows"], prm_step_features(prm[s["id"]])):
            row.update(f)
        for j, row in enumerate(s["rows"]):
            row.update({k: lp[s["id"]][k][j] for k in LP})
    steps = {rule: cv_first_rule(err, feats, 0) for rule, feats in RULES.items()}
    ref_b = sl.cv_predict(sl.load()[0], BASE)
    assert all(steps["(b)"][i] == ref_b[i]["first"] for i in ref_b), "(b) seed 0 differs from the committed localiser"

    lines, rows = [], []
    log = lambda x="": (print(x, flush=True), lines.append(x))
    log("===== Final system in the ProcessBench protocol (flag if error score > threshold, then the step rule)")
    for c in CAVEATS:
        log(c)
    log("\n## Error scores: pooled out-of-fold AUROC [95% CI], logistic regression")
    for name, (v, l, h) in auc.items():
        log(f"  {name}: {v:.3f} [{l:.3f}, {h:.3f}]")
    log(f"  ALL + PRM mean + LP mean minus ALL + PRM mean, paired: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    rows += [{"kind": "error score AUROC", "error_score": n, "step_rule": "", "threshold_mode": "", "group": "pooled",
              "n": len(recs), "n_erroneous": int(y.sum()), "n_correct": int((1 - y).sum()), "threshold": "",
              "flagged_pct": "", "acc_erroneous": "", "acc_correct": "", "f1": "", "auroc": round(v, 3),
              "ci_low": round(l, 3), "ci_high": round(h, 3)} for n, (v, l, h) in auc.items()]
    rows.append({"kind": "error score AUROC paired difference", "error_score": "ALL + PRM mean + LP mean minus ALL + PRM mean",
                 "step_rule": "", "threshold_mode": "", "group": "pooled", "n": len(recs), "n_erroneous": int(y.sum()),
                 "n_correct": int((1 - y).sum()), "threshold": "", "flagged_pct": "", "acc_erroneous": "", "acc_correct": "",
                 "f1": "", "auroc": round(d, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})

    for score_name, rule in COMBOS:
        sols = [{"id": r["id"], "split": r["split"], "label": r["label"], "score": float(q),
                 "steps": {rule: steps[rule].get(r["id"])}} for r, q in zip(recs, p[score_name])]
        groups = [(sp, [s for s in sols if s["split"] == sp]) for sp in SPLITS]
        t_g = gsm8k_threshold(sols, rule)
        t_s = {sp: best_threshold(ss, rule) for sp, ss in groups}
        for mode, thr in (("GSM8K-chosen threshold", {sp: t_g for sp in SPLITS}), ("per-split threshold (upper bound)", t_s)):
            f1s = []
            for g, ss in groups + [("pooled", sols)]:
                fl = [s["score"] > thr[s["split"]] for s in ss]
                ae, ac, f1 = metrics(ss, fl, [s["steps"][rule] for s in ss])
                if g != "pooled":
                    f1s.append(f1)
                rows.append({"kind": "protocol", "error_score": score_name, "step_rule": rule, "threshold_mode": mode, "group": g,
                             "n": len(ss), "n_erroneous": sum(s["label"] != -1 for s in ss),
                             "n_correct": sum(s["label"] == -1 for s in ss),
                             "threshold": round(thr[g], 4) if g != "pooled" else ("GSM8K" if mode.startswith("GSM8K") else "per split"),
                             "flagged_pct": round(100 * np.mean(fl), 1), "acc_erroneous": round(ae, 1),
                             "acc_correct": round(ac, 1), "f1": round(f1, 1), "auroc": "", "ci_low": "", "ci_high": ""})
            rows.append({"kind": "protocol", "error_score": score_name, "step_rule": rule, "threshold_mode": mode,
                         "group": "mean of 4 splits", "n": len(sols), "n_erroneous": "", "n_correct": "", "threshold": "",
                         "flagged_pct": "", "acc_erroneous": "", "acc_correct": "", "f1": round(float(np.mean(f1s)), 1),
                         "auroc": "", "ci_low": "", "ci_high": ""})

    ref = {(r["threshold_mode"], r["group"]): r for r in csv.DictReader(open("results/processbench_protocol.csv", encoding="utf-8"))
           if r["step_rule"] == "(b) learned, first-error rule"}
    for r in rows:
        if r["kind"] == "protocol" and r["error_score"] == "ALL" and r["step_rule"] == "(b)":
            c = ref[(r["threshold_mode"], r["group"])]
            assert float(c["f1"]) == r["f1"], (r["threshold_mode"], r["group"], r["f1"], c["f1"])
    log("\nreproduced: ALL + (b) matches results/processbench_protocol.csv on every row (GSM8K mean F1 42.8)")

    for mode in ("GSM8K-chosen threshold", "per-split threshold (upper bound)"):
        log(f"\n## {mode}: F1 (acc erroneous / acc correct)\n")
        log("| error score | step rule | " + " | ".join(SPLITS) + " | pooled | mean F1 |")
        log("|---|---|" + "---|" * (len(SPLITS) + 2))
        for score_name, rule in COMBOS:
            rr = {r["group"]: r for r in rows if r["kind"] == "protocol" and r["error_score"] == score_name
                  and r["step_rule"] == rule and r["threshold_mode"] == mode}
            cells = [f"{rr[g]['f1']:.1f} ({rr[g]['acc_erroneous']:.1f} / {rr[g]['acc_correct']:.1f})" for g in SPLITS + ["pooled"]]
            log(f"| {score_name} | {rule} | " + " | ".join(cells) + f" | {rr['mean of 4 splits']['f1']:.1f} |")

    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"\n-> {a.out}")
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
