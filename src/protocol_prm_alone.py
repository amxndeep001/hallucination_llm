"""Like-for-like baseline in the ProcessBench protocol: the Skywork-o1-Open-PRM-Qwen-2.5-1.5B verifier alone.

No model is fitted. Error score = 1 - mean PRM step score of the solution (a low mean means erroneous). Step rules:
  first below t   the first step whose PRM score is below t, t chosen on the GSM8K erroneous solutions to maximise
                  exact match (prm_feature_eval.gsm8k_threshold; must equal the committed 0.5348); no step below t ->
                  no step, so a flagged erroneous solution counts as wrong
  largest drop    the step with the largest drop in PRM score (step 0 compared with 1.0; prm_feature_eval.largest_drop)
Flag threshold: maximising F1 on the GSM8K rows only (processbench_protocol.gsm8k_threshold), applied to every split;
per-split threshold = upper bound. So the PRM-alone rows use only two thresholds picked on GSM8K, while our rows are
cross-validated supervised models: the comparison favours ours somewhat.
Comparison rows (ALL + (b); ALL + PRM mean + (f')) are read from results/final_protocol.csv, not recomputed.

Usage:
  python src/protocol_prm_alone.py [--out results/protocol_prm_alone.csv] [--log results/logs/protocol_prm_alone.txt]
"""
import argparse, csv, json, os
import numpy as np
from sklearn.metrics import roc_auc_score
from processbench_protocol import best_threshold, gsm8k_threshold, metrics
from prm_feature_eval import first_below, gsm8k_threshold as step_threshold, largest_drop
from prm_step_scores import REPO as PRM_REPO, REV as PRM_REV
from stage7_evaluate import boot_idx
import step_localisation_learned as sl

P = "data/processed"
SPLITS = ["gsm8k", "math", "olympiadbench", "omnimath"]
COMMITTED_STEP_T = 0.8366
NOTES = [
    "NOTE: the PRM-alone rows fit no model: they use only two thresholds picked on GSM8K (the step threshold for 'first "
    "below t' and the error-flag threshold), so they are zero-shot except for those thresholds. Our rows (ALL + ...) are "
    "cross-validated models trained on ProcessBench labels, so the comparison favours ours somewhat.",
    f"NOTE: PRM = {PRM_REPO}, revision {PRM_REV} (Skywork Community License); its training data is undisclosed.",
    "NOTE: our 1,300-problem sample of ProcessBench, not the full 3,400 problems; per-split threshold rows are upper bounds.",
]


def build_solutions(prm, labels, splits, step_t):
    """Protocol rows for the PRM alone. labels are only stored for scoring, never used to build score or steps."""
    sols = []
    for i, sc in prm.items():
        sols.append({"id": i, "split": splits[i], "label": labels[i], "score": 1.0 - float(np.mean(sc)),
                     "steps": {"first below t": first_below(sc, step_t), "largest drop": largest_drop(sc)}})
    return sols


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/protocol_prm_alone.csv")
    ap.add_argument("--log", default="results/logs/protocol_prm_alone.txt")
    a = ap.parse_args()
    prm = {r["id"]: r["step_scores"] for r in map(json.loads, open(f"{P}/prm_skywork_steps.jsonl", encoding="utf-8"))}
    labels, splits = {}, {}
    for sp in SPLITS:
        for r in map(json.loads, open(f"{P}/s3_{sp}.jsonl", encoding="utf-8")):
            labels[r["id"]], splits[r["id"]] = r["label"], sp
    prm = {i: prm[i] for i in labels}
    err, _ = sl.load()
    step_t = step_threshold(err, prm)
    assert round(step_t, 4) == COMMITTED_STEP_T, step_t
    sols = build_solutions(prm, labels, splits, step_t)
    y = np.array([s["label"] != -1 for s in sols], dtype=int)
    sc = np.array([s["score"] for s in sols])
    boots = boot_idx(y)
    b = [roc_auc_score(y[i], sc[i]) for i in boots]
    auc = (roc_auc_score(y, sc), np.percentile(b, 2.5), np.percentile(b, 97.5))

    lines, rows = [], []
    log = lambda x="": (print(x, flush=True), lines.append(x))
    log("===== ProcessBench protocol: Skywork PRM alone (no fitted model) next to our final rows")
    for n in NOTES:
        log(n)
    log(f"\nerror score 1 - mean PRM step score: pooled AUROC {auc[0]:.3f} [{auc[1]:.3f}, {auc[2]:.3f}] (raw, no model); "
        f"step threshold t = {step_t:.4f} (GSM8K, as results/prm_feature_localisation.csv)")
    rows.append({"kind": "error score AUROC", "error_score": "PRM mean alone (1 - mean step score)", "step_rule": "",
                 "threshold_mode": "", "group": "pooled", "n": len(sols), "n_erroneous": int(y.sum()),
                 "n_correct": int((1 - y).sum()), "threshold": "", "flagged_pct": "", "acc_erroneous": "", "acc_correct": "",
                 "f1": "", "auroc": round(auc[0], 3), "ci_low": round(auc[1], 3), "ci_high": round(auc[2], 3)})
    for rule in ("first below t", "largest drop"):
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
                rows.append({"kind": "protocol", "error_score": "PRM mean alone", "step_rule": f"PRM alone: {rule}",
                             "threshold_mode": mode, "group": g, "n": len(ss), "n_erroneous": sum(s["label"] != -1 for s in ss),
                             "n_correct": sum(s["label"] == -1 for s in ss),
                             "threshold": round(thr[g], 4) if g != "pooled" else ("GSM8K" if mode.startswith("GSM8K") else "per split"),
                             "flagged_pct": round(100 * np.mean(fl), 1), "acc_erroneous": round(ae, 1),
                             "acc_correct": round(ac, 1), "f1": round(f1, 1), "auroc": "", "ci_low": "", "ci_high": ""})
            rows.append({"kind": "protocol", "error_score": "PRM mean alone", "step_rule": f"PRM alone: {rule}",
                         "threshold_mode": mode, "group": "mean of 4 splits", "n": len(sols), "n_erroneous": "", "n_correct": "",
                         "threshold": "", "flagged_pct": "", "acc_erroneous": "", "acc_correct": "",
                         "f1": round(float(np.mean(f1s)), 1), "auroc": "", "ci_low": "", "ci_high": ""})

    ours = [r for r in csv.DictReader(open("results/final_protocol.csv", encoding="utf-8")) if r["kind"] == "protocol" and
            (r["error_score"], r["step_rule"]) in (("ALL", "(b)"), ("ALL + PRM mean", "(f') (b) + PRM + LP"))]
    table = [(f"{r['error_score']}", f"{r['step_rule']}", r) for r in ours] + \
            [("PRM mean alone", r["step_rule"], r) for r in rows if r["kind"] == "protocol"]
    for mode in ("GSM8K-chosen threshold", "per-split threshold (upper bound)"):
        log(f"\n## {mode}: F1 (acc erroneous / acc correct)\n")
        log("| error score | step rule | trained on labels | " + " | ".join(SPLITS) + " | pooled | mean F1 |")
        log("|---|---|---|" + "---|" * (len(SPLITS) + 2))
        order = [("PRM mean alone", "PRM alone: first below t"), ("PRM mean alone", "PRM alone: largest drop"),
                 ("ALL", "(b)"), ("ALL + PRM mean", "(f') (b) + PRM + LP")]
        for es, rule in order:
            rr = {r["group"]: r for e, ru, r in table if e == es and ru == rule and r["threshold_mode"] == mode}
            fmt = lambda r: f"{float(r['f1']):.1f} ({float(r['acc_erroneous']):.1f} / {float(r['acc_correct']):.1f})"
            trained = "thresholds only (GSM8K)" if es == "PRM mean alone" else "yes (CV)"
            log(f"| {es} | {rule} | {trained} | " + " | ".join(fmt(rr[g]) for g in SPLITS + ["pooled"])
                + f" | {float(rr['mean of 4 splits']['f1']):.1f} |")

    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"\n-> {a.out}")
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
