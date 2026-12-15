"""Our full system in the ProcessBench protocol (Zheng et al. 2024), for a table next to published numbers.

Per solution, from held-out predictions only:
  error score     the ALL (Stage 4 + 7) logistic-regression out-of-fold probability, from ONE model over all 1,300
                  problems (stratified 5-fold CV x 10 repeats, seed 0, averaged over the repeats; the same predictions
                  as the pooled ALL row of results/all_splits_auroc.csv, AUROC 0.897). One model, so that a threshold
                  chosen on GSM8K means the same on every split.
  decision        flagged if score > threshold. Flagged -> predicted first wrong step from the step rule; not flagged
                  -> "no error".
  step rules      (b) learned  variant (b) of step_localisation_learned.py (position + Stage 3 + SymPy + step type +
                               claims), first-error rule, out-of-fold (5-fold over the erroneous solutions, seed 0)
                  Stage 3 forced, always middle step  (step_localisation_with_b.py)
Metrics over all solutions of a split (erroneous and correct):
  acc_erroneous  share of erroneous solutions that are flagged AND whose predicted step is the human first wrong step
  acc_correct    share of correct solutions that are not flagged
  F1             harmonic mean of the two
Thresholds (per step rule, maximising F1; ties -> the lowest threshold):
  GSM8K-chosen   chosen on the GSM8K rows only, applied unchanged to every split (as the published PRM tables do)
  per-split      chosen on each split itself = an UPPER BOUND (it uses that split's labels to pick the threshold)
Pooled: all 1,300 solutions with the given thresholds; "mean F1" = the mean of the four split F1s (ProcessBench's
"Avg." column).

Usage:
  python src/processbench_protocol.py [--out results/processbench_protocol.csv] [--log results/logs/processbench_protocol.txt]
"""
import argparse, csv, os, warnings
import numpy as np
from sklearn.metrics import roc_auc_score
from evaluate_all import SPLITS, load
from stage7_evaluate import ALL, boot_idx, evaluate_set, matrix
import step_localisation_learned as sl

RULES = ["(b) learned, first-error rule", "Stage 3 (forced)", "middle step"]
NOTES = [
    "NOTE: this is our 1,300-problem sample (GSM8K 400, MATH / OlympiadBench / Omni-MATH 300 each, seed 0), not the "
    "full ProcessBench (3,400 problems); numbers are not directly comparable to the full-benchmark tables.",
    "NOTE: the step localiser (and the error score) are trained by cross-validation on ProcessBench labels of the "
    "other folds; published zero-shot PRMs never see ProcessBench labels. Our numbers are supervised in-distribution.",
    "NOTE: the per-split threshold rows are an upper bound: they pick the threshold with the split's own labels.",
]


def metrics(sols, flagged, step):
    """sols: [{'label'}]; flagged / step: aligned lists. -> acc on erroneous, acc on correct, F1 (all in %)."""
    err = [i for i, s in enumerate(sols) if s["label"] != -1]
    ok = [i for i, s in enumerate(sols) if s["label"] == -1]
    a_err = 100 * np.mean([flagged[i] and step[i] == sols[i]["label"] for i in err]) if err else float("nan")
    a_ok = 100 * np.mean([not flagged[i] for i in ok]) if ok else float("nan")
    f1 = 2 * a_err * a_ok / (a_err + a_ok) if a_err + a_ok > 0 else 0.0
    return a_err, a_ok, f1


def best_threshold(sols, rule):
    """Threshold maximising F1 on exactly the rows given (ties -> lowest). Flag = score > t."""
    scores = np.array([s["score"] for s in sols])
    cands = np.concatenate([[-np.inf], np.unique(scores)])
    best = None
    for t in cands:
        f1 = metrics(sols, list(scores > t), [s["steps"][rule] for s in sols])[2]
        if best is None or f1 > best[1] + 1e-12:
            best = (t, f1)
    return float(best[0])


def gsm8k_threshold(all_sols, rule):
    """The protocol threshold: chosen on the GSM8K rows only."""
    return best_threshold([s for s in all_sols if s["split"] == "gsm8k"], rule)


def build():
    data = {sp: load(sp, "") for sp in SPLITS}
    recs = [r for d in data.values() for r in d["recs"]]
    y = np.array([r["label"] != -1 for r in recs], dtype=int)
    p = evaluate_set(matrix(recs, ALL), y, "LR", boot_idx(y))["p"]
    auc = roc_auc_score(y, p)
    err_sols, _ = sl.load()
    pred_b = sl.cv_predict(err_sols, sl.VARIANTS["(b) position + Stage 3 + SymPy + type"])
    steps = {s["id"]: {RULES[0]: pred_b[s["id"]]["first"], RULES[1]: s["baseline"]["Stage 3 (forced)"],
                       RULES[2]: s["baseline"]["middle step"]} for s in err_sols}
    sols = [{"id": r["id"], "split": r["split"], "label": r["label"], "score": float(q),
             "steps": steps.get(r["id"], {k: None for k in RULES})} for r, q in zip(recs, p)]
    return sols, auc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/processbench_protocol.csv")
    ap.add_argument("--log", default="results/logs/processbench_protocol.txt")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    sols, auc = build()
    lines = []
    log = lambda s="": (print(s), lines.append(s))
    log("===== ProcessBench protocol: flag if ALL error score > threshold, then the step rule; acc on erroneous "
        "(flagged and exact first wrong step), acc on correct (not flagged), F1 = harmonic mean")
    for n in NOTES:
        log(n)
    log(f"error score: pooled ALL LR out-of-fold, AUROC {auc:.3f} (must be 0.897)")
    if round(auc, 3) != 0.897:
        raise SystemExit("ERROR: the pooled ALL predictions do not reproduce AUROC 0.897")

    groups = [(sp, [s for s in sols if s["split"] == sp]) for sp in SPLITS]
    rows = []
    for rule in RULES:
        t_g = gsm8k_threshold(sols, rule)
        t_s = {sp: best_threshold(ss, rule) for sp, ss in groups}
        for mode, thr in (("GSM8K-chosen threshold", {sp: t_g for sp, _ in groups}), ("per-split threshold (upper bound)", t_s)):
            f1s = []
            for sp, ss in groups + [("pooled", sols)]:
                fl = [s["score"] > thr[s["split"]] for s in ss]
                a_err, a_ok, f1 = metrics(ss, fl, [s["steps"][rule] for s in ss])
                if sp != "pooled":
                    f1s.append(f1)
                rows.append({"step_rule": rule, "threshold_mode": mode, "group": sp, "n": len(ss),
                             "n_erroneous": sum(s["label"] != -1 for s in ss), "n_correct": sum(s["label"] == -1 for s in ss),
                             "threshold": round(thr[sp], 4) if sp != "pooled" else ("GSM8K" if mode.startswith("GSM8K") else "per split"),
                             "flagged_pct": round(100 * np.mean(fl), 1), "acc_erroneous": round(a_err, 1),
                             "acc_correct": round(a_ok, 1), "f1": round(f1, 1)})
            rows.append({"step_rule": rule, "threshold_mode": mode, "group": "mean of 4 splits", "n": len(sols),
                         "n_erroneous": "", "n_correct": "", "threshold": "", "flagged_pct": "", "acc_erroneous": "",
                         "acc_correct": "", "f1": round(float(np.mean(f1s)), 1)})

    for rule in RULES:
        for mode in ("GSM8K-chosen threshold", "per-split threshold (upper bound)"):
            log(f"\n## {rule} — {mode}\n")
            log("| group | n (err / correct) | threshold | flagged % | acc erroneous | acc correct | F1 |")
            log("|---|---|---|---|---|---|---|")
            for r in rows:
                if r["step_rule"] == rule and r["threshold_mode"] == mode:
                    if r["group"] == "mean of 4 splits":
                        log(f"| mean of 4 splits | | | | | | {r['f1']:.1f} |")
                    else:
                        log(f"| {r['group']} | {r['n']} ({r['n_erroneous']} / {r['n_correct']}) | {r['threshold']} | "
                            f"{r['flagged_pct']:.1f} | {r['acc_erroneous']:.1f} | {r['acc_correct']:.1f} | {r['f1']:.1f} |")
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"\n-> {a.out}")
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
