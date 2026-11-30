"""Robustness of the learned first-wrong-step localiser to the CV fold seed.

Variant (b) of src/step_localisation_learned.py (position + Stage 3 + SymPy + step type + claims, the same fixed
StandardScaler + LogisticRegression(C=1), no tuning) with the first-error rule, refitted with 5-fold CV for fold
seeds 0..9. The baselines Stage 3 (forced) and always-middle use no folds, so they are identical for every seed
(computed once and checked). Per split and pooled, across the 10 seeds: mean, min and max of exact and within-one;
the mean, min and max paired difference of (b) against each baseline; and per seed a paired bootstrap 95% CI
(2000 resamples of the solutions, bootstrap seed 0, the same resamples for every fold seed) with the number of
seeds whose interval lies above zero. Seed 0 must reproduce results/step_localisation_learned.csv.

Usage:
  python src/step_localisation_seeds.py [--seeds 0 1 ... 9] [--out results/step_localisation_seeds.csv]
        [--log results/logs/step_localisation_seeds.txt]
"""
import argparse, csv, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from step_localisation_learned import N_BOOT, N_FOLDS, VARIANTS, first_error_probs, load, score
from step_localisation_with_b import SPLITS

VARIANT = "(b) position + Stage 3 + SymPy + type"
BASELINES = ["Stage 3 (forced)", "middle step"]


def cv_first_rule(sols, feats, seed):
    """Out-of-fold predicted step (first-error rule) per solution for one fold seed."""
    strata = np.array([s["split"] for s in sols])
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(sols)), strata)
    pred = {}
    for tr, te in folds:
        X = np.array([[row[f] for f in feats] for i in tr for row in sols[i]["rows"][:sols[i]["label"] + 1]])
        y = np.array([int(k == sols[i]["label"]) for i in tr for k in range(sols[i]["label"] + 1)])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X, y)
        for i in te:
            h = clf.predict_proba(np.array([[row[f] for f in feats] for row in sols[i]["rows"]]))[:, 1]
            assert np.isfinite(h).all(), sols[i]["id"]
            pred[sols[i]["id"]] = int(np.argmax(first_error_probs(h)))
    return pred


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--out", default="results/step_localisation_seeds.csv")
    ap.add_argument("--log", default="results/logs/step_localisation_seeds.txt")
    a = ap.parse_args()
    sols, _ = load()
    groups = [(sp, [s for s in sols if s["split"] == sp]) for sp in SPLITS] + [("pooled", sols)]
    feats = VARIANTS[VARIANT]
    preds = {seed: cv_first_rule(sols, feats, seed) for seed in a.seeds}
    base = {m: {s["id"]: s["baseline"][m] for s in sols} for m in BASELINES}

    ref = {(r["group"], r["method"]): r for r in csv.DictReader(open("results/step_localisation_learned.csv", encoding="utf-8"))}
    if 0 in preds:
        for g, ss in groups:
            ex, wi = score(ss, [preds[0][s["id"]] for s in ss])
            r = ref[(g, f"{VARIANT} [first]")]
            if (round(100 * ex.mean(), 1), round(100 * wi.mean(), 1)) != (float(r["exact_pct"]), float(r["within_one_pct"])):
                raise SystemExit(f"ERROR: seed 0 does not reproduce results/step_localisation_learned.csv for {g}")

    lines = []
    log = lambda s="": (print(s), lines.append(s))
    log(f"===== Fold-seed robustness: variant {VARIANT}, first-error rule, seeds {a.seeds}; "
        f"seed 0 reproduces results/step_localisation_learned.csv")
    log("Baselines use no folds, so they are the same for every seed.\n")
    rows = []
    for g, ss in groups:
        n = len(ss)
        rng = np.random.default_rng(0)
        boots = [rng.integers(0, n, n) for _ in range(N_BOOT)]
        hb = {m: score(ss, [base[m][s["id"]] for s in ss]) for m in BASELINES}
        for metric, j in (("exact", 0), ("within_one", 1)):
            vals = np.array([100 * score(ss, [preds[sd][s["id"]] for s in ss])[j].mean() for sd in a.seeds])
            row = {"group": g, "n_erroneous": n, "metric": metric, "n_seeds": len(a.seeds),
                   "b_mean": round(vals.mean(), 1), "b_min": round(vals.min(), 1), "b_max": round(vals.max(), 1)}
            for m in BASELINES:
                key = "stage3" if m.startswith("Stage 3") else "middle"
                bv = hb[m][j]
                row[f"{key}_pct"] = round(100 * bv.mean(), 1)
                diffs, above = [], 0
                for sd in a.seeds:
                    bh = score(ss, [preds[sd][s["id"]] for s in ss])[j]
                    diffs.append(100 * (bh.mean() - bv.mean()))
                    lo = 100 * np.percentile([bh[i].mean() - bv[i].mean() for i in boots], 2.5)
                    above += lo > 0
                diffs = np.array(diffs)
                row.update({f"diff_vs_{key}_mean": round(diffs.mean(), 1), f"diff_vs_{key}_min": round(diffs.min(), 1),
                            f"diff_vs_{key}_max": round(diffs.max(), 1), f"seeds_ci_above_0_vs_{key}": int(above)})
            rows.append(row)

    log("| group | metric | (b) mean [min, max] | Stage 3 forced | middle | (b) − Stage 3: mean [min, max], seeds CI>0 "
        "| (b) − middle: mean [min, max], seeds CI>0 |")
    log("|---|---|---|---|---|---|---|")
    for r in rows:
        log(f"| {r['group']} | {r['metric']} | {r['b_mean']:.1f} [{r['b_min']:.1f}, {r['b_max']:.1f}] | {r['stage3_pct']:.1f} | "
            f"{r['middle_pct']:.1f} | {r['diff_vs_stage3_mean']:+.1f} [{r['diff_vs_stage3_min']:+.1f}, {r['diff_vs_stage3_max']:+.1f}], "
            f"{r['seeds_ci_above_0_vs_stage3']}/{r['n_seeds']} | {r['diff_vs_middle_mean']:+.1f} [{r['diff_vs_middle_min']:+.1f}, "
            f"{r['diff_vs_middle_max']:+.1f}], {r['seeds_ci_above_0_vs_middle']}/{r['n_seeds']} |")
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"-> {a.out}")
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
