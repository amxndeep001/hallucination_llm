"""Learned step-level localiser of the first wrong step (Objective 2): does it beat Stage 3 (forced) and
"always the middle step"? Erroneous sampled solutions only (777: GSM8K 207, MATH 167, OlympiadBench 189,
Omni-MATH 214), as in results/step_localisation_with_B.csv.

Rows: one per step. Features (built by step_features(), which never sees the label):
  rel_pos, n_steps                       position (step index / number of steps) and solution length
  s3_support_min, s3_has_signal          Stage 3 support_min (no key numbers -> 1.0, has_signal = 0)
  s3_delta_prev                          support_min minus the previous step's (0 for the first step)
  sympy_fail, sympy_pass                 the Stage 4 SymPy status of the step (otherwise none / skipped)
  type_computational, type_knowledge     Stage 1 step type (reasoning is the reference level)
  n_claims                               Stage 5 claims in the step
  b_max_pc                               source B: max over the step's claims of the mean p_contradict (0 if none)
Training rows: steps 0 .. the true first wrong step of each training solution (later steps depend on the error).
Target: 1 for the first wrong step, else 0. So the model estimates a hazard h_k = P(step k is the first wrong step |
steps before it are fine). Prediction on a held-out solution uses ALL its steps (its label is unknown), two rules:
  argmax  the step with the highest h_k (ties -> earliest)                     [the rule asked for]
  first   the step with the highest P(first error at k) = h_k * prod_{j<k}(1 - h_j)   [consistent with the hazard]
Model: StandardScaler + LogisticRegression(C=1, max_iter=5000), fixed, no tuning. One model over all four splits:
5-fold CV over solutions (each solution is its own problem id, so folds are grouped by problem), stratified by
split, seed 0; every solution is predicted once, out of fold.
Variants: (a) position only, (b) position + Stage 3 + SymPy + step type + claims, (c) (b) + B.
Paired bootstrap (2000 resamples of the solutions, seed 0; the same resamples within each comparison):
(b) - Stage 3 (forced), (b) - middle step, (c) - (b), for both rules and both metrics.

Usage:
  python src/step_localisation_learned.py [--out results/step_localisation_learned.csv]
        [--log results/logs/step_localisation_learned.txt]
"""
import argparse, csv, json, os
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from step_localisation_with_b import P, SPLITS, b_step_scores, predict, read_jsonl
from stage4_precision import wilson

POSITION = ["rel_pos", "n_steps"]
STAGE3 = ["s3_support_min", "s3_has_signal", "s3_delta_prev", "sympy_fail", "sympy_pass",
          "type_computational", "type_knowledge", "n_claims"]
B = ["b_max_pc"]
VARIANTS = {"(a) position only": POSITION, "(b) position + Stage 3 + SymPy + type": POSITION + STAGE3,
            "(c) (b) + B": POSITION + STAGE3 + B}
FEATURES = POSITION + STAGE3 + B
SEED, N_BOOT, N_FOLDS = 0, 2000, 5


def step_features(s3_steps, s4_steps, pb_steps, n_claims, b_step):
    """Feature rows for every step of one solution. Inputs carry no label."""
    n = len(s3_steps)
    rows, prev = [], None
    for k, (s3, s4, pb) in enumerate(zip(s3_steps, s4_steps, pb_steps)):
        sup = 1.0 if s3["support_min"] is None else s3["support_min"]
        status = s4["sympy_status"]
        rows.append({"rel_pos": k / n, "n_steps": n, "s3_support_min": sup,
                     "s3_has_signal": float(s3["support_min"] is not None),
                     "s3_delta_prev": 0.0 if prev is None else sup - prev,
                     "sympy_fail": float(status == "fail"), "sympy_pass": float(status == "pass"),
                     "type_computational": float(pb["type"] == "computational"),
                     "type_knowledge": float(pb["type"] == "knowledge_claim"),
                     "n_claims": float(n_claims.get(k, 0)), "b_max_pc": float(b_step.get(k, 0.0))})
        prev = sup
    return rows


def load():
    bs = b_step_scores()
    n_claims = defaultdict(lambda: defaultdict(int))
    for c in read_jsonl(f"{P}/rag_full_claims.jsonl"):
        n_claims[c["id"]][c["step"]] += 1
    sols, statuses = [], set()
    for sp in SPLITS:
        s4 = {r["id"]: r for r in read_jsonl(f"{P}/s4_{sp}.jsonl")}
        pb = {r["id"]: r for r in read_jsonl(f"{P}/pb_{sp}.jsonl")}
        for r in read_jsonl(f"{P}/s3_{sp}.jsonl"):
            if r["label"] == -1:
                continue
            s4s, pbs = s4[r["id"]]["sympy"]["steps"], pb[r["id"]]["steps"]
            assert len(s4s) == len(pbs) == len(r["steps"]), r["id"]
            statuses |= {s["sympy_status"] for s in s4s}
            sols.append({"id": r["id"], "split": sp, "label": r["label"], "s3_steps": r["steps"],
                         "rows": step_features(r["steps"], s4s, pbs, n_claims[r["id"]], bs[r["id"]]),
                         "baseline": predict(r["steps"], bs[r["id"]])})
    return sols, statuses


def first_error_probs(h):
    surv = np.concatenate([[1.0], np.cumprod(1 - h)[:-1]])
    return h * surv


def cv_predict(sols, feats):
    """Out-of-fold predicted step per solution for both rules."""
    strata = np.array([s["split"] for s in sols])
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(sols)), strata)
    pred = {}
    for tr, te in folds:
        X = np.array([[row[f] for f in feats] for i in tr for row in sols[i]["rows"][:sols[i]["label"] + 1]])
        y = np.array([int(k == sols[i]["label"]) for i in tr for k in range(sols[i]["label"] + 1)])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X, y)
        for i in te:
            h = clf.predict_proba(np.array([[row[f] for f in feats] for row in sols[i]["rows"]]))[:, 1]
            assert np.isfinite(h).all(), sols[i]["id"]          # a NaN would silently become step 0
            pred[sols[i]["id"]] = {"argmax": int(np.argmax(h)), "first": int(np.argmax(first_error_probs(h)))}
    return pred


def score(sols, p):
    lab = np.array([s["label"] for s in sols])
    p = np.array([-10 if q is None else q for q in p])
    return (p == lab).astype(float), (np.abs(p - lab) <= 1).astype(float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/step_localisation_learned.csv")
    ap.add_argument("--log", default="results/logs/step_localisation_learned.txt")
    a = ap.parse_args()
    sols, statuses = load()
    lines = []
    log = lambda s="": (print(s), lines.append(s))
    log(f"===== Learned first-wrong-step localiser: {len(sols)} erroneous solutions, "
        f"{sum(s['label'] + 1 for s in sols)} training rows in all (steps up to the first wrong one), "
        f"{sum(len(s['rows']) for s in sols)} steps scored; SymPy statuses seen: {sorted(statuses)}")
    methods = {}                                             # name -> {id: predicted step}
    for name, feats in VARIANTS.items():
        pr = cv_predict(sols, feats)
        for rule in ("argmax", "first"):
            methods[f"{name} [{rule}]"] = {i: v[rule] for i, v in pr.items()}
    for m in ("Stage 3 (forced)", "middle step"):
        methods[m] = {s["id"]: s["baseline"][m] for s in sols}

    # reproduce the committed baseline rows
    ref = {(r["group"], r["method"]): r for r in csv.DictReader(open("results/step_localisation_with_B.csv", encoding="utf-8"))}
    groups = [(sp, [s for s in sols if s["split"] == sp]) for sp in SPLITS] + [("pooled", sols)]
    for g, ss in groups:
        for m in ("Stage 3 (forced)", "middle step"):
            ex, wi = score(ss, [methods[m][s["id"]] for s in ss])
            r = ref[(g, m)]
            if (round(100 * ex.mean(), 1), round(100 * wi.mean(), 1)) != (float(r["exact_pct"]), float(r["within_one_pct"])):
                raise SystemExit(f"ERROR: {g} / {m} does not reproduce results/step_localisation_with_B.csv")
    log("baselines Stage 3 (forced) and middle step reproduce results/step_localisation_with_B.csv")

    rows, deltas = [], []
    order = list(methods)
    for g, ss in groups:
        n = len(ss)
        log(f"\n## {g}: {n} erroneous solutions — exact / within one, % [95% Wilson CI]")
        log("| method | exact | within one |")
        log("|---|---|---|")
        hits = {}
        for m in order + ["chance"]:
            if m == "chance":
                r = ref[(g, "chance")]
                rows.append({"group": g, "method": "chance", "n_erroneous": n, "exact_pct": float(r["exact_pct"]),
                             "exact_ci_low": "", "exact_ci_high": "", "within_one_pct": float(r["within_one_pct"]),
                             "within_one_ci_low": "", "within_one_ci_high": ""})
                log(f"| chance | {r['exact_pct']} | {r['within_one_pct']} |")
                continue
            ex, wi = hits[m] = score(ss, [methods[m][s["id"]] for s in ss])
            row = {"group": g, "method": m, "n_erroneous": n}
            for k, v in (("exact", ex), ("within_one", wi)):
                lo, hi = wilson(int(v.sum()), n)
                row.update({f"{k}_pct": round(100 * v.mean(), 1), f"{k}_ci_low": round(100 * lo, 1),
                            f"{k}_ci_high": round(100 * hi, 1)})
            rows.append(row)
            log(f"| {m} | {row['exact_pct']:.1f} [{row['exact_ci_low']:.1f}, {row['exact_ci_high']:.1f}] | "
                f"{row['within_one_pct']:.1f} [{row['within_one_ci_low']:.1f}, {row['within_one_ci_high']:.1f}] |")
        for rule in ("argmax", "first"):
            vb, vc = f"(b) position + Stage 3 + SymPy + type [{rule}]", f"(c) (b) + B [{rule}]"
            for x, y in ((vb, "Stage 3 (forced)"), (vb, "middle step"), (vc, vb)):
                rng = np.random.default_rng(SEED)                # same resamples within this comparison
                boots = [rng.integers(0, n, n) for _ in range(N_BOOT)]
                for k, j in (("exact", 0), ("within_one", 1)):
                    a_, b_ = hits[x][j], hits[y][j]
                    d = [a_[i].mean() - b_[i].mean() for i in boots]
                    rec = {"group": g, "method": x, "vs": y, "metric": k,
                           "delta_pct_points": round(100 * (a_.mean() - b_.mean()), 1),
                           "ci_low": round(100 * np.percentile(d, 2.5), 1), "ci_high": round(100 * np.percentile(d, 97.5), 1)}
                    deltas.append(rec)
                    log(f"  [{g}] {x} minus {y}, {k}: {rec['delta_pct_points']:+.1f} [{rec['ci_low']:+.1f}, {rec['ci_high']:+.1f}]")

    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    for path, rs in ((a.out, rows), (a.out.replace(".csv", "_delta.csv"), deltas)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        log(f"-> {path}")
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
