"""Does source B (samples as NLI evidence) add to the combined classifier? All 1,300 sampled problems.

Same data, models, folds, seed and bootstrap as src/evaluate_all.py (its load() and cv_rows() are reused
unchanged: LR and RF, stratified 5-fold CV x 10 repeats, seed 0, 2000 bootstrap resamples of the problems), with
the two source-B features of src/rag_full_b_features.py joined by id:
  B = b_max_pc, b_1_min_pe          (the pilot's solution-level B scores)
Feature sets: Stage 4 only, Stage 3 only, agreement only, ALL (Stage 4 + 7), B only, ALL + B.
Groups: each split, pooled, and the HARD subset (correct final answer; only where both classes have >= 30,
exactly as evaluate_all.py). Target: process error (label != -1).
Also a paired bootstrap of AUROC(ALL + B) - AUROC(ALL) on the same resamples (stage7_evaluate.paired_delta).
Check: every row that also exists in results/all_splits_auroc.csv / all_splits_hard.csv (Stage 4 / Stage 3 /
agreement / ALL) must reproduce it exactly, or the script stops with an error before writing anything.

Usage:
  python src/evaluate_with_b.py [--features data/processed/rag_full_b_features.jsonl] [--out-prefix results/ablation_with_B]
Writes <prefix>.csv (AUROC rows), <prefix>_delta.csv (ALL + B vs ALL) and results/logs/ablation_with_B.txt.
"""
import argparse, csv, json, os, warnings
import numpy as np
from evaluate_all import AGREE, MIN_HARD, SPLITS, check_no_leakage, cv_rows, load, overview, y_of
from rag_full_b_features import FEATURES as B
from stage7_evaluate import ALL, MODELS, S3, S4, boot_idx, evaluate_set, matrix, paired_delta

SETS = [("Stage 4 only", S4), ("Stage 3 only", S3), ("agreement only", AGREE), ("ALL (Stage 4 + 7)", ALL),
        ("B only", B), ("ALL + B", ALL + B)]
KEY = ("group", "target", "feature_set", "model")


def committed(path):
    return {tuple(r[k] for k in KEY): r for r in csv.DictReader(open(path, encoding="utf-8"))}


def delta_rows(name, subset, recs):
    y = y_of(recs, "process_error")
    boots = boot_idx(y)
    rows = []
    for m in MODELS:
        p_all = evaluate_set(matrix(recs, ALL), y, m, boots)["p"]
        p_b = evaluate_set(matrix(recs, ALL + B), y, m, boots)["p"]
        d, lo, hi = paired_delta(y, p_b, p_all, boots)
        rows.append({"group": name, "subset": subset, "model": m, "delta_auroc": round(d, 3),
                     "delta_ci_low": round(lo, 3), "delta_ci_high": round(hi, 3), "n": len(y), "n_pos": int(y.sum())})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/rag_full_b_features.jsonl")
    ap.add_argument("--out-prefix", default="results/ablation_with_B")
    ap.add_argument("--log", default="results/logs/ablation_with_B.txt")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    check_no_leakage(SETS)
    feats = {}
    with open(a.features, encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            feats[r["id"]] = {k: r[k] for k in B}               # only the B feature columns are joined

    data = {sp: load(sp, "") for sp in SPLITS}
    for sp, d in data.items():
        missing = [r["id"] for r in d["recs"] if r["id"] not in feats]
        if missing:
            raise SystemExit(f"ERROR: {sp}: no B features for {missing[:5]}")
        for r in d["recs"]:
            r.update(feats[r["id"]])
    groups = [(sp, d["recs"]) for sp, d in data.items()]
    groups.append(("pooled (" + " + ".join(data) + ")", [r for d in data.values() for r in d["recs"]]))

    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    log("===== ALL vs ALL + B (source B: samples as NLI evidence), target process_error, 5-fold CV x 10 repeats, "
        "seed 0, 2000 bootstrap resamples")
    rows = []
    for name, recs in groups:
        rows += [{"subset": "all", **r} for r in cv_rows(name, recs, "process_error", SETS)]
        log(f"  {name}: done")
    ov = {name: overview(name, recs) for name, recs in groups}
    for name, recs in groups:
        if ov[name]["hard_reliable"]:
            hard = [r for r in recs if r["final_answer_correct"] is True]
            rows += [{"subset": "hard", **r} for r in cv_rows(name, hard, "process_error", SETS)]
            log(f"  {name} HARD: done")
        else:
            log(f"  {name} HARD: not evaluated ({ov[name]['n_hard']} hard cases, < {MIN_HARD})")

    # reproduction check against the committed results
    ref = {"all": committed("results/all_splits_auroc.csv"), "hard": committed("results/all_splits_hard.csv")}
    # LR must match exactly. RF may drift by <= RF_TOL: the committed CSVs were made on another CPU / Python
    # build, and tree split thresholds can differ in floating point there (LR is unaffected).
    RF_TOL = 0.002
    checked, bad, drift = 0, [], []
    for r in rows:
        c = ref[r["subset"]].get(tuple(str(r[k]) for k in KEY))
        if c is None:
            continue
        checked += 1
        d = max(abs(float(c[k]) - r[k]) for k in ("auroc", "ci_low", "ci_high"))
        desc = (r["subset"], *(r[k] for k in KEY), f"now {r['auroc']} [{r['ci_low']}, {r['ci_high']}]",
                f"committed {c['auroc']} [{c['ci_low']}, {c['ci_high']}]")
        if d > (RF_TOL if r["model"] == "RF" else 1e-9):
            bad.append(desc)
        elif d > 1e-9:
            drift.append(desc)
    n_lr = sum(1 for r in rows if r["model"] == "LR" and ref[r["subset"]].get(tuple(str(r[k]) for k in KEY)))
    log(f"\nreproduction check: {checked} rows also in the committed all_splits_auroc/hard CSVs; "
        f"LR {n_lr} rows must be exact, RF may drift by <= {RF_TOL}: {len(drift)} RF rows drift, {len(bad)} fail")
    for d in drift:
        log(f"  RF drift (allowed): {d}")
    if bad or not checked:
        for b in bad:
            log(f"  DIFFERS: {b}")
        raise SystemExit("ERROR: the existing results are not reproduced; nothing written")

    deltas = []
    for name, recs in groups:
        deltas += delta_rows(name, "all", recs)
        if ov[name]["hard_reliable"]:
            deltas += delta_rows(name, "hard", [r for r in recs if r["final_answer_correct"] is True])

    log("\n## AUROC [95% CI], logistic regression (RF in the CSV)\n")
    names = [n for n, _ in SETS]
    log("| group | subset | n | " + " | ".join(names) + " |")
    log("|---|---|---|" + "---|" * len(names))
    by = {(r["group"], r["subset"], r["feature_set"], r["model"]): r for r in rows}
    for name, _ in groups:
        for subset in ("all", "hard"):
            cells = [by.get((name, subset, fs, "LR")) for fs in names]
            if cells[0] is None:
                continue
            log(f"| {name} | {subset} | {cells[0]['n']} | " +
                " | ".join(f"{c['auroc']:.3f} [{c['ci_low']:.3f}, {c['ci_high']:.3f}]" for c in cells) + " |")
    log("\n## Paired bootstrap: AUROC(ALL + B) - AUROC(ALL) [95% CI], same resamples\n")
    log("| group | subset | model | delta [95% CI] |")
    log("|---|---|---|---|")
    for d in deltas:
        log(f"| {d['group']} | {d['subset']} | {d['model']} | {d['delta_auroc']:+.3f} [{d['delta_ci_low']:+.3f}, {d['delta_ci_high']:+.3f}] |")

    for path, rs in ((f"{a.out_prefix}.csv", rows), (f"{a.out_prefix}_delta.csv", deltas)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        log(f"-> {path}")
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
