"""External-style baselines for solution-level error detection, evaluated exactly like evaluate_with_b.py.

Baselines (each the sole feature):
  semantic entropy only   semantic_entropy from s7_<split>.jsonl (Stage 7: entropy over the 5 samples' final-answer
                          clusters, clustered by mathematical equivalence)
  SelfCheck-NLI-style     selfcheck_nli: per claim the mean over the 5 samples of P(contradict) / (P(entail) +
                          P(contradict)), then the mean over the solution's claims (SelfCheckGPT-NLI, Manakul et al.
                          2023). APPROXIMATION: the evidence for each sample is its 3 sentences most similar to the
                          claim (BM25, source B of stage6_evidence.py), not the whole sample.
Compared with Stage 3 only, agreement only and ALL (Stage 4 + 7). Same data, models, folds, seed and bootstrap as
evaluate_all.py / evaluate_with_b.py (load() and cv_rows() reused unchanged: LR and RF, stratified 5-fold CV x 10
repeats, seed 0, 2000 bootstrap resamples), per split, pooled and HARD (both classes >= 30). Target: process error.
Paired bootstrap of AUROC(ALL) - AUROC(baseline) on the same resamples (stage7_evaluate.paired_delta).
Check first: rows also in the committed all_splits_auroc/hard CSVs reproduce them (LR exactly, RF within 0.002).

Usage:
  python src/evaluate_baselines.py [--nli data/processed/rag_full_nli_B.jsonl] [--out-prefix results/baselines_selfcheck]
Writes <prefix>.csv, <prefix>_delta.csv and results/logs/baselines_selfcheck.txt.
"""
import argparse, csv, json, os, warnings
from collections import defaultdict
import numpy as np
from evaluate_all import AGREE, MIN_HARD, SPLITS, check_no_leakage, cv_rows, load, overview, y_of
from stage7_evaluate import ALL, MODELS, S3, boot_idx, evaluate_set, matrix, paired_delta

SE = ["semantic_entropy"]
SELFCHECK = ["selfcheck_nli"]
SETS = [("semantic entropy only", SE), ("SelfCheck-NLI-style", SELFCHECK), ("Stage 3 only", S3),
        ("agreement only", AGREE), ("ALL (Stage 4 + 7)", ALL)]
BASELINES = ["semantic entropy only", "SelfCheck-NLI-style", "Stage 3 only", "agreement only"]
KEY = ("group", "target", "feature_set", "model")
APPROX_NOTE = ("SelfCheck-NLI-style is an APPROXIMATION of SelfCheckGPT-NLI: for each sample the evidence is its 3 "
               "sentences most similar to the claim (BM25, as in source B), not the whole sample.")


def selfcheck_scores(nli_path):
    """id -> mean over claims of the mean over samples of pc / (pe + pc). Reads only the source-B NLI file."""
    per_id = defaultdict(list)
    with open(nli_path, encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            ratios = [pc / (pe + pc) for pe, _, pc in r["per_sample"].values() if pe + pc > 0]
            if ratios:
                per_id[r["id"]].append(sum(ratios) / len(ratios))
    return {i: sum(v) / len(v) for i, v in per_id.items()}


def committed(path):
    return {tuple(r[k] for k in KEY): r for r in csv.DictReader(open(path, encoding="utf-8"))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli", default="data/processed/rag_full_nli_B.jsonl")
    ap.add_argument("--out-prefix", default="results/baselines_selfcheck")
    ap.add_argument("--log", default="results/logs/baselines_selfcheck.txt")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    check_no_leakage(SETS)
    sc = selfcheck_scores(a.nli)
    data = {sp: load(sp, "") for sp in SPLITS}
    for sp, d in data.items():
        missing = [r["id"] for r in d["recs"] if r["id"] not in sc]
        if missing:
            raise SystemExit(f"ERROR: {sp}: no SelfCheck score for {missing[:5]}")
        for r in d["recs"]:
            r["selfcheck_nli"] = sc[r["id"]]
    groups = [(sp, d["recs"]) for sp, d in data.items()]
    groups.append(("pooled (" + " + ".join(data) + ")", [r for d in data.values() for r in d["recs"]]))
    ov = {name: overview(name, recs) for name, recs in groups}
    subsets = [(name, "all", recs) for name, recs in groups]
    subsets += [(name, "hard", [r for r in recs if r["final_answer_correct"] is True])
                for name, recs in groups if ov[name]["hard_reliable"]]

    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    log("===== Baselines: semantic entropy only, SelfCheck-NLI-style vs Stage 3 / agreement / ALL; target process_error; "
        "5-fold CV x 10 repeats, seed 0, 2000 bootstrap resamples")
    log(APPROX_NOTE)
    rows = []
    for name, subset, recs in subsets:
        rows += [{"subset": subset, **r} for r in cv_rows(name, recs, "process_error", SETS)]

    ref = {"all": committed("results/all_splits_auroc.csv"), "hard": committed("results/all_splits_hard.csv")}
    checked, bad, drift = 0, [], 0
    for r in rows:
        c = ref[r["subset"]].get(tuple(str(r[k]) for k in KEY))
        if c is None:
            continue
        checked += 1
        d = max(abs(float(c[k]) - r[k]) for k in ("auroc", "ci_low", "ci_high"))
        if d > (0.002 if r["model"] == "RF" else 1e-9):
            bad.append((r["subset"], *(r[k] for k in KEY), r["auroc"], c["auroc"]))
        drift += 1e-9 < d
    pooled_all = next(r for r in rows if r["subset"] == "all" and r["group"].startswith("pooled")
                      and r["feature_set"] == "ALL (Stage 4 + 7)" and r["model"] == "LR")
    log(f"\nreproduction check: {checked} rows also in the committed CSVs, {len(bad)} fail, {drift} RF rows drift <= 0.002; "
        f"ALL pooled LR = {pooled_all['auroc']:.3f} [{pooled_all['ci_low']:.3f}, {pooled_all['ci_high']:.3f}]")
    if bad or not checked or (pooled_all["auroc"], pooled_all["ci_low"], pooled_all["ci_high"]) != (0.897, 0.877, 0.914):
        for b in bad:
            log(f"  DIFFERS: {b}")
        raise SystemExit("ERROR: the existing results are not reproduced; nothing written")

    deltas = []
    for name, subset, recs in subsets:
        y = y_of(recs, "process_error")
        boots = boot_idx(y)
        for m in MODELS:
            p = {fs: evaluate_set(matrix(recs, feats), y, m, boots)["p"] for fs, feats in SETS}
            for b in BASELINES:
                d, lo, hi = paired_delta(y, p["ALL (Stage 4 + 7)"], p[b], boots)
                deltas.append({"group": name, "subset": subset, "model": m, "baseline": b,
                               "delta_all_minus_baseline": round(d, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                               "ci_excludes_zero": bool(lo > 0 or hi < 0), "n": len(y), "n_pos": int(y.sum())})

    names = [n for n, _ in SETS]
    by = {(r["group"], r["subset"], r["feature_set"], r["model"]): r for r in rows}
    log("\n## AUROC [95% CI], logistic regression (RF in the CSV)\n")
    log("| group | subset | n | " + " | ".join(names) + " |")
    log("|---|---|---|" + "---|" * len(names))
    for name, subset, recs in subsets:
        cells = [by[(name, subset, fs, "LR")] for fs in names]
        log(f"| {name} | {subset} | {len(recs)} | " +
            " | ".join(f"{c['auroc']:.3f} [{c['ci_low']:.3f}, {c['ci_high']:.3f}]" for c in cells) + " |")
    log("\n## Paired bootstrap: AUROC(ALL) - AUROC(baseline) [95% CI], LR (RF in the CSV); * = CI excludes zero\n")
    log("| group | subset | " + " | ".join(BASELINES) + " |")
    log("|---|---|" + "---|" * len(BASELINES))
    dby = {(d["group"], d["subset"], d["model"], d["baseline"]): d for d in deltas}
    for name, subset, _ in subsets:
        cells = [dby[(name, subset, "LR", b)] for b in BASELINES]
        log(f"| {name} | {subset} | " + " | ".join(
            f"{c['delta_all_minus_baseline']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}]{'*' if c['ci_excludes_zero'] else ''}"
            for c in cells) + " |")

    for path, rs in ((f"{a.out_prefix}.csv", rows), (f"{a.out_prefix}_delta.csv", deltas)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        log(f"-> {path}")
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
