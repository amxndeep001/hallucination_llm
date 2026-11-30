"""Read-only diagnosis: can source B localise the first wrong step? (Objective 2)

Erroneous solutions only (label >= 0 = index of the human first wrong step), the 1,300 sampled problems
(GSM8K 400, MATH / OlympiadBench / Omni-MATH 300 each). The label is the target only: every step score below
is built from s3_<split>.jsonl step supports, the claims and the source-B NLI file.

Methods (predicted step per solution; ties -> earliest step):
  Stage 3 (committed rule)   earliest step with support_min <= 0.2, else NOT flagged (counts as a miss). This is
                             the rule in evaluate_all.py step_rows and reproduces results/all_splits_steps.csv.
  Stage 3 (forced)           the committed prediction where it flags; otherwise the step with the lowest
                             support_min (steps without key numbers count as 1.0, i.e. no signal); if no step has a
                             signal, step 0. Every solution gets a step, so it compares fairly with the rest.
  B (max p_contradict)       step score = max over the step's claims of the per-claim mean p_contradict over the 5
                             samples (the pilot's step rule); steps without claims score 0; predicted = argmax.
  Stage 3 + B (rank average) within each solution, rank the steps by Stage 3 suspicion (1 - support_min, no signal
                             = 0) and by B score (average ranks for ties), average the two ranks, predicted = argmax.
  first step / middle step   always step 0 / always step (n_steps - 1) // 2.
  chance                     expected accuracy of a uniformly random step (exact 1/n, within-one up to 3/n).
Exact = predicted == label; within one = |predicted - label| <= 1. 95% Wilson intervals; paired bootstrap
(2000 resamples of the solutions, seed 0) of the differences vs Stage 3 (forced).

Usage:
  python src/step_localisation_with_b.py [--out results/step_localisation_with_B.csv]
        [--log results/logs/step_localisation_with_B.txt]
"""
import argparse, csv, json, os
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
from stage3_align import LOW
from stage4_precision import wilson

SPLITS = ["gsm8k", "math", "olympiadbench", "omnimath"]
P = "data/processed"
SEED, N_BOOT = 0, 2000


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def argmax_earliest(scores):
    return int(np.argmax(scores))                            # numpy returns the first maximum


def stage3_scores(steps):
    """Suspicion per step: 1 - support_min; a step without key numbers has no signal (0)."""
    return [0.0 if s["support_min"] is None else 1.0 - s["support_min"] for s in steps]


def predict(steps, b_step):
    """steps: the Stage 3 step records of one solution; b_step: step index -> B score. Never sees the label."""
    n = len(steps)
    s3 = stage3_scores(steps)
    low = [s["idx"] for s in steps if s["support_min"] is not None and s["support_min"] <= LOW]
    b = [b_step.get(i, 0.0) for i in range(n)]
    rank_avg = (rankdata(s3) + rankdata(b)) / 2
    return {"Stage 3 (committed rule)": min(low) if low else None,
            "Stage 3 (forced)": min(low) if low else argmax_earliest(s3),
            "B (max p_contradict)": argmax_earliest(b),
            "Stage 3 + B (rank average)": argmax_earliest(rank_avg),
            "first step": 0,
            "middle step": (n - 1) // 2}


METHODS = ["Stage 3 (committed rule)", "Stage 3 (forced)", "B (max p_contradict)", "Stage 3 + B (rank average)",
           "first step", "middle step", "chance"]


def b_step_scores():
    nli = {r["key"]: r for r in read_jsonl(f"{P}/rag_full_nli_B.jsonl")}
    out = defaultdict(dict)
    for c in read_jsonl(f"{P}/rag_full_claims.jsonl"):
        r = nli[f"{c['id']}|{c['step']}.{c['claim_idx']}"]
        if r["p_contradict"] is not None:
            out[c["id"]][c["step"]] = max(out[c["id"]].get(c["step"], 0.0), r["p_contradict"])
    return out


def hits(recs, preds):
    """-> {method: (exact array, within-one array)}, chance as expected values."""
    out = {}
    for m in METHODS:
        if m == "chance":
            n = np.array([len(r["steps"]) for r in recs], dtype=float)
            lab = np.array([r["label"] for r in recs])
            within = np.array([(min(l + 1, k - 1) - max(l - 1, 0) + 1) / k for l, k in zip(lab, n)])
            out[m] = (1 / n, within)
        else:
            p = [preds[r["id"]][m] for r in recs]
            out[m] = (np.array([q is not None and q == r["label"] for q, r in zip(p, recs)], dtype=float),
                      np.array([q is not None and abs(q - r["label"]) <= 1 for q, r in zip(p, recs)], dtype=float))
    return out


def paired(a, b, boots):
    d = [a[i].mean() - b[i].mean() for i in boots]
    return 100 * (a.mean() - b.mean()), 100 * np.percentile(d, 2.5), 100 * np.percentile(d, 97.5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/step_localisation_with_B.csv")
    ap.add_argument("--log", default="results/logs/step_localisation_with_B.txt")
    a = ap.parse_args()
    bs = b_step_scores()
    groups = []
    for sp in SPLITS:
        recs = [r for r in read_jsonl(f"{P}/s3_{sp}.jsonl") if r["label"] != -1]
        groups.append((sp, recs))
    groups.append(("pooled", [r for _, recs in groups for r in recs]))
    preds = {r["id"]: predict(r["steps"], bs[r["id"]]) for _, recs in groups[:-1] for r in recs}

    lines = []
    log = lambda s="": (print(s), lines.append(s))
    log("===== First-wrong-step localisation on erroneous solutions (sampled problems), exact / within one step, "
        "% [95% Wilson CI]")
    ref = {r["group"].split(" ")[0]: r for r in csv.DictReader(open("results/all_splits_steps.csv", encoding="utf-8"))
           if r["method"].startswith("Stage 3")}
    rows, deltas = [], []
    for name, recs in groups:
        h = hits(recs, preds)
        n = len(recs)
        committed = float(ref[name]["exact_match_pct"])
        mine = round(100 * h["Stage 3 (committed rule)"][0].mean(), 1)
        log(f"\n## {name}: {n} erroneous solutions, mean {np.mean([len(r['steps']) for r in recs]):.1f} steps; "
            f"Stage 3 committed exact {mine}% (results/all_splits_steps.csv: {committed}%)")
        if mine != committed:
            raise SystemExit(f"ERROR: {name}: Stage 3 exact match {mine} does not reproduce the committed {committed}")
        log(f"| method | exact | within one |")
        log("|---|---|---|")
        for m in METHODS:
            ex, wi = h[m]
            row = {"group": name, "method": m, "n_erroneous": n}
            for k, v in (("exact", ex), ("within_one", wi)):
                row[f"{k}_pct"] = round(100 * v.mean(), 1)
                if m == "chance":
                    row[f"{k}_ci_low"] = row[f"{k}_ci_high"] = ""
                else:
                    lo, hi = wilson(int(v.sum()), n)
                    row[f"{k}_ci_low"], row[f"{k}_ci_high"] = round(100 * lo, 1), round(100 * hi, 1)
            rows.append(row)
            cell = lambda k: (f"{row[k + '_pct']:.1f}" if m == "chance" else
                              f"{row[k + '_pct']:.1f} [{row[k + '_ci_low']:.1f}, {row[k + '_ci_high']:.1f}]")
            log(f"| {m} | {cell('exact')} | {cell('within_one')} |")
        rng = np.random.default_rng(SEED)
        boots = [rng.integers(0, n, n) for _ in range(N_BOOT)]
        for m in ("B (max p_contradict)", "Stage 3 + B (rank average)"):
            for k, j in (("exact", 0), ("within_one", 1)):
                d, lo, hi = paired(h[m][j], h["Stage 3 (forced)"][j], boots)
                deltas.append({"group": name, "method": m, "vs": "Stage 3 (forced)", "metric": k,
                               "delta_pct_points": round(d, 1), "ci_low": round(lo, 1), "ci_high": round(hi, 1)})
                log(f"  {m} minus Stage 3 (forced), {k}: {d:+.1f} points [{lo:+.1f}, {hi:+.1f}]")

    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    for path, rs in ((a.out, rows), (a.out.replace(".csv", "_delta.csv"), deltas)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        log(f"-> {path}")
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
