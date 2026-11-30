"""Does the Skywork-o1-Open-PRM-Qwen-2.5-1.5B step verifier add a signal our features cannot see?

Input: data/processed/prm_skywork_steps.jsonl (src/prm_step_scores.py; one score per pipeline step, read only from the
problem and step texts). Per-step PRM features (no label):
  prm_score  the PRM step score (sigmoid of the value head at the step's separator token)
  prm_drop   previous step's score minus this step's; for step 0 the previous score is taken as 1.0
Localisation, erroneous sampled solutions (777):
  (a) PRM alone  largest drop: the step with the largest prm_drop (ties -> earliest)
                 first below threshold: the first step with prm_score < t, t chosen on the GSM8K erroneous solutions
                 (maximising exact match; no step below t -> no prediction = miss), applied to every split
  (b) variant (b) of step_localisation_learned.py, and (b) + prm_score + prm_drop; the same fixed LR, 5-fold CV over
      solutions stratified by split, first-error rule, fold seeds 0..9 (step_localisation_seeds.cv_first_rule)
  Paired differences ((b)+PRM minus (b)) per fold seed with a paired bootstrap 95% CI (2000 resamples, seed 0, the same
  resamples for every fold seed); exact match for invisible vs visible true first wrong steps (error_analysis.py).
Solution level: mean PRM score over the solution's steps as one extra feature, ALL vs ALL + PRM and PRM alone, the
same models, folds, seed and bootstrap as evaluate_with_b.py, paired bootstrap of ALL + PRM minus ALL.

Usage:
  python src/prm_feature_eval.py [--prm data/processed/prm_skywork_steps.jsonl] [--out-prefix results/prm_feature]
"""
import argparse, copy, csv, json, os, warnings
import numpy as np
from error_analysis import step_signals
from evaluate_all import SPLITS, check_no_leakage, cv_rows, load as load_split, overview, y_of
from stage4_precision import wilson
from stage7_evaluate import ALL, MODELS, boot_idx, evaluate_set, matrix, paired_delta
from step_localisation_seeds import cv_first_rule
import step_localisation_learned as sl

P = "data/processed"
VARIANT = "(b) position + Stage 3 + SymPy + type"
PRM = ["prm_score", "prm_drop"]
SEEDS = list(range(10))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def prm_step_features(scores):
    """[{prm_score, prm_drop}] for one solution's step scores. No label."""
    out, prev = [], 1.0
    for s in scores:
        out.append({"prm_score": s, "prm_drop": prev - s})
        prev = s
    return out


def first_below(scores, t):
    return next((k for k, s in enumerate(scores) if s < t), None)


def largest_drop(scores):
    return int(np.argmax([f["prm_drop"] for f in prm_step_features(scores)]))


def hits(sols, pred):
    lab = np.array([s["label"] for s in sols])
    p = np.array([-10 if pred[s["id"]] is None else pred[s["id"]] for s in sols])
    return (p == lab).astype(float), (np.abs(p - lab) <= 1).astype(float)


def gsm8k_threshold(sols, prm):
    """t maximising exact match of 'first step below t' on the GSM8K erroneous solutions only (ties -> lowest t)."""
    g = [s for s in sols if s["split"] == "gsm8k"]
    cands = sorted({x for s in g for x in prm[s["id"]]} | {1.01})
    best = None
    for t in cands:
        ex = hits(g, {s["id"]: first_below(prm[s["id"]], t) for s in g})[0].mean()
        if best is None or ex > best[1] + 1e-12:
            best = (t, ex)
    return best[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prm", default=f"{P}/prm_skywork_steps.jsonl")
    ap.add_argument("--out-prefix", default="results/prm_feature")
    ap.add_argument("--log", default="results/logs/prm_feature.txt")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    prm = {r["id"]: r["step_scores"] for r in read_jsonl(a.prm)}
    sols, _ = sl.load()
    missing = [s["id"] for s in sols if s["id"] not in prm]
    if missing:
        raise SystemExit(f"ERROR: {len(missing)} erroneous solutions have no PRM scores, e.g. {missing[:3]}")
    for s in sols:
        assert len(prm[s["id"]]) == len(s["rows"]), s["id"]
    sols_prm = copy.deepcopy(sols)
    for s in sols_prm:
        for row, f in zip(s["rows"], prm_step_features(prm[s["id"]])):
            row.update(f)
    s4 = {r["id"]: r for sp in SPLITS for r in read_jsonl(f"{P}/s4_{sp}.jsonl")}
    vis = {s["id"]: any(step_signals(s["s3_steps"][s["label"]], s4[s["id"]]["sympy"]["steps"][s["label"]])) for s in sols}

    feats_b = sl.VARIANTS[VARIANT]
    t = gsm8k_threshold(sols, prm)
    single = {"PRM alone: largest drop": {s["id"]: largest_drop(prm[s["id"]]) for s in sols},
              f"PRM alone: first step below t = {t:.4f} (GSM8K)": {s["id"]: first_below(prm[s["id"]], t) for s in sols}}
    by_seed = {"(b)": {sd: cv_first_rule(sols, feats_b, sd) for sd in SEEDS},
               "(b) + PRM": {sd: cv_first_rule(sols_prm, feats_b + PRM, sd) for sd in SEEDS}}
    ref = {(r["group"], r["metric"]): r for r in csv.DictReader(open("results/step_localisation_seeds.csv", encoding="utf-8"))}

    lines, rows, deltas = [], [], []
    log = lambda x="": (print(x, flush=True), lines.append(x))
    log("===== Skywork-o1-Open-PRM-Qwen-2.5-1.5B as a step signal (revision 98d6960, fp32, CPU; our step boundaries)")
    log(f"step-level: {len(sols)} erroneous solutions; (b) and (b) + PRM over fold seeds {SEEDS}, first-error rule")
    groups = [(sp, [s for s in sols if s["split"] == sp]) for sp in SPLITS] + [("pooled", sols)]
    for g, ss in groups:
        for m, j in (("exact", 0), ("within_one", 1)):
            v = np.mean([100 * hits(ss, by_seed["(b)"][sd])[j].mean() for sd in SEEDS])
            if round(v, 1) != float(ref[(g, m)]["b_mean"]):
                raise SystemExit(f"ERROR: (b) {g} {m} mean {v:.1f} != results/step_localisation_seeds.csv")
    log("(b) reproduces results/step_localisation_seeds.csv (mean over seeds, every split and metric)")

    log("\n## Localisation: exact / within one, % (learned rows: mean over 10 fold seeds [min, max])\n")
    log("| method | " + " | ".join(g for g, _ in groups) + " |")
    log("|---|" + "---|" * len(groups))
    for name, pr in single.items():
        cells = []
        for g, ss in groups:
            ex, wi = hits(ss, pr)
            cells.append(f"{100 * ex.mean():.1f} / {100 * wi.mean():.1f}")
            rows.append({"section": "localisation", "method": name, "group": g, "n": len(ss),
                         "exact_mean": round(100 * ex.mean(), 1), "exact_min": "", "exact_max": "",
                         "within_one_mean": round(100 * wi.mean(), 1), "within_one_min": "", "within_one_max": ""})
        log(f"| {name} | " + " | ".join(cells) + " |")
    for name, pr in by_seed.items():
        cells = []
        for g, ss in groups:
            ex = np.array([100 * hits(ss, pr[sd])[0].mean() for sd in SEEDS])
            wi = np.array([100 * hits(ss, pr[sd])[1].mean() for sd in SEEDS])
            cells.append(f"{ex.mean():.1f} [{ex.min():.1f}, {ex.max():.1f}] / {wi.mean():.1f}")
            rows.append({"section": "localisation", "method": name, "group": g, "n": len(ss),
                         "exact_mean": round(ex.mean(), 1), "exact_min": round(ex.min(), 1), "exact_max": round(ex.max(), 1),
                         "within_one_mean": round(wi.mean(), 1), "within_one_min": round(wi.min(), 1),
                         "within_one_max": round(wi.max(), 1)})
        log(f"| {name} | " + " | ".join(cells) + " |")

    log("\n## Paired difference (b) + PRM minus (b), percentage points: mean over seeds [min, max]; "
        "seeds whose paired bootstrap CI is above / below zero; seed 0 CI\n")
    log("| group | metric | mean [min, max] | CI > 0 | CI < 0 | seed 0 [95% CI] |")
    log("|---|---|---|---|---|---|")
    for g, ss in groups:
        n = len(ss)
        rng = np.random.default_rng(0)
        boots = [rng.integers(0, n, n) for _ in range(2000)]
        for m, j in (("exact", 0), ("within_one", 1)):
            d, up, down, s0 = [], 0, 0, None
            for sd in SEEDS:
                hb, hp = hits(ss, by_seed["(b)"][sd])[j], hits(ss, by_seed["(b) + PRM"][sd])[j]
                bd = [hp[i].mean() - hb[i].mean() for i in boots]
                lo, hi = 100 * np.percentile(bd, 2.5), 100 * np.percentile(bd, 97.5)
                d.append(100 * (hp.mean() - hb.mean()))
                up += lo > 0
                down += hi < 0
                if sd == 0:
                    s0 = (d[-1], lo, hi)
            d = np.array(d)
            log(f"| {g} | {m} | {d.mean():+.1f} [{d.min():+.1f}, {d.max():+.1f}] | {up}/10 | {down}/10 | "
                f"{s0[0]:+.1f} [{s0[1]:+.1f}, {s0[2]:+.1f}] |")
            deltas.append({"section": "localisation (b)+PRM minus (b)", "group": g, "metric": m, "model": "",
                           "delta_mean": round(d.mean(), 1), "delta_min": round(d.min(), 1), "delta_max": round(d.max(), 1),
                           "seeds_ci_above_0": up, "seeds_ci_below_0": down, "seed0_delta": round(s0[0], 1),
                           "seed0_ci_low": round(s0[1], 1), "seed0_ci_high": round(s0[2], 1)})

    log("\n## Exact match by visibility of the true first wrong step (pooled; learned rows mean over seeds)\n")
    log("| method | invisible (n) | visible (n) |")
    log("|---|---|---|")
    inv = [s for s in sols if not vis[s["id"]]]
    vsb = [s for s in sols if vis[s["id"]]]
    for name, pr in list(single.items()) + [(k, None) for k in by_seed]:
        if pr is None:
            ei = np.mean([100 * hits(inv, by_seed[name][sd])[0].mean() for sd in SEEDS])
            ev = np.mean([100 * hits(vsb, by_seed[name][sd])[0].mean() for sd in SEEDS])
        else:
            ei, ev = 100 * hits(inv, pr)[0].mean(), 100 * hits(vsb, pr)[0].mean()
        log(f"| {name} | {ei:.1f} ({len(inv)}) | {ev:.1f} ({len(vsb)}) |")
        for sub, v, nn in (("invisible", ei, len(inv)), ("visible", ev, len(vsb))):
            rows.append({"section": f"exact by visibility: {sub}", "method": name, "group": "pooled", "n": nn,
                         "exact_mean": round(v, 1), "exact_min": "", "exact_max": "", "within_one_mean": "",
                         "within_one_min": "", "within_one_max": ""})
    for sub, ss in (("invisible", inv), ("visible", vsb)):
        n = len(ss)
        rng = np.random.default_rng(0)
        boots = [rng.integers(0, n, n) for _ in range(2000)]
        hb, hp = hits(ss, by_seed["(b)"][0])[0], hits(ss, by_seed["(b) + PRM"][0])[0]
        bd = [hp[i].mean() - hb[i].mean() for i in boots]
        d0, lo, hi = 100 * (hp.mean() - hb.mean()), 100 * np.percentile(bd, 2.5), 100 * np.percentile(bd, 97.5)
        log(f"  {sub}: (b) + PRM minus (b), exact, seed 0: {d0:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        deltas.append({"section": f"exact by visibility: {sub}, (b)+PRM minus (b)", "group": "pooled", "metric": "exact",
                       "model": "", "delta_mean": "", "delta_min": "", "delta_max": "", "seeds_ci_above_0": "",
                       "seeds_ci_below_0": "", "seed0_delta": round(d0, 1), "seed0_ci_low": round(lo, 1),
                       "seed0_ci_high": round(hi, 1)})

    # solution level
    sets = [("PRM mean only", ["prm_mean"]), ("ALL (Stage 4 + 7)", ALL), ("ALL + PRM mean", ALL + ["prm_mean"])]
    check_no_leakage(sets)
    data = {sp: load_split(sp, "") for sp in SPLITS}
    for sp, d in data.items():
        for r in d["recs"]:
            if r["id"] not in prm:
                raise SystemExit(f"ERROR: no PRM scores for {r['id']}")
            r["prm_mean"] = float(np.mean(prm[r["id"]]))
    sgroups = [(sp, d["recs"]) for sp, d in data.items()]
    sgroups.append(("pooled (" + " + ".join(data) + ")", [r for d in data.values() for r in d["recs"]]))
    ov = {nm: overview(nm, rs) for nm, rs in sgroups}
    subsets = [(nm, "all", rs) for nm, rs in sgroups]
    subsets += [(nm, "hard", [r for r in rs if r["final_answer_correct"] is True]) for nm, rs in sgroups if ov[nm]["hard_reliable"]]
    srows = []
    for nm, sub, rs in subsets:
        srows += [{"subset": sub, **r} for r in cv_rows(nm, rs, "process_error", sets)]
    pooled_all = next(r for r in srows if r["subset"] == "all" and r["group"].startswith("pooled")
                      and r["feature_set"] == "ALL (Stage 4 + 7)" and r["model"] == "LR")
    if (pooled_all["auroc"], pooled_all["ci_low"], pooled_all["ci_high"]) != (0.897, 0.877, 0.914):
        raise SystemExit("ERROR: ALL pooled does not reproduce 0.897 [0.877, 0.914]")
    log("\n## Solution level: process-error AUROC [95% CI], logistic regression (RF in the CSV)\n")
    log("| group | subset | PRM mean only | ALL | ALL + PRM mean | ALL + PRM minus ALL, paired [95% CI] |")
    log("|---|---|---|---|---|---|")
    by = {(r["group"], r["subset"], r["feature_set"], r["model"]): r for r in srows}
    for nm, sub, rs in subsets:
        y = y_of(rs, "process_error")
        boots = boot_idx(y)
        for m in MODELS:
            pa = evaluate_set(matrix(rs, ALL), y, m, boots)["p"]
            pp = evaluate_set(matrix(rs, ALL + ["prm_mean"]), y, m, boots)["p"]
            d, lo, hi = paired_delta(y, pp, pa, boots)
            deltas.append({"section": "solution AUROC: ALL + PRM mean minus ALL", "group": nm, "metric": sub, "model": m,
                           "delta_mean": round(d, 3), "delta_min": "", "delta_max": "", "seeds_ci_above_0": "",
                           "seeds_ci_below_0": "", "seed0_delta": "", "seed0_ci_low": round(lo, 3), "seed0_ci_high": round(hi, 3)})
            if m == "LR":
                c = [by[(nm, sub, fs, "LR")] for fs, _ in sets]
                log(f"| {nm} | {sub} | " + " | ".join(f"{x['auroc']:.3f} [{x['ci_low']:.3f}, {x['ci_high']:.3f}]" for x in c)
                    + f" | {d:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''} |")

    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    for path, rs in ((f"{a.out_prefix}_localisation.csv", rows), (f"{a.out_prefix}_auroc.csv", srows),
                     (f"{a.out_prefix}_delta.csv", deltas)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        log(f"-> {path}")
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
