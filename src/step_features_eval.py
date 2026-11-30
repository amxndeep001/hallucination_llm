"""Two new per-step signals aimed at "invisible" first wrong steps: embedding step support and token log-probs.

Variants fixed in advance; all are reported:
  (e) (b) + EMB   (f) (b) + LP   (g) (b) + EMB + LP      and the same on the base (b) + PRM: (e') (f') (g')
  EMB = emb_max, emb_top3, emb_delta                   (src/step_embed_support.py)
  LP  = lp_mean, lp_min, lp_num_mean, lp_delta         (src/step_token_logprob.py)
Evaluation exactly as results/step_localisation_seeds.csv: 5-fold CV over the 777 erroneous solutions (stratified by
split), fixed StandardScaler + LogisticRegression(C=1), first-error rule, fold seeds 0..9. Paired differences against
(b) and against (b) + PRM per seed, with a paired bootstrap 95% CI (2000 resamples, seed 0; the same resamples for every
fold seed) and the number of seeds whose CI lies above zero; exact match for invisible vs visible true first wrong
steps (error_analysis.step_signals). Solution level: ALL + the solution mean of emb_max and of lp_mean (one at a time),
the same CV and bootstrap as evaluate_with_b.py, paired vs ALL. Leave-one-split-out transfer for the best new variant
(highest pooled mean exact match over the seeds), as transfer_loso.py.

Usage:
  python src/step_features_eval.py [--out-prefix results/step_features]
"""
import argparse, csv, json, os, warnings
import numpy as np
from error_analysis import step_signals
from evaluate_all import SPLITS, check_no_leakage, cv_rows, load as load_split, overview, y_of
from prm_feature_eval import PRM, prm_step_features
from stage7_evaluate import ALL, MODELS, boot_idx, evaluate_set, matrix, paired_delta
from step_localisation_seeds import cv_first_rule
from transfer_loso import fit_steps, loso_folds, predict_steps
import step_localisation_learned as sl

P = "data/processed"
EMB = ["emb_max", "emb_top3", "emb_delta"]
LP = ["lp_mean", "lp_min", "lp_num_mean", "lp_delta"]
BASE = sl.VARIANTS["(b) position + Stage 3 + SymPy + type"]
VARIANTS = {"(b)": BASE, "(e) (b) + EMB": BASE + EMB, "(f) (b) + LP": BASE + LP, "(g) (b) + EMB + LP": BASE + EMB + LP,
            "(b) + PRM": BASE + PRM, "(e') (b) + PRM + EMB": BASE + PRM + EMB, "(f') (b) + PRM + LP": BASE + PRM + LP,
            "(g') (b) + PRM + EMB + LP": BASE + PRM + EMB + LP}
NEW = [k for k in VARIANTS if k not in ("(b)", "(b) + PRM")]
SEEDS = list(range(10))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f) if r}


def step_rows(n_steps, emb, lp, prm):
    """New per-step feature dicts for one solution (no label). Each list must have one value per step."""
    for name, rec, keys in (("emb", emb, EMB), ("lp", lp, LP)):
        for k in keys:
            assert len(rec[k]) == n_steps, (name, k)
    assert len(prm) == n_steps
    pf = prm_step_features(prm)
    return [{**{k: emb[k][j] for k in EMB}, **{k: lp[k][j] for k in LP}, **pf[j]} for j in range(n_steps)]


def hits(ss, pred):
    lab = np.array([s["label"] for s in ss])
    p = np.array([pred[s["id"]] for s in ss])
    return (p == lab).astype(float), (np.abs(p - lab) <= 1).astype(float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-prefix", default="results/step_features")
    ap.add_argument("--log", default="results/logs/step_features.txt")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    emb = read_jsonl(f"{P}/step_embed_support.jsonl")
    lp = read_jsonl(f"{P}/step_token_logprob.jsonl")
    prm = {i: r["step_scores"] for i, r in read_jsonl(f"{P}/prm_skywork_steps.jsonl").items()}
    sols, _ = sl.load()
    for s in sols:
        for row, extra in zip(s["rows"], step_rows(len(s["rows"]), emb[s["id"]], lp[s["id"]], prm[s["id"]])):
            row.update(extra)
    s4 = {r["id"]: r for sp in SPLITS for r in map(json.loads, open(f"{P}/s4_{sp}.jsonl", encoding="utf-8"))}
    vis = {s["id"]: any(step_signals(s["s3_steps"][s["label"]], s4[s["id"]]["sympy"]["steps"][s["label"]])) for s in sols}
    pred = {v: {sd: cv_first_rule(sols, f, sd) for sd in SEEDS} for v, f in VARIANTS.items()}

    lines, rows, deltas = [], [], []
    log = lambda x="": (print(x, flush=True), lines.append(x))
    log("===== New step signals: embedding step support (bge-small, rev 5c38ec7c40) and token log-probs "
        "(Qwen2.5-Math-1.5B-Instruct, rev aafeb0fc6f); 5-fold CV, first-error rule, fold seeds 0-9")
    ref = {(r["group"], r["metric"]): r for r in csv.DictReader(open("results/step_localisation_seeds.csv", encoding="utf-8"))}
    groups = [(sp, [s for s in sols if s["split"] == sp]) for sp in SPLITS] + [("pooled", sols)]
    for g, ss in groups:
        for m, j in (("exact", 0), ("within_one", 1)):
            v = np.mean([100 * hits(ss, pred["(b)"][sd])[j].mean() for sd in SEEDS])
            assert round(v, 1) == float(ref[(g, m)]["b_mean"]), (g, m, v)
    log("(b) reproduces results/step_localisation_seeds.csv")

    log("\n## Localisation, exact / within one %, mean over 10 fold seeds [exact min, max]\n")
    log("| variant | " + " | ".join(g for g, _ in groups) + " |")
    log("|---|" + "---|" * len(groups))
    for v in VARIANTS:
        cells = []
        for g, ss in groups:
            ex = np.array([100 * hits(ss, pred[v][sd])[0].mean() for sd in SEEDS])
            wi = np.array([100 * hits(ss, pred[v][sd])[1].mean() for sd in SEEDS])
            cells.append(f"{ex.mean():.1f} [{ex.min():.1f}, {ex.max():.1f}] / {wi.mean():.1f}")
            rows.append({"section": "localisation", "variant": v, "group": g, "n": len(ss), "exact_mean": round(ex.mean(), 1),
                         "exact_min": round(ex.min(), 1), "exact_max": round(ex.max(), 1), "within_one_mean": round(wi.mean(), 1)})
        log(f"| {v} | " + " | ".join(cells) + " |")

    log("\n## Paired differences, exact / within one, percentage points: mean over seeds; seeds with CI > 0 (and < 0)\n")
    log("| variant | vs | " + " | ".join(g for g, _ in groups) + " |")
    log("|---|---|" + "---|" * len(groups))
    for v in NEW:
        bases = ["(b)", "(b) + PRM"] if "PRM" in v else ["(b)"]
        if "PRM" not in v:
            bases.append("(b) + PRM")
        for base in bases:
            cells = []
            for g, ss in groups:
                n = len(ss)
                rng = np.random.default_rng(0)
                boots = [rng.integers(0, n, n) for _ in range(2000)]
                parts = []
                for m, j in (("exact", 0), ("within_one", 1)):
                    d, up, dn = [], 0, 0
                    for sd in SEEDS:
                        hv, hb = hits(ss, pred[v][sd])[j], hits(ss, pred[base][sd])[j]
                        bd = [hv[i].mean() - hb[i].mean() for i in boots]
                        lo, hi = np.percentile(bd, 2.5), np.percentile(bd, 97.5)
                        d.append(100 * (hv.mean() - hb.mean()))
                        up += lo > 0
                        dn += hi < 0
                    d = np.array(d)
                    deltas.append({"section": "localisation", "variant": v, "vs": base, "group": g, "metric": m,
                                   "delta_mean": round(d.mean(), 1), "delta_min": round(d.min(), 1), "delta_max": round(d.max(), 1),
                                   "seeds_ci_above_0": up, "seeds_ci_below_0": dn, "ci_low": "", "ci_high": ""})
                    parts.append(f"{d.mean():+.1f} ({up}" + (f", -{dn}" if dn else "") + ")")
                cells.append(" / ".join(parts))
            log(f"| {v} | {base} | " + " | ".join(cells) + " |")

    log("\n## Exact match by visibility of the true first wrong step (pooled, mean over seeds); "
        "paired vs the variant's base, seeds with CI > 0\n")
    log("| variant | invisible (223) | visible (554) | invisible minus base | visible minus base |")
    log("|---|---|---|---|---|")
    inv = [s for s in sols if not vis[s["id"]]]
    vsb = [s for s in sols if vis[s["id"]]]
    for v in VARIANTS:
        base = "(b) + PRM" if "PRM" in v and v != "(b) + PRM" else "(b)"
        cell = []
        for ss in (inv, vsb):
            cell.append(np.mean([100 * hits(ss, pred[v][sd])[0].mean() for sd in SEEDS]))
        dcells = []
        for name, ss in (("invisible", inv), ("visible", vsb)):
            if v in ("(b)",):
                dcells.append("")
                continue
            n = len(ss)
            rng = np.random.default_rng(0)
            boots = [rng.integers(0, n, n) for _ in range(2000)]
            d, up, dn = [], 0, 0
            for sd in SEEDS:
                hv, hb = hits(ss, pred[v][sd])[0], hits(ss, pred[base][sd])[0]
                bd = [hv[i].mean() - hb[i].mean() for i in boots]
                d.append(100 * (hv.mean() - hb.mean()))
                up += np.percentile(bd, 2.5) > 0
                dn += np.percentile(bd, 97.5) < 0
            d = np.mean(d)
            dcells.append(f"{d:+.1f} vs {base} ({up}/10 > 0" + (f", {dn}/10 < 0" if dn else "") + ")")
            deltas.append({"section": f"exact, {name} true step", "variant": v, "vs": base, "group": "pooled", "metric": "exact",
                           "delta_mean": round(d, 1), "delta_min": "", "delta_max": "", "seeds_ci_above_0": up,
                           "seeds_ci_below_0": dn, "ci_low": "", "ci_high": ""})
        for name, val, n in (("invisible", cell[0], len(inv)), ("visible", cell[1], len(vsb))):
            rows.append({"section": f"exact, {name} true step", "variant": v, "group": "pooled", "n": n,
                         "exact_mean": round(val, 1), "exact_min": "", "exact_max": "", "within_one_mean": ""})
        log(f"| {v} | {cell[0]:.1f} | {cell[1]:.1f} | {dcells[0]} | {dcells[1]} |")

    # solution level
    sets = [("ALL (Stage 4 + 7)", ALL), ("ALL + EMB mean", ALL + ["emb_mean"]), ("ALL + LP mean", ALL + ["lp_mean_sol"])]
    check_no_leakage(sets)
    data = {sp: load_split(sp, "") for sp in SPLITS}
    for d in data.values():
        for r in d["recs"]:
            r["emb_mean"] = float(np.mean(emb[r["id"]]["emb_max"]))
            r["lp_mean_sol"] = float(np.mean(lp[r["id"]]["lp_mean"]))
    sg = [(sp, d["recs"]) for sp, d in data.items()]
    sg.append(("pooled (" + " + ".join(data) + ")", [r for d in data.values() for r in d["recs"]]))
    ov = {nm: overview(nm, rs) for nm, rs in sg}
    subsets = [(nm, "all", rs) for nm, rs in sg] + [(nm, "hard", [r for r in rs if r["final_answer_correct"] is True])
                                                    for nm, rs in sg if ov[nm]["hard_reliable"]]
    log("\n## Solution level: AUROC, logistic regression; ALL + the solution mean of a new signal minus ALL, paired [95% CI]\n")
    log("| group | subset | ALL | ALL + EMB mean | diff | ALL + LP mean | diff |")
    log("|---|---|---|---|---|---|---|")
    srows = []
    for nm, sub, rs in subsets:
        srows += [{"subset": sub, **r} for r in cv_rows(nm, rs, "process_error", sets)]
        y = y_of(rs, "process_error")
        boots = boot_idx(y)
        cells = []
        for m in MODELS:
            pa = evaluate_set(matrix(rs, ALL), y, m, boots)["p"]
            for fs, feats in sets[1:]:
                pn = evaluate_set(matrix(rs, feats), y, m, boots)["p"]
                d, lo, hi = paired_delta(y, pn, pa, boots)
                deltas.append({"section": "solution AUROC", "variant": fs, "vs": "ALL (Stage 4 + 7)", "group": nm, "metric": f"{sub} {m}",
                               "delta_mean": round(d, 3), "delta_min": "", "delta_max": "", "seeds_ci_above_0": "",
                               "seeds_ci_below_0": "", "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
                if m == "LR":
                    from sklearn.metrics import roc_auc_score
                    cells.append((roc_auc_score(y, pn), d, lo, hi))
        auc_all = next(r["auroc"] for r in srows if r["group"] == nm and r["subset"] == sub
                       and r["feature_set"] == "ALL (Stage 4 + 7)" and r["model"] == "LR")
        log(f"| {nm} | {sub} | {auc_all:.3f} | " + " | ".join(
            f"{c[0]:.3f} | {c[1]:+.3f} [{c[2]:+.3f}, {c[3]:+.3f}]{' *' if c[2] > 0 or c[3] < 0 else ''}" for c in cells) + " |")
    pooled_all = next(r for r in srows if r["subset"] == "all" and r["group"].startswith("pooled") and r["feature_set"] == "ALL (Stage 4 + 7)"
                      and r["model"] == "LR")
    assert (pooled_all["auroc"], pooled_all["ci_low"], pooled_all["ci_high"]) == (0.897, 0.877, 0.914)

    # leave-one-split-out for the best new variant
    best = max(NEW, key=lambda v: np.mean([hits(sols, pred[v][sd])[0].mean() for sd in SEEDS]))
    base = "(b) + PRM" if "PRM" in best else "(b)"
    log(f"\n## Leave-one-split-out transfer of the best new variant ({best}, highest pooled mean exact) vs its base ({base})\n")
    log("| held-out | n | best: exact / within one | base: exact / within one | best - base exact [95% CI] |")
    log("|---|---|---|---|---|")
    tp = {best: {}, base: {}}
    folds = list(loso_folds([s["split"] for s in sols]))
    for s, tr, te in folds:
        for v in (best, base):
            clf = fit_steps(sols, tr, VARIANTS[v])
            for i in te:
                tp[v][sols[i]["id"]] = predict_steps(clf, sols[i], VARIANTS[v])
    for g, ss in [(s, [sols[i] for i in te]) for s, _, te in folds] + [("pooled", sols)]:
        n = len(ss)
        rng = np.random.default_rng(0)
        boots = [rng.integers(0, n, n) for _ in range(2000)]
        hb, hs = hits(ss, tp[best]), hits(ss, tp[base])
        bd = [hb[0][i].mean() - hs[0][i].mean() for i in boots]
        d, lo, hi = 100 * (hb[0].mean() - hs[0].mean()), 100 * np.percentile(bd, 2.5), 100 * np.percentile(bd, 97.5)
        log(f"| {g} | {n} | {100 * hb[0].mean():.1f} / {100 * hb[1].mean():.1f} | {100 * hs[0].mean():.1f} / {100 * hs[1].mean():.1f} | "
            f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]{' *' if lo > 0 or hi < 0 else ''} |")
        rows.append({"section": "transfer (leave one split out)", "variant": best, "group": g, "n": n,
                     "exact_mean": round(100 * hb[0].mean(), 1), "exact_min": "", "exact_max": "",
                     "within_one_mean": round(100 * hb[1].mean(), 1)})
        deltas.append({"section": "transfer (leave one split out)", "variant": best, "vs": base, "group": g, "metric": "exact",
                       "delta_mean": round(d, 1), "delta_min": "", "delta_max": "", "seeds_ci_above_0": "",
                       "seeds_ci_below_0": "", "ci_low": round(lo, 1), "ci_high": round(hi, 1)})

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
