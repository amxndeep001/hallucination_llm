"""Nested selection: how much of the best variant's score is optimism from choosing the best of several on the same data.

Step model (777 erroneous solutions). Candidates, in this fixed order (ties go to the earlier one):
  (b), (e), (f), (g), (b) + PRM, (e'), (f'), (g')          (step_features_eval.VARIANTS)
Outer loop: StratifiedKFold(5, shuffle, random_state = s) by solution (each solution is its own problem id), stratified
by split, fold seeds s = 0..9: exactly the folds of step_localisation_seeds.cv_first_rule, so the fixed variants
reproduce the committed numbers. For each outer fold: an inner StratifiedKFold(5, shuffle, random_state = s) over the
outer TRAINING solutions only scores every candidate by exact match (first-error rule); the best is fitted on the whole
outer training set and predicts the outer test fold. Same fixed StandardScaler + LogisticRegression(C=1), no tuning.
Reported: nested-selected vs fixed (f'), (b) + PRM, (b); how often each candidate is chosen; selection optimism =
fixed (f') minus nested-selected (mean and range over seeds); nested minus fixed (b) + PRM with a paired bootstrap per
seed (2000 resamples, seed 0).
Error score (1,300 problems). Candidates ALL, ALL + PRM mean, ALL + PRM mean + LP mean (final_protocol.SCORES). Outer:
RepeatedStratifiedKFold(5, 10, random_state = 0), the folds behind every committed AUROC; inner StratifiedKFold(5, shuffle,
random_state = repeat) on the outer training problems, choosing by inner out-of-fold AUROC; the chosen score is fitted on
the outer training set; out-of-fold predictions are averaged over the 10 repeats. Compared with fixed ALL + PRM mean
(the committed 0.916) pooled and per split (AUROC of the pooled predictions on each split), paired bootstrap.
Labels are targets only (tests/test_nested_selection.py).

Usage:
  python src/nested_selection.py [--out results/nested_selection.csv] [--log results/logs/nested_selection.txt]
"""
import argparse, csv, json, os, warnings
from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from evaluate_all import SPLITS, load as load_split
from prm_feature_eval import prm_step_features
from stage7_evaluate import MODELS, N_REPEATS, N_SPLITS, SEED, boot_idx, evaluate_set, matrix, paired_delta
from step_features_eval import EMB, LP, VARIANTS
from step_localisation_seeds import cv_first_rule
from transfer_loso import fit_steps, predict_steps
import final_protocol as fp
import step_localisation_learned as sl

P = "data/processed"
SEEDS = list(range(10))
STEP_CANDIDATES = list(VARIANTS)                         # (b), (e), (f), (g), (b) + PRM, (e'), (f'), (g')
SCORE_CANDIDATES = list(fp.SCORES)                       # ALL, ALL + PRM mean, ALL + PRM mean + LP mean
FIXED_STEP = ["(f') (b) + PRM + LP", "(b) + PRM", "(b)"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f) if r}


# ------------------------------------------------------------------ step model
def inner_select(sols, train_idx, seed, variants=VARIANTS, fit=fit_steps, predict=predict_steps, audit=None):
    """Best candidate by exact match of an inner 5-fold CV over the given (outer training) solutions only."""
    train_idx = np.asarray(train_idx)
    strata = [sols[i]["split"] for i in train_idx]
    inner = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(train_idx)), strata))
    scores = {}
    for name, feats in variants.items():
        hits = 0
        for tr, te in inner:
            tr_i, te_i = train_idx[tr], train_idx[te]
            if audit:
                audit(set(tr_i) | set(te_i))
            clf = fit(sols, tr_i, feats)
            hits += sum(predict(clf, sols[i], feats) == sols[i]["label"] for i in te_i)
        scores[name] = hits / len(train_idx)
    best = max(variants, key=lambda v: (scores[v], -list(variants).index(v)))
    return best, scores


def nested_steps(sols, seed, variants=VARIANTS, fit=fit_steps, predict=predict_steps, audit=None):
    """-> ({id: predicted step}, [chosen variant per outer fold]). audit(outer_test, used) is called on every use."""
    strata = np.array([s["split"] for s in sols])
    pred, chosen = {}, []
    for tr, te in StratifiedKFold(n_splits=sl.N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(sols)), strata):
        hook = (lambda used, te=frozenset(te): audit(te, used)) if audit else None
        best, _ = inner_select(sols, tr, seed, variants, fit, predict, hook)
        chosen.append(best)
        if hook:
            hook(set(tr))
        clf = fit(sols, tr, variants[best])
        for i in te:
            pred[sols[i]["id"]] = predict(clf, sols[i], variants[best])
    return pred, chosen


# ------------------------------------------------------------------ error score
def nested_score(X, y, audit=None):
    """X: {candidate: feature matrix}. -> averaged out-of-fold probabilities and the chosen candidate per outer fold."""
    model = MODELS["LR"]
    p = np.zeros((N_REPEATS, len(y)))
    chosen = []
    outer = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(X[SCORE_CANDIDATES[0]], y))
    for k, (tr, te) in enumerate(outer):
        r = k // N_SPLITS
        inner = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=r).split(np.zeros(len(tr)), y[tr]))
        best, best_auc = None, -1.0
        for c in SCORE_CANDIDATES:
            oof = np.zeros(len(tr))
            for itr, ite in inner:
                if audit:
                    audit(frozenset(te), set(tr[itr]) | set(tr[ite]))
                oof[ite] = model().fit(X[c][tr[itr]], y[tr[itr]]).predict_proba(X[c][tr[ite]])[:, 1]
            auc = roc_auc_score(y[tr], oof)
            if auc > best_auc + 1e-12:
                best, best_auc = c, auc
        chosen.append(best)
        if audit:
            audit(frozenset(te), set(tr))
        p[r, te] = model().fit(X[best][tr], y[tr]).predict_proba(X[best][te])[:, 1]
    return p.mean(0), chosen


def hits(ss, pred):
    lab = np.array([s["label"] for s in ss])
    q = np.array([pred[s["id"]] for s in ss])
    return (q == lab).astype(float), (np.abs(q - lab) <= 1).astype(float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/nested_selection.csv")
    ap.add_argument("--log", default="results/logs/nested_selection.txt")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    prm = {i: r["step_scores"] for i, r in read_jsonl(f"{P}/prm_skywork_steps.jsonl").items()}
    lp = read_jsonl(f"{P}/step_token_logprob.jsonl")
    emb = read_jsonl(f"{P}/step_embed_support.jsonl")
    sols, _ = sl.load()
    for s in sols:
        pf = prm_step_features(prm[s["id"]])
        for j, row in enumerate(s["rows"]):
            row.update({**pf[j], **{k: lp[s["id"]][k][j] for k in LP}, **{k: emb[s["id"]][k][j] for k in EMB}})
    lines, rows = [], []
    log = lambda x="": (print(x, flush=True), lines.append(x))
    log("===== Nested selection: optimism from choosing the best of the candidates on the same data")

    nested, choices, fixed = {}, Counter(), {v: {} for v in FIXED_STEP}
    for sd in SEEDS:
        nested[sd], ch = nested_steps(sols, sd)
        choices.update(ch)
        for v in FIXED_STEP:
            fixed[v][sd] = cv_first_rule(sols, VARIANTS[v], sd)
    ref = {(r["variant"], r["group"]): r for r in csv.DictReader(open("results/step_features_localisation.csv", encoding="utf-8"))
           if r["section"] == "localisation"}
    groups = [(sp, [s for s in sols if s["split"] == sp]) for sp in SPLITS] + [("pooled", sols)]
    for v in FIXED_STEP:
        for g, ss in groups:
            m = np.mean([100 * hits(ss, fixed[v][sd])[0].mean() for sd in SEEDS])
            assert round(m, 1) == float(ref[(v, g)]["exact_mean"]), (v, g, m)
    log("fixed variants reproduce results/step_features_localisation.csv (same outer folds)")

    log("\n## Step model: exact / within one %, mean over fold seeds 0-9 [exact min, max]\n")
    log("| system | " + " | ".join(g for g, _ in groups) + " |")
    log("|---|" + "---|" * len(groups))
    systems = [("nested-selected", nested)] + [(f"fixed {v}", fixed[v]) for v in FIXED_STEP]
    for name, pr in systems:
        cells = []
        for g, ss in groups:
            ex = np.array([100 * hits(ss, pr[sd])[0].mean() for sd in SEEDS])
            wi = np.array([100 * hits(ss, pr[sd])[1].mean() for sd in SEEDS])
            cells.append(f"{ex.mean():.1f} [{ex.min():.1f}, {ex.max():.1f}] / {wi.mean():.1f}")
            rows.append({"section": "step", "system": name, "group": g, "metric": "exact", "value": round(ex.mean(), 1),
                         "low": round(ex.min(), 1), "high": round(ex.max(), 1), "interval_type": "seed range", "n": len(ss)})
            rows.append({"section": "step", "system": name, "group": g, "metric": "within_one", "value": round(wi.mean(), 1),
                         "low": round(wi.min(), 1), "high": round(wi.max(), 1), "interval_type": "seed range", "n": len(ss)})
        log(f"| {name} | " + " | ".join(cells) + " |")

    n_outer = len(SEEDS) * sl.N_FOLDS
    log(f"\n## How often each candidate is chosen ({n_outer} outer folds)\n")
    for v in STEP_CANDIDATES:
        log(f"  {v}: {choices[v]} ({100 * choices[v] / n_outer:.0f}%)")
        rows.append({"section": "step choice", "system": v, "group": "pooled", "metric": "times_chosen", "value": choices[v],
                     "low": "", "high": "", "interval_type": "", "n": n_outer})

    log("\n## Selection optimism = fixed (f') minus nested-selected, exact, percentage points: mean [min, max] over seeds;"
        " and nested-selected minus fixed (b) + PRM with the seeds whose paired bootstrap CI is above / below zero\n")
    log("| group | optimism (f') - nested | nested - (b) + PRM | CI > 0 | CI < 0 |")
    log("|---|---|---|---|---|")
    for g, ss in groups:
        n = len(ss)
        rng = np.random.default_rng(0)
        boots = [rng.integers(0, n, n) for _ in range(2000)]
        opt, dvb, up, dn = [], [], 0, 0
        for sd in SEEDS:
            hf, hn, hb = hits(ss, fixed["(f') (b) + PRM + LP"][sd])[0], hits(ss, nested[sd])[0], hits(ss, fixed["(b) + PRM"][sd])[0]
            opt.append(100 * (hf.mean() - hn.mean()))
            dvb.append(100 * (hn.mean() - hb.mean()))
            bd = [hn[i].mean() - hb[i].mean() for i in boots]
            up += np.percentile(bd, 2.5) > 0
            dn += np.percentile(bd, 97.5) < 0
        opt, dvb = np.array(opt), np.array(dvb)
        log(f"| {g} | {opt.mean():+.1f} [{opt.min():+.1f}, {opt.max():+.1f}] | {dvb.mean():+.1f} [{dvb.min():+.1f}, {dvb.max():+.1f}] "
            f"| {up}/10 | {dn}/10 |")
        rows.append({"section": "step optimism", "system": "fixed (f') minus nested-selected", "group": g, "metric": "exact",
                     "value": round(opt.mean(), 1), "low": round(opt.min(), 1), "high": round(opt.max(), 1),
                     "interval_type": "seed range", "n": n})
        rows.append({"section": "step vs (b) + PRM", "system": "nested-selected minus fixed (b) + PRM", "group": g, "metric": "exact",
                     "value": round(dvb.mean(), 1), "low": round(dvb.min(), 1), "high": round(dvb.max(), 1),
                     "interval_type": "seed range", "n": n})
        rows.append({"section": "step vs (b) + PRM", "system": "seeds with paired CI above zero", "group": g, "metric": "exact",
                     "value": int(up), "low": "", "high": "", "interval_type": "", "n": len(SEEDS)})

    # error score
    recs = []
    for sp in SPLITS:
        for r in load_split(sp, "")["recs"]:
            r["prm_mean"] = float(np.mean(prm[r["id"]]))
            r["lp_mean_sol"] = float(np.mean(lp[r["id"]]["lp_mean"]))
            recs.append(r)
    y = np.array([r["label"] != -1 for r in recs], dtype=int)
    X = {c: matrix(recs, fp.SCORES[c]) for c in SCORE_CANDIDATES}
    p_nested, sch = nested_score(X, y)
    boots = boot_idx(y)
    p_fixed = evaluate_set(X["ALL + PRM mean"], y, "LR", boots)["p"]
    assert round(roc_auc_score(y, p_fixed), 3) == 0.916
    log(f"\n## Error score: nested selection among {SCORE_CANDIDATES}; chosen in {len(sch)} outer folds: "
        + ", ".join(f"{c} {Counter(sch)[c]}" for c in SCORE_CANDIDATES))
    for c in SCORE_CANDIDATES:
        rows.append({"section": "score choice", "system": c, "group": "pooled", "metric": "times_chosen", "value": Counter(sch)[c],
                     "low": "", "high": "", "interval_type": "", "n": len(sch)})
    log("\n| group | nested-selected AUROC [95% CI] | fixed ALL + PRM mean AUROC [95% CI] | nested - fixed, paired [95% CI] |")
    log("|---|---|---|---|")
    split_of = np.array([r["split"] for r in recs])
    for g in SPLITS + ["pooled"]:
        idx = np.arange(len(y)) if g == "pooled" else np.flatnonzero(split_of == g)
        yg, pn, pf = y[idx], p_nested[idx], p_fixed[idx]
        bg = boots if g == "pooled" else boot_idx(yg)
        an = [roc_auc_score(yg[i], pn[i]) for i in bg]
        af = [roc_auc_score(yg[i], pf[i]) for i in bg]
        d, lo, hi = paired_delta(yg, pn, pf, bg)
        vn, vf = roc_auc_score(yg, pn), roc_auc_score(yg, pf)
        log(f"| {g} | {vn:.3f} [{np.percentile(an, 2.5):.3f}, {np.percentile(an, 97.5):.3f}] | {vf:.3f} "
            f"[{np.percentile(af, 2.5):.3f}, {np.percentile(af, 97.5):.3f}] | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
        for name, v, b in (("nested-selected", vn, an), ("fixed ALL + PRM mean", vf, af)):
            rows.append({"section": "score", "system": name, "group": g, "metric": "auroc", "value": round(v, 3),
                         "low": round(np.percentile(b, 2.5), 3), "high": round(np.percentile(b, 97.5), 3),
                         "interval_type": "95% CI", "n": len(yg)})
        rows.append({"section": "score", "system": "nested-selected minus fixed ALL + PRM mean", "group": g, "metric": "auroc",
                     "value": round(d, 3), "low": round(lo, 3), "high": round(hi, 3), "interval_type": "95% CI", "n": len(yg)})
    log("(per-split AUROC = the pooled model's predictions restricted to the split, for both systems)")

    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"\n-> {a.out}")
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
