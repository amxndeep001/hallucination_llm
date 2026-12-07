"""Probe on Qwen2.5-Math-1.5B-Instruct hidden states: does it see the "invisible" first wrong steps?

PRE-REGISTERED SUCCESS CRITERION (fixed before any result, reported verbatim): the probe "helps invisible steps" only if
variant (f') + probe improves exact match on invisible true steps by at least +4 points over (f') pooled, with the paired
interval above zero on at least 8 of the 10 fold seeds.

Settings (4, fixed in advance): layer 19 (2/3 depth) or 28 (final) x last token or mean over the step's tokens
(src/step_hidden_states.py). Probe (fixed): StandardScaler -> PCA(64 components, random_state 0) -> LogisticRegression(C=0.1,
max_iter 5000); target 1 for the true first wrong step, trained on steps 0 .. the first wrong step (like variant (b)).
Fitted ONLY on training solutions.
Variants per setting: probe alone (first-error rule on the probe's probabilities); (f') + probe (the probe score = its
log-odds, one extra feature). Leakage-free stacking for (f') + probe, inside each outer fold: an inner StratifiedKFold(5,
shuffle, random_state = fold seed) over the outer TRAINING solutions gives each training solution an out-of-fold probe
score (the probe is fitted on the other inner folds); the test solutions are scored by a probe fitted on all outer training
rows; then the (f') + probe logistic regression is fitted on the outer training rows and predicts the test fold.
Evaluation as results/step_localisation_seeds.csv: outer StratifiedKFold(5, shuffle, fold seeds 0-9) over the 777 erroneous
solutions, stratified by split, first-error rule; paired bootstrap (2000 resamples, seed 0, same resamples for every seed)
against (f'); exact match on invisible vs visible true steps (error_analysis.step_signals).
Controls (criteria fixed now; STOP if either fails), fold seed 0, setting layer 28 mean:
  shuffled labels   each training solution's first-wrong-step label is replaced by a random step of that solution
                    (random.Random(0)); probe alone must stay near chance: pooled exact <= chance + 5 points
  position only     the same probe pipeline on rel_pos and n_steps only (PCA to 2 components); pooled exact must be within
                    2 points of the committed position-only baseline (variant (a), first-error rule, seed 0)
Solution level: mean probe log-odds over a solution's steps added to ALL + PRM mean, inside each of the committed
5-fold x 10 outer folds over all 1,300 problems (probe fitted on the erroneous outer-training solutions, inner 5-fold out-of-
fold scores for the outer-training problems, full-training probe for the test problems); paired bootstrap vs ALL + PRM mean.
Leave-one-split-out transfer for the setting with the best pooled (f') + probe exact match.

Usage:
  python src/probe_eval.py [--hidden data/processed/step_hidden_states.npz] [--out-prefix results/probe]
"""
import argparse, copy, csv, json, os, random, warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from error_analysis import step_signals
from evaluate_all import SPLITS, load as load_split
from prm_feature_eval import prm_step_features
from stage7_evaluate import MODELS, N_REPEATS, N_SPLITS, SEED, boot_idx, evaluate_set, matrix, paired_delta
from step_features_eval import EMB, LP, VARIANTS
from step_localisation_seeds import cv_first_rule
from transfer_loso import fit_steps, loso_folds, predict_steps
import final_protocol as fp
import step_localisation_learned as sl

P = "data/processed"
SETTINGS = ["mid_last", "mid_mean", "fin_last", "fin_mean"]
SETTING_NAMES = {"mid_last": "layer 19, last token", "mid_mean": "layer 19, mean", "fin_last": "layer 28, last token",
                 "fin_mean": "layer 28, mean"}
FP = VARIANTS["(f') (b) + PRM + LP"]
SEEDS = list(range(10))
CONTROL_SETTING = "fin_mean"
CHANCE_MARGIN, POSITION_TOL = 5.0, 2.0


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f) if r}


def make_probe(n_features):
    return make_pipeline(StandardScaler(), PCA(n_components=min(64, n_features), random_state=0),
                         LogisticRegression(C=0.1, max_iter=5000))


def fit_probe(sols, idx, H, labels=None, audit=None):
    """Probe fitted on the given solutions only; rows 0 .. label (labels overrides the true labels, for the control)."""
    if audit:
        audit(set(idx))
    lab = labels or {}
    X = np.concatenate([H[sols[i]["id"]][:lab.get(sols[i]["id"], sols[i]["label"]) + 1] for i in idx]).astype(np.float32)
    y = np.concatenate([np.eye(1, lab.get(sols[i]["id"], sols[i]["label"]) + 1, lab.get(sols[i]["id"], sols[i]["label"]))[0]
                        for i in idx]).astype(int)
    return make_probe(X.shape[1]).fit(X, y)


def probe_logit(clf, H_sol):
    return clf.decision_function(np.asarray(H_sol, dtype=np.float32))


def first_error_from_logit(z):
    h = 1 / (1 + np.exp(-z))
    return int(np.argmax(sl.first_error_probs(h)))


def oof_probe(sols, train_idx, H, seed, audit=None):
    """Out-of-fold probe log-odds for every training solution (inner 5-fold over the training solutions only)."""
    train_idx = np.asarray(train_idx)
    strata = [sols[i]["split"] for i in train_idx]
    out = {}
    for itr, ite in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(train_idx)), strata):
        clf = fit_probe(sols, train_idx[itr], H, audit=audit)
        for i in train_idx[ite]:
            out[sols[i]["id"]] = probe_logit(clf, H[sols[i]["id"]])
    return out


def run_seed(sols, H, seed, audit=None):
    """-> predictions {id: step} for probe alone and (f') + probe at one fold seed. audit(test_set, used) on every fit."""
    strata = np.array([s["split"] for s in sols])
    alone, stacked = {}, {}
    for tr, te in StratifiedKFold(n_splits=sl.N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(sols)), strata):
        hook = (lambda used, te=frozenset(te): audit(te, used)) if audit else None
        full = fit_probe(sols, tr, H, audit=hook)
        test_scores = {sols[i]["id"]: probe_logit(full, H[sols[i]["id"]]) for i in te}
        for i in te:
            alone[sols[i]["id"]] = first_error_from_logit(test_scores[sols[i]["id"]])
        oof = oof_probe(sols, tr, H, seed, audit=hook)
        work = [dict(s, rows=[dict(r) for r in s["rows"]]) for s in sols]
        for i in tr:
            for r, z in zip(work[i]["rows"], oof[sols[i]["id"]]):
                r["probe"] = float(z)
        for i in te:
            for r, z in zip(work[i]["rows"], test_scores[sols[i]["id"]]):
                r["probe"] = float(z)
        if hook:
            hook(set(tr))
        clf = fit_steps(work, tr, FP + ["probe"])
        for i in te:
            stacked[sols[i]["id"]] = predict_steps(clf, work[i], FP + ["probe"])
    return alone, stacked


def control_seed0(sols, H, labels=None):
    """Probe alone at fold seed 0, optionally trained on replaced labels; always scored against the true labels."""
    strata = np.array([s["split"] for s in sols])
    pred = {}
    for tr, te in StratifiedKFold(n_splits=sl.N_FOLDS, shuffle=True, random_state=0).split(np.zeros(len(sols)), strata):
        clf = fit_probe(sols, tr, H, labels=labels)
        for i in te:
            pred[sols[i]["id"]] = first_error_from_logit(probe_logit(clf, H[sols[i]["id"]]))
    return pred


def hits(ss, pred):
    lab = np.array([s["label"] for s in ss])
    q = np.array([pred[s["id"]] for s in ss])
    return (q == lab).astype(float), (np.abs(q - lab) <= 1).astype(float)


def load_hidden(path):
    with np.load(path) as zf:                                  # read each array ONCE (npz access re-reads the file)
        z = {k: zf[k] for k in ["ids", "step"] + SETTINGS}
    ids, step = z["ids"], z["step"]
    out = {k: {} for k in SETTINGS}
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    ends = np.r_[starts[1:], len(ids)]
    for a, b in zip(starts, ends):
        assert (step[a:b] == np.arange(b - a)).all()
        for k in SETTINGS:
            out[k][str(ids[a])] = z[k][a:b]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", default=f"{P}/step_hidden_states.npz")
    ap.add_argument("--out-prefix", default="results/probe")
    ap.add_argument("--log", default="results/logs/probe.txt")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    H = load_hidden(a.hidden)
    prm = {i: r["step_scores"] for i, r in read_jsonl(f"{P}/prm_skywork_steps.jsonl").items()}
    lp = read_jsonl(f"{P}/step_token_logprob.jsonl")
    emb = read_jsonl(f"{P}/step_embed_support.jsonl")
    sols, _ = sl.load()
    for s in sols:
        pf = prm_step_features(prm[s["id"]])
        for j, row in enumerate(s["rows"]):
            row.update({**pf[j], **{k: lp[s["id"]][k][j] for k in LP}, **{k: emb[s["id"]][k][j] for k in EMB}})
        for k in SETTINGS:
            assert H[k][s["id"]].shape[0] == len(s["rows"]), (k, s["id"])
    lines, rows, deltas = [], [], []
    log = lambda x="": (print(x, flush=True), lines.append(x))
    log("===== Hidden-state probe (Qwen2.5-Math-1.5B-Instruct rev aafeb0fc6f, layers 19 and 28; PCA 64, LR C=0.1)")
    log("PRE-REGISTERED SUCCESS CRITERION: the probe \"helps invisible steps\" only if variant (f') + probe improves exact "
        "match on invisible true steps by at least +4 points over (f') pooled, with the paired interval above zero on at "
        "least 8 of the 10 fold seeds.")
    log("Stacking without leakage: inside each outer fold, training solutions get out-of-fold probe log-odds from an inner "
        "5-fold over the outer training solutions; test solutions get log-odds from a probe fitted on all outer training rows; "
        "(f') + probe is then fitted on the outer training rows only.")

    # controls first
    ref_a = next(r for r in csv.DictReader(open("results/step_localisation_learned.csv", encoding="utf-8"))
                 if r["group"] == "pooled" and r["method"] == "(a) position only [first]")
    chance = float(next(r for r in csv.DictReader(open("results/step_localisation_with_B.csv", encoding="utf-8"))
                        if r["group"] == "pooled" and r["method"] == "chance")["exact_pct"])
    rng = random.Random(0)
    shuffled = {s["id"]: rng.randrange(len(s["rows"])) for s in sols}
    c_shuf = 100 * hits(sols, control_seed0(sols, H[CONTROL_SETTING], labels=shuffled))[0].mean()
    pos = {s["id"]: np.array([[r["rel_pos"], r["n_steps"]] for r in s["rows"]]) for s in sols}
    c_pos = 100 * hits(sols, control_seed0(sols, pos))[0].mean()
    ok_shuf = c_shuf <= chance + CHANCE_MARGIN
    ok_pos = abs(c_pos - float(ref_a["exact_pct"])) <= POSITION_TOL
    log(f"\n## Controls (fold seed 0, criteria fixed in advance)\n")
    log(f"  shuffled labels ({SETTING_NAMES[CONTROL_SETTING]}): pooled exact {c_shuf:.1f}%; chance {chance:.1f}%; "
        f"criterion <= {chance + CHANCE_MARGIN:.1f} -> {'PASS' if ok_shuf else 'FAIL'}")
    log(f"  position only: pooled exact {c_pos:.1f}%; committed position-only baseline {ref_a['exact_pct']}%; "
        f"criterion within {POSITION_TOL} -> {'PASS' if ok_pos else 'FAIL'}")
    rows += [{"section": "control", "method": "probe alone, shuffled labels", "setting": CONTROL_SETTING, "group": "pooled",
              "metric": "exact", "mean": round(c_shuf, 1), "min": "", "max": "", "n": len(sols)},
             {"section": "control", "method": "probe alone, position only", "setting": "rel_pos + n_steps", "group": "pooled",
              "metric": "exact", "mean": round(c_pos, 1), "min": "", "max": "", "n": len(sols)}]
    if not (ok_shuf and ok_pos):
        with open(a.log, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        raise SystemExit("CONTROL FAILED: stopping before the main evaluation")

    s4 = {r["id"]: r for sp in SPLITS for r in map(json.loads, open(f"{P}/s4_{sp}.jsonl", encoding="utf-8"))}
    vis = {s["id"]: any(step_signals(s["s3_steps"][s["label"]], s4[s["id"]]["sympy"]["steps"][s["label"]])) for s in sols}
    fixed = {sd: cv_first_rule(sols, FP, sd) for sd in SEEDS}
    pred = {k: {"probe alone": {}, "(f') + probe": {}} for k in SETTINGS}
    for k in SETTINGS:
        for sd in SEEDS:
            pred[k]["probe alone"][sd], pred[k]["(f') + probe"][sd] = run_seed(sols, H[k], sd)
        log(f"  {SETTING_NAMES[k]}: done")
    groups = [(sp, [s for s in sols if s["split"] == sp]) for sp in SPLITS] + [("pooled", sols)]
    inv = [s for s in sols if not vis[s["id"]]]
    vsb = [s for s in sols if vis[s["id"]]]

    log("\n## Localisation: exact / within one %, mean over fold seeds 0-9 [exact min, max]\n")
    log("| system | " + " | ".join(g for g, _ in groups) + " | invisible exact | visible exact |")
    log("|---|" + "---|" * (len(groups) + 2))
    systems = [("(f')", "", fixed)] + [(f"{m} [{SETTING_NAMES[k]}]", k, pred[k][m]) for k in SETTINGS
                                       for m in ("probe alone", "(f') + probe")]
    for name, k, pr in systems:
        cells = []
        for g, ss in groups + [("invisible", inv), ("visible", vsb)]:
            ex = np.array([100 * hits(ss, pr[sd])[0].mean() for sd in SEEDS])
            wi = np.array([100 * hits(ss, pr[sd])[1].mean() for sd in SEEDS])
            cells.append(f"{ex.mean():.1f} [{ex.min():.1f}, {ex.max():.1f}]" + ("" if g in ("invisible", "visible") else f" / {wi.mean():.1f}"))
            for metric, v in (("exact", ex), ("within_one", wi)):
                rows.append({"section": "localisation", "method": name.split(" [")[0], "setting": k, "group": g, "metric": metric,
                             "mean": round(v.mean(), 1), "min": round(v.min(), 1), "max": round(v.max(), 1), "n": len(ss)})
        log(f"| {name} | " + " | ".join(cells) + " |")

    log("\n## Paired difference against (f'), exact, points: mean over seeds [min, max]; seeds with CI > 0 (CI < 0)\n")
    log("| system | " + " | ".join(g for g, _ in groups) + " | invisible | visible |")
    log("|---|" + "---|" * (len(groups) + 2))
    verdict = {}
    for name, k, pr in systems[1:]:
        cells = []
        for g, ss in groups + [("invisible", inv), ("visible", vsb)]:
            n = len(ss)
            rng = np.random.default_rng(0)
            boots = [rng.integers(0, n, n) for _ in range(2000)]
            d, up, dn = [], 0, 0
            for sd in SEEDS:
                hp, hf = hits(ss, pr[sd])[0], hits(ss, fixed[sd])[0]
                bd = [hp[i].mean() - hf[i].mean() for i in boots]
                d.append(100 * (hp.mean() - hf.mean()))
                up += np.percentile(bd, 2.5) > 0
                dn += np.percentile(bd, 97.5) < 0
            d = np.array(d)
            cells.append(f"{d.mean():+.1f} [{d.min():+.1f}, {d.max():+.1f}] ({up}" + (f", -{dn}" if dn else "") + ")")
            deltas.append({"section": "localisation vs (f')", "method": name.split(" [")[0], "setting": k, "group": g,
                           "metric": "exact", "delta_mean": round(d.mean(), 1), "delta_min": round(d.min(), 1),
                           "delta_max": round(d.max(), 1), "seeds_ci_above_0": up, "seeds_ci_below_0": dn, "ci_low": "", "ci_high": ""})
            if g == "invisible" and name.startswith("(f') + probe"):
                verdict[k] = (d.mean(), up)
        log(f"| {name} | " + " | ".join(cells) + " |")

    log("\n## Pre-registered criterion: (f') + probe minus (f') on invisible true steps, pooled\n")
    for k, (d, up) in verdict.items():
        ok = d >= 4.0 and up >= 8
        log(f"  {SETTING_NAMES[k]}: {d:+.1f} points, paired interval above zero on {up}/10 seeds -> "
            f"{'MEETS' if ok else 'does NOT meet'} the criterion")
        deltas.append({"section": "pre-registered criterion", "method": "(f') + probe", "setting": k, "group": "invisible",
                       "metric": "exact", "delta_mean": round(d, 1), "delta_min": "", "delta_max": "", "seeds_ci_above_0": up,
                       "seeds_ci_below_0": "", "ci_low": "", "ci_high": "MEETS" if ok else "does NOT meet"})

    # solution level: ALL + PRM mean + mean probe log-odds, nested inside the committed outer folds
    recs = []
    for sp in SPLITS:
        for r in load_split(sp, "")["recs"]:
            r["prm_mean"] = float(np.mean(prm[r["id"]]))
            recs.append(r)
    y = np.array([r["label"] != -1 for r in recs], dtype=int)
    boots = boot_idx(y)
    base = fp.SCORES["ALL + PRM mean"]
    p_base = evaluate_set(matrix(recs, base), y, "LR", boots)["p"]
    assert round(roc_auc_score(y, p_base), 3) == 0.923
    by_id = {s["id"]: s for s in sols}
    full_H = H
    log("\n## Solution level: ALL + PRM mean + mean probe log-odds vs ALL + PRM mean (pooled, logistic regression)\n")
    log("| setting | AUROC [95% CI] | minus ALL + PRM, paired [95% CI] |")
    log("|---|---|---|")
    outer = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(np.zeros(len(y)), y))
    Xb = matrix(recs, base)
    for k in SETTINGS:
        p = np.zeros((N_REPEATS, len(y)))
        for f_i, (tr, te) in enumerate(outer):
            r_i = f_i // N_SPLITS
            score = np.zeros(len(y))
            err_tr = [by_id[recs[i]["id"]] for i in tr if recs[i]["label"] != -1]
            full = fit_probe(err_tr, range(len(err_tr)), full_H[k])
            for i in te:
                score[i] = probe_logit(full, full_H[k][recs[i]["id"]]).mean()
            for itr, ite in StratifiedKFold(n_splits=5, shuffle=True, random_state=r_i).split(np.zeros(len(tr)), y[tr]):
                e = [by_id[recs[i]["id"]] for i in tr[itr] if recs[i]["label"] != -1]
                clf = fit_probe(e, range(len(e)), full_H[k])
                for i in tr[ite]:
                    score[i] = probe_logit(clf, full_H[k][recs[i]["id"]]).mean()
            X = np.column_stack([Xb, score])
            p[r_i, te] = MODELS["LR"]().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        pk = p.mean(0)
        b = [roc_auc_score(y[i], pk[i]) for i in boots]
        d, lo, hi = paired_delta(y, pk, p_base, boots)
        v = roc_auc_score(y, pk)
        log(f"| {SETTING_NAMES[k]} | {v:.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}] | {d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            f"{' *' if lo > 0 or hi < 0 else ''} |")
        rows.append({"section": "solution auroc", "method": "ALL + PRM mean + probe mean", "setting": k, "group": "pooled",
                     "metric": "auroc", "mean": round(v, 3), "min": round(np.percentile(b, 2.5), 3),
                     "max": round(np.percentile(b, 97.5), 3), "n": len(y)})
        deltas.append({"section": "solution auroc vs ALL + PRM mean", "method": "ALL + PRM mean + probe mean", "setting": k,
                       "group": "pooled", "metric": "auroc", "delta_mean": round(d, 3), "delta_min": "", "delta_max": "",
                       "seeds_ci_above_0": "", "seeds_ci_below_0": "", "ci_low": round(lo, 3), "ci_high": round(hi, 3)})

    # leave-one-split-out transfer for the best setting
    best = max(SETTINGS, key=lambda k: np.mean([hits(sols, pred[k]["(f') + probe"][sd])[0].mean() for sd in SEEDS]))
    log(f"\n## Leave-one-split-out transfer, best setting by pooled (f') + probe exact: {SETTING_NAMES[best]}\n")
    log("| held-out | n | (f') + probe exact / within one | (f') exact / within one | difference exact [95% CI] |")
    log("|---|---|---|---|---|")
    tp, tf = {}, {}
    for s_out, tr, te in loso_folds([s["split"] for s in sols]):
        full = fit_probe(sols, tr, H[best])
        oof = oof_probe(sols, tr, H[best], 0)
        work = [dict(s, rows=[dict(r) for r in s["rows"]]) for s in sols]
        for i in tr:
            for r, z in zip(work[i]["rows"], oof[sols[i]["id"]]):
                r["probe"] = float(z)
        for i in te:
            for r, z in zip(work[i]["rows"], probe_logit(full, H[best][sols[i]["id"]])):
                r["probe"] = float(z)
        c1, c2 = fit_steps(work, tr, FP + ["probe"]), fit_steps(sols, tr, FP)
        for i in te:
            tp[sols[i]["id"]] = predict_steps(c1, work[i], FP + ["probe"])
            tf[sols[i]["id"]] = predict_steps(c2, sols[i], FP)
    for g, ss in groups:
        n = len(ss)
        rng = np.random.default_rng(0)
        bt = [rng.integers(0, n, n) for _ in range(2000)]
        hp, hf = hits(ss, tp), hits(ss, tf)
        bd = [hp[0][i].mean() - hf[0][i].mean() for i in bt]
        d, lo, hi = 100 * (hp[0].mean() - hf[0].mean()), 100 * np.percentile(bd, 2.5), 100 * np.percentile(bd, 97.5)
        log(f"| {g} | {n} | {100 * hp[0].mean():.1f} / {100 * hp[1].mean():.1f} | {100 * hf[0].mean():.1f} / {100 * hf[1].mean():.1f} | "
            f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]{' *' if lo > 0 or hi < 0 else ''} |")
        rows.append({"section": "transfer", "method": "(f') + probe", "setting": best, "group": g, "metric": "exact",
                     "mean": round(100 * hp[0].mean(), 1), "min": "", "max": "", "n": n})
        deltas.append({"section": "transfer vs (f')", "method": "(f') + probe", "setting": best, "group": g, "metric": "exact",
                       "delta_mean": round(d, 1), "delta_min": "", "delta_max": "", "seeds_ci_above_0": "", "seeds_ci_below_0": "",
                       "ci_low": round(lo, 1), "ci_high": round(hi, 1)})

    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    for path, rs in ((f"{a.out_prefix}.csv", rows), (f"{a.out_prefix}_delta.csv", deltas)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        log(f"-> {path}")
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
