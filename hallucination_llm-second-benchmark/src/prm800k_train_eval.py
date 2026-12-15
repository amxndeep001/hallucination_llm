"""Train the frozen system architecture (ALL + PRM detector, (f') + probe localiser) on PRM800K
and evaluate on PRM800K phase2_test (and optionally cross-dataset targets).

No ProcessBench labels or thresholds are used anywhere in training or calibration:
  - Solution detector: StandardScaler + LogisticRegression(C=1, max_iter=5000) for ALL and ALL + PRM mean,
    plus raw PRM alone (1 - mean step score).
  - Step localiser: hazard LR trained on prefix steps 0 .. y of erroneous prm800k_train solutions for
    (b), (b) + PRM, (f'), probe alone [L19, mean], and (f') + probe [L19, mean] (with inner 5-fold OOF
    probe stacking on prm800k_train so the stacked localiser has zero stacking leakage).
  - Thresholds:
      t_prm_step   maximising exact match of 'first step below t' on prm800k_train erroneous solutions.
      t_flag       maximising ProcessBench-protocol F1 on prm800k_train out-of-fold predictions.

Usage:
  python src/prm800k_train_eval.py [--out results/prm800k_eval.csv] [--delta-out results/prm800k_eval_delta.csv]
        [--log results/logs/prm800k_eval.txt] [--save-model data/processed/prm800k_trained_model.joblib]
        [--eval-external processbench mr_gsm8k_500 hard2verify]
"""
import argparse, csv, json, os, warnings
from collections import defaultdict
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from error_analysis import step_signals
from evaluate_all import SPLITS as PB_SPLITS, load as load_pb_split
from processbench_protocol import best_threshold, metrics
from prm_feature_eval import first_below, hits as prm_hits, prm_step_features
from stage7_evaluate import ALL, MODELS, matrix
from step_features_eval import LP, VARIANTS
from transfer_loso import fit_steps, predict_steps
import final_protocol as fp
import prm800k_data as p8d
import probe_eval as pe
import second_benchmark_eval as sbe
import step_localisation_learned as sl

SETTING = "mid_mean"
N_BOOT = 2000
FP = VARIANTS["(f') (b) + PRM + LP"]
STEP_RULES = {"(b)": VARIANTS["(b)"], "(b) + PRM": VARIANTS["(b) + PRM"], "(f')": FP}
SCORES = {"ALL": ALL, "ALL + PRM": fp.SCORES["ALL + PRM mean"]}


def _jsonl_by_id(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f) if r}


def load_split(split):
    """Load extracted features for prm800k_train or prm800k_test in the pipeline's exact record formats."""
    pa = p8d.paths(split)
    raw = {r["id"]: r for r in _jsonl_by_id(pa["raw"]).values()}
    pb, s3, s4, s7 = (_jsonl_by_id(pa[k]) for k in ("pb", "s3", "s4", "s7"))
    prm = {i: r["step_scores"] for i, r in _jsonl_by_id(pa["prm"]).items()}
    lp = _jsonl_by_id(pa["lp"])
    n_claims = defaultdict(lambda: defaultdict(int))
    with open(pa["claims"], encoding="utf-8") as f:
        for line in f:
            if line.strip():
                c = json.loads(line)
                n_claims[c["id"]][c["step"]] += 1
    H = {i: np.load(f"{pa['hidden']}/{i}.npz")[SETTING] for i in raw}

    recs, sols = [], []
    for i, rw in raw.items():
        r = dict(s7[i], split=split, prm_mean=float(np.mean(prm[i])))
        recs.append(r)
        n = len(pb[i]["steps"])
        assert len(s3[i]["steps"]) == len(s4[i]["sympy"]["steps"]) == len(prm[i]) == len(lp[i]["lp_mean"]) == H[i].shape[0] == n, i
        assert s7[i]["label"] == s3[i]["label"] == rw["label"]
        inv = None
        if rw["label"] != -1:
            key, sym = step_signals(s3[i]["steps"][rw["label"]], s4[i]["sympy"]["steps"][rw["label"]])
            inv = not key and not sym
        sols.append({
            "id": i, "split": split, "label": rw["label"], "n": n,
            "question_type": rw.get("question_type", "math"), "generator": rw.get("generator", "prm800k"),
            "invisible": inv, "rows": sbe.step_rows(s3[i], s4[i], pb[i], n_claims[i], prm[i], lp[i]),
        })
    return recs, sols, H, prm


def _fit_probe(sols, idx, H):
    X = np.concatenate([H[sols[i]["id"]][:sols[i]["label"] + 1] for i in idx]).astype(np.float32)
    y = np.concatenate([np.eye(1, sols[i]["label"] + 1, sols[i]["label"])[0] for i in idx]).astype(int)
    n_comp = min(64, X.shape[0], X.shape[1])
    return make_pipeline(StandardScaler(), PCA(n_components=n_comp, random_state=0),
                         LogisticRegression(C=0.1, max_iter=5000)).fit(X, y)


def _oof_probe(sols, train_idx, H, seed=0):
    train_idx = np.asarray(train_idx)
    y_bin = np.array([sols[i]["split"] for i in train_idx])
    out = {}
    for itr, ite in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(train_idx)), y_bin):
        clf = _fit_probe(sols, train_idx[itr], H)
        for i in train_idx[ite]:
            out[sols[i]["id"]] = pe.probe_logit(clf, H[sols[i]["id"]])
    return out


def _best_prm_step_threshold(err_sols, prm):
    cands = sorted({x for s in err_sols for x in prm[s["id"]]} | {1.01})
    best = None
    for t in cands:
        ex = prm_hits(err_sols, {s["id"]: first_below(prm[s["id"]], t) for s in err_sols})[0].mean()
        if best is None or ex > best[1] + 1e-12:
            best = (float(t), ex)
    return best[0]


def train_on_prm800k(recs, sols, H, prm):
    """Fit all PRM800K models + thresholds on prm800k_train only; also compute OOF CV predictions on train."""
    y = np.array([r["label"] != -1 for r in recs], dtype=int)
    cv = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros(len(recs)), y))

    # 1. Train OOF error scores for train CV & threshold selection
    oof_scores = {n: np.zeros(len(recs)) for n in SCORES}
    for n, feats in SCORES.items():
        X = matrix(recs, feats)
        for tr, te in cv:
            m = MODELS["LR"]().fit(X[tr], y[tr])
            oof_scores[n][te] = m.predict_proba(X[te])[:, 1]
    oof_scores["PRM alone"] = np.array([1.0 - float(np.mean(prm[r["id"]])) for r in recs])

    # 2. Train OOF step predictions on erroneous train solutions
    err_sols = [s for s in sols if s["label"] != -1]
    err_idx = np.arange(len(err_sols))
    oof_steps = {n: {} for n in list(STEP_RULES) + ["probe alone", "(f') + probe"]}
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(
            np.zeros(len(err_sols)), np.ones(len(err_sols), dtype=int)):
        for n, feats in STEP_RULES.items():
            clf = fit_steps(err_sols, tr, feats)
            for i in te:
                oof_steps[n][err_sols[i]["id"]] = predict_steps(clf, err_sols[i], feats)

        prb = _fit_probe(err_sols, tr, H)
        for i in te:
            oof_steps["probe alone"][err_sols[i]["id"]] = pe.first_error_from_logit(pe.probe_logit(prb, H[err_sols[i]["id"]]))

        inner_oof = _oof_probe(err_sols, tr, H, seed=0)
        work = [dict(s, rows=[dict(r) for r in s["rows"]]) for s in err_sols]
        for i in tr:
            for r, z in zip(work[i]["rows"], inner_oof[err_sols[i]["id"]]):
                r["probe"] = float(z)
        for i in te:
            z_te = pe.probe_logit(prb, H[err_sols[i]["id"]])
            for r, z in zip(work[i]["rows"], z_te):
                r["probe"] = float(z)
        stacked = fit_steps(work, tr, FP + ["probe"])
        for i in te:
            oof_steps["(f') + probe"][err_sols[i]["id"]] = predict_steps(stacked, work[i], FP + ["probe"])

    oof_steps["always-middle"] = {s["id"]: (s["n"] - 1) // 2 for s in sols}
    t_prm_step = _best_prm_step_threshold(err_sols, prm)
    oof_steps["PRM first below t"] = {s["id"]: first_below(prm[s["id"]], t_prm_step) for s in sols}

    # 3. Choose ProcessBench-protocol flag thresholds strictly on train OOF predictions
    def pick_flag_t(score_name, step_name):
        ps = [{"id": r["id"], "label": r["label"], "score": float(q),
               "steps": {"r": oof_steps[step_name].get(r["id"])}}
              for r, q in zip(recs, oof_scores[score_name])]
        return float(best_threshold(ps, "r"))

    thresholds = {
        "prm_step": t_prm_step,
        "prm_alone_flag": pick_flag_t("PRM alone", "PRM first below t"),
        "all_prm_fp_flag": pick_flag_t("ALL + PRM", "(f')"),
        "all_prm_probe_flag": pick_flag_t("ALL + PRM", "(f') + probe"),
    }

    # 4. Fit final models on ALL prm800k_train data
    score_models = {n: MODELS["LR"]().fit(matrix(recs, f), y) for n, f in SCORES.items()}
    step_models = {n: fit_steps(err_sols, err_idx, f) for n, f in STEP_RULES.items()}
    probe = _fit_probe(err_sols, err_idx, H)
    full_oof = _oof_probe(err_sols, err_idx, H, seed=0)
    work_full = [dict(s, rows=[dict(r, probe=float(z)) for r, z in zip(s["rows"], full_oof[s["id"]])]) for s in err_sols]
    stacked_model = fit_steps(work_full, err_idx, FP + ["probe"])

    models = {
        "score_models": score_models,
        "step_models": step_models,
        "probe": probe,
        "stacked": stacked_model,
        "thresholds": thresholds,
    }
    return models, oof_scores, oof_steps


def apply_prm800k_models(models, recs, sols, H, prm):
    scores = {n: models["score_models"][n].predict_proba(matrix(recs, f))[:, 1] for n, f in SCORES.items()}
    scores["PRM alone"] = np.array([1.0 - float(np.mean(prm[r["id"]])) for r in recs])

    steps = {n: {s["id"]: predict_steps(m, s, STEP_RULES[n]) for s in sols}
             for n, m in models["step_models"].items()}
    steps["always-middle"] = {s["id"]: (s["n"] - 1) // 2 for s in sols}
    steps["PRM first below t"] = {s["id"]: first_below(prm[s["id"]], models["thresholds"]["prm_step"]) for s in sols}
    steps["probe alone"] = {}
    steps["(f') + probe"] = {}
    for s in sols:
        z = pe.probe_logit(models["probe"], H[s["id"]])
        steps["probe alone"][s["id"]] = pe.first_error_from_logit(z)
        w = dict(s, rows=[dict(r, probe=float(v)) for r, v in zip(s["rows"], z)])
        steps["(f') + probe"][s["id"]] = predict_steps(models["stacked"], w, FP + ["probe"])
    return scores, steps


def evaluate_split(name, recs, sols, scores, steps, thresholds, log):
    rows, deltas = [], []
    y = np.array([r["label"] != -1 for r in recs], dtype=int)
    by_id = {s["id"]: s for s in sols}
    order = [r["id"] for r in recs]
    err = [by_id[i] for i in order if by_id[i]["label"] != -1]
    n_err, n_ok = len(err), len(recs) - len(err)

    def add_row(section, method, group, metric, value, lo="", hi="", it="", n=""):
        rows.append({
            "split": name, "section": section, "method": method, "group": group, "metric": metric,
            "value": round(value, 3 if metric == "auroc" else 1) if value != "" else "",
            "ci_low": round(lo, 3 if metric == "auroc" else 1) if lo != "" else "",
            "ci_high": round(hi, 3 if metric == "auroc" else 1) if hi != "" else "",
            "interval_type": it, "n": n,
        })

    log(f"\n# {name}: {len(recs)} solutions ({n_err} erroneous, {n_ok} correct)\n")
    add_row("sample", "", "all", "n_solutions", len(recs), n=len(recs))
    add_row("sample", "", "all", "n_erroneous", n_err, n=len(recs))
    add_row("sample", "", "all", "n_correct", n_ok, n=len(recs))

    # Solution-level AUROC
    log("## Solution-level AUROC [bootstrap 95% CI] (error = label != -1)\n")
    log("| error score | AUROC |")
    log("|---|---|")
    if n_ok and n_err:
        bs = sbe.boots_of(len(y), y)
        for m in ("ALL", "ALL + PRM", "PRM alone"):
            p = scores[m]
            v = roc_auc_score(y, p)
            lo, hi = sbe.ci([roc_auc_score(y[i], p[i]) for i in bs])
            add_row("detection", m, "all", "auroc", v, lo, hi, "95% CI", len(y))
            log(f"| {m} | {v:.3f} [{lo:.3f}, {hi:.3f}] |")
        dd = [roc_auc_score(y[i], scores["ALL + PRM"][i]) - roc_auc_score(y[i], scores["ALL"][i]) for i in bs]
        v = roc_auc_score(y, scores["ALL + PRM"]) - roc_auc_score(y, scores["ALL"])
        lo, hi = sbe.ci(dd)
        deltas.append({"split": name, "section": "detection", "method": "ALL + PRM", "vs": "ALL", "group": "all",
                       "metric": "auroc", "delta": round(v, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3), "n": len(y)})
        log(f"\nALL + PRM minus ALL: {v:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    # Step-level localisation
    methods = ["always-middle", "PRM first below t", "(b)", "(b) + PRM", "(f')", "probe alone", "(f') + probe"]
    hits = {m: sbe.hit_arrays(err, steps[m]) for m in methods}
    eb = sbe.boots_of(n_err)
    inv = np.array([bool(s["invisible"]) for s in err])
    log(f"\n## First wrong step on {n_err} erroneous solutions: exact / within one, % [bootstrap 95% CI]\n")
    log(f"invisible first wrong steps: {inv.sum()} of {n_err} ({100 * inv.mean():.1f}%)\n")
    add_row("localisation", "", "erroneous", "invisible_share", 100 * inv.mean(), n=n_err)
    log("| method | exact | within one | exact, invisible | exact, visible |")
    log("|---|---|---|---|---|")
    for m in methods:
        ex, wi = hits[m]
        cells = []
        for metric, a in (("exact", ex), ("within_one", wi)):
            lo, hi = sbe.ci([a[i].mean() for i in eb])
            add_row("localisation", m, "erroneous", metric, a.mean(), lo, hi, "95% CI", n_err)
            cells.append(f"{a.mean():.1f} [{lo:.1f}, {hi:.1f}]")
        for g, mask in (("invisible", inv), ("visible", ~inv)):
            v = ex[mask].mean() if mask.any() else float("nan")
            add_row("localisation", m, g, "exact", v if mask.any() else "", n=int(mask.sum()))
            cells.append(f"{v:.1f} (n={mask.sum()})" if mask.any() else "-")
        log(f"| {m} | " + " | ".join(cells) + " |")

    log("\n## Paired differences, exact match, points [bootstrap 95% CI]\n")
    log("| comparison | all erroneous | invisible | visible |")
    log("|---|---|---|---|")
    for a_m, b_m in (("(f') + probe", "(f')"), ("(f') + probe", "always-middle"), ("(f')", "always-middle"),
                     ("(b)", "always-middle"), ("(f')", "(b)")):
        cells = []
        for g, mask in (("erroneous", np.ones(n_err, bool)), ("invisible", inv), ("visible", ~inv)):
            da = hits[a_m][0][mask] - hits[b_m][0][mask]
            if not mask.any():
                cells.append("-")
                continue
            gb = sbe.boots_of(int(mask.sum()))
            lo, hi = sbe.ci([da[i].mean() for i in gb])
            deltas.append({"split": name, "section": "localisation", "method": a_m, "vs": b_m, "group": g,
                           "metric": "exact", "delta": round(da.mean(), 1), "ci_low": round(lo, 1),
                           "ci_high": round(hi, 1), "n": int(mask.sum())})
            cells.append(f"{da.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
        log(f"| {a_m} minus {b_m} | " + " | ".join(cells) + " |")

    # Protocol F1
    lab = [{"id": r["id"], "label": r["label"]} for r in recs]
    combos = [("PRM alone", "PRM first below t", thresholds["prm_alone_flag"]),
              ("ALL + PRM", "(f')", thresholds["all_prm_fp_flag"]),
              ("ALL + PRM", "(f') + probe", thresholds["all_prm_probe_flag"])]
    log("\n## ProcessBench protocol (thresholds chosen on prm800k_train only): F1 [95% CI] (acc_err / acc_corr), % flagged\n")
    log("| error score | step rule | threshold | F1 | acc erroneous | acc correct | flagged |")
    log("|---|---|---|---|---|---|---|")
    ab = sbe.boots_of(len(recs))
    f1_by = {}
    for sc, rule, t in combos:
        fl = np.array([s > t for s in scores[sc]])
        st = [steps[rule].get(i) for i in order]
        ae, ac, f1 = metrics(lab, list(fl), st)
        bf = []
        for idx in ab:
            sub = [lab[i] for i in idx]
            if not any(s["label"] == -1 for s in sub) or all(s["label"] == -1 for s in sub):
                continue
            bf.append(metrics(sub, list(fl[idx]), [st[i] for i in idx])[2])
        lo, hi = sbe.ci(bf)
        f1_by[(sc, rule)] = (f1, fl, st)
        mname = f"{sc} + {rule}" if sc != "PRM alone" else "PRM alone"
        add_row("protocol", mname, "all", "f1", f1, lo, hi, "95% CI", len(recs))
        add_row("protocol", mname, "all", "acc_erroneous", ae, n=n_err)
        add_row("protocol", mname, "all", "acc_correct", ac if n_ok else "", n=n_ok)
        add_row("protocol", mname, "all", "flagged_pct", 100 * fl.mean(), n=len(recs))
        add_row("protocol", mname, "all", "threshold", "", n="")
        rows[-1]["value"] = round(t, 4)
        log(f"| {sc} | {rule} | {t:.4f} | {f1:.1f} [{lo:.1f}, {hi:.1f}] | {ae:.1f} | {ac:.1f} | {100 * fl.mean():.1f} |")

    f_a, fl_a, st_a = f1_by[("ALL + PRM", "(f') + probe")]
    f_b, fl_b, st_b = f1_by[("ALL + PRM", "(f')")]
    bd = []
    for idx in ab:
        sub = [lab[i] for i in idx]
        if not any(s["label"] == -1 for s in sub) or all(s["label"] == -1 for s in sub):
            continue
        bd.append(metrics(sub, list(fl_a[idx]), [st_a[i] for i in idx])[2]
                  - metrics(sub, list(fl_b[idx]), [st_b[i] for i in idx])[2])
    lo, hi = sbe.ci(bd)
    deltas.append({"split": name, "section": "protocol", "method": "ALL + PRM + (f') + probe",
                   "vs": "ALL + PRM + (f')", "group": "all", "metric": "f1",
                   "delta": round(f_a - f_b, 1), "ci_low": round(lo, 1), "ci_high": round(hi, 1), "n": len(recs)})
    log(f"\nALL + PRM + (f') + probe minus ALL + PRM + (f'), F1: {f_a - f_b:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    return rows, deltas


def _load_processbench():
    prm = {i: r["step_scores"] for i, r in _jsonl_by_id("data/processed/prm_skywork_steps.jsonl").items()}
    lp = _jsonl_by_id("data/processed/step_token_logprob.jsonl")
    recs = []
    for sp in PB_SPLITS:
        for r in load_pb_split(sp, "")["recs"]:
            r["prm_mean"] = float(np.mean(prm[r["id"]]))
            recs.append(r)
    sols, _ = sl.load()
    for s in sols:
        s["invisible"] = not any(step_signals(s["s3_steps"][s["label"]],
                                              _jsonl_by_id(f"data/processed/s4_{s['split']}.jsonl")[s["id"]]["sympy"]["steps"][s["label"]]))
        for j, (row, pf) in enumerate(zip(s["rows"], prm_step_features(prm[s["id"]]))):
            row.update({**pf, **{k: lp[s["id"]][k][j] for k in LP}})
    H = pe.load_hidden("data/processed/step_hidden_states.npz")[SETTING]
    return recs, sols, H, prm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/prm800k_eval.csv")
    ap.add_argument("--delta-out", default="results/prm800k_eval_delta.csv")
    ap.add_argument("--log", default="results/logs/prm800k_eval.txt")
    ap.add_argument("--summary-json", default="results/prm800k_model_summary.json")
    ap.add_argument("--save-model", default="data/processed/prm800k_trained_model.joblib")
    ap.add_argument("--eval-external", nargs="*", default=[])
    a = ap.parse_args()
    warnings.filterwarnings("ignore")

    lines = []
    log = lambda x="": (print(x, flush=True), lines.append(x))
    log("===== Training frozen system architecture on PRM800K (phase2_train) and evaluating on phase2_test")

    tr_recs, tr_sols, tr_H, tr_prm = load_split("prm800k_train")
    models, oof_scores, oof_steps = train_on_prm800k(tr_recs, tr_sols, tr_H, tr_prm)
    log(f"Trained thresholds on prm800k_train: {models['thresholds']}")

    all_rows, all_deltas = [], []
    r, dl = evaluate_split("prm800k_train_cv5", tr_recs, tr_sols, oof_scores, oof_steps, models["thresholds"], log)
    all_rows += r
    all_deltas += dl

    te_recs, te_sols, te_H, te_prm = load_split("prm800k_test")
    te_scores, te_steps = apply_prm800k_models(models, te_recs, te_sols, te_H, te_prm)
    r, dl = evaluate_split("prm800k_test", te_recs, te_sols, te_scores, te_steps, models["thresholds"], log)
    all_rows += r
    all_deltas += dl

    for ext in a.eval_external:
        if ext == "processbench":
            er, es, eH, eprm = _load_processbench()
        else:
            er, es, eH, eprm = sbe.benchmark(ext)
        escores, esteps = apply_prm800k_models(models, er, es, eH, eprm)
        r, dl = evaluate_split(f"transfer_{ext}", er, es, escores, esteps, models["thresholds"], log)
        all_rows += r
        all_deltas += dl

    for path, rr in ((a.out, all_rows), (a.delta_out, all_deltas)):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
        log(f"-> {path}")

    if a.save_model:
        import joblib
        os.makedirs(os.path.dirname(a.save_model) or ".", exist_ok=True)
        joblib.dump(models, a.save_model)
        log(f"-> {a.save_model}")

    if a.summary_json:
        summary = {
            "train_n": len(tr_recs),
            "train_erroneous": sum(r["label"] != -1 for r in tr_recs),
            "test_n": len(te_recs),
            "test_erroneous": sum(r["label"] != -1 for r in te_recs),
            "thresholds": models["thresholds"],
            "score_features": SCORES,
            "step_features": {"(b)": STEP_RULES["(b)"], "(b) + PRM": STEP_RULES["(b) + PRM"],
                              "(f')": FP, "(f') + probe": FP + ["probe"]},
            "probe_setting": SETTING,
        }
        with open(a.summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        log(f"-> {a.summary_json}")

    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
