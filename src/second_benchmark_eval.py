"""Second benchmark: the frozen final system (configs/final_system.json), trained once on our 1,300 ProcessBench problems
and applied UNCHANGED to MR-GSM8K and Hard2Verify. No tuning on the new benchmarks.

PRE-REGISTERED READING (verbatim): the probe "transfers" to a new benchmark if (f') + probe beats (f') by at least +3
points exact match with the paired interval above zero, and beats always-middle.

Frozen models (fitted on ProcessBench only; every hyper-parameter from the config / the committed code):
  error scores   ALL and ALL + PRM mean: StandardScaler + LR(C=1, max_iter 5000) fitted on all 1,300 problems.
                 PRM alone: 1 - mean Skywork step score (no model).
  step models    (b), (b) + PRM, (f') = (b) + PRM + LP: the hazard LR fitted on steps 0 .. first wrong step of all 777
                 erroneous ProcessBench solutions; first-error rule.
  (f') + probe   probe (layer 19, mean over the step's tokens; StandardScaler -> PCA 64 -> LR C=0.1) fitted on all 777;
                 the stacked LR is fitted on ProcessBench rows whose probe feature is out-of-fold (inner StratifiedKFold(5,
                 shuffle, seed 0) by split, as in src/probe_eval.py); new-benchmark steps get the full probe's log-odds.
  always-middle  step (n - 1) // 2.
Protocol (flag if error score > threshold, then the step rule; F1 of acc on erroneous and acc on correct):
  thresholds were chosen on ProcessBench GSM8K only, as committed: ALL + PRM + (f') 0.4582 (results/final_protocol.csv);
  PRM alone flag 0.3421 with 'first step below 0.5348' (results/protocol_prm_alone.csv); ALL + PRM + (f') + probe: the
  GSM8K-chosen threshold of the committed fold-seed-0 out-of-fold run (recomputed here; its mean F1 must equal the committed
  57.5 in results/probe_protocol.csv).
Intervals: bootstrap 95% (2000 resamples, seed 0) over the benchmark's solutions (AUROC: both classes in each resample;
step metrics: the erroneous solutions; paired differences use the same resamples).
Invisible first wrong step: the true step has no key number (Stage 3) and no SymPy-checked equation (Stage 4).

Usage:
  python src/second_benchmark_eval.py [--benches mr_gsm8k hard2verify]
Writes results/second_benchmark.csv, results/second_benchmark_delta.csv, results/logs/second_benchmark.txt
"""
import argparse, csv, json, os, warnings
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from error_analysis import step_signals
from evaluate_all import SPLITS, load as load_split
from processbench_protocol import gsm8k_threshold, metrics
from prm_feature_eval import first_below, prm_step_features
from stage7_evaluate import ALL, MODELS, matrix
from step_features_eval import LP, VARIANTS
from transfer_loso import fit_steps, predict_steps
import final_protocol as fp
import probe_eval as pe
import second_benchmark_data as d
import step_localisation_learned as sl

P = "data/processed"
SETTING = "mid_mean"
N_BOOT = 2000
BASE = VARIANTS["(b)"]
STEP_RULES = {"(b)": BASE, "(b) + PRM": VARIANTS["(b) + PRM"], "(f')": VARIANTS["(f') (b) + PRM + LP"]}
FP = VARIANTS["(f') (b) + PRM + LP"]
SCORES = {"ALL": ALL, "ALL + PRM": fp.SCORES["ALL + PRM mean"]}
T_ALL_PRM_FP = 0.4582                      # results/final_protocol.csv, ALL + PRM mean, (f'), GSM8K-chosen
T_PRM_FLAG, T_PRM_STEP = 0.3421, 0.5348    # results/protocol_prm_alone.csv / protocol_prm_alone.COMMITTED_STEP_T
COMMITTED_PROBE_MEAN_F1 = 57.5             # results/probe_protocol.csv
# secondary reading, set before the Hard2Verify result was seen
SECONDARY = {"hard2verify": "SECONDARY READING (set before the Hard2Verify result): on invisible first wrong steps, "
                            "(f') + probe beats (f') by at least +4 points exact match with the paired interval above zero."}
NAMES = {"mr_gsm8k": "MR-GSM8K", "mr_gsm8k_500": "MR-GSM8K (500)", "hard2verify": "Hard2Verify"}
READING = ("PRE-REGISTERED READING: the probe \"transfers\" to a new benchmark if (f') + probe beats (f') by at least +3 "
           "points exact match with the paired interval above zero, and beats always-middle.")


def jsonl_by_id(path):
    return {r["id"]: r for r in d.read_jsonl(path)}


def step_rows(s3, s4, pb, claims, prm, lp):
    """Step feature rows exactly as the committed pipeline builds them (no label)."""
    rows = sl.step_features(s3["steps"], s4["sympy"]["steps"], pb["steps"], claims, {})
    for j, (row, pf) in enumerate(zip(rows, prm_step_features(prm))):
        row.update({**pf, **{k: lp[k][j] for k in LP}})
    return rows


# ------------------------------------------------------------------ ProcessBench (training) side
def processbench():
    prm = {i: r["step_scores"] for i, r in jsonl_by_id(f"{P}/prm_skywork_steps.jsonl").items()}
    lp = jsonl_by_id(f"{P}/step_token_logprob.jsonl")
    recs = []
    for sp in SPLITS:
        for r in load_split(sp, "")["recs"]:
            r["prm_mean"] = float(np.mean(prm[r["id"]]))
            recs.append(r)
    sols, _ = sl.load()
    for s in sols:
        for j, (row, pf) in enumerate(zip(s["rows"], prm_step_features(prm[s["id"]]))):
            row.update({**pf, **{k: lp[s["id"]][k][j] for k in LP}})
    H = pe.load_hidden(f"{P}/step_hidden_states.npz")[SETTING]
    return recs, sols, H, prm


def fit_frozen(recs, sols, H):
    y = np.array([r["label"] != -1 for r in recs], dtype=int)
    score_models = {n: MODELS["LR"]().fit(matrix(recs, f), y) for n, f in SCORES.items()}
    idx = np.arange(len(sols))
    step_models = {n: fit_steps(sols, idx, f) for n, f in STEP_RULES.items()}
    probe = pe.fit_probe(sols, idx, H)
    oof = pe.oof_probe(sols, idx, H, 0)                     # inner 5-fold, seed 0, stratified by split
    work = [dict(s, rows=[dict(r, probe=float(z)) for r, z in zip(s["rows"], oof[s["id"]])]) for s in sols]
    stacked = fit_steps(work, idx, FP + ["probe"])
    return score_models, step_models, probe, stacked


def probe_protocol_threshold(recs, sols, H):
    """GSM8K-chosen flag threshold for ALL + PRM + (f') + probe, from the committed fold-seed-0 out-of-fold run."""
    from stage7_evaluate import boot_idx, evaluate_set
    y = np.array([r["label"] != -1 for r in recs], dtype=int)
    p = evaluate_set(matrix(recs, SCORES["ALL + PRM"]), y, "LR", boot_idx(y))["p"]
    _, stacked = pe.run_seed(sols, H, 0)
    ps = [{"id": r["id"], "split": r["split"], "label": r["label"], "score": float(q), "steps": {"s": stacked.get(r["id"])}}
          for r, q in zip(recs, p)]
    t = gsm8k_threshold(ps, "s")
    f1 = [metrics(ss, [s["score"] > t for s in ss], [s["steps"]["s"] for s in ss])[2]
          for ss in ([s for s in ps if s["split"] == sp] for sp in SPLITS)]
    return t, round(float(np.mean(f1)), 1)


# ------------------------------------------------------------------ benchmark side
def benchmark(bench):
    pa = d.paths(bench)
    raw = {r["id"]: r for r in d.read_jsonl(pa["raw"])}
    pb, s3, s4, s7 = (jsonl_by_id(pa[k]) for k in ("pb", "s3", "s4", "s7"))
    prm = {i: r["step_scores"] for i, r in jsonl_by_id(pa["prm"]).items()}
    lp = jsonl_by_id(pa["lp"])
    n_claims = defaultdict(lambda: defaultdict(int))
    for c in d.read_jsonl(pa["claims"]):
        n_claims[c["id"]][c["step"]] += 1
    H = {i: np.load(f"{pa['hidden']}/{i}.npz")[SETTING] for i in raw}
    recs, sols = [], []
    for i, rw in raw.items():
        r = dict(s7[i], split=bench, prm_mean=float(np.mean(prm[i])))
        recs.append(r)
        n = len(pb[i]["steps"])
        assert len(s3[i]["steps"]) == len(s4[i]["sympy"]["steps"]) == len(prm[i]) == len(lp[i]["lp_mean"]) == H[i].shape[0] == n, i
        assert s7[i]["label"] == s3[i]["label"] == rw["label"]
        inv = None
        if rw["label"] != -1:
            key, sym = step_signals(s3[i]["steps"][rw["label"]], s4[i]["sympy"]["steps"][rw["label"]])
            inv = not key and not sym
        sols.append({"id": i, "split": bench, "label": rw["label"], "n": n, "question_type": rw["question_type"],
                     "generator": rw["generator"], "invisible": inv,
                     "rows": step_rows(s3[i], s4[i], pb[i], n_claims[i], prm[i], lp[i])})
    return recs, sols, H, prm


def apply_frozen(models, recs, sols, H, prm):
    score_models, step_models, probe, stacked = models
    scores = {n: score_models[n].predict_proba(matrix(recs, f))[:, 1] for n, f in SCORES.items()}
    scores["PRM alone"] = np.array([1.0 - float(np.mean(prm[r["id"]])) for r in recs])
    steps = {n: {s["id"]: predict_steps(m, s, STEP_RULES[n]) for s in sols} for n, m in step_models.items()}
    steps["always-middle"] = {s["id"]: (s["n"] - 1) // 2 for s in sols}
    steps["(f') + probe"] = {}
    for s in sols:
        z = pe.probe_logit(probe, H[s["id"]])
        w = dict(s, rows=[dict(r, probe=float(v)) for r, v in zip(s["rows"], z)])
        steps["(f') + probe"][s["id"]] = predict_steps(stacked, w, FP + ["probe"])
    steps["PRM first below t"] = {s["id"]: first_below(prm[s["id"]], T_PRM_STEP) for s in sols}
    return scores, steps


def boots_of(n, need_both=None):
    rng = np.random.default_rng(0)
    out = []
    while len(out) < N_BOOT:
        idx = rng.integers(0, n, n)
        if need_both is None or 0 < need_both[idx].sum() < n:
            out.append(idx)
    return out


def ci(vals):
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def hit_arrays(err, pred):
    lab = np.array([s["label"] for s in err])
    q = np.array([-10 if pred[s["id"]] is None else pred[s["id"]] for s in err])
    return 100 * (q == lab).astype(float), 100 * (np.abs(q - lab) <= 1).astype(float)


def evaluate(bench, recs, sols, scores, steps, t_probe, log):
    rows, deltas = [], []
    name = NAMES[bench]
    y = np.array([r["label"] != -1 for r in recs], dtype=int)
    by_id = {s["id"]: s for s in sols}
    order = [r["id"] for r in recs]
    err = [by_id[i] for i in order if by_id[i]["label"] != -1]
    n_err, n_ok = len(err), len(recs) - len(err)
    row = lambda section, method, group, metric, value, lo="", hi="", it="", n="": rows.append(
        {"benchmark": bench, "section": section, "method": method, "group": group, "metric": metric,
         "value": round(value, 3 if metric == "auroc" else 1) if value != "" else "",
         "ci_low": round(lo, 3 if metric == "auroc" else 1) if lo != "" else "",
         "ci_high": round(hi, 3 if metric == "auroc" else 1) if hi != "" else "", "interval_type": it, "n": n})
    log(f"\n# {name}: {len(recs)} solutions ({n_err} erroneous, {n_ok} correct)\n")
    row("sample", "", "all", "n_solutions", len(recs), n=len(recs))
    row("sample", "", "all", "n_erroneous", n_err, n=len(recs))
    row("sample", "", "all", "n_correct", n_ok, n=len(recs))

    # solution-level AUROC
    log("## Solution-level AUROC [bootstrap 95% CI] (error = label != -1)\n")
    log("| error score | AUROC |")
    log("|---|---|")
    if n_ok and n_err:
        bs = boots_of(len(y), y)
        for m in ("ALL", "ALL + PRM", "PRM alone"):
            p = scores[m]
            v = roc_auc_score(y, p)
            lo, hi = ci([roc_auc_score(y[i], p[i]) for i in bs])
            row("detection", m, "all", "auroc", v, lo, hi, "95% CI", len(y))
            log(f"| {m} | {v:.3f} [{lo:.3f}, {hi:.3f}] |")
        dd = [roc_auc_score(y[i], scores["ALL + PRM"][i]) - roc_auc_score(y[i], scores["ALL"][i]) for i in bs]
        v = roc_auc_score(y, scores["ALL + PRM"]) - roc_auc_score(y, scores["ALL"])
        lo, hi = ci(dd)
        deltas.append({"benchmark": bench, "section": "detection", "method": "ALL + PRM", "vs": "ALL", "group": "all",
                       "metric": "auroc", "delta": round(v, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3), "n": len(y)})
        log(f"\nALL + PRM minus ALL: {v:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    # first wrong step
    methods = ["always-middle", "(b)", "(b) + PRM", "(f')", "(f') + probe"]
    hits = {m: hit_arrays(err, steps[m]) for m in methods}
    eb = boots_of(n_err)
    inv = np.array([s["invisible"] for s in err])
    log(f"\n## First wrong step on the {n_err} erroneous solutions: exact / within one, % [bootstrap 95% CI]\n")
    log(f"invisible first wrong steps (no key number, no SymPy-checked equation): {inv.sum()} of {n_err} "
        f"({100 * inv.mean():.1f}%)\n")
    row("localisation", "", "erroneous", "invisible_share", 100 * inv.mean(), n=n_err)
    log("| method | exact | within one | exact, invisible | exact, visible |")
    log("|---|---|---|---|---|")
    for m in methods:
        ex, wi = hits[m]
        cells = []
        for metric, a in (("exact", ex), ("within_one", wi)):
            lo, hi = ci([a[i].mean() for i in eb])
            row("localisation", m, "erroneous", metric, a.mean(), lo, hi, "95% CI", n_err)
            cells.append(f"{a.mean():.1f} [{lo:.1f}, {hi:.1f}]")
        for g, mask in (("invisible", inv), ("visible", ~inv)):
            v = ex[mask].mean() if mask.any() else float("nan")
            row("localisation", m, g, "exact", v if mask.any() else "", n=int(mask.sum()))
            cells.append(f"{v:.1f} (n={mask.sum()})")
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
            gb = boots_of(int(mask.sum()))
            lo, hi = ci([da[i].mean() for i in gb])
            deltas.append({"benchmark": bench, "section": "localisation", "method": a_m, "vs": b_m, "group": g,
                           "metric": "exact", "delta": round(da.mean(), 1), "ci_low": round(lo, 1), "ci_high": round(hi, 1),
                           "n": int(mask.sum())})
            cells.append(f"{da.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
        log(f"| {a_m} minus {b_m} | " + " | ".join(cells) + " |")

    # breakdowns (descriptive)
    key = "question_type" if d.base(bench) == "mr_gsm8k" else "generator"
    log(f"\n## Exact match by {key.replace('_', ' ')} (descriptive)\n")
    log(f"| {key.replace('_', ' ')} | n erroneous | " + " | ".join(methods) + " |")
    log("|---|---|" + "---|" * len(methods))
    for g in sorted({s[key] for s in err}):
        mask = np.array([s[key] == g for s in err])
        for m in methods:
            row("localisation", m, f"{key}={g}", "exact", hits[m][0][mask].mean(), n=int(mask.sum()))
        log(f"| {g} | {mask.sum()} | " + " | ".join(f"{hits[m][0][mask].mean():.1f}" for m in methods) + " |")

    # protocol
    lab = [{"id": r["id"], "label": r["label"]} for r in recs]
    combos = [("PRM alone", "PRM first below t", T_PRM_FLAG), ("ALL + PRM", "(f')", T_ALL_PRM_FP),
              ("ALL + PRM", "(f') + probe", t_probe)]
    log("\n## ProcessBench protocol, GSM8K-chosen thresholds from ProcessBench: F1 [bootstrap 95% CI] "
        "(acc erroneous / acc correct), % flagged\n")
    log("| error score | step rule | threshold | F1 | acc erroneous | acc correct | flagged |")
    log("|---|---|---|---|---|---|---|")
    ab = boots_of(len(recs))
    f1_by = {}
    for sc, rule, t in combos:
        fl = np.array([s > t for s in scores[sc]])
        st = [steps[rule][i] for i in order]
        ae, ac, f1 = metrics(lab, list(fl), st)
        bf = []
        for idx in ab:
            sub = [lab[i] for i in idx]
            if not any(s["label"] == -1 for s in sub) or all(s["label"] == -1 for s in sub):
                continue
            bf.append(metrics(sub, list(fl[idx]), [st[i] for i in idx])[2])
        lo, hi = ci(bf)
        f1_by[(sc, rule)] = (f1, fl, st)
        mname = f"{sc} + {rule}" if sc != "PRM alone" else "PRM alone"
        row("protocol", mname, "all", "f1", f1, lo, hi, "95% CI", len(recs))
        row("protocol", mname, "all", "acc_erroneous", ae, n=n_err)
        row("protocol", mname, "all", "acc_correct", ac if n_ok else "", n=n_ok)
        row("protocol", mname, "all", "flagged_pct", 100 * fl.mean(), n=len(recs))
        row("protocol", mname, "all", "threshold", "", n="")
        rows[-1]["value"] = round(t, 4)
        log(f"| {sc} | {rule} | {t:.4f} | {f1:.1f} [{lo:.1f}, {hi:.1f}] | {ae:.1f} | {ac:.1f} | {100 * fl.mean():.1f} |")
    f_a, fl_a, st_a = f1_by[("ALL + PRM", "(f') + probe")]
    f_b, fl_b, st_b = f1_by[("ALL + PRM", "(f')")]
    bd = []
    for idx in ab:
        sub = [lab[i] for i in idx]
        if not any(s["label"] == -1 for s in sub) or all(s["label"] == -1 for s in sub):
            continue
        bd.append(metrics(sub, list(fl_a[idx]), [st_a[i] for i in idx])[2] - metrics(sub, list(fl_b[idx]), [st_b[i] for i in idx])[2])
    lo, hi = ci(bd)
    deltas.append({"benchmark": bench, "section": "protocol", "method": "ALL + PRM + (f') + probe", "vs": "ALL + PRM + (f')",
                   "group": "all", "metric": "f1", "delta": round(f_a - f_b, 1), "ci_low": round(lo, 1), "ci_high": round(hi, 1),
                   "n": len(recs)})
    log(f"\nALL + PRM + (f') + probe minus ALL + PRM + (f'), F1: {f_a - f_b:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    if bench == "hard2verify":
        log("NOTE: Hard2Verify has only 42 correct solutions, so acc correct and F1 are imprecise.")

    # pre-registered reading
    dprobe = next(x for x in deltas if x["section"] == "localisation" and x["method"] == "(f') + probe" and x["vs"] == "(f')"
                  and x["group"] == "erroneous")
    dmid = next(x for x in deltas if x["section"] == "localisation" and x["method"] == "(f') + probe"
                and x["vs"] == "always-middle" and x["group"] == "erroneous")
    c1 = dprobe["delta"] >= 3 and dprobe["ci_low"] > 0
    c2 = dmid["delta"] > 0 and dmid["ci_low"] > 0
    inconclusive = dprobe["delta"] > 0 and dprobe["ci_low"] <= 0
    if c1 and c2:
        verdict = "TRANSFERS"
    elif inconclusive:
        verdict = "is CONSISTENT WITH TRANSFER, NOT CONCLUSIVE AT THIS SAMPLE SIZE (neither a pass nor a failure)"
    else:
        verdict = "DOES NOT TRANSFER"
    width = dprobe["ci_high"] - dprobe["ci_low"]
    log(f"\n{READING}")
    log("ADDED RULE (set before the MR-GSM8K result): if the point estimate of (f') + probe minus (f') is positive but the "
        "paired interval includes zero, it is reported as \"consistent with transfer, not conclusive at this sample size\", "
        "not as a pass or a failure.")
    log(f"  (f') + probe minus (f'): {dprobe['delta']:+.1f} [{dprobe['ci_low']:+.1f}, {dprobe['ci_high']:+.1f}], interval "
        f"width {width:.1f} points, {n_err} erroneous solutions -> {'MET' if c1 else 'NOT MET'} (needs >= +3 and lower bound > 0)")
    row("reading", "(f') + probe minus (f')", "erroneous", "interval_width", width, n=n_err)
    row("reading", "(f') + probe", "erroneous", "inconclusive", float(inconclusive and not (c1 and c2)), n=n_err)
    log(f"  (f') + probe minus always-middle: {dmid['delta']:+.1f} [{dmid['ci_low']:+.1f}, {dmid['ci_high']:+.1f}] -> "
        f"{'MET' if c2 else 'NOT MET'} (beats: difference > 0 with lower bound > 0)")
    log(f"  => {name}: the probe {verdict}")
    row("reading", "(f') + probe", "erroneous", "transfers", float(c1 and c2), n=n_err)
    dfm = next(x for x in deltas if x["section"] == "localisation" and x["method"] == "(f')" and x["vs"] == "always-middle"
               and x["group"] == "erroneous")
    near = dfm["ci_low"] <= 0
    log(f"  whole system: (f') minus always-middle {dfm['delta']:+.1f} [{dfm['ci_low']:+.1f}, {dfm['ci_high']:+.1f}] -> "
        + ("the whole step system is NOT distinguishable from always-middle on this benchmark"
           if near else "the step system stays above always-middle"))
    row("reading", "(f')", "erroneous", "near_always_middle", float(near), n=n_err)
    # plain statement when the primary estimate is near zero (|difference| < 1 point of exact match)
    if abs(dprobe["delta"]) < 1:
        log(f"  NOTE: the point estimate {dprobe['delta']:+.1f} is NEAR ZERO (|difference| < 1 point)")
    if bench in SECONDARY:
        dinv = next(x for x in deltas if x["section"] == "localisation" and x["method"] == "(f') + probe"
                    and x["vs"] == "(f')" and x["group"] == "invisible")
        c3 = dinv["delta"] >= 4 and dinv["ci_low"] > 0
        log(f"\n{SECONDARY[bench]}")
        log(f"  (f') + probe minus (f') on invisible first wrong steps: {dinv['delta']:+.1f} [{dinv['ci_low']:+.1f}, "
            f"{dinv['ci_high']:+.1f}], {dinv['n']} invisible erroneous solutions -> {'MET' if c3 else 'NOT MET'} "
            "(needs >= +4 and lower bound > 0)")
        row("reading", "(f') + probe", "invisible", "secondary_met", float(c3), n=dinv["n"])
    return rows, deltas


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--benches", nargs="+", default=d.BENCHES)
    ap.add_argument("--out", default="results/second_benchmark.csv")
    ap.add_argument("--delta-out", default="results/second_benchmark_delta.csv")
    ap.add_argument("--log", default="results/logs/second_benchmark.txt")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    lines = []
    log = lambda x="": (print(x, flush=True), lines.append(x))
    log("===== Second benchmark: frozen final system (trained on our 1,300 ProcessBench problems), applied unchanged")
    log(READING)
    recs, sols, H, _ = processbench()
    t_probe, mean_f1 = probe_protocol_threshold(recs, sols, H)
    assert mean_f1 == COMMITTED_PROBE_MEAN_F1, (mean_f1, COMMITTED_PROBE_MEAN_F1)
    log(f"ProcessBench check: the fold-seed-0 ALL + PRM + (f') + probe run reproduces the committed mean F1 {mean_f1}; "
        f"its GSM8K-chosen threshold is {t_probe:.4f}")
    models = fit_frozen(recs, sols, H)
    all_rows, all_deltas = [], []
    for b in a.benches:
        if not os.path.exists(d.paths(b)["s7"]):
            log(f"\n# {NAMES[b]}: NOT EVALUATED (no extracted features; see colab/README_second_benchmark.md)")
            continue
        brecs, bsols, bH, bprm = benchmark(b)
        scores, steps = apply_frozen(models, brecs, bsols, bH, bprm)
        r, dl = evaluate(b, brecs, bsols, scores, steps, t_probe, log)
        all_rows += r
        all_deltas += dl
    if "mr_gsm8k_500" in a.benches and os.path.exists("results/second_benchmark_delta.csv"):
        log("\n# Earlier look (140 problems, a subset of the 500; committed results/second_benchmark_delta.csv), "
            "kept for reference -- the 500-problem result above is the PRIMARY result\n")
        log("| comparison | group | difference [95% CI] | n |")
        log("|---|---|---|---|")
        for r in csv.DictReader(open("results/second_benchmark_delta.csv", encoding="utf-8")):
            if r["benchmark"] == "mr_gsm8k" and r["section"] == "localisation" and r["group"] == "erroneous":
                log(f"| {r['method']} minus {r['vs']} | {r['group']} | {float(r['delta']):+.1f} [{float(r['ci_low']):+.1f}, "
                    f"{float(r['ci_high']):+.1f}] | {r['n']} |")
    for path, rr in ((a.out, all_rows), (a.delta_out, all_deltas)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
        log(f"-> {path}")
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
