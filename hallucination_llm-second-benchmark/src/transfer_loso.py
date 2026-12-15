"""Leave-one-split-out transfer: fit on three splits, predict the fourth (GSM8K, MATH, OlympiadBench, Omni-MATH).

Fixed models, no tuning, the same features and settings as the in-distribution runs; labels are targets only.
Solution level (all 1,300 sampled problems): LR and RF of stage7_evaluate.MODELS fitted once on the three training
splits, AUROC on the held-out split with a bootstrap 95% CI (stage7_evaluate.boot_idx on the held-out labels, as
evaluate_all.transfer_rows); "pooled" = the four held-out prediction sets concatenated (1,300 problems).
  feature sets: ALL, ALL + PRM mean, PRM mean only, semantic entropy only, SelfCheck-NLI-style, Stage 3 only, agreement only
  in-distribution reference: the same feature set's out-of-fold predictions (5-fold x 10, seed 0) within the split
  (pooled: the pooled CV model), recomputed and checked against the committed CSVs; paired bootstrap of
  AUROC(transfer) - AUROC(in-distribution) on the same resamples.
Step level (777 erroneous solutions): variant (b) and (b) + PRM of step_localisation_learned.py (same fixed LR,
training rows up to the true first wrong step, first-error rule) fitted on the erroneous solutions of the three
training splits, predicting every step of the held-out split; always-middle and Stage 3 (forced) baselines; paired
bootstrap (2000 resamples, seed 0) against always-middle.

Usage:
  python src/transfer_loso.py [--out results/transfer_loso.csv] [--log results/logs/transfer_loso.txt]
"""
import argparse, csv, json, os, warnings
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from evaluate_all import AGREE, SPLITS, check_no_leakage, load as load_split, y_of
from evaluate_baselines import selfcheck_scores
from prm_feature_eval import PRM, prm_step_features
from stage7_evaluate import ALL, MODELS, S3, boot_idx, evaluate_set, matrix, paired_delta
import step_localisation_learned as sl

P = "data/processed"
SETS = [("ALL (Stage 4 + 7)", ALL), ("ALL + PRM mean", ALL + ["prm_mean"]), ("PRM mean only", ["prm_mean"]),
        ("semantic entropy only", ["semantic_entropy"]), ("SelfCheck-NLI-style", ["selfcheck_nli"]),
        ("Stage 3 only", S3), ("agreement only", AGREE)]
VARIANT = "(b) position + Stage 3 + SymPy + type"
N_BOOT = 2000


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def loso_folds(splits_of_rows):
    """(held-out split, train indices, test indices): train = every row whose split is not the held-out one."""
    sp = np.asarray(splits_of_rows)
    for s in SPLITS:
        te = np.flatnonzero(sp == s)
        tr = np.flatnonzero(sp != s)
        assert len(te) and not set(tr) & set(te)
        yield s, tr, te


def fit_steps(sols, idx, feats):
    X = np.array([[row[f] for f in feats] for i in idx for row in sols[i]["rows"][:sols[i]["label"] + 1]])
    y = np.array([int(k == sols[i]["label"]) for i in idx for k in range(sols[i]["label"] + 1)])
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X, y)


def predict_steps(clf, sol, feats):
    h = clf.predict_proba(np.array([[row[f] for f in feats] for row in sol["rows"]]))[:, 1]
    assert np.isfinite(h).all(), sol["id"]
    return int(np.argmax(sl.first_error_probs(h)))


def step_hits(sols, pred):
    lab = np.array([s["label"] for s in sols])
    p = np.array([pred[s["id"]] for s in sols])
    return (p == lab).astype(float), (np.abs(p - lab) <= 1).astype(float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/transfer_loso.csv")
    ap.add_argument("--log", default="results/logs/transfer_loso.txt")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    check_no_leakage(SETS)
    prm = {r["id"]: r["step_scores"] for r in read_jsonl(f"{P}/prm_skywork_steps.jsonl")}
    sc = selfcheck_scores(f"{P}/rag_full_nli_B.jsonl")
    recs = []
    for sp in SPLITS:
        for r in load_split(sp, "")["recs"]:
            r["prm_mean"], r["selfcheck_nli"] = float(np.mean(prm[r["id"]])), sc[r["id"]]
            recs.append(r)
    y = y_of(recs, "process_error")
    splits = [r["split"] for r in recs]
    lines, rows, deltas = [], [], []
    log = lambda x="": (print(x, flush=True), lines.append(x))
    log("===== Leave-one-split-out transfer: fit on three splits, predict the fourth; fixed models, no tuning")

    # what shifts between splits
    claims = defaultdict(int)
    for c in read_jsonl(f"{P}/rag_full_claims.jsonl"):
        claims[c["id"]] += 1
    pb = {r["id"]: r for sp in SPLITS for r in read_jsonl(f"{P}/pb_{sp}.jsonl")}
    sols, _ = sl.load()
    from error_analysis import step_signals
    s4 = {r["id"]: r for sp in SPLITS for r in read_jsonl(f"{P}/s4_{sp}.jsonl")}
    log("\n## What shifts between splits (all sampled problems; last two columns erroneous solutions only)\n")
    log("| split | n | error rate | hard (right answer, wrong step) | mean steps | mean characters | claims per solution "
        "| samples truncated % | true step invisible % | mean true step / steps |")
    log("|---|---|---|---|---|---|---|---|---|---|")
    for sp in SPLITS:
        rs = [r for r in recs if r["split"] == sp]
        es = [s for s in sols if s["split"] == sp]
        n_steps = [len(pb[r["id"]]["steps"]) for r in rs]
        chars = [len(pb[r["id"]]["problem"]) + sum(len(s["text"]) for s in pb[r["id"]]["steps"]) for r in rs]
        inv = np.mean([not any(step_signals(s["s3_steps"][s["label"]], s4[s["id"]]["sympy"]["steps"][s["label"]])) for s in es])
        rel = np.mean([s["label"] / len(s["rows"]) for s in es])
        hard = np.mean([r["label"] != -1 and r["final_answer_correct"] is True for r in rs])
        log(f"| {sp} | {len(rs)} | {np.mean([r['label'] != -1 for r in rs]):.2f} | {hard:.2f} | {np.mean(n_steps):.1f} | "
            f"{np.mean(chars):.0f} | {np.mean([claims[r['id']] for r in rs]):.1f} | "
            f"{100 * np.mean([r['truncated_rate'] for r in rs]):.1f} | {100 * inv:.1f} | {rel:.2f} |")

    # solution level
    ref = {}
    for path in ("results/all_splits_auroc.csv", "results/baselines_selfcheck.csv", "results/prm_feature_auroc.csv"):
        for r in csv.DictReader(open(path, encoding="utf-8")):
            if r["target"] == "process_error" and r.get("subset", "all") == "all":
                ref[(r["group"].split(" ")[0], r["feature_set"], r["model"])] = r
    committed_transfer = {(r["test"], r["feature_set"], r["model"]): r
                          for r in csv.DictReader(open("results/all_splits_transfer.csv", encoding="utf-8"))
                          if r["target"] == "process_error" and "+" in r["train"]}
    held = {(fs, m): np.zeros(len(recs)) for fs, _ in SETS for m in MODELS}
    folds = list(loso_folds(splits))
    for s, tr, te in folds:
        for fs, feats in SETS:
            X = matrix(recs, feats)
            for m in MODELS:
                held[(fs, m)][te] = MODELS[m]().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    checked = 0
    for s, tr, te in folds:
        for fs, _ in SETS:
            for m in MODELS:
                c = committed_transfer.get((s, fs, m))
                if c is not None:
                    checked += 1
                    auc = round(roc_auc_score(y[te], held[(fs, m)][te]), 3)
                    if abs(auc - float(c["auroc"])) > (1e-9 if m == "LR" else 0.002):
                        raise SystemExit(f"ERROR: {s} {fs} {m}: {auc} != committed transfer {c['auroc']}")
    log(f"\nheld-out ALL / agreement rows reproduce results/all_splits_transfer.csv ({checked} rows; RF within 0.002)")

    log("\n## Solution level: process-error AUROC [95% CI], logistic regression; in-distribution = within-split 5-fold x 10 "
        "CV (pooled: the pooled CV model); paired difference = transfer - in-distribution [95% CI], * = CI excludes 0\n")
    log("| held-out | feature set | transfer | in-distribution | transfer - in-distribution |")
    log("|---|---|---|---|---|")
    groups = [(s, te) for s, _, te in folds] + [("pooled", np.arange(len(recs)))]
    for g, te in groups:
        yt = y[te]
        boots = boot_idx(yt)
        sub = [recs[i] for i in te]
        for fs, feats in SETS:
            for m in MODELS:
                pt = held[(fs, m)][te]
                pin = evaluate_set(matrix(sub, feats), yt, m, boots)["p"]
                auc_t, auc_i = roc_auc_score(yt, pt), roc_auc_score(yt, pin)
                rc = ref.get((g, fs, m))
                if rc is not None and abs(round(auc_i, 3) - float(rc["auroc"])) > (1e-9 if m == "LR" else 0.002):
                    raise SystemExit(f"ERROR: in-distribution {g} {fs} {m} {auc_i:.3f} != committed {rc['auroc']}")
                b = [roc_auc_score(yt[i], pt[i]) for i in boots]
                bi = [roc_auc_score(yt[i], pin[i]) for i in boots]
                d, lo, hi = paired_delta(yt, pt, pin, boots)
                rows.append({"level": "solution", "held_out": g, "method": fs, "model": m, "n": len(te), "n_pos": int(yt.sum()),
                             "transfer": round(auc_t, 3), "transfer_ci_low": round(np.percentile(b, 2.5), 3),
                             "transfer_ci_high": round(np.percentile(b, 97.5), 3), "in_distribution": round(auc_i, 3),
                             "in_distribution_ci_low": round(np.percentile(bi, 2.5), 3),
                             "in_distribution_ci_high": round(np.percentile(bi, 97.5), 3), "within_one": "", "within_one_ci_low": "",
                             "within_one_ci_high": ""})
                deltas.append({"level": "solution", "held_out": g, "method": fs, "model": m, "metric": "auroc",
                               "comparison": "transfer - in-distribution", "delta": round(d, 3), "ci_low": round(lo, 3),
                               "ci_high": round(hi, 3), "ci_excludes_zero": bool(lo > 0 or hi < 0)})
                if m == "LR":
                    log(f"| {g} | {fs} | {auc_t:.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}] | "
                        f"{auc_i:.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''} |")
    log("in-distribution numbers recomputed and checked against all_splits_auroc / baselines_selfcheck / prm_feature_auroc")

    # step level
    sols_prm = [dict(s, rows=[dict(r, **f) for r, f in zip(s["rows"], prm_step_features(prm[s["id"]]))]) for s in sols]
    variants = {"(b) learned": (sols, sl.VARIANTS[VARIANT]), "(b) + PRM": (sols_prm, sl.VARIANTS[VARIANT] + PRM)}
    pred = {name: {} for name in variants}
    sfolds = list(loso_folds([s["split"] for s in sols]))
    for s, tr, te in sfolds:
        for name, (ss, feats) in variants.items():
            clf = fit_steps(ss, tr, feats)
            for i in te:
                pred[name][ss[i]["id"]] = predict_steps(clf, ss[i], feats)
    for m in ("Stage 3 (forced)", "middle step"):
        pred[m] = {s["id"]: s["baseline"][m] for s in sols}
    seeds_ref = {(r["group"], r["metric"]): r for r in csv.DictReader(open("results/step_localisation_seeds.csv", encoding="utf-8"))}
    prm_ref = {(r["group"], r["method"]): r for r in csv.DictReader(open("results/prm_feature_localisation.csv", encoding="utf-8"))
               if r["section"] == "localisation"}
    log("\n## Step level (erroneous solutions): exact / within one %, held-out split; in-distribution = the committed "
        "5-fold CV mean over 10 seeds; paired difference vs always-middle [95% CI]\n")
    log("| held-out | n | method | exact | within one | in-distribution exact | exact - middle | within one - middle |")
    log("|---|---|---|---|---|---|---|---|")
    sgroups = [(s, [sols[i] for i in te]) for s, _, te in sfolds] + [("pooled", sols)]
    for g, ss in sgroups:
        n = len(ss)
        rng = np.random.default_rng(0)
        boots = [rng.integers(0, n, n) for _ in range(N_BOOT)]
        hm = step_hits(ss, pred["middle step"])
        for name in ("(b) learned", "(b) + PRM", "Stage 3 (forced)", "middle step"):
            ex, wi = step_hits(ss, pred[name])
            ind = {"(b) learned": seeds_ref[(g, "exact")]["b_mean"], "(b) + PRM": prm_ref[(g, "(b) + PRM")]["exact_mean"],
                   "Stage 3 (forced)": seeds_ref[(g, "exact")]["stage3_pct"], "middle step": seeds_ref[(g, "exact")]["middle_pct"]}[name]
            cells = []
            for j, metric in ((0, "exact"), (1, "within_one")):
                a_, b_ = (ex, wi)[j], hm[j]
                bd = [a_[i].mean() - b_[i].mean() for i in boots]
                d, lo, hi = 100 * (a_.mean() - b_.mean()), 100 * np.percentile(bd, 2.5), 100 * np.percentile(bd, 97.5)
                cells.append("" if name == "middle step" else f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]{' *' if lo > 0 or hi < 0 else ''}")
                if name != "middle step":
                    deltas.append({"level": "step", "held_out": g, "method": name, "model": "LR", "metric": metric,
                                   "comparison": "method - always middle", "delta": round(d, 1), "ci_low": round(lo, 1),
                                   "ci_high": round(hi, 1), "ci_excludes_zero": bool(lo > 0 or hi < 0)})
            rows.append({"level": "step", "held_out": g, "method": name, "model": "LR", "n": n, "n_pos": n,
                         "transfer": round(100 * ex.mean(), 1), "transfer_ci_low": "", "transfer_ci_high": "",
                         "in_distribution": ind, "in_distribution_ci_low": "", "in_distribution_ci_high": "",
                         "within_one": round(100 * wi.mean(), 1), "within_one_ci_low": "", "within_one_ci_high": ""})
            log(f"| {g} | {n} | {name} | {100 * ex.mean():.1f} | {100 * wi.mean():.1f} | {ind} | {cells[0]} | {cells[1]} |")

    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    for path, rs in ((a.out, rows), (a.out.replace(".csv", "_delta.csv"), deltas)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        log(f"-> {path}")
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
