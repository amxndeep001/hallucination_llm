"""Recompute the frozen final system's headline numbers from configs/final_system.json and the committed intermediate
files, and check them against results/final_summary.csv.

  error score   ALL + PRM mean, pooled out-of-fold AUROC [95% CI]                         (0.916 [0.899, 0.931])
  step model    (f') (b) + PRM + LP, exact and within-one, mean over the config's fold seeds   (43.2, 69.5)
  protocol      ALL + PRM error score + (f') at fold seed 0, GSM8K-chosen threshold, mean F1 over 4 splits   (51.4)
Feature lists, folds, repeats and seeds come from the config (and must equal the code's).

Usage:
  python src/final_system.py [--config configs/final_system.json]
"""
import argparse, csv, json, warnings
import numpy as np
from sklearn.metrics import roc_auc_score
from evaluate_all import SPLITS, load as load_split
from processbench_protocol import gsm8k_threshold, metrics
from prm_feature_eval import prm_step_features
from stage7_evaluate import N_REPEATS, N_SPLITS, SEED, boot_idx, evaluate_set, matrix
from step_features_eval import EMB, LP, VARIANTS
from step_localisation_seeds import cv_first_rule
import final_protocol as fp
import step_localisation_learned as sl

P = "data/processed"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f) if r}


def compute(config_path="configs/final_system.json"):
    warnings.filterwarnings("ignore")
    cfg = json.load(open(config_path, encoding="utf-8"))
    es, sm = cfg["error_score"], cfg["step_model"]
    assert es["features"] == fp.SCORES["ALL + PRM mean"], "config error-score features differ from the code"
    assert sm["features"] == VARIANTS["(f') (b) + PRM + LP"], "config step features differ from the code"
    assert (es["cv"]["n_splits"], es["cv"]["n_repeats"], es["cv"]["random_state"]) == (N_SPLITS, N_REPEATS, SEED)
    assert sm["cv"]["n_splits"] == sl.N_FOLDS

    prm = {i: r["step_scores"] for i, r in read_jsonl(f"{P}/prm_skywork_steps.jsonl").items()}
    lp = read_jsonl(f"{P}/step_token_logprob.jsonl")
    emb = read_jsonl(f"{P}/step_embed_support.jsonl")
    recs = []
    for sp in SPLITS:
        for r in load_split(sp, "")["recs"]:
            r["prm_mean"] = float(np.mean(prm[r["id"]]))
            recs.append(r)
    y = np.array([r["label"] != -1 for r in recs], dtype=int)
    res = evaluate_set(matrix(recs, es["features"]), y, "LR", boot_idx(y))
    auc = (round(roc_auc_score(y, res["p"]), 3), round(res["ci_low"], 3), round(res["ci_high"], 3))

    sols, _ = sl.load()
    for s in sols:
        pf = prm_step_features(prm[s["id"]])
        for j, row in enumerate(s["rows"]):
            row.update({**pf[j], **{k: lp[s["id"]][k][j] for k in LP}, **{k: emb[s["id"]][k][j] for k in EMB}})
    lab = {s["id"]: s["label"] for s in sols}
    ex, wi, seed0 = [], [], None
    for sd in sm["cv"]["fold_seeds_reported"]:
        pr = cv_first_rule(sols, sm["features"], sd)
        ex.append(100 * np.mean([pr[i] == lab[i] for i in lab]))
        wi.append(100 * np.mean([abs(pr[i] - lab[i]) <= 1 for i in lab]))
        if sd == sm["cv"]["fold_seed_for_protocol"]:
            seed0 = pr

    psols = [{"id": r["id"], "split": r["split"], "label": r["label"], "score": float(q), "steps": {"f": seed0.get(r["id"])}}
             for r, q in zip(recs, res["p"])]
    t = gsm8k_threshold(psols, "f")
    f1s = []
    for sp in SPLITS:
        ss = [s for s in psols if s["split"] == sp]
        f1s.append(metrics(ss, [s["score"] > t for s in ss], [s["steps"]["f"] for s in ss])[2])
    return {"det.auroc.all_prm.pooled": auc, "loc.exact.f_prime.pooled": round(float(np.mean(ex)), 1),
            "loc.within_one.f_prime.pooled": round(float(np.mean(wi)), 1),
            "protocol.f1.all_prm.f_prime.gsm8k_thr.mean": round(float(np.mean(f1s)), 1)}


def committed():
    by = {r["key"]: r for r in csv.DictReader(open("results/final_summary.csv", encoding="utf-8"))}
    out = {"det.auroc.all_prm.pooled": tuple(float(by["det.auroc.all_prm.pooled"][c]) for c in ("value", "ci_low", "ci_high"))}
    for k in ("loc.exact.f_prime.pooled", "loc.within_one.f_prime.pooled", "protocol.f1.all_prm.f_prime.gsm8k_thr.mean"):
        out[k] = float(by[k]["value"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final_system.json")
    a = ap.parse_args()
    got, ref = compute(a.config), committed()
    bad = []
    for k in ref:
        ok = got[k] == ref[k]
        bad += [] if ok else [k]
        print(f"{'OK  ' if ok else 'DIFF'} {k}: recomputed {got[k]}  committed {ref[k]}")
    raise SystemExit(f"{len(bad)} headline numbers differ: {bad}" if bad else 0)
