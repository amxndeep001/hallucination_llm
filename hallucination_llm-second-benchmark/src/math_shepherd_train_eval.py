"""Train the frozen system architecture (ALL + PRM detector, (f') + probe localiser) on Math-Shepherd
and evaluate on held-out math_shepherd_test (plus optional cross-dataset transfer on prm800k_test).

No ProcessBench or PRM800K labels or thresholds are used anywhere in training or calibration:
  - Solution detector: StandardScaler + LogisticRegression(C=1, max_iter=5000) for ALL and ALL + PRM mean,
    plus raw PRM alone (1 - mean step score).
  - Step localiser: hazard LR trained on prefix steps 0 .. y of erroneous math_shepherd_train solutions for
    (b), (b) + PRM, (f'), probe alone [L19, mean], and (f') + probe [L19, mean] (with inner 5-fold OOF
    probe stacking on math_shepherd_train so the stacked localiser has zero stacking leakage).
  - Thresholds:
      t_prm_step   maximising exact match of 'first step below t' on math_shepherd_train erroneous solutions.
      t_flag       maximising ProcessBench-protocol F1 on math_shepherd_train out-of-fold predictions.

Usage:
  python src/math_shepherd_train_eval.py [--out results/math_shepherd_eval.csv]
        [--delta-out results/math_shepherd_eval_delta.csv] [--log results/logs/math_shepherd_eval.txt]
        [--save-model data/processed/math_shepherd_trained_model.joblib]
        [--eval-external prm800k_test]
"""
import argparse, csv, json, os, warnings
from collections import defaultdict
import numpy as np

from error_analysis import step_signals
import math_shepherd_data as msd
import prm800k_train_eval as p8e
import second_benchmark_eval as sbe


def _jsonl_by_id(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f) if r}


def load_split(split):
    """Load extracted features for math_shepherd_train or math_shepherd_test in the pipeline's exact record formats."""
    pa = msd.paths(split)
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
    H = {i: np.load(f"{pa['hidden']}/{i}.npz")[p8e.SETTING] for i in raw}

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
            "question_type": rw.get("question_type", "MATH"),
            "generator": rw.get("generator", "math_shepherd_mistral"),
            "invisible": inv,
            "rows": sbe.step_rows(s3[i], s4[i], pb[i], n_claims[i], prm[i], lp[i]),
        })
    return recs, sols, H, prm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/math_shepherd_eval.csv")
    ap.add_argument("--delta-out", default="results/math_shepherd_eval_delta.csv")
    ap.add_argument("--log", default="results/logs/math_shepherd_eval.txt")
    ap.add_argument("--summary-json", default="results/math_shepherd_model_summary.json")
    ap.add_argument("--save-model", default="data/processed/math_shepherd_trained_model.joblib")
    ap.add_argument("--eval-external", nargs="*", default=["prm800k_test"])
    a = ap.parse_args()
    warnings.filterwarnings("ignore")

    lines = []
    log = lambda x="": (print(x, flush=True), lines.append(x))
    log("===== Training frozen system architecture on Math-Shepherd (math_shepherd_train) and evaluating on math_shepherd_test")

    tr_recs, tr_sols, tr_H, tr_prm = load_split("math_shepherd_train")
    models, oof_scores, oof_steps = p8e.train_on_prm800k(tr_recs, tr_sols, tr_H, tr_prm)
    log(f"Trained thresholds on math_shepherd_train: {models['thresholds']}")

    all_rows, all_deltas = [], []
    r, dl = p8e.evaluate_split("math_shepherd_train_cv5", tr_recs, tr_sols, oof_scores, oof_steps, models["thresholds"], log)
    all_rows += r
    all_deltas += dl

    te_recs, te_sols, te_H, te_prm = load_split("math_shepherd_test")
    te_scores, te_steps = p8e.apply_prm800k_models(models, te_recs, te_sols, te_H, te_prm)
    r, dl = p8e.evaluate_split("math_shepherd_test", te_recs, te_sols, te_scores, te_steps, models["thresholds"], log)
    all_rows += r
    all_deltas += dl

    for ext in a.eval_external:
        if ext in ("prm800k_test", "prm800k_train"):
            pa_ext = p8e.p8d.paths(ext)
            if not os.path.exists(pa_ext["s7"]) or not os.path.isdir(pa_ext["hidden"]):
                continue
            er, es, eH, eprm = p8e.load_split(ext)
        elif ext == "processbench":
            er, es, eH, eprm = p8e._load_processbench()
        else:
            er, es, eH, eprm = sbe.benchmark(ext)
        escores, esteps = p8e.apply_prm800k_models(models, er, es, eH, eprm)
        r, dl = p8e.evaluate_split(f"transfer_ms_to_{ext}", er, es, escores, esteps, models["thresholds"], log)
        all_rows += r
        all_deltas += dl

    # Also evaluate PRM800K-trained model zero-shot on math_shepherd_test if available
    prm_model_path = "data/processed/prm800k_trained_model.joblib"
    if os.path.exists(prm_model_path):
        import joblib
        prm_models = joblib.load(prm_model_path)
        pscores, psteps = p8e.apply_prm800k_models(prm_models, te_recs, te_sols, te_H, te_prm)
        r, dl = p8e.evaluate_split("transfer_prm800k_to_math_shepherd_test", te_recs, te_sols,
                                   pscores, psteps, prm_models["thresholds"], log)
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
            "train_gsm8k": sum(s["question_type"] == "GSM8K" for s in tr_sols),
            "train_math": sum(s["question_type"] == "MATH" for s in tr_sols),
            "test_n": len(te_recs),
            "test_erroneous": sum(r["label"] != -1 for r in te_recs),
            "test_gsm8k": sum(s["question_type"] == "GSM8K" for s in te_sols),
            "test_math": sum(s["question_type"] == "MATH" for s in te_sols),
            "thresholds": models["thresholds"],
            "score_features": p8e.SCORES,
            "step_features": {"(b)": p8e.STEP_RULES["(b)"], "(b) + PRM": p8e.STEP_RULES["(b) + PRM"],
                              "(f')": p8e.FP, "(f') + probe": p8e.FP + ["probe"]},
            "probe_setting": p8e.SETTING,
        }
        with open(a.summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        log(f"-> {a.summary_json}")

    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
