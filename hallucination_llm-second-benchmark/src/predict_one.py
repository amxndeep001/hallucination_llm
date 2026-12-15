"""Predict the first wrong step of ONE ProcessBench solution id and print the result as JSON.

A thin wrapper around src/demo_first_wrong_step.py (imported, not changed): the same held-out predictions.
  error_score   ALL (Stage 4 + 7) logistic-regression out-of-fold probability (processbench_protocol.build)
  step          variant (b) localiser, first-error rule, from the fold model for which this solution was HELD OUT;
                a correct solution is never in the localiser's training data, so it uses the model fitted on all
                erroneous solutions ("prediction_model" says which).
Everything under "prediction" is computed without reading the label; the ProcessBench label is reported separately
under "ground_truth".

Only the 1,300 sampled ProcessBench solutions (data/processed) are supported.

Usage (from the repo root):
  python src/predict_one.py ID [--compact]
Exit status 2 and a JSON error on stderr for an unknown id.
"""
import argparse, json, os, sys, warnings

os.environ.setdefault("PYTHONWARNINGS", "ignore")
import demo_first_wrong_step as d
from stage3_align import align


def predict(demo, sid):
    """-> dict for one id. Raises KeyError for an id outside the sampled ProcessBench solutions."""
    if sid not in demo.s3:
        raise KeyError(sid)
    pb, s4 = demo.pb[sid], demo.s4[sid]
    rows = demo.rows_for(sid)
    k, h, q, clf, X = demo.predict_rows(sid, rows)
    steps_s3, _ = align(pb, demo.samples[sid]["samples"])
    per_step = []
    for st, a3 in zip(pb["steps"], steps_s3):
        per_step.append({
            "step": st["idx"],
            "type": st["type"],
            "prob_first_error_here": round(float(q[st["idx"]]), 4),
            "prob_wrong_given_previous_fine": round(float(h[st["idx"]]), 4),
            "stage3_key_numbers": [{"number": str(n), "samples_containing": c, "n_samples": d.N_SAMPLES}
                                   for n, c in demo._shares(pb, sid, a3)],
            "sympy_status": s4["sympy"]["steps"][st["idx"]]["sympy_status"],
        })
    prediction = {
        "error_score": round(float(demo.score[sid]), 4),
        "predicted_first_wrong_step": k,
        "prob_first_error_at_predicted_step": round(float(q[k]), 4),
        "prediction_model": "held-out fold model" if sid in demo.models else "model fitted on all erroneous solutions",
        "why": demo.reason(sid, k, steps_s3, rows, clf, X),
        "steps": per_step,
    }
    lab = demo.s3[sid]["label"]
    if lab == -1:
        truth = {"has_error": False, "first_wrong_step": None, "verdict": None}
    else:
        dist = abs(k - lab)
        truth = {"has_error": True, "first_wrong_step": lab,
                 "verdict": "exact" if dist == 0 else "within one step" if dist == 1 else "miss"}
    return {"id": sid, "split": demo.split_of[sid], "n_steps": len(pb["steps"]), "prediction": prediction,
            "ground_truth": truth}


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description="First-wrong-step prediction for one ProcessBench id, as JSON.")
    ap.add_argument("id")
    ap.add_argument("--compact", action="store_true", help="one-line JSON")
    a = ap.parse_args()
    demo = d.Demo()
    try:
        out = predict(demo, a.id)
    except KeyError:
        json.dump({"error": f"unknown id {a.id!r}: not one of the 1,300 sampled ProcessBench solutions"}, sys.stderr)
        sys.stderr.write("\n")
        raise SystemExit(2)
    print(json.dumps(out, ensure_ascii=False, indent=None if a.compact else 2))
