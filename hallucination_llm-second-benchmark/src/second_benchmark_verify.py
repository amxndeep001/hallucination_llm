"""Check that the one-model-at-a-time forward pass reproduces the earlier extraction exactly.

20 MR-GSM8K solutions of the committed 140 whose features were written by the earlier code (both models loaded at
once): their PRM step scores, token log-prob features and hidden states are recomputed with the current
second_benchmark_extract.forward (PRM pass, model freed, then the Qwen pass) into a scratch directory, compared
with the committed / local files, and the frozen models (trained on the 1,300 ProcessBench problems) are applied to
both feature versions: error-score probabilities (ALL + PRM, PRM alone), per-step hazards of (b), (b) + PRM, (f') and
(f') + probe, probe log-odds, and the predicted first wrong steps.

Usage:  python src/second_benchmark_verify.py [--n 20] [--scratch DIR]
Writes results/logs/second_benchmark_verify.txt
"""
import argparse, os, shutil, tempfile, warnings
import numpy as np
import second_benchmark_data as d
import second_benchmark_eval as ev
import second_benchmark_extract as ex
import probe_eval as pe
from stage7_evaluate import matrix

BENCH = "mr_gsm8k"


def frozen_outputs(models, bench_paths):
    """Probabilities and predictions of the frozen models on one feature version."""
    old = d.paths
    d.paths = lambda b: bench_paths
    try:
        recs, sols, H, prm = ev.benchmark(BENCH)
    finally:
        d.paths = old
    score_models, step_models, probe, stacked = models
    out = {"score ALL + PRM": score_models["ALL + PRM"].predict_proba(matrix(recs, ev.SCORES["ALL + PRM"]))[:, 1],
           "score PRM alone": np.array([1 - np.mean(prm[r["id"]]) for r in recs])}
    for s in sols:
        for n, m in step_models.items():
            out.setdefault(f"hazards {n}", []).extend(
                m.predict_proba(np.array([[row[f] for f in ev.STEP_RULES[n]] for row in s["rows"]]))[:, 1])
        z = pe.probe_logit(probe, H[s["id"]])
        out.setdefault("probe log-odds", []).extend(z)
        w = [dict(r, probe=float(v)) for r, v in zip(s["rows"], z)]
        out.setdefault("hazards (f') + probe", []).extend(
            stacked.predict_proba(np.array([[row[f] for f in ev.FP + ["probe"]] for row in w]))[:, 1])
    steps = ev.apply_frozen(models, recs, sols, H, prm)[1]
    return {k: np.asarray(v) for k, v in out.items()}, steps


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--scratch", default=None)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    lines = []
    log = lambda x="": (print(x, flush=True), lines.append(x))
    pa = d.paths(BENCH)
    in_sample = {r["id"] for r in d.read_jsonl(pa["pb"])}
    ids = [r["id"] for r in d.read_jsonl(pa["prm"]) if r["id"] in in_sample][:a.n]      # earliest written: earlier code
    scratch = a.scratch or tempfile.mkdtemp()
    sp = {**pa, "pb": f"{scratch}/pb.jsonl", "raw": f"{scratch}/raw.jsonl", "prm": f"{scratch}/prm.jsonl",
          "lp": f"{scratch}/lp.jsonl", "hidden": f"{scratch}/hidden"}
    for k in ("pb", "raw"):
        d.write_jsonl(sp[k], [r for r in d.read_jsonl(pa[k]) if r["id"] in ids])
    log(f"===== Verification: one-model-at-a-time forward pass vs the earlier extraction, {len(ids)} MR-GSM8K solutions")
    log(f"ids: {', '.join(ids)}")
    old = d.paths
    d.paths = lambda b: sp
    try:
        ex.forward(BENCH, 0, "cpu")
    finally:
        d.paths = old
    new_prm = {r["id"]: r for r in d.read_jsonl(sp["prm"])}
    new_lp = {r["id"]: r for r in d.read_jsonl(sp["lp"])}
    old_prm = {r["id"]: r for r in d.read_jsonl(pa["prm"]) if r["id"] in ids}
    old_lp = {r["id"]: r for r in d.read_jsonl(pa["lp"]) if r["id"] in ids}
    same_prm = sum(new_prm[i] == old_prm[i] for i in ids)
    same_lp = sum(new_lp[i] == old_lp[i] for i in ids)
    same_h, maxdiff = 0, 0.0
    for i in ids:
        x, y = np.load(f"{sp['hidden']}/{i}.npz"), np.load(f"{pa['hidden']}/{i}.npz")
        same_h += all(np.array_equal(x[k], y[k]) for k in y.files)
        maxdiff = max(maxdiff, max(float(np.max(np.abs(x[k].astype(np.float32) - y[k].astype(np.float32)))) for k in y.files))
    log("\n## Features (exact equality per solution)\n")
    log("| feature file | identical | of |")
    log("|---|---|---|")
    log(f"| PRM step scores | {same_prm} | {len(ids)} |")
    log(f"| token log-prob features (lp_mean, lp_min, lp_num_mean, lp_n_num, lp_delta) | {same_lp} | {len(ids)} |")
    log(f"| hidden states (4 matrices, float16) | {same_h} | {len(ids)} |  (max abs difference {maxdiff:g})")

    recs, sols, H, _ = ev.processbench()
    models = ev.fit_frozen(recs, sols, H)
    # earlier features: the committed files restricted to these ids
    op = {**sp, "prm": f"{scratch}/old_prm.jsonl", "lp": f"{scratch}/old_lp.jsonl", "hidden": f"{scratch}/old_hidden"}
    d.write_jsonl(op["prm"], [old_prm[i] for i in ids])
    d.write_jsonl(op["lp"], [old_lp[i] for i in ids])
    os.makedirs(op["hidden"], exist_ok=True)
    for i in ids:
        shutil.copy2(f"{pa['hidden']}/{i}.npz", f"{op['hidden']}/{i}.npz")
    o_old, st_old = frozen_outputs(models, op)
    o_new, st_new = frozen_outputs(models, sp)
    log("\n## Frozen-model outputs on the earlier vs the recomputed features\n")
    log("| output | values | identical | max abs difference |")
    log("|---|---|---|---|")
    ok = same_prm == same_lp == same_h == len(ids)
    for k in o_old:
        eq = np.array_equal(o_old[k], o_new[k])
        ok &= eq
        log(f"| {k} | {len(o_old[k])} | {'yes' if eq else 'NO'} | {float(np.max(np.abs(o_old[k] - o_new[k]))):g} |")
    for k in st_old:
        eq = st_old[k] == st_new[k]
        ok &= eq
        log(f"| predicted first wrong step, {k} | {len(st_old[k])} | {'yes' if eq else 'NO'} | |")
    log(f"\nRESULT: {'all features and all probabilities are IDENTICAL' if ok else 'DIFFERENCES FOUND'}")
    with open("results/logs/second_benchmark_verify.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    raise SystemExit(0 if ok else 1)
