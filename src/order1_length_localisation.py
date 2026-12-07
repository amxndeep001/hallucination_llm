"""Order-1, addition G: length sensitivity of LOCALISATION.

Rule (order1_rules_G_loc.md, committed before this ran): flag a length bin when its pooled exact-match for (f') + probe
(layer 19, mean pooling, 10 seeds averaged) is more than 5 points below the overall pooled exact-match of the same method
(52.0). Report the same for (f') alone (overall 43.2) and for always-middle.

Nothing is re-implemented: predictions come from the committed code, imported unchanged:
  (f')           step_localisation_seeds.cv_first_rule(sols, probe_eval.FP, seed)        (as in probe_eval.py)
  (f') + probe   probe_eval.run_seed(sols, H['mid_mean'], seed)[1]                       (leakage-free stacking)
  always-middle  sol['baseline']['middle step']                                           (step_localisation_learned)
Step rows get the PRM / token log-prob / embedding-support features exactly as in probe_eval.py __main__.
STOP unless pooled exact-match reproduces 43.2 ((f')) and 52.0 ((f') + probe) within 0.1.

Bins: edges are the quartiles over all 1,300 problems used by the detection analysis (order1_experiments.py, section G):
np.unique(np.quantile(v, [0, .25, .5, .75, 1])), bin = searchsorted(edges, v, 'right') - 1 clipped, i.e. [e0,e1), [e1,e2),
[e2,e3), [e3,e4]. Length = n_steps, and solution tokens (prm_skywork_steps n_tokens). Applied to the 777 erroneous problems.
Per bin: n, exact and within-one per method (per-problem hits averaged over the 10 seeds), 95% percentile bootstrap over
problems (2,000 resamples, seed 0), invisible-step share (error_analysis.step_signals, as in probe_eval.py).

Usage (from the repo root): python src/order1_length_localisation.py
"""
import csv, json, os, sys, warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from error_analysis import step_signals
from evaluate_all import SPLITS
from prm_feature_eval import prm_step_features
from probe_eval import FP, load_hidden, read_jsonl, run_seed
from step_features_eval import EMB, LP
from step_localisation_seeds import cv_first_rule
import step_localisation_learned as sl

P, OUT = "data/processed", "results_order1"
SEEDS = list(range(10))
COMMITTED = {"(f')": 43.2, "(f') + probe": 52.0}
METHODS = ["always-middle", "(f')", "(f') + probe"]
MARGIN, N_BOOT = 5.0, 2000


def bin_edges(v_all):
    return np.unique(np.quantile(v_all, [0, .25, .5, .75, 1]))


def bin_of(v, edges):
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    os.makedirs(OUT, exist_ok=True)
    H = load_hidden(f"{P}/step_hidden_states.npz")["mid_mean"]
    prm_all = read_jsonl(f"{P}/prm_skywork_steps.jsonl")
    prm = {i: r["step_scores"] for i, r in prm_all.items()}
    lp = read_jsonl(f"{P}/step_token_logprob.jsonl")
    emb = read_jsonl(f"{P}/step_embed_support.jsonl")
    sols, _ = sl.load()
    for s in sols:                                         # same row features as probe_eval.py __main__
        pf = prm_step_features(prm[s["id"]])
        for j, row in enumerate(s["rows"]):
            row.update({**pf[j], **{k: lp[s["id"]][k][j] for k in LP}, **{k: emb[s["id"]][k][j] for k in EMB}})
        assert H[s["id"]].shape[0] == len(s["rows"]), s["id"]
    s4 = {r["id"]: r for sp in SPLITS for r in map(json.loads, open(f"{P}/s4_{sp}.jsonl", encoding="utf-8"))}
    invisible = {s["id"]: not any(step_signals(s["s3_steps"][s["label"]], s4[s["id"]]["sympy"]["steps"][s["label"]]))
                 for s in sols}

    pred = {m: {} for m in METHODS}
    for sd in SEEDS:
        pred["(f')"][sd] = cv_first_rule(sols, FP, sd)
        pred["(f') + probe"][sd] = run_seed(sols, H, sd)[1]
        pred["always-middle"][sd] = {s["id"]: s["baseline"]["middle step"] for s in sols}
        print(f"seed {sd} done", flush=True)

    # per-problem predictions
    n_tok = {i: r["n_tokens"] for i, r in prm_all.items()}
    with open(f"{OUT}/per_problem_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "domain", "n_steps", "n_tokens", "true_first_error_step", "invisible", "seed",
                    "pred_always_middle", "pred_fprime", "pred_fprime_probe"])
        for sd in SEEDS:
            for s in sols:
                w.writerow([s["id"], s["split"], len(s["rows"]), n_tok[s["id"]], s["label"], int(invisible[s["id"]]), sd,
                            pred["always-middle"][sd][s["id"]], pred["(f')"][sd][s["id"]], pred["(f') + probe"][sd][s["id"]]])

    # per-problem hits averaged over seeds
    lab = np.array([s["label"] for s in sols])
    ex, wi = {}, {}
    for m in METHODS:
        q = np.array([[pred[m][sd][s["id"]] for s in sols] for sd in SEEDS])
        ex[m], wi[m] = (q == lab).mean(0), (np.abs(q - lab) <= 1).mean(0)
    overall = {m: 100 * ex[m].mean() for m in METHODS}
    print("overall pooled exact: " + ", ".join(f"{m} {overall[m]:.2f}" for m in METHODS))
    for m, ref in COMMITTED.items():
        if abs(round(overall[m], 1) - ref) > 0.1:
            raise SystemExit(f"STOP: {m} pooled exact {overall[m]:.2f} does not reproduce committed {ref} within 0.1")
    ref_overall = {"always-middle": overall["always-middle"], **COMMITTED}   # the rule's reference values

    # bins: edges from all 1,300 problems (as in the detection analysis)
    pb = {r["id"]: r for sp in SPLITS for r in read_jsonl(f"{P}/pb_{sp}.jsonl").values()}
    all_ids = sorted(set(pb) & set(prm_all) & set(lp) & {r["id"] for sp in SPLITS for r in read_jsonl(f"{P}/s7_{sp}.jsonl").values()})
    assert len(all_ids) == 1300 and {s["id"] for s in sols} <= set(all_ids)   # same 1,300 as order1_experiments.py
    lengths = {"n_steps": (np.array([len(pb[i]["steps"]) for i in all_ids], float),
                           np.array([len(s["rows"]) for s in sols], float)),
               "solution tokens": (np.array([n_tok[i] for i in all_ids], float),
                                   np.array([n_tok[s["id"]] for s in sols], float))}
    inv = np.array([invisible[s["id"]] for s in sols], float)
    rows, flags = [], []
    rng = np.random.default_rng(0)
    for lname, (v_all, v) in lengths.items():
        edges = bin_edges(v_all)
        b = bin_of(v, edges)
        groups = [(f"[{edges[k]:.0f}, {edges[k + 1]:.0f}" + ("]" if k == len(edges) - 2 else ")"), np.flatnonzero(b == k))
                  for k in range(len(edges) - 1)] + [("all", np.arange(len(sols)))]
        for gname, idx in groups:
            n = len(idx)
            boots = [idx[rng.integers(0, n, n)] for _ in range(N_BOOT)]
            row = {"length": lname, "bin": gname, "n": n, "invisible_share_pct": round(100 * inv[idx].mean(), 1)}
            for m in METHODS:
                for metric, h in (("exact", ex[m]), ("within_one", wi[m])):
                    lo, hi = np.percentile([100 * h[bi].mean() for bi in boots], [2.5, 97.5])
                    row[f"{m} {metric}"] = round(100 * h[idx].mean(), 1)
                    row[f"{m} {metric} ci_low"], row[f"{m} {metric} ci_high"] = round(lo, 1), round(hi, 1)
                if gname != "all":
                    fl = 100 * ex[m][idx].mean() < ref_overall[m] - MARGIN
                    row[f"{m} flag"] = "FLAG" if fl else ""
                    if fl:
                        flags.append((lname, gname, m))
                else:
                    row[f"{m} flag"] = ""
            rows.append(row)
    with open(f"{OUT}/length_localisation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\n| length | bin | n | invisible % | " + " | ".join(f"{m} exact [CI] / within-one" for m in METHODS) + " |")
    print("|---|---|---|---|" + "---|" * len(METHODS))
    for r in rows:
        cells = [f"{r[f'{m} exact']:.1f} [{r[f'{m} exact ci_low']:.1f}, {r[f'{m} exact ci_high']:.1f}] / "
                 f"{r[f'{m} within_one']:.1f}{' FLAG' if r[f'{m} flag'] else ''}" for m in METHODS]
        print(f"| {r['length']} | {r['bin']} | {r['n']} | {r['invisible_share_pct']:.1f} | " + " | ".join(cells) + " |")
    print("\nreference overall (rule): " + ", ".join(f"{m} {ref_overall[m]:.1f}" for m in METHODS))
    print("flagged: " + ("; ".join(f"{l} {g} {m}" for l, g, m in flags) if flags else "none"))
