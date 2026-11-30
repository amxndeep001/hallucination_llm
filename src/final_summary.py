"""Master list of every number the paper cites -> results/final_summary.csv.

Every value is READ from a committed result file, never retyped: each row stores its source file, a selector (a JSON
object of column == value filters that must match exactly one row, or for a text log a regex and group numbers),
and the column(s) the value and the interval come from. The value is copied as the exact string in the source.
interval_type says what the interval is: "95% CI", "seed range" (min-max over 10 fold seeds) or empty.
tests/test_final_summary.py re-reads every row from its source and checks it.

Usage:
  python src/final_summary.py [--out results/final_summary.csv]
"""
import argparse, csv, json, re

SPLITS = ["gsm8k", "math", "olympiadbench", "omnimath"]
POOLED = "pooled (gsm8k + math + olympiadbench + omnimath)"
COLS = ["key", "description", "value", "ci_low", "ci_high", "interval_type", "source_file", "selector", "value_column",
        "ci_low_column", "ci_high_column"]


def select(path, selector):
    """Rows of a CSV matching every column == value of selector; must be exactly one."""
    with open(path, encoding="utf-8", newline="") as f:
        hits = [r for r in csv.DictReader(f) if all(r.get(k) == v for k, v in selector.items())]
    if len(hits) != 1:
        raise ValueError(f"{path} {selector}: {len(hits)} matching rows")
    return hits[0]


def read_text(path, selector):
    """For a text log: selector = {"regex": ..., "groups": [value, low, high]} on the file content."""
    m = re.search(selector["regex"], open(path, encoding="utf-8").read(), re.M)
    if not m:
        raise ValueError(f"{path}: regex not found")
    return [m.group(g) if g else "" for g in selector["groups"]]


def lookup(spec):
    """-> (value, ci_low, ci_high) as strings from the source file."""
    if spec["source_file"].endswith(".txt"):
        return tuple(read_text(spec["source_file"], spec["selector"]))
    r = select(spec["source_file"], spec["selector"])
    return (r[spec["value_column"]], r[spec["ci_low_column"]] if spec["ci_low_column"] else "",
            r[spec["ci_high_column"]] if spec["ci_high_column"] else "")


def specs():
    out = []

    def add(key, desc, src, sel, val, lo="", hi="", itype=""):
        out.append({"key": key, "description": desc, "source_file": src, "selector": sel, "value_column": val,
                    "ci_low_column": lo, "ci_high_column": hi, "interval_type": itype})

    # 1. solution-level detection, process-error AUROC, logistic regression
    det = [("all", "results/all_splits_auroc.csv", "ALL (Stage 4 + 7)", None),
           ("all_prm", "results/prm_feature_auroc.csv", "ALL + PRM mean", "all"),
           ("prm_mean", "results/prm_feature_auroc.csv", "PRM mean only", "all"),
           ("semantic_entropy", "results/baselines_selfcheck.csv", "semantic entropy only", "all"),
           ("selfcheck_nli", "results/baselines_selfcheck.csv", "SelfCheck-NLI-style", "all"),
           ("stage3", "results/all_splits_auroc.csv", "Stage 3 only", None),
           ("agreement", "results/all_splits_auroc.csv", "agreement only", None)]
    for short, src, fs, subset in det:
        for g in SPLITS + [POOLED]:
            sel = {"group": g, "target": "process_error", "feature_set": fs, "model": "LR"}
            if subset:
                sel["subset"] = subset
            gk = "pooled" if g == POOLED else g
            add(f"det.auroc.{short}.{gk}", f"process-error AUROC, {fs}, LR, in-distribution CV, {gk}", src, sel,
                "auroc", "ci_low", "ci_high", "95% CI")
    add("det.auroc.all.hard_pooled", "process-error AUROC, ALL, hard subset (right answer), pooled", "results/all_splits_hard.csv",
        {"group": POOLED, "target": "process_error", "feature_set": "ALL (Stage 4 + 7)", "model": "LR"},
        "auroc", "ci_low", "ci_high", "95% CI")
    add("det.auroc.all_prm.hard_pooled", "process-error AUROC, ALL + PRM mean, hard subset, pooled", "results/prm_feature_auroc.csv",
        {"subset": "hard", "group": POOLED, "feature_set": "ALL + PRM mean", "model": "LR"}, "auroc", "ci_low", "ci_high", "95% CI")
    for es, short in (("ALL", "all"), ("ALL + PRM mean", "all_prm"), ("ALL + PRM mean + LP mean", "all_prm_lp")):
        add(f"det.auroc.{short}.pooled_final", f"pooled out-of-fold AUROC of the error score {es} (final_protocol)",
            "results/final_protocol.csv", {"kind": "error score AUROC", "error_score": es}, "auroc", "ci_low", "ci_high", "95% CI")
    add("det.delta.all_prm_lp_minus_all_prm.pooled", "paired AUROC difference, ALL + PRM + LP mean minus ALL + PRM mean, pooled",
        "results/final_protocol.csv", {"kind": "error score AUROC paired difference"}, "auroc", "ci_low", "ci_high", "95% CI")

    # 2. localisation (erroneous solutions)
    for m, short in (("first step", "always_first"), ("middle step", "always_middle"), ("Stage 3 (forced)", "stage3_forced"),
                     ("chance", "chance")):
        for g in SPLITS + ["pooled"]:
            for metric in ("exact", "within_one"):
                ci = ("", "", "") if short == "chance" else (f"{metric}_ci_low", f"{metric}_ci_high", "95% CI")
                add(f"loc.{metric}.{short}.{g}", f"first-wrong-step {metric.replace('_', ' ')} %, {m}, {g}",
                    "results/step_localisation_with_B.csv", {"group": g, "method": m}, f"{metric}_pct", *ci)
    variants = [("(b)", "b"), ("(e) (b) + EMB", "e"), ("(f) (b) + LP", "f"), ("(g) (b) + EMB + LP", "g"), ("(b) + PRM", "b_prm"),
                ("(e') (b) + PRM + EMB", "e_prime"), ("(f') (b) + PRM + LP", "f_prime"), ("(g') (b) + PRM + EMB + LP", "g_prime")]
    for v, short in variants:
        for g in SPLITS + ["pooled"]:
            add(f"loc.exact.{short}.{g}", f"exact match %, {v}, first-error rule, mean over 10 fold seeds, {g}",
                "results/step_features_localisation.csv", {"section": "localisation", "variant": v, "group": g},
                "exact_mean", "exact_min", "exact_max", "seed range")
            add(f"loc.within_one.{short}.{g}", f"within-one %, {v}, mean over 10 fold seeds, {g}",
                "results/step_features_localisation.csv", {"section": "localisation", "variant": v, "group": g}, "within_one_mean")
        for vis in ("invisible", "visible"):
            add(f"loc.exact_{vis}.{short}.pooled", f"exact match % on {vis} true first wrong steps, {v}, pooled",
                "results/step_features_localisation.csv", {"section": f"exact, {vis} true step", "variant": v, "group": "pooled"},
                "exact_mean")
    for g in SPLITS + ["pooled"]:
        add(f"err.invisible_share.{g}", f"% of erroneous solutions whose true first wrong step has no key number and no SymPy check, {g}",
            "results/error_analysis.csv", {"section": "1 visibility of true first wrong step", "group": g, "metric": "c_invisible"}, "pct")

    # 3. transfer (leave one split out)
    for fs, short in [(d[2], d[0]) for d in det]:
        for g in SPLITS + ["pooled"]:
            sel = {"level": "solution", "held_out": g, "method": fs, "model": "LR"}
            add(f"transfer.auroc.{short}.{g}", f"process-error AUROC, {fs}, fitted on the other three splits, held-out {g}",
                "results/transfer_loso.csv", sel, "transfer", "transfer_ci_low", "transfer_ci_high", "95% CI")
    for m, short in (("(b) learned", "b"), ("(b) + PRM", "b_prm"), ("Stage 3 (forced)", "stage3_forced"), ("middle step", "always_middle")):
        for g in SPLITS + ["pooled"]:
            sel = {"level": "step", "held_out": g, "method": m}
            add(f"transfer.exact.{short}.{g}", f"exact match %, {m}, fitted on the other three splits, held-out {g}",
                "results/transfer_loso.csv", sel, "transfer")
            add(f"transfer.within_one.{short}.{g}", f"within-one %, {m}, held-out {g}", "results/transfer_loso.csv", sel, "within_one")
    for g in SPLITS + ["pooled"]:
        add(f"transfer.exact.f_prime.{g}", f"exact match %, (f') (b) + PRM + LP, fitted on the other three splits, held-out {g}",
            "results/step_features_localisation.csv",
            {"section": "transfer (leave one split out)", "variant": "(f') (b) + PRM + LP", "group": g}, "exact_mean")

    # 4. negative results: source B and the RAG pilot
    for fs, short in (("B only", "b_only"), ("ALL + B", "all_plus_b")):
        add(f"neg.b.auroc.{short}.pooled", f"process-error AUROC, {fs}, pooled", "results/ablation_with_B.csv",
            {"subset": "all", "group": POOLED, "target": "process_error", "feature_set": fs, "model": "LR"},
            "auroc", "ci_low", "ci_high", "95% CI")
    add("neg.b.delta.all_plus_b_minus_all.pooled", "paired AUROC difference, ALL + B minus ALL, pooled",
        "results/ablation_with_B_delta.csv", {"group": POOLED, "subset": "all", "model": "LR"},
        "delta_auroc", "delta_ci_low", "delta_ci_high", "95% CI")
    for src_, score in (("A", "1-min_pe"), ("A2", "1-min_pe"), ("B", "1-min_pe"), ("C", "n_fail"), ("D-bm25", "1-min_pe"),
                        ("D-bge", "1-min_pe")):
        add(f"neg.rag_pilot.auroc.{src_}", f"RAG pilot, source {src_} ({score}), solution AUROC on TEST (n = 74)",
            "results/rag_pilot_eval.csv", {"section": "auroc", "source": src_, "score": score, "group": "TEST all"},
            "value", "ci_low", "ci_high", "95% CI")

    # 5. retrieval audit (source D), verdicts made by Claude
    pct = r"\s+(\d+\.\d)% \[\s*(\d+\.\d)%,\s*(\d+\.\d)%\]"
    row = r"^ALL\s+50" + pct + pct + pct
    for k, short in ((1, "precision_at_1"), (4, "hit_at_5"), (7, "precision_at_5")):
        add(f"audit.{short}", f"retrieval audit (50 rows, verdicts by Claude), {short.replace('_', ' ')} %, all rows",
            "results/logs/rag_retrieval_precision.txt", {"regex": row, "groups": [k, k + 1, k + 2]}, "", "", "", "95% CI")

    # 6. ProcessBench protocol F1
    for rule, short in (("(b) learned, first-error rule", "b"), ("Stage 3 (forced)", "stage3_forced"), ("middle step", "always_middle")):
        for mode, ms in (("GSM8K-chosen threshold", "gsm8k_thr"), ("per-split threshold (upper bound)", "split_thr")):
            for g in SPLITS + ["pooled", "mean of 4 splits"]:
                gk = "mean" if g == "mean of 4 splits" else g
                add(f"protocol.f1.all.{short}.{ms}.{gk}", f"ProcessBench-protocol F1, error score ALL, step rule {rule}, {mode}, {g}",
                    "results/processbench_protocol.csv", {"step_rule": rule, "threshold_mode": mode, "group": g}, "f1")
    final_combos = [("ALL + PRM mean", "(b)"), ("ALL + PRM mean", "(b) + PRM"), ("ALL + PRM mean", "(f') (b) + PRM + LP"),
                    ("ALL + PRM mean + LP mean", "(b)"), ("ALL + PRM mean + LP mean", "(b) + PRM"),
                    ("ALL + PRM mean + LP mean", "(f') (b) + PRM + LP")]
    for es, rule in final_combos:
        esk = {"ALL + PRM mean": "all_prm", "ALL + PRM mean + LP mean": "all_prm_lp"}[es]
        rk = {"(b)": "b", "(b) + PRM": "b_prm", "(f') (b) + PRM + LP": "f_prime"}[rule]
        for mode, ms in (("GSM8K-chosen threshold", "gsm8k_thr"), ("per-split threshold (upper bound)", "split_thr")):
            for g in SPLITS + ["pooled", "mean of 4 splits"]:
                gk = "mean" if g == "mean of 4 splits" else g
                add(f"protocol.f1.{esk}.{rk}.{ms}.{gk}", f"ProcessBench-protocol F1, error score {es}, step rule {rule}, {mode}, {g}",
                    "results/final_protocol.csv", {"kind": "protocol", "error_score": es, "step_rule": rule, "threshold_mode": mode,
                                                   "group": g}, "f1")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/final_summary.csv")
    a = ap.parse_args()
    rows = []
    for s in specs():
        v, lo, hi = lookup(s)
        rows.append({**{k: s[k] for k in ("key", "description")}, "value": v, "ci_low": lo, "ci_high": hi,
                     "interval_type": s["interval_type"] if (lo or hi) else "", "source_file": s["source_file"],
                     "selector": json.dumps(s["selector"], ensure_ascii=False), "value_column": s["value_column"],
                     "ci_low_column": s["ci_low_column"], "ci_high_column": s["ci_high_column"]})
    keys = [r["key"] for r in rows]
    assert len(keys) == len(set(keys)), "duplicate keys"
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} numbers from {len({r['source_file'] for r in rows})} result files -> {a.out}")
