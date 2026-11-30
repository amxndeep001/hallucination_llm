"""Addendum to results/final_summary.csv (which stays unchanged): the PRM-alone ProcessBench-protocol rows.

Same columns and rules as src/final_summary.py: every value is read from results/protocol_prm_alone.csv by a selector
that matches exactly one row; tests/test_final_summary_prm_alone.py re-reads each one.

Usage:
  python src/final_summary_prm_alone.py [--out results/final_summary_prm_alone.csv]
"""
import argparse, csv, json
from final_summary import COLS, lookup

SRC = "results/protocol_prm_alone.csv"
SPLITS = ["gsm8k", "math", "olympiadbench", "omnimath"]


def specs():
    out = [{"key": "det.auroc.prm_mean_raw.pooled", "description": "pooled AUROC of 1 - mean PRM step score, no fitted model",
            "source_file": SRC, "selector": {"kind": "error score AUROC"}, "value_column": "auroc",
            "ci_low_column": "ci_low", "ci_high_column": "ci_high", "interval_type": "95% CI"}]
    for rule, rk in (("PRM alone: first below t", "first_below"), ("PRM alone: largest drop", "largest_drop")):
        for mode, ms in (("GSM8K-chosen threshold", "gsm8k_thr"), ("per-split threshold (upper bound)", "split_thr")):
            for g in SPLITS + ["pooled", "mean of 4 splits"]:
                gk = "mean" if g == "mean of 4 splits" else g
                for col in (("f1", "acc_erroneous", "acc_correct") if g != "mean of 4 splits" else ("f1",)):
                    out.append({"key": f"protocol.{col}.prm_alone.{rk}.{ms}.{gk}",
                                "description": f"ProcessBench protocol {col}, PRM alone (no fitted model), {rule}, {mode}, {g}",
                                "source_file": SRC, "selector": {"kind": "protocol", "step_rule": rule, "threshold_mode": mode,
                                                                 "group": g},
                                "value_column": col, "ci_low_column": "", "ci_high_column": "", "interval_type": ""})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/final_summary_prm_alone.csv")
    a = ap.parse_args()
    rows = []
    for s in specs():
        v, lo, hi = lookup(s)
        rows.append({"key": s["key"], "description": s["description"], "value": v, "ci_low": lo, "ci_high": hi,
                     "interval_type": s["interval_type"] if (lo or hi) else "", "source_file": s["source_file"],
                     "selector": json.dumps(s["selector"]), "value_column": s["value_column"],
                     "ci_low_column": s["ci_low_column"], "ci_high_column": s["ci_high_column"]})
    master = {r["key"] for r in csv.DictReader(open("results/final_summary.csv", encoding="utf-8"))}
    assert not master & {r["key"] for r in rows}, "keys clash with the master file"
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} numbers -> {a.out}")
