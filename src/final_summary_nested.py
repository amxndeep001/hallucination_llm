"""Addendum to results/final_summary.csv (which stays unchanged): the nested-selection numbers.

Every value is read from results/nested_selection.csv by a selector matching exactly one row (same columns and rules
as src/final_summary.py); tests/test_final_summary_nested.py re-reads each one.

Usage:
  python src/final_summary_nested.py [--out results/final_summary_nested.csv]
"""
import argparse, csv, json, re
from final_summary import COLS, lookup

SRC = "results/nested_selection.csv"


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/final_summary_nested.csv")
    a = ap.parse_args()
    src = list(csv.DictReader(open(SRC, encoding="utf-8")))
    rows = []
    for r in src:
        sel = {"section": r["section"], "system": r["system"], "group": r["group"], "metric": r["metric"]}
        spec = {"source_file": SRC, "selector": sel, "value_column": "value",
                "ci_low_column": "low" if r["low"] else "", "ci_high_column": "high" if r["high"] else ""}
        v, lo, hi = lookup(spec)
        rows.append({"key": f"nested.{slug(r['section'])}.{slug(r['system'])}.{r['metric']}.{slug(r['group'])}",
                     "description": f"nested selection, {r['section']}: {r['system']}, {r['metric']}, {r['group']}",
                     "value": v, "ci_low": lo, "ci_high": hi, "interval_type": r["interval_type"] if (lo or hi) else "",
                     "source_file": SRC, "selector": json.dumps(sel), "value_column": "value",
                     "ci_low_column": spec["ci_low_column"], "ci_high_column": spec["ci_high_column"]})
    keys = [r["key"] for r in rows]
    master = {r["key"] for r in csv.DictReader(open("results/final_summary.csv", encoding="utf-8"))}
    assert len(keys) == len(set(keys)) and not master & set(keys)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} numbers -> {a.out}")
