"""results/final_summary_second_benchmark.csv: every row of the second-benchmark result files as a keyed summary row,
each value read from its source CSV through a selector (tests/test_final_summary_second_benchmark.py re-reads them all).
Keys start with 'second.' and never clash with results/final_summary.csv.

Usage:  python src/final_summary_second_benchmark.py
"""
import csv, json, re

OUT = "results/final_summary_second_benchmark.csv"
SOURCES = [
    ("results/second_benchmark_inspect.csv", ["step", "benchmark", "item", "metric"], "value", "", "", ""),
    ("results/second_benchmark.csv", ["benchmark", "section", "method", "group", "metric"], "value", "ci_low", "ci_high",
     "interval_type"),
    ("results/second_benchmark_delta.csv", ["benchmark", "section", "method", "vs", "group", "metric"], "delta", "ci_low",
     "ci_high", "95% CI"),
    # primary result: the originally planned 500 MR-GSM8K problems (the 140 above are the earlier look, a subset)
    ("results/second_benchmark_500.csv", ["benchmark", "section", "method", "group", "metric"], "value", "ci_low",
     "ci_high", "interval_type"),
    ("results/second_benchmark_500_delta.csv", ["benchmark", "section", "method", "vs", "group", "metric"], "delta",
     "ci_low", "ci_high", "95% CI"),
    # Hard2Verify: all 200 solutions, features extracted on Colab (colab/hard2verify_colab.ipynb), evaluated here
    ("results/second_benchmark_hard2verify.csv", ["benchmark", "section", "method", "group", "metric"], "value",
     "ci_low", "ci_high", "interval_type"),
    ("results/second_benchmark_hard2verify_delta.csv", ["benchmark", "section", "method", "vs", "group", "metric"],
     "delta", "ci_low", "ci_high", "95% CI"),
]
STATUS = {"results/second_benchmark.csv": "earlier look (140 problems)",
          "results/second_benchmark_delta.csv": "earlier look (140 problems)",
          "results/second_benchmark_500.csv": "PRIMARY (500 problems)",
          "results/second_benchmark_500_delta.csv": "PRIMARY (500 problems)"}


def slug(s):
    s = s.replace("(f')", "f_prime").replace("+", " plus ").replace("'", "_prime")
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_") or "na"


def build():
    out, seen = [], set()
    for path, keys, vcol, lcol, hcol, itype in SOURCES:
        tag = {"results/second_benchmark_inspect.csv": "inspect", "results/second_benchmark.csv": "result",
               "results/second_benchmark_delta.csv": "delta", "results/second_benchmark_500.csv": "result",
               "results/second_benchmark_500_delta.csv": "delta", "results/second_benchmark_hard2verify.csv": "result",
               "results/second_benchmark_hard2verify_delta.csv": "delta"}[path]
        for r in csv.DictReader(open(path, encoding="utf-8", newline="")):
            sel = {k: r[k] for k in keys}
            key = "second." + tag + "." + ".".join(slug(r[k]) for k in keys)
            assert key not in seen, key
            seen.add(key)
            it = r.get(itype, "") if itype in r else (itype if r.get(lcol) else "")
            out.append({"key": key, "description": " | ".join(f"{k}={r[k]}" for k in keys)
                        + (f" | {STATUS[path]}" if path in STATUS and r.get("benchmark", "").startswith("mr_gsm8k") else ""), "value": r[vcol],
                        "ci_low": r[lcol] if lcol else "", "ci_high": r[hcol] if hcol else "",
                        "interval_type": it if (lcol and r.get(lcol)) else "", "source_file": path,
                        "selector": json.dumps(sel), "value_column": vcol, "ci_low_column": lcol, "ci_high_column": hcol})
    return out


if __name__ == "__main__":
    rows = build()
    master = {r["key"] for r in csv.DictReader(open("results/final_summary.csv", encoding="utf-8"))}
    assert not master & {r["key"] for r in rows}
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {OUT}")
