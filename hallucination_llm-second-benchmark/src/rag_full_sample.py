"""Full RAG sample: every sampled problem (the ids in s7_<split>.jsonl), 1,300 in all
(GSM8K 400, MATH 300, OlympiadBench 300, Omni-MATH 300), in s7 order.

Same columns as results/rag_pilot_sample.csv (id, split, stratum, label, final_answer_correct, n_steps, half):
  stratum  correct / hard / other_error, as in rag_pilot_sample.py
  half     DEV or TEST for the 150 pilot solutions (copied from the pilot sample), 'none' for the other 1,150
The label columns are for evaluation only; Stage 5 and Stage 6 read only the 'id' column of this file.

Usage:
  python src/rag_full_sample.py [--pilot results/rag_pilot_sample.csv] [--out results/rag_full_sample.csv]
"""
import argparse, csv
from collections import Counter
from rag_pilot_sample import P, PLAN, read_jsonl


def build(pilot_csv):
    with open(pilot_csv, encoding="utf-8", newline="") as f:
        pilot_half = {r["id"]: r["half"] for r in csv.DictReader(f)}
    rows = []
    for sp in PLAN:
        raw = {r["id"]: r for r in read_jsonl(f"data/raw/processbench_{sp}.jsonl")}
        for i in [r["id"] for r in read_jsonl(f"{P}/s7_{sp}.jsonl")]:
            r = raw[i]
            stratum = "correct" if r["label"] == -1 else "hard" if r["final_answer_correct"] is True else "other_error"
            rows.append({"id": i, "split": sp, "stratum": stratum, "label": r["label"],
                         "final_answer_correct": r["final_answer_correct"], "n_steps": len(r["steps"]),
                         "half": pilot_half.get(i, "none")})
    missing = set(pilot_half) - {r["id"] for r in rows}
    if missing:
        raise SystemExit(f"ERROR: pilot ids not among the sampled problems: {sorted(missing)[:5]}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", default="results/rag_pilot_sample.csv")
    ap.add_argument("--out", default="results/rag_full_sample.csv")
    a = ap.parse_args()
    rows = build(a.pilot)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    c = Counter((r["split"], r["stratum"]) for r in rows)
    print(f"{len(rows)} solutions -> {a.out}  (pilot: {sum(r['half'] != 'none' for r in rows)})")
    print(f"{'split':14s} {'correct':>8s} {'hard':>5s} {'other_err':>9s} {'total':>6s}")
    for sp in PLAN:
        k = [c[(sp, s)] for s in ("correct", "hard", "other_error")]
        print(f"{sp:14s} {k[0]:8d} {k[1]:5d} {k[2]:9d} {sum(k):6d}")
