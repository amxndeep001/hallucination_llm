"""Timing slice for the full source-B run: 100 of the 1,300 sampled problems, stratified over the four splits
(proportional to split size: GSM8K 31, MATH / OlympiadBench / Omni-MATH 23 each), random.Random(seed) per split.
Writes the claims of those problems (copied from the full claims file, unchanged) to a separate JSONL, so that
  python src/stage6_evidence.py nli --source B --claims <out> --out <timing output> --runtime-csv <csv>
times source B without touching the pilot or full outputs.

Usage:
  python src/rag_full_timing_slice.py [--claims data/processed/rag_full_claims.jsonl]
        [--out data/processed/rag_full_timing_claims.jsonl] [--n 100] [--seed 0]
"""
import argparse, json, random
from collections import Counter, defaultdict

SIZES = {"gsm8k": 400, "math": 300, "olympiadbench": 300, "omnimath": 300}


def quotas(n):
    total = sum(SIZES.values())
    q = {sp: n * s // total for sp, s in SIZES.items()}
    for sp in sorted(SIZES, key=lambda sp: -(n * SIZES[sp] % total))[: n - sum(q.values())]:
        q[sp] += 1                                                       # largest remainder
    return q


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", default="data/processed/rag_full_claims.jsonl")
    ap.add_argument("--out", default="data/processed/rag_full_timing_claims.jsonl")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    lines, ids = defaultdict(list), defaultdict(list)
    with open(a.claims, encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            if r["id"] not in lines:
                ids[r["split"]].append(r["id"])
            lines[r["id"]].append(l)
    q = quotas(a.n)
    rng = random.Random(a.seed)
    chosen = {sp: set(rng.sample(sorted(ids[sp]), q[sp])) for sp in SIZES}
    n = Counter()
    with open(a.out, "w", encoding="utf-8") as f:
        for sp in SIZES:
            for i in ids[sp]:                                            # keep the full file's order
                if i in chosen[sp]:
                    f.writelines(lines[i])
                    n[sp] += len(lines[i])
    print(f"{sum(q.values())} problems, {sum(n.values())} claims -> {a.out}")
    for sp in SIZES:
        print(f"  {sp:14s} {q[sp]:3d} problems {n[sp]:5d} claims")
