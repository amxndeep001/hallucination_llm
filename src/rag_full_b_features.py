"""Source-B features per solution for all 1,300 sampled problems (input to src/evaluate_with_b.py).

The two solution-level scores of the RAG pilot (src/rag_pilot_evaluate.py, solution_scores), unchanged:
  b_max_pc    max over the solution's claims of the per-claim mean p_contradict over the 5 samples
  b_1_min_pe  1 - min over the solution's claims of the per-claim max p_entail over the 5 samples
              (the pilot's best B score: TEST AUROC 0.747)
  b_n_claims  number of scored claims (kept for inspection; not used as a feature)
A solution without scored claims gets b_max_pc = 0 and b_1_min_pe = 0 (no signal), as in the pilot.
Reads only the claims file and the source-B NLI file: no label, no final_answer_correct, no split column.

Usage:
  python src/rag_full_b_features.py [--claims data/processed/rag_full_claims.jsonl]
        [--nli data/processed/rag_full_nli_B.jsonl] [--out data/processed/rag_full_b_features.jsonl]
"""
import argparse, json
from collections import defaultdict

FEATURES = ["b_max_pc", "b_1_min_pe"]
COLUMNS = ["id"] + FEATURES + ["b_n_claims"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def b_features(claims, nli):
    """claims: [claim records of one solution]; nli: key -> source-B record. Same rule as the pilot."""
    pcs, pes = [], []
    for c in claims:
        r = nli.get(f"{c['id']}|{c['step']}.{c['claim_idx']}")
        if r is None or r.get("p_contradict") is None:
            continue
        pcs.append(r["p_contradict"])
        pes.append(r["p_entail"])
    return {"b_max_pc": max(pcs, default=0.0), "b_1_min_pe": round(1 - min(pes, default=1.0), 5), "b_n_claims": len(pcs)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", default="data/processed/rag_full_claims.jsonl")
    ap.add_argument("--nli", default="data/processed/rag_full_nli_B.jsonl")
    ap.add_argument("--out", default="data/processed/rag_full_b_features.jsonl")
    a = ap.parse_args()
    by_id = defaultdict(list)
    for c in read_jsonl(a.claims):
        by_id[c["id"]].append(c)
    nli = {r["key"]: r for r in read_jsonl(a.nli)}
    with open(a.out, "w", encoding="utf-8") as f:
        for i, cl in by_id.items():
            f.write(json.dumps({"id": i, **b_features(cl, nli)}) + "\n")
    print(f"{len(by_id)} solutions -> {a.out}")
