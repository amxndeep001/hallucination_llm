"""Embedding step support: how closely each step of the original solution is matched by a step of the 5 samples.

Model: BAAI/bge-small-en-v1.5, revision 5c38ec7c40 (the Stage 6 retrieval model, requirements-rag.txt), CPU, normalised
embeddings, no query prefix (symmetric step-to-step similarity). Original steps = Stage 1 steps (pb_<split>.jsonl);
sample steps = stage1_preprocess.split_steps on each sample's text (the same splitter Stage 1 used).
Per original step k:
  emb_max    highest cosine similarity to any step of any of the 5 samples
  emb_top3   mean of the 3 highest similarities (fewer if the samples have fewer steps)
  emb_delta  emb_max(k) - emb_max(k-1); 0 for step 0
Reads only problem / step / sample texts: no label. Output one record per solution, one value per step.

Usage:
  python src/step_embed_support.py [--ids-from results/rag_full_sample.csv] [--out data/processed/step_embed_support.jsonl]
"""
import argparse, csv, json, os, time
import numpy as np
from stage1_preprocess import split_steps

MODEL = "BAAI/bge-small-en-v1.5"
REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
SPLITS = ["gsm8k", "math", "olympiadbench", "omnimath"]
P = "data/processed"


def support(orig_emb, sample_emb):
    """orig_emb (n, d), sample_emb (m, d), both normalised -> per-step emb_max, emb_top3, emb_delta."""
    if len(sample_emb) == 0:
        z = [0.0] * len(orig_emb)
        return {"emb_max": z, "emb_top3": z, "emb_delta": z}
    sims = orig_emb @ sample_emb.T
    top = -np.sort(-sims, axis=1)
    mx = top[:, 0]
    t3 = top[:, :3].mean(axis=1)
    delta = np.concatenate([[0.0], mx[1:] - mx[:-1]])
    r = lambda v: [round(float(x), 5) for x in v]
    return {"emb_max": r(mx), "emb_top3": r(t3), "emb_delta": r(delta)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-from", default="results/rag_full_sample.csv")
    ap.add_argument("--out", default=f"{P}/step_embed_support.jsonl")
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    ids = [r["id"] for r in csv.DictReader(open(a.ids_from, encoding="utf-8", newline=""))]
    pb, samples = {}, {}
    for sp in SPLITS:
        pb.update({r["id"]: r for r in map(json.loads, open(f"{P}/pb_{sp}.jsonl", encoding="utf-8"))})
        samples.update({r["id"]: r for r in map(json.loads, open(f"{P}/samples_{sp}.jsonl", encoding="utf-8"))})
    t0 = time.time()
    enc = SentenceTransformer(MODEL, revision=REV, device="cpu")
    t_load = time.time() - t0
    orig = {i: [s["text"] for s in pb[i]["steps"]] for i in ids}
    samp = {i: [st for x in samples[i]["samples"] for st in split_steps(x.get("text") or "")] for i in ids}
    texts = sorted({t for i in ids for t in orig[i] + samp[i]})
    t1 = time.time()
    vec = enc.encode(texts, batch_size=a.batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    t_emb = time.time() - t1
    index = {t: k for k, t in enumerate(texts)}
    with open(a.out, "w", encoding="utf-8") as f:
        for i in ids:
            o = vec[[index[t] for t in orig[i]]]
            s = vec[[index[t] for t in samp[i]]] if samp[i] else np.zeros((0, vec.shape[1]))
            f.write(json.dumps({"id": i, **support(o, s), "n_sample_steps": len(samp[i])}) + "\n")
    n_orig = sum(len(v) for v in orig.values())
    n_samp = sum(len(v) for v in samp.values())
    print(f"{len(ids)} solutions: {n_orig} original steps, {n_samp} sample steps, {len(texts)} distinct texts embedded; "
          f"model load {t_load:.0f} s, embedding {t_emb:.0f} s ({1000 * t_emb / len(texts):.1f} ms per text) -> {a.out}")
