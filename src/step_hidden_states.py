"""Per-step hidden states of Qwen2.5-Math-1.5B-Instruct for a probe on "invisible" first wrong steps.

Same prompt, step boundaries and token-to-step mapping as src/step_token_logprob.py (its build_input is imported), the
same pinned revision, fp32, CPU, one forward pass per solution with output_hidden_states, no generation.
Layers, fixed in advance (28 decoder layers): hidden_states[19] = output of block 19, the layer at 2/3 of the depth
(round(2/3 * 28) = 19), and hidden_states[28] = the final layer (after the model's final norm).
Per step, saved in float16:  {mid,fin}_last = the hidden state at the step's last token; {mid,fin}_mean = the mean over
the step's tokens (an empty step uses the token before it). One row per pipeline step.
Resumable: one .npz per solution in data/processed/step_hidden_states/; --consolidate writes
data/processed/step_hidden_states.npz (ids, step index and the 4 matrices) and prints its size and SHA-256.
Reads only problem and step texts, no label.

Usage:
  python src/step_hidden_states.py [--limit 20 --pick stratified]          # extract (resumable)
  python src/step_hidden_states.py --consolidate
"""
import argparse, hashlib, json, os, time
import numpy as np
import torch
from prm_step_scores import pick_ids
from step_token_logprob import MODEL, REV, build_input

SPLITS = ["gsm8k", "math", "olympiadbench", "omnimath"]
P = "data/processed"
SHARDS = f"{P}/step_hidden_states"
OUT = f"{P}/step_hidden_states.npz"
N_LAYERS = 28
MID = round(2 * N_LAYERS / 3)
FIN = N_LAYERS
KEYS = ["mid_last", "mid_mean", "fin_last", "fin_mean"]


def step_vectors(hidden, spans):
    """hidden: (layers + 1, T, d) for one solution; spans: per step (start, end) token range. -> dict of (n_steps, d)."""
    out = {k: [] for k in KEYS}
    for a, b in spans:
        lo, hi = (a, b) if b > a else (a - 1, a)               # an empty step: the token before it
        for name, layer in (("mid", MID), ("fin", FIN)):
            h = hidden[layer]
            out[f"{name}_last"].append(h[hi - 1])
            out[f"{name}_mean"].append(h[lo:hi].mean(0))
    return {k: np.stack(v).astype(np.float16) for k, v in out.items()}


@torch.inference_mode()
def extract(tok, model, problem, steps):
    ids, spans = build_input(tok, problem, steps)
    hs = model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states
    assert len(hs) == N_LAYERS + 1
    hidden = np.stack([h[0].float().numpy() for h in (hs[MID], hs[FIN])])
    return step_vectors({MID: hidden[0], FIN: hidden[1]}, spans), len(ids)


def consolidate(ids):
    arrays = {k: [] for k in KEYS}
    sid, sidx = [], []
    for i in ids:
        z = np.load(f"{SHARDS}/{i}.npz")
        n = z[KEYS[0]].shape[0]
        for k in KEYS:
            arrays[k].append(z[k])
        sid += [i] * n
        sidx += list(range(n))
    np.savez(OUT, ids=np.array(sid), step=np.array(sidx, dtype=np.int32), **{k: np.concatenate(v) for k, v in arrays.items()},
             layers=np.array([MID, FIN], dtype=np.int32))
    h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    print(f"{len(sid)} steps of {len(ids)} solutions -> {OUT}: {os.path.getsize(OUT) / 2**20:.1f} MB, sha256 {h}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-from", default="results/rag_full_sample.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pick", choices=["first", "stratified"], default="first")
    ap.add_argument("--consolidate", action="store_true")
    a = ap.parse_args()
    ids = pick_ids(a.ids_from, a.limit, a.pick)
    if a.consolidate:
        missing = [i for i in ids if not os.path.exists(f"{SHARDS}/{i}.npz")]
        if missing:
            raise SystemExit(f"ERROR: {len(missing)} solutions not extracted yet, e.g. {missing[:3]}")
        consolidate(ids)
        raise SystemExit
    os.makedirs(SHARDS, exist_ok=True)
    todo = [i for i in ids if not os.path.exists(f"{SHARDS}/{i}.npz")]
    print(f"{len(ids)} solutions, {len(ids) - len(todo)} already extracted, {len(todo)} to do; layers {MID} and {FIN}", flush=True)
    if not todo:
        raise SystemExit
    from transformers import AutoModelForCausalLM, AutoTokenizer
    pb = {}
    for sp in SPLITS:
        for l in open(f"{P}/pb_{sp}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["id"] in set(todo):
                pb[r["id"]] = r
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float32).eval()
    assert model.config.num_hidden_layers == N_LAYERS
    t_run, n_tok = 0.0, 0
    for k, i in enumerate(todo):
        t = time.time()
        vec, n = extract(tok, model, pb[i]["problem"], [s["text"] for s in pb[i]["steps"]])
        t_run += time.time() - t
        n_tok += n
        assert all(v.shape == (len(pb[i]["steps"]), model.config.hidden_size) for v in vec.values()), i
        tmp = f"{SHARDS}/{i}.tmp.npz"
        np.savez(tmp, **vec)
        os.replace(tmp, f"{SHARDS}/{i}.npz")                       # atomic: a killed run never leaves a half file
        if (k + 1) % 10 == 0 or k + 1 == len(todo):
            print(f"  {k + 1}/{len(todo)} solutions, {t_run:.0f} s ({t_run / (k + 1):.2f} s per solution, "
                  f"{n_tok / (k + 1):.0f} tokens per solution)", flush=True)
