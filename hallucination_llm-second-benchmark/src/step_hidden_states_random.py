"""Random-network control: per-step hidden states from a Qwen2.5-Math-1.5B-Instruct-shaped model with RANDOM weights.

The architecture comes from the pinned config (src/step_token_logprob.py MODEL / REV); the weights are the library's
random initialisation under torch.manual_seed(0) (never trained). Tokeniser, prompt, step boundaries, token-to-step
mapping, layers (19 and 28), pooling (last token, mean) and float16 storage are exactly those of src/step_hidden_states.py.
CPU, fp32, no generation. Resumable shards in data/processed/step_hidden_states_random/; --consolidate writes
data/processed/step_hidden_states_random.npz (local only, like the trained-model file).

Usage:
  python src/step_hidden_states_random.py [--limit 20 --pick stratified]
  python src/step_hidden_states_random.py --consolidate
"""
import argparse, hashlib, json, os, time
import numpy as np
import torch
import step_hidden_states as sh
from prm_step_scores import pick_ids
from step_token_logprob import MODEL, REV

P = "data/processed"
SHARDS = f"{P}/step_hidden_states_random"
OUT = f"{P}/step_hidden_states_random.npz"


def random_model():
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(MODEL, revision=REV)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-from", default="results/rag_full_sample.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pick", choices=["first", "stratified"], default="first")
    ap.add_argument("--consolidate", action="store_true")
    a = ap.parse_args()
    ids = pick_ids(a.ids_from, a.limit, a.pick)
    if a.consolidate:
        sh.SHARDS, sh.OUT = SHARDS, OUT
        sh.consolidate(ids)
        raise SystemExit
    os.makedirs(SHARDS, exist_ok=True)
    todo = [i for i in ids if not os.path.exists(f"{SHARDS}/{i}.npz")]
    print(f"{len(ids)} solutions, {len(ids) - len(todo)} already extracted, {len(todo)} to do; RANDOM weights "
          f"(seed 0); layers {sh.MID} and {sh.FIN}", flush=True)
    if not todo:
        raise SystemExit
    from transformers import AutoTokenizer
    pb = {}
    for sp in sh.SPLITS:
        for l in open(f"{P}/pb_{sp}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["id"] in set(todo):
                pb[r["id"]] = r
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = random_model()
    assert model.config.num_hidden_layers == sh.N_LAYERS
    t_run, n_tok = 0.0, 0
    for k, i in enumerate(todo):
        t = time.time()
        vec, n = sh.extract(tok, model, pb[i]["problem"], [s["text"] for s in pb[i]["steps"]])
        t_run += time.time() - t
        n_tok += n
        tmp = f"{SHARDS}/{i}.tmp.npz"
        np.savez(tmp, **vec)
        os.replace(tmp, f"{SHARDS}/{i}.npz")
        if (k + 1) % 10 == 0 or k + 1 == len(todo):
            print(f"  {k + 1}/{len(todo)} solutions, {t_run:.0f} s ({t_run / (k + 1):.2f} s per solution, "
                  f"{n_tok / (k + 1):.0f} tokens per solution)", flush=True)
