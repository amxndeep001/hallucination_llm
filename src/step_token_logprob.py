"""Token log-prob features per step: how surprised the Stage 2 sampler is by each step of the original solution.

Model: Qwen/Qwen2.5-Math-1.5B-Instruct, revision aafeb0fc6f (the Hub main since 2024-09-23, so the revision Stage 2
sampled with in October 2026; Stage 2 did not pin it), fp32, CPU. One forward pass per solution, no generation.
Input: Stage 2's prompt (stage2_generate.SYSTEM_PROMPT + the problem, the model's chat template with the generation
prompt), then the original solution's steps (pb_<split>.jsonl, Stage 1 boundaries) joined by "\\n\\n". Each step's
tokens are tracked separately; the "\\n\\n" separators are scored but excluded from the step statistics.
Per step k (log-probs of the step's own tokens):
  lp_mean      mean token log-prob
  lp_min       minimum token log-prob
  lp_num_mean  mean over tokens containing a digit or one of = + - * / ^ < > (the step's lp_mean if it has none;
               lp_n_num gives the count)
  lp_delta     lp_mean(k) - lp_mean(k-1); 0 for step 0
Resumable; reads only problem and step texts, no label.

Usage:
  python src/step_token_logprob.py [--limit 20 --pick stratified] [--out data/processed/step_token_logprob.jsonl]
"""
import argparse, json, os, re, time
import torch
from prm_step_scores import pick_ids
from stage2_generate import SYSTEM_PROMPT

MODEL = "Qwen/Qwen2.5-Math-1.5B-Instruct"
REV = "aafeb0fc6f22cbf0eaeed126eff8be45b0360a35"
SPLITS = ["gsm8k", "math", "olympiadbench", "omnimath"]
P = "data/processed"
NUMERIC = re.compile(r"[0-9=+\-*/^<>]")


def build_input(tok, problem, steps):
    """ids and, per step, the index range of its own tokens (separators excluded)."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": problem}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    sep = tok("\n\n", add_special_tokens=False)["input_ids"]
    spans = []
    for k, st in enumerate(steps):
        if k:
            ids = ids + sep
        piece = tok(st, add_special_tokens=False)["input_ids"] if st else []
        spans.append((len(ids), len(ids) + len(piece)))
        ids = ids + piece
    return ids, spans


def step_stats(lp, toks, spans):
    """lp[t] = log-prob of token t given tokens < t; toks[t] its text. One record per step."""
    out, prev = {"lp_mean": [], "lp_min": [], "lp_num_mean": [], "lp_n_num": [], "lp_delta": []}, None
    for a, b in spans:
        v = lp[a:b]
        mean = float(sum(v) / len(v)) if v else 0.0
        num = [lp[t] for t in range(a, b) if NUMERIC.search(toks[t])]
        out["lp_mean"].append(round(mean, 5))
        out["lp_min"].append(round(float(min(v)), 5) if v else 0.0)
        out["lp_num_mean"].append(round(float(sum(num) / len(num)), 5) if num else round(mean, 5))
        out["lp_n_num"].append(len(num))
        out["lp_delta"].append(round(mean - prev, 5) if prev is not None else 0.0)
        prev = mean
    return out


@torch.inference_mode()
def score(tok, model, problem, steps):
    ids, spans = build_input(tok, problem, steps)
    logits = model(input_ids=torch.tensor([ids])).logits[0].float()
    logp = torch.log_softmax(logits[:-1], dim=-1)
    tgt = torch.tensor(ids[1:])
    lp = [0.0] + logp.gather(1, tgt[:, None])[:, 0].tolist()          # lp[t] for t >= 1
    toks = tok.convert_ids_to_tokens(ids)
    toks = [tok.convert_tokens_to_string([t]) for t in toks]
    return step_stats(lp, toks, spans), len(ids)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-from", default="results/rag_full_sample.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pick", choices=["first", "stratified"], default="first")
    ap.add_argument("--out", default=f"{P}/step_token_logprob.jsonl")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ids = pick_ids(a.ids_from, a.limit, a.pick)
    done = {json.loads(l)["id"] for l in open(a.out, encoding="utf-8") if l.strip()} if os.path.exists(a.out) else set()
    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} solutions, {len(ids) - len(todo)} already scored, {len(todo)} to do -> {a.out}", flush=True)
    if not todo:
        raise SystemExit
    pb = {}
    for sp in SPLITS:
        for l in open(f"{P}/pb_{sp}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["id"] in set(todo):
                pb[r["id"]] = r
    if a.threads:
        torch.set_num_threads(a.threads)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, torch_dtype=torch.float32).eval()
    print(f"model loaded in {time.time() - t0:.0f} s; threads {torch.get_num_threads()}", flush=True)
    t_run, n_tok = 0.0, 0
    with open(a.out, "a", encoding="utf-8") as f:
        for k, i in enumerate(todo):
            t = time.time()
            st, n = score(tok, model, pb[i]["problem"], [s["text"] for s in pb[i]["steps"]])
            t_run += time.time() - t
            n_tok += n
            assert all(len(v) == len(pb[i]["steps"]) for v in st.values()), i
            f.write(json.dumps({"id": i, **st, "n_tokens": n}) + "\n")
            f.flush()
            if (k + 1) % 10 == 0 or k + 1 == len(todo):
                print(f"  {k + 1}/{len(todo)} solutions, {t_run:.0f} s ({t_run / (k + 1):.2f} s per solution, "
                      f"{n_tok / (k + 1):.0f} tokens per solution)", flush=True)
