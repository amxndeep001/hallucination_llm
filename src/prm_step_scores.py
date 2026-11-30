"""Step scores from the published Skywork-o1-Open-PRM-Qwen-2.5-1.5B process reward model, on our step boundaries.

Model: Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B, revision 98d6960 (Skywork Community License; outputs unclaimed by the
licensor). Architecture (from SkyworkAI/skywork-o1-prm-inference, model_utils/prm_model.py): a Qwen2 causal LM whose last
hidden state goes through a linear value head (v_head.summary, hidden -> 1); step reward = sigmoid(value) at the step
separator token. We load the stock transformers Qwen2Model and that one linear layer from pytorch_model.bin with
torch.load(weights_only=True); no remote code is executed.
Input (as io_utils.prepare_input, step_token "\\n"): ids = encode(bos + problem + "\\n"), then for every step of OUR
pipeline (Stage 1 steps, pb_<split>.jsonl) encode(step text) + the "\\n" token; the reward is read at that appended "\\n"
token only, so every one of our steps gets exactly one score even if its text contains line breaks.
One forward pass per solution, batch 1, fp32, CPU. Resumable: solutions already in --out are skipped.
Reads only problem and step texts: no label, no final_answer_correct.

Usage:
  python src/prm_step_scores.py --ids-from results/rag_full_sample.csv [--limit 20 --pick stratified]
        [--out data/processed/prm_skywork_steps.jsonl] [--threads N]
"""
import argparse, csv, json, os, random, time
from collections import defaultdict
import torch

REPO = "Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B"
REV = "98d69606595eedbdbbbf0a7d28efdcd462ba6a67"
SPLITS = ["gsm8k", "math", "olympiadbench", "omnimath"]
P = "data/processed"


def load_model(threads=None):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Qwen2Config, Qwen2Model
    if threads:
        torch.set_num_threads(threads)
    path = snapshot_download(REPO, revision=REV, allow_patterns=["*.json", "*.txt", "pytorch_model.bin"])
    tok = AutoTokenizer.from_pretrained(path)                          # stock Qwen2 tokenizer files, no remote code
    cfg_d = json.load(open(os.path.join(path, "config.json")))
    cfg = Qwen2Config(**{k: v for k, v in cfg_d.items() if k not in ("architectures", "auto_map", "torch_dtype")})
    sd = torch.load(os.path.join(path, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    base = Qwen2Model(cfg)
    base_sd = {k[len("model."):]: v.float() for k, v in sd.items() if k.startswith("model.")}
    missing, unexpected = base.load_state_dict(base_sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"ERROR: weight mismatch, missing {missing[:5]}, unexpected {unexpected[:5]}")
    head = torch.nn.Linear(cfg.hidden_size, 1)
    head.load_state_dict({"weight": sd["v_head.summary.weight"].float(), "bias": sd["v_head.summary.bias"].float()})
    other = sorted(k for k in sd if not k.startswith("model.") and not k.startswith("v_head."))
    return tok, base.eval(), head.eval(), other


def build_input(tok, problem, steps):
    """ids and the positions of the per-step separator tokens (prepare_input, on our step boundaries)."""
    ids = tok.encode(tok.bos_token + problem + "\n")
    nl = tok.encode("\n")[-1]
    pos = []
    for st in steps:
        ids += tok.encode(st) if st else []
        ids.append(nl)
        pos.append(len(ids) - 1)
    return ids, pos


@torch.inference_mode()
def score(tok, base, head, problem, steps):
    ids, pos = build_input(tok, problem, steps)
    h = base(input_ids=torch.tensor([ids])).last_hidden_state[0]
    r = torch.sigmoid(head(h[pos]).squeeze(-1))
    return [round(float(x), 5) for x in r], len(ids)


def pick_ids(ids_from, limit, pick):
    with open(ids_from, encoding="utf-8", newline="") as f:
        ids = [r["id"] for r in csv.DictReader(f)]
    if not limit:
        return ids
    if pick == "stratified":                                          # equal share per split, seed 0
        by = defaultdict(list)
        for i in ids:
            by[i.rsplit("-", 1)[0]].append(i)
        rng = random.Random(0)
        per = limit // len(SPLITS)
        return [i for sp in SPLITS for i in sorted(rng.sample(by[sp], per), key=ids.index)]
    return ids[:limit]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-from", default="results/rag_full_sample.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pick", choices=["first", "stratified"], default="first")
    ap.add_argument("--out", default=f"{P}/prm_skywork_steps.jsonl")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    ids = pick_ids(a.ids_from, a.limit, a.pick)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out, encoding="utf-8") if l.strip()}
    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} solutions, {len(done & set(ids))} already scored, {len(todo)} to do -> {a.out}", flush=True)
    if not todo:
        raise SystemExit
    pb = {}
    for sp in SPLITS:
        need = {i for i in todo if i.startswith(sp + "-")}
        if need:
            for l in open(f"{P}/pb_{sp}.jsonl", encoding="utf-8"):
                r = json.loads(l)
                if r["id"] in need:
                    pb[r["id"]] = r
    t0 = time.time()
    tok, base, head, other = load_model(a.threads)
    print(f"model loaded in {time.time() - t0:.0f} s; threads {torch.get_num_threads()}; "
          f"ignored non-base weights: {other}", flush=True)
    t_run, n_tok = 0.0, 0
    with open(a.out, "a", encoding="utf-8") as f:
        for k, i in enumerate(todo):
            t = time.time()
            sc, n = score(tok, base, head, pb[i]["problem"], [s["text"] for s in pb[i]["steps"]])
            t_run += time.time() - t
            n_tok += n
            assert len(sc) == len(pb[i]["steps"]), i
            f.write(json.dumps({"id": i, "step_scores": sc, "n_tokens": n}) + "\n")
            f.flush()
            if (k + 1) % 10 == 0 or k + 1 == len(todo):
                print(f"  {k + 1}/{len(todo)} solutions, {t_run:.0f} s ({t_run / (k + 1):.2f} s per solution, "
                      f"{n_tok / (k + 1):.0f} tokens per solution)", flush=True)
