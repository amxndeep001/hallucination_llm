"""7B Backbone Scaling & Comparison Study on Remote GPU Host:
  - Qwen/Qwen2.5-Math-PRM-7B (7.6B open Process Reward Model, 28 layers, d=3,584)
  - Qwen/Qwen2.5-Math-7B-Instruct (7.6B CausalLM, 28 layers, d=3,584: 7B token log-probs + Layer-19 [2/3 depth] mean-pooled hidden-state probe)

Extracts resumable single-forward-pass 7B features and evaluates 1.5B vs 7B across all five benchmarks:
  1. ProcessBench (1,300 problems: 5x10 CV, hard subset, LOSO, 10-seed step localisation, invisible steps, GSM8K-threshold protocol F1)
  2. Hard2Verify (200 frontier olympiad proofs from GPT-5, Gemini 2.5 Pro, Claude Sonnet 4: zero-shot transfer from ProcessBench-1,300)
  3. MR-GSM8K (500 MetaMath-7B solutions: zero-shot transfer from ProcessBench-1,300)
  4. PRM800K Phase 2 (200 train -> 100 held-out test, ProcessBench-free OOD training)
  5. Math-Shepherd (200 train -> 100 held-out test + PRM800K -> Math-Shepherd cross-dataset transfer)

Usage:
  PYTHONPATH=src python src/scale_7b_eval.py
"""
import argparse, csv, gc, json, os, subprocess, sys, time, warnings
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from error_analysis import step_signals
from evaluate_all import SPLITS as PB_SPLITS, load as load_pb_split
from prm_feature_eval import first_below, prm_step_features
from processbench_protocol import best_threshold, gsm8k_threshold, metrics
from stage2_generate import SYSTEM_PROMPT
from stage7_evaluate import ALL, MODELS, boot_idx, evaluate_set, matrix, paired_delta
from step_features_eval import LP, VARIANTS
from step_token_logprob import build_input as build_lm_input, step_stats
from transfer_loso import fit_steps, loso_folds, predict_steps
import math_shepherd_data as msd
import prm800k_data as p8d
import probe_eval as pe
import second_benchmark_data as sbd
import second_benchmark_eval as sbe
import step_localisation_learned as sl

PRM_7B_MODEL = "Qwen/Qwen2.5-Math-PRM-7B"
LM_7B_MODEL = "Qwen/Qwen2.5-Math-7B-Instruct"
MID_LAYER_7B = 19
P = "data/processed"
B_FEATS = VARIANTS["(b)"]
B_PRM_FEATS = VARIANTS["(b) + PRM"]
FP_FEATS = VARIANTS["(f') (b) + PRM + LP"]


def _read_jsonl_map(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in (json.loads(l) for l in f if l.strip())}


def ensure_hard2verify_1p5b_features():
    """Ensure Hard2Verify 1.5B Stage 2/3/4/5/7/PRM/LP/hidden features exist locally on GPU host (gitignored)."""
    pa = sbd.paths("hard2verify")
    if not os.path.exists(pa["pb"]):
        import second_benchmark_extract as sbx
        sbx.fetch(["hard2verify"])
        sbx.prepare(["hard2verify"], n_max=200)
    need_samples = True
    if os.path.exists(pa["samples"]):
        n_done = sum(1 for l in open(pa["samples"], encoding="utf-8") if l.strip())
        need_samples = (n_done < 200)
    if need_samples:
        print("=== Extracting Hard2Verify Stage-2 samples on CUDA (batch_size=2, matching second_benchmark_extract.py) ===", flush=True)
        cmd = [sys.executable, "src/stage2_generate.py", "--input", pa["pb"], "--output", pa["samples"],
               "--n", "5", "--temperature", "0.7", "--top-p", "0.95", "--max-new-tokens", "1024",
               "--batch-size", "2", "--seed", "0"]
        subprocess.run(cmd, check=True)
    need_fwd = (not os.path.exists(pa["prm"])) or (not os.path.exists(pa["lp"])) or (
        not os.path.isdir(pa["hidden"]) or len(os.listdir(pa["hidden"])) < 200
    )
    if need_fwd:
        print("=== Extracting Hard2Verify 1.5B forward features (Skywork PRM + Qwen-1.5B LP & hidden) ===", flush=True)
        import second_benchmark_extract as sbx
        sbx.forward("hard2verify", limit=0, device="cuda")
    if not all(os.path.exists(pa[k]) for k in ("s3", "s4", "s7", "claims")):
        print("=== Deriving Hard2Verify Stage 3/4/5/7 features ===", flush=True)
        import second_benchmark_extract as sbx
        sbx.derive("hard2verify")


def collect_all_benchmark_pb_records():
    """Return dict mapping dataset_key -> (ordered list of Stage-1 pb records, prm7b_path, lp7b_path, h7b_npz_path)."""
    pb_1300 = []
    for sp in PB_SPLITS:
        s7_ids = [json.loads(l)["id"] for l in open(f"{P}/s7_{sp}.jsonl", encoding="utf-8") if l.strip()]
        pb_map = _read_jsonl_map(f"{P}/pb_{sp}.jsonl")
        for i in s7_ids:
            pb_1300.append(pb_map[i])

    datasets = {
        "processbench": (pb_1300, f"{P}/prm7b_processbench.jsonl", f"{P}/lp7b_processbench.jsonl", f"{P}/h7b_processbench.npz"),
        "mr_gsm8k_500": (sbd.read_jsonl(sbd.paths("mr_gsm8k_500")["pb"]), f"{P}/prm7b_mr_gsm8k_500.jsonl",
                         f"{P}/lp7b_mr_gsm8k_500.jsonl", f"{P}/h7b_mr_gsm8k_500.npz"),
        "hard2verify": (sbd.read_jsonl(sbd.paths("hard2verify")["pb"]), f"{P}/sb_hard2verify_prm7b.jsonl",
                        f"{P}/sb_hard2verify_lp7b.jsonl", f"{P}/sb_hard2verify_h7b.npz"),
        "prm800k_train": (sbd.read_jsonl(p8d.paths("prm800k_train")["pb"]), f"{P}/prm7b_prm800k_train.jsonl",
                          f"{P}/lp7b_prm800k_train.jsonl", f"{P}/h7b_prm800k_train.npz"),
        "prm800k_test": (sbd.read_jsonl(p8d.paths("prm800k_test")["pb"]), f"{P}/prm7b_prm800k_test.jsonl",
                         f"{P}/lp7b_prm800k_test.jsonl", f"{P}/h7b_prm800k_test.npz"),
        "math_shepherd_train": (sbd.read_jsonl(msd.paths("math_shepherd_train")["pb"]), f"{P}/prm7b_math_shepherd_train.jsonl",
                                f"{P}/lp7b_math_shepherd_train.jsonl", f"{P}/h7b_math_shepherd_train.npz"),
        "math_shepherd_test": (sbd.read_jsonl(msd.paths("math_shepherd_test")["pb"]), f"{P}/prm7b_math_shepherd_test.jsonl",
                               f"{P}/lp7b_math_shepherd_test.jsonl", f"{P}/h7b_math_shepherd_test.npz"),
    }
    return datasets


@torch.inference_mode()
def extract_prm_7b(datasets):
    need_any = False
    for key, (recs, prm_out, _, _) in datasets.items():
        done = _read_jsonl_map(prm_out) if os.path.exists(prm_out) else {}
        if len(done) < len(recs):
            need_any = True
    if not need_any:
        print("=== Qwen2.5-Math-PRM-7B step scores already extracted for all 2,600 solutions ===", flush=True)
        return

    from transformers import AutoModel, AutoTokenizer
    print(f"=== Loading {PRM_7B_MODEL} (bf16, device_map=auto) ===", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(PRM_7B_MODEL, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        PRM_7B_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "12.5GiB", "cpu": "32GiB"},
        trust_remote_code=True,
    ).eval()
    first_dev = next(model.parameters()).device
    step_sep_id = tok.encode("<extra_0>", add_special_tokens=False)[0]
    print(f"Loaded {PRM_7B_MODEL} in {time.time() - t0:.1f}s on {first_dev} (hf_device_map={getattr(model, 'hf_device_map', None)})", flush=True)

    for key, (recs, prm_out, _, _) in datasets.items():
        done = _read_jsonl_map(prm_out) if os.path.exists(prm_out) else {}
        todo = [r for r in recs if r["id"] not in done]
        print(f"  [PRM-7B] {key}: {len(recs)} total, {len(todo)} to score -> {prm_out}", flush=True)
        if not todo:
            continue
        t_start = time.time()
        with open(prm_out, "a", encoding="utf-8") as f:
            for idx, r in enumerate(todo):
                steps = [s["text"].replace("<extra_0>", " ") for s in r["steps"]]
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": r["problem"].replace("<extra_0>", " ")},
                    {"role": "assistant", "content": "<extra_0>".join(steps) + "<extra_0>"},
                ]
                conv = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                inp = tok.encode(conv, return_tensors="pt").to(first_dev)
                logits = model(input_ids=inp, use_cache=False)[0]
                probs = F.softmax(logits.float(), dim=-1)[0]
                mask = (inp[0] == step_sep_id)
                scores = [round(float(v), 5) for v in probs[mask][:, 1].cpu().tolist()]
                assert len(scores) == len(steps), (r["id"], len(scores), len(steps))
                f.write(json.dumps({"id": r["id"], "step_scores": scores, "n_tokens": int(inp.shape[1])}) + "\n")
                if (idx + 1) % 100 == 0 or (idx + 1) == len(todo):
                    f.flush()
                    el = time.time() - t_start
                    print(f"    {key}: {idx+1}/{len(todo)} ({el:.1f}s, {el/(idx+1):.2f}s/sol)", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def extract_lm_7b_lp_and_hidden(datasets):
    need_any = False
    for key, (recs, _, lp_out, h_out) in datasets.items():
        done_lp = _read_jsonl_map(lp_out) if os.path.exists(lp_out) else {}
        if len(done_lp) < len(recs) or not os.path.exists(h_out):
            need_any = True
    if not need_any:
        print("=== Qwen2.5-Math-7B-Instruct LP & Layer-19 hidden states already extracted for all 2,600 solutions ===", flush=True)
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"=== Loading {LM_7B_MODEL} (bf16, device_map=auto) ===", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(LM_7B_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        LM_7B_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "13.5GiB", "cpu": "32GiB"},
    ).eval()
    assert model.config.num_hidden_layers == 28 and model.config.hidden_size == 3584
    first_dev = next(model.parameters()).device
    cpu_model = None
    print(f"Loaded {LM_7B_MODEL} in {time.time() - t0:.1f}s on {first_dev}", flush=True)

    def _run_lm7b_single(m, dev, ids):
        inp = torch.tensor([ids], device=dev)
        cap = {}
        hk = m.model.layers[MID_LAYER_7B - 1].register_forward_hook(
            lambda mod, a, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach().cpu())
        )
        try:
            last = m.model(input_ids=inp, use_cache=False).last_hidden_state[0]
        finally:
            hk.remove()
        lp_vec = [0.0]
        for c0 in range(0, len(ids) - 1, 1024):
            c1 = min(c0 + 1024, len(ids) - 1)
            # Pass slice directly so Accelerate's AlignDevicesHook routes it to execution_device (not meta)
            lg = m.lm_head(last[c0:c1]).float()
            tg = torch.tensor(ids[c0 + 1:c1 + 1], device=lg.device)
            lp_vec += torch.log_softmax(lg, dim=-1).gather(1, tg[:, None])[:, 0].cpu().tolist()
            del lg
        del last
        return lp_vec, cap["h"][0].float().numpy()

    for key, (recs, _, lp_out, h_out) in datasets.items():
        shard_dir = h_out.replace(".npz", "_shards")
        os.makedirs(shard_dir, exist_ok=True)
        done_lp = _read_jsonl_map(lp_out) if os.path.exists(lp_out) else {}
        todo = [r for r in recs if (r["id"] not in done_lp) or (not os.path.exists(f"{shard_dir}/{r['id']}.npy"))]
        print(f"  [LM-7B LP+L19] {key}: {len(recs)} total, {len(todo)} to extract -> {lp_out}, {h_out}", flush=True)
        if todo:
            t_start = time.time()
            with open(lp_out, "a", encoding="utf-8") as f_lp:
                for idx, r in enumerate(todo):
                    steps = [s["text"] for s in r["steps"]]
                    ids, spans = build_lm_input(tok, r["problem"], steps)
                    try:
                        lp_vec, h19 = _run_lm7b_single(model, first_dev, ids)
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if cpu_model is None:
                            cpu_model = AutoModelForCausalLM.from_pretrained(
                                LM_7B_MODEL, torch_dtype=torch.bfloat16
                            ).eval()
                        print(f"    [LM-7B] {r['id']}: CUDA OOM at {len(ids)} tokens -> CPU bf16 fallback", flush=True)
                        lp_vec, h19 = _run_lm7b_single(cpu_model, "cpu", ids)
                    toks = [tok.convert_tokens_to_string([t]) for t in tok.convert_ids_to_tokens(ids)]
                    st_lp = step_stats(lp_vec, toks, spans)

                    vecs = []
                    for a, b in spans:
                        lo, hi = (a, b) if b > a else (a - 1, a)
                        vecs.append(h19[lo:hi].mean(0))
                    arr = np.stack(vecs).astype(np.float16)
                    assert arr.shape == (len(steps), 3584)
                    np.save(f"{shard_dir}/{r['id']}.npy", arr)
                    if r["id"] not in done_lp:
                        f_lp.write(json.dumps({"id": r["id"], "n_tokens": len(ids), **st_lp}) + "\n")
                    if (idx + 1) % 100 == 0 or (idx + 1) == len(todo):
                        f_lp.flush()
                        el = time.time() - t_start
                        print(f"    {key}: {idx+1}/{len(todo)} ({el:.1f}s, {el/(idx+1):.2f}s/sol)", flush=True)

        # Consolidate shards into single .npz mapping id -> (n_steps, 3584) via flat arrays (ids, mid_mean)
        sid_list, mats = [], []
        for r in recs:
            arr = np.load(f"{shard_dir}/{r['id']}.npy")
            sid_list.extend([r["id"]] * arr.shape[0])
            mats.append(arr)
        np.savez(h_out, ids=np.asarray(sid_list), mid_mean=np.concatenate(mats, axis=0))

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()


def load_h7b_dict(npz_path):
    z = np.load(npz_path, allow_pickle=True)
    ids = z["ids"]
    mat = z["mid_mean"]
    out = {}
    cur_id, start = None, 0
    for idx, i in enumerate(ids):
        s = str(i)
        if s != cur_id:
            if cur_id is not None:
                out[cur_id] = mat[start:idx]
            cur_id, start = s, idx
    if cur_id is not None:
        out[cur_id] = mat[start:len(ids)]
    return out


def fit_probe_generic(sols, idx, H_map):
    X = np.concatenate([H_map[sols[i]["id"]][:sols[i]["label"] + 1] for i in idx]).astype(np.float32)
    y = np.concatenate([np.eye(1, sols[i]["label"] + 1, sols[i]["label"])[0] for i in idx]).astype(int)
    n_comp = min(64, X.shape[0], X.shape[1])
    return make_pipeline(
        StandardScaler(),
        PCA(n_components=n_comp, random_state=0),
        LogisticRegression(C=0.1, max_iter=5000),
    ).fit(X, y)


def oof_probe_generic(sols, train_idx, H_map, seed=0):
    train_idx = np.asarray(train_idx)
    y_sp = np.asarray([sols[i]["split"] for i in train_idx])
    out = {}
    for itr, ite in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(train_idx)), y_sp):
        clf = fit_probe_generic(sols, train_idx[itr], H_map)
        for i in train_idx[ite]:
            out[sols[i]["id"]] = clf.decision_function(H_map[sols[i]["id"]].astype(np.float32))
    return out


def evaluate_all_7b():
    """Evaluate 7B PRM + 7B LP + 7B Layer-19 Probe across ProcessBench, Hard2Verify, MR-GSM8K, PRM800K, and Math-Shepherd."""
    # 1. ProcessBench-1,300
    prm7_pb = {i: r["step_scores"] for i, r in _read_jsonl_map(f"{P}/prm7b_processbench.jsonl").items()}
    lp7_pb = _read_jsonl_map(f"{P}/lp7b_processbench.jsonl")
    H7_pb = load_h7b_dict(f"{P}/h7b_processbench.npz")

    pb_recs = []
    for sp in PB_SPLITS:
        for r in load_pb_split(sp, "")["recs"]:
            pb_recs.append(dict(r, prm_mean=float(np.mean(prm7_pb[r["id"]]))))
    y_pb = np.asarray([int(r["label"] != -1) for r in pb_recs])
    boots_pb = boot_idx(y_pb)

    X_all_pb = matrix(pb_recs, ALL)
    X_ap7_pb = matrix(pb_recs, ALL + ["prm_mean"])
    p_all_pb = evaluate_set(X_all_pb, y_pb, "LR", boots_pb)["p"]
    p_ap7_pb = evaluate_set(X_ap7_pb, y_pb, "LR", boots_pb)["p"]
    p_prm7_pb = np.asarray([1.0 - r["prm_mean"] for r in pb_recs])

    def auc_with_ci(y_v, p_v, b_v):
        pt = float(roc_auc_score(y_v, p_v))
        bs = [roc_auc_score(y_v[idx], p_v[idx]) for idx in b_v]
        return round(pt, 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)

    hard_mask = np.asarray([r["final_answer_correct"] is True for r in pb_recs])
    yh = y_pb[hard_mask]
    bh = boot_idx(yh)
    ph7 = evaluate_set(X_ap7_pb[hard_mask], yh, "LR", bh)["p"]

    p_loso7 = np.zeros(len(y_pb))
    for _, tr, te in loso_folds([r["split"] for r in pb_recs]):
        p_loso7[te] = MODELS["LR"]().fit(X_ap7_pb[tr], y_pb[tr]).predict_proba(X_ap7_pb[te])[:, 1]

    per_split_ap7 = {}
    for sp in PB_SPLITS:
        m = np.asarray([r["split"] == sp for r in pb_recs])
        ys = y_pb[m]
        bs = boot_idx(ys)
        ps = evaluate_set(X_ap7_pb[m], ys, "LR", bs)["p"]
        per_split_ap7[sp] = round(float(roc_auc_score(ys, ps)), 4)

    # ProcessBench 777 erroneous step localisation (10 seeds 0..9)
    pb_sols, _ = sl.load()
    s3_all, s4_all = {}, {}
    for sp in PB_SPLITS:
        s3_all.update(_read_jsonl_map(f"{P}/s3_{sp}.jsonl"))
        s4_all.update(_read_jsonl_map(f"{P}/s4_{sp}.jsonl"))
    for s in pb_sols:
        sid = s["id"]
        key, sym = step_signals(s3_all[sid]["steps"][s["label"]], s4_all[sid]["sympy"]["steps"][s["label"]])
        s["invisible"] = (not key) and (not sym)
        for j, (row, pf) in enumerate(zip(s["rows"], prm_step_features(prm7_pb[sid]))):
            row.update({**pf, **{k: lp7_pb[sid][k][j] for k in LP}})

    splits_err = np.asarray([s["split"] for s in pb_sols])
    loc_7b = {k: {"exact": [], "w1": [], "inv": [], "vis": []} for k in ("(b)+PRM-7B", "(f'-7B)", "Probe-7B alone", "(f'-7B)+Probe-7B")}
    seed0_pb_preds = {}
    for seed in range(10):
        pr_b, pr_f, pr_p, pr_s = {}, {}, {}, {}
        for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(pb_sols)), splits_err):
            cb = fit_steps(pb_sols, tr, B_PRM_FEATS)
            cf = fit_steps(pb_sols, tr, FP_FEATS)
            cp = fit_probe_generic(pb_sols, tr, H7_pb)
            in_z = oof_probe_generic(pb_sols, tr, H7_pb, seed=seed)
            wk = [dict(s, rows=[dict(r) for r in s["rows"]]) for s in pb_sols]
            for i in tr:
                for r, z in zip(wk[i]["rows"], in_z[pb_sols[i]["id"]]):
                    r["probe"] = float(z)
            for i in te:
                zt = cp.decision_function(H7_pb[pb_sols[i]["id"]].astype(np.float32))
                for r, z in zip(wk[i]["rows"], zt):
                    r["probe"] = float(z)
                pr_p[pb_sols[i]["id"]] = pe.first_error_from_logit(zt)
            cs = fit_steps(wk, tr, FP_FEATS + ["probe"])
            for i in te:
                sid = pb_sols[i]["id"]
                pr_b[sid] = predict_steps(cb, pb_sols[i], B_PRM_FEATS)
                pr_f[sid] = predict_steps(cf, pb_sols[i], FP_FEATS)
                pr_s[sid] = predict_steps(cs, wk[i], FP_FEATS + ["probe"])
        for mname, pmap in [("(b)+PRM-7B", pr_b), ("(f'-7B)", pr_f), ("Probe-7B alone", pr_p), ("(f'-7B)+Probe-7B", pr_s)]:
            loc_7b[mname]["exact"].append(100.0 * np.mean([pmap[s["id"]] == s["label"] for s in pb_sols]))
            loc_7b[mname]["w1"].append(100.0 * np.mean([abs(pmap[s["id"]] - s["label"]) <= 1 for s in pb_sols]))
            loc_7b[mname]["inv"].append(100.0 * np.mean([pmap[s["id"]] == s["label"] for s in pb_sols if s["invisible"]]))
            loc_7b[mname]["vis"].append(100.0 * np.mean([pmap[s["id"]] == s["label"] for s in pb_sols if not s["invisible"]]))
        if seed == 0:
            seed0_pb_preds = {"(f'-7B)": pr_f, "(f'-7B)+Probe-7B": pr_s}

    gsm_err = [s for s in pb_sols if s["split"] == "gsm8k"]
    cands_t7 = sorted({x for s in gsm_err for x in prm7_pb[s["id"]]} | {1.01})
    t_prm7_step_pb = max(cands_t7, key=lambda t: np.mean([first_below(prm7_pb[s["id"]], t) == s["label"] for s in gsm_err]))
    prm7_alone_pb_steps = {r["id"]: first_below(prm7_pb[r["id"]], t_prm7_step_pb) for r in pb_recs}

    def pb_proto(sc_vec, st_map):
        ps = [{"id": r["id"], "split": r["split"], "label": r["label"], "score": float(q),
               "steps": {"r": st_map.get(r["id"])}} for r, q in zip(pb_recs, sc_vec)]
        tf = gsm8k_threshold(ps, "r")
        by_sp = {sp: round(float(metrics([x for x in ps if x["split"] == sp],
                                         [x["score"] > tf for x in ps if x["split"] == sp],
                                         [x["steps"]["r"] for x in ps if x["split"] == sp])[2]), 2) for sp in PB_SPLITS}
        ae, ac, pf1 = metrics(ps, [x["score"] > tf for x in ps], [x["steps"]["r"] for x in ps])
        return {"threshold": round(float(tf), 4), "per_split_f1": by_sp, "mean_f1": round(float(np.mean(list(by_sp.values()))), 2),
                "pooled_f1": round(float(pf1), 2), "acc_err": round(float(ae), 2), "acc_corr": round(float(ac), 2)}

    pb_proto_prm7 = pb_proto(p_prm7_pb, prm7_alone_pb_steps)
    pb_proto_fp7 = pb_proto(p_ap7_pb, seed0_pb_preds["(f'-7B)"])
    pb_proto_stk7 = pb_proto(p_ap7_pb, seed0_pb_preds["(f'-7B)+Probe-7B"])

    # Fit frozen 7B ProcessBench-1,300 models for zero-shot transfer to MR-GSM8K-500 & Hard2Verify-200
    full_det7 = MODELS["LR"]().fit(X_ap7_pb, y_pb)
    err_idx_pb = np.arange(len(pb_sols))
    full_fp7 = fit_steps(pb_sols, err_idx_pb, FP_FEATS)
    full_pr7 = fit_probe_generic(pb_sols, err_idx_pb, H7_pb)
    oof_z7_pb = oof_probe_generic(pb_sols, err_idx_pb, H7_pb, seed=0)
    wk_full_pb = [dict(s, rows=[dict(r, probe=float(z)) for r, z in zip(s["rows"], oof_z7_pb[s["id"]])]) for s in pb_sols]
    full_stk7 = fit_steps(wk_full_pb, err_idx_pb, FP_FEATS + ["probe"])

    def load_external_7b(split_pa, prm7_path, lp7_path, h7_path, split_tag):
        raw = {r["id"]: r for r in sbd.read_jsonl(split_pa["raw"])}
        pb, s3, s4, s7 = (_read_jsonl_map(split_pa[k]) for k in ("pb", "s3", "s4", "s7"))
        prm7 = {i: r["step_scores"] for i, r in _read_jsonl_map(prm7_path).items()}
        lp7 = _read_jsonl_map(lp7_path)
        H7 = load_h7b_dict(h7_path)
        n_claims = defaultdict(lambda: defaultdict(int))
        for c in sbd.read_jsonl(split_pa["claims"]):
            n_claims[c["id"]][c["step"]] += 1
        recs, sols = [], []
        for i, rw in raw.items():
            recs.append(dict(s7[i], split=split_tag, prm_mean=float(np.mean(prm7[i]))))
            inv = None
            if rw["label"] != -1:
                key, sym = step_signals(s3[i]["steps"][rw["label"]], s4[i]["sympy"]["steps"][rw["label"]])
                inv = (not key) and (not sym)
            sols.append({
                "id": i, "split": split_tag, "label": rw["label"], "n": len(pb[i]["steps"]),
                "invisible": inv, "rows": sbe.step_rows(s3[i], s4[i], pb[i], n_claims[i], prm7[i], lp7[i]),
            })
        return recs, sols, H7, prm7

    def eval_zero_shot_7b(recs, sols, H7, prm7):
        yv = np.asarray([int(r["label"] != -1) for r in recs])
        bv = boot_idx(yv)
        sc_ap7 = full_det7.predict_proba(matrix(recs, ALL + ["prm_mean"]))[:, 1]
        sc_prm7 = np.asarray([1.0 - r["prm_mean"] for r in recs])

        err_s = [s for s in sols if s["label"] != -1]
        rng_b = np.random.default_rng(0).integers(0, len(err_s), size=(2000, len(err_s)))
        st_prm7 = {s["id"]: first_below(prm7[s["id"]], t_prm7_step_pb) for s in sols}
        st_fp7 = {s["id"]: predict_steps(full_fp7, s, FP_FEATS) for s in sols}
        st_pr7, st_stk7 = {}, {}
        for s in sols:
            z = full_pr7.decision_function(H7[s["id"]].astype(np.float32))
            st_pr7[s["id"]] = pe.first_error_from_logit(z)
            w = dict(s, rows=[dict(r, probe=float(v)) for r, v in zip(s["rows"], z)])
            st_stk7[s["id"]] = predict_steps(full_stk7, w, FP_FEATS + ["probe"])

        def loc_stats(pmap):
            ex = np.asarray([int(pmap.get(s["id"]) == s["label"]) for s in err_s], float) * 100.0
            w1 = np.asarray([int(pmap.get(s["id"]) is not None and abs(pmap[s["id"]] - s["label"]) <= 1) for s in err_s], float) * 100.0
            ci = np.percentile([ex[idx].mean() for idx in rng_b], [2.5, 97.5])
            inv = [100.0 * int(pmap.get(s["id"]) == s["label"]) for s in err_s if s["invisible"]]
            return {"exact": round(float(ex.mean()), 2), "exact_ci": [round(float(ci[0]), 2), round(float(ci[1]), 2)],
                    "within_one": round(float(w1.mean()), 2), "invisible_exact": round(float(np.mean(inv)), 2) if inv else None}

        rng_p = np.random.default_rng(0).integers(0, len(recs), size=(2000, len(recs)))

        def proto_stats(sc_v, pmap, thr):
            fl = [float(q) > thr for q in sc_v]
            ps = [pmap.get(r["id"]) for r in recs]
            ae, ac, f1 = metrics(recs, fl, ps)
            bs = [metrics([recs[i] for i in idx], [fl[i] for i in idx], [ps[i] for i in idx])[2] for idx in rng_p]
            ci = np.percentile(bs, [2.5, 97.5])
            return {"threshold": thr, "f1": round(float(f1), 2), "ci": [round(float(ci[0]), 2), round(float(ci[1]), 2)],
                    "acc_err": round(float(ae), 2), "acc_corr": round(float(ac), 2)}

        return {
            "n_total": len(recs), "n_err": len(err_s),
            "detection": {
                "ALL_plus_PRM7B": auc_with_ci(yv, sc_ap7, bv),
                "PRM7B_alone": auc_with_ci(yv, sc_prm7, bv),
            },
            "localisation": {
                "PRM7B_first_below_t": loc_stats(st_prm7),
                "(f'-7B)": loc_stats(st_fp7),
                "Probe-7B_alone": loc_stats(st_pr7),
                "(f'-7B)+Probe-7B": loc_stats(st_stk7),
            },
            "protocol_frozen_gsm8k_thr": {
                "PRM7B_alone": proto_stats(sc_prm7, st_prm7, pb_proto_prm7["threshold"]),
                "ALL_plus_PRM7B_fprime7B": proto_stats(sc_ap7, st_fp7, pb_proto_fp7["threshold"]),
                "ALL_plus_PRM7B_fprime7B_probe7B": proto_stats(sc_ap7, st_stk7, pb_proto_stk7["threshold"]),
            },
        }

    mr7 = load_external_7b(sbd.paths("mr_gsm8k_500"), f"{P}/prm7b_mr_gsm8k_500.jsonl",
                           f"{P}/lp7b_mr_gsm8k_500.jsonl", f"{P}/h7b_mr_gsm8k_500.npz", "mr_gsm8k_500")
    h2v7 = load_external_7b(sbd.paths("hard2verify"), f"{P}/sb_hard2verify_prm7b.jsonl",
                            f"{P}/sb_hard2verify_lp7b.jsonl", f"{P}/sb_hard2verify_h7b.npz", "hard2verify")

    # ProcessBench-free OOD 200->100 on PRM800K and Math-Shepherd with 7B features
    import prm800k_train_eval as p8e
    p8_tr7 = load_external_7b(p8d.paths("prm800k_train"), f"{P}/prm7b_prm800k_train.jsonl",
                              f"{P}/lp7b_prm800k_train.jsonl", f"{P}/h7b_prm800k_train.npz", "prm800k_train")
    p8_te7 = load_external_7b(p8d.paths("prm800k_test"), f"{P}/prm7b_prm800k_test.jsonl",
                              f"{P}/lp7b_prm800k_test.jsonl", f"{P}/h7b_prm800k_test.npz", "prm800k_test")
    ms_tr7 = load_external_7b(msd.paths("math_shepherd_train"), f"{P}/prm7b_math_shepherd_train.jsonl",
                              f"{P}/lp7b_math_shepherd_train.jsonl", f"{P}/h7b_math_shepherd_train.npz", "math_shepherd_train")
    ms_te7 = load_external_7b(msd.paths("math_shepherd_test"), f"{P}/prm7b_math_shepherd_test.jsonl",
                              f"{P}/lp7b_math_shepherd_test.jsonl", f"{P}/h7b_math_shepherd_test.npz", "math_shepherd_test")

    p8_m7, _, _ = p8e.train_on_prm800k(*p8_tr7)
    ms_m7, _, _ = p8e.train_on_prm800k(*ms_tr7)

    def summarize_ood_7b(models, te_tuple):
        recs, sols, H7, prm7 = te_tuple
        sc, st = p8e.apply_prm800k_models(models, recs, sols, H7, prm7)
        yv = np.asarray([int(r["label"] != -1) for r in recs])
        bv = boot_idx(yv)
        err_s = [s for s in sols if s["label"] != -1]
        t_p = models["thresholds"]["all_prm_probe_flag"]
        t_a = models["thresholds"]["prm_alone_flag"]
        f1_ours = metrics(recs, [float(q) > t_p for q in sc["ALL + PRM"]], [st["(f') + probe"].get(r["id"]) for r in recs])[2]
        f1_prm = metrics(recs, [float(q) > t_a for q in sc["PRM alone"]], [st["PRM first below t"].get(r["id"]) for r in recs])[2]
        return {
            "ALL_plus_PRM7B_auroc": auc_with_ci(yv, sc["ALL + PRM"], bv),
            "PRM7B_alone_auroc": auc_with_ci(yv, sc["PRM alone"], bv),
            "(f'-7B)_exact_w1": [
                round(100.0 * float(np.mean([st["(f')"][s["id"]] == s["label"] for s in err_s])), 2),
                round(100.0 * float(np.mean([abs(st["(f')"][s["id"]] - s["label"]) <= 1 for s in err_s])), 2),
            ],
            "(f'-7B)+Probe7B_exact_w1": [
                round(100.0 * float(np.mean([st["(f') + probe"][s["id"]] == s["label"] for s in err_s])), 2),
                round(100.0 * float(np.mean([abs(st["(f') + probe"][s["id"]] - s["label"]) <= 1 for s in err_s])), 2),
            ],
            "protocol_f1_ours_7B": round(float(f1_ours), 2),
            "protocol_f1_prm7B_alone": round(float(f1_prm), 2),
        }

    return {
        "processbench_1300_7B": {
            "detection": {
                "PRM7B_mean_only": auc_with_ci(y_pb, p_prm7_pb, boots_pb),
                "ALL_plus_PRM7B": auc_with_ci(y_pb, p_ap7_pb, boots_pb),
                "delta_vs_ALL": tuple(round(float(x), 4) for x in paired_delta(y_pb, p_ap7_pb, p_all_pb, boots_pb)),
                "hard_subset_ALL_plus_PRM7B": auc_with_ci(yh, ph7, bh),
                "loso_ALL_plus_PRM7B": auc_with_ci(y_pb, p_loso7, boots_pb),
                "per_split_ALL_plus_PRM7B": per_split_ap7,
            },
            "localisation_10seed_mean": {
                "PRM7B_alone_exact": round(100.0 * float(np.mean([prm7_alone_pb_steps[s["id"]] == s["label"] for s in pb_sols])), 2),
                **{
                    k: {
                        "exact": round(float(np.mean(v["exact"])), 2),
                        "within_one": round(float(np.mean(v["w1"])), 2),
                        "invisible_exact": round(float(np.mean(v["inv"])), 2),
                        "visible_exact": round(float(np.mean(v["vis"])), 2),
                    }
                    for k, v in loc_7b.items()
                },
            },
            "protocol_gsm8k_threshold": {
                "PRM7B_alone": pb_proto_prm7,
                "ALL_plus_PRM7B_fprime7B": pb_proto_fp7,
                "ALL_plus_PRM7B_fprime7B_probe7B": pb_proto_stk7,
            },
        },
        "zero_shot_hard2verify_200_7B": eval_zero_shot_7b(*h2v7),
        "zero_shot_mr_gsm8k_500_7B": eval_zero_shot_7b(*mr7),
        "ood_prm800k_200_to_100_7B": summarize_ood_7b(p8_m7, p8_te7),
        "ood_math_shepherd_200_to_100_7B": summarize_ood_7b(ms_m7, ms_te7),
        "transfer_prm800k_to_math_shepherd_7B": summarize_ood_7b(p8_m7, ms_te7),
    }


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    os.makedirs("results/logs", exist_ok=True)
    ensure_hard2verify_1p5b_features()
    datasets = collect_all_benchmark_pb_records()
    extract_prm_7b(datasets)
    extract_lm_7b_lp_and_hidden(datasets)
    res = evaluate_all_7b()
    with open("results/scale_7b_summary.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    txt = json.dumps(res, indent=2)
    with open("results/logs/scale_7b_eval.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)
