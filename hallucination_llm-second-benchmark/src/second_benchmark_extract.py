"""Second benchmark: feature extraction with the frozen pipeline's own code, unchanged settings.

  fetch      download the benchmark files at their pinned revisions into data/external/ (git-ignored)
  prepare    sample (src/second_benchmark_data.py) -> data/processed/sb_<bench>_{raw,pb}.jsonl and
             results/second_benchmark_sample_<bench>.csv
  samples    Stage 2: 5 samples per problem, Qwen2.5-Math-1.5B-Instruct rev aafeb0fc6f, temperature 0.7, top-p 0.95,
             seed 0, through src/stage2_generate.py (cap 768 new tokens for MR-GSM8K as for GSM8K; 1024 for Hard2Verify
             as for the other ProcessBench splits). stage2_generate.py itself uses a GPU (fp16) when one is present,
             as the committed Colab splits did, and the CPU (fp32) otherwise.
  forward    one pass per solution over the ORIGINAL solution: Skywork PRM step scores (prm_step_scores.build_input,
             value head at the "\\n" separators) and, from one Qwen2.5-Math-1.5B-Instruct forward pass, the token log-prob
             step features (step_token_logprob.build_input / step_stats) and the per-step hidden states
             (step_hidden_states.step_vectors; layers 19 and 28) -- the same prompt, step boundaries and token mapping
             as the committed runs, fp32 on --device (cpu by default; cuda on Colab). Hidden states: one .npz per
             solution in data/processed/sb_<bench>_hidden/ (local only).
  derive     Stage 4 SymPy (verify_record), Stage 3 support (align), Stage 7 consistency (features), Stage 5 claims
             (extract_claims) -> sb_<bench>_{s4,s3,s7,claims}.jsonl  (CPU; run where the results are evaluated)
  package    results/second_benchmark_features_<bench>.tar.gz with ONLY the extracted feature files of the sampled ids:
             Stage 2 samples (problem text removed), PRM step scores, token log-prob features, hidden-state shards, and a
             manifest (sha256 per file, versions, device). Copy it back and unpack at the repository root.
All steps are resumable and read no label (labels are copied as targets only, as in the committed pipeline).

Usage (from the repository root; --root runs from another directory):
  python src/second_benchmark_extract.py fetch --bench hard2verify
  python src/second_benchmark_extract.py prepare [--bench hard2verify] [--n-max 200]
  python src/second_benchmark_extract.py samples --bench hard2verify [--limit 20]
  python src/second_benchmark_extract.py forward --bench hard2verify [--device cuda] [--limit 20]
  python src/second_benchmark_extract.py package --bench hard2verify
  python src/second_benchmark_extract.py derive --bench mr_gsm8k
"""
import argparse, csv, hashlib, io, json, os, subprocess, sys, tarfile, time
from collections import Counter
import numpy as np
import second_benchmark_data as d

CAP = {"mr_gsm8k": 768, "mr_gsm8k_500": 768, "hard2verify": 1024}
# CPU time per problem (20-problem timing): MR-GSM8K 3.3 s forward + 46 s Stage 2 -> 500 problems ~6.9 h, over the
# 2-hour budget, so a seed-0 class-balanced subset of the 500 is used (140 problems, ~1.9 h).
REDUCED = {"mr_gsm8k": 140}
FETCH = {
    "mr_gsm8k": [("https://raw.githubusercontent.com/dvlab-research/MR-GSM8K/3f666d60dd5f2fe31d619c528076bac54f4a13b7/"
                  "dataset/MR-GSM8K.json", d.MR_PATH)],
    "hard2verify": [("hf:Salesforce/Hard2Verify@8f1226246127de3775e92006435ec84781183079:test.jsonl", d.H2V_PATH)],
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(benches):
    import urllib.request
    for b in benches:
        for src, dst in FETCH[b]:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(dst):
                print(f"{dst} exists ({os.path.getsize(dst)} bytes)")
                continue
            if src.startswith("hf:"):
                from huggingface_hub import hf_hub_download
                repo, rest = src[3:].split("@")
                rev, fn = rest.split(":")
                path = hf_hub_download(repo, fn, repo_type="dataset", revision=rev, local_dir=os.path.dirname(dst))
                assert os.path.abspath(path) == os.path.abspath(dst), path
            else:
                urllib.request.urlretrieve(src, dst)
            print(f"{src} -> {dst} ({os.path.getsize(dst)} bytes, sha256 {sha256(dst)})")


def prepare(benches, n_max=None):
    ours = d.our_problems()
    for b in benches:
        recs = d.load_raw(b)
        ov = d.overlap(recs, ours)
        chosen = d.choose(recs, ov)
        if b in REDUCED:
            chosen = d.choose(chosen, {}, n_max=REDUCED[b])
        if n_max:                                   # balanced seed-0 subset: keeps every correct one while n_max >= 2 x them
            chosen = d.choose(chosen, {}, n_max=n_max)
        pa = d.paths(b)
        d.write_jsonl(pa["raw"], chosen)
        d.write_jsonl(pa["pb"], [d.to_pb(r) for r in chosen])
        with open(pa["sample_csv"], "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "source_id", "benchmark", "generator", "question_type", "label",
                                              "erroneous", "n_steps", "final_answer_correct"])
            w.writeheader()
            for r in chosen:
                w.writerow({"id": r["id"], "source_id": r["source_id"], "benchmark": b, "generator": r["generator"],
                            "question_type": r["question_type"], "label": r["label"], "erroneous": r["label"] != -1,
                            "n_steps": len(r["steps"]), "final_answer_correct": r["final_answer_correct"]})
        print(f"{b}: {len(recs)} solutions; overlap with our 1,300 problems {dict(Counter(v or 'none' for v in ov.values()))}; "
              f"sample {len(chosen)} ({sum(r['label'] != -1 for r in chosen)} erroneous) -> {pa['raw']}, {pa['pb']}, "
              f"{pa['sample_csv']}")


def samples(bench, limit):
    pa = d.paths(bench)
    cmd = [sys.executable, "src/stage2_generate.py", "--input", pa["pb"], "--output", pa["samples"], "--n", "5",
           "--temperature", "0.7", "--top-p", "0.95", "--max-new-tokens", str(CAP[bench]), "--batch-size", "2", "--seed", "0"]
    if limit:
        cmd += ["--limit", str(limit)]
    t = time.time()
    subprocess.run(cmd, check=True)
    print(f"stage 2 wall time {time.time() - t:.0f} s", flush=True)


def forward(bench, limit, device="cpu"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import prm_step_scores as prm
    import step_hidden_states as sh
    import step_token_logprob as stl
    pa = d.paths(bench)
    pb = d.read_jsonl(pa["pb"])[:limit or None]
    os.makedirs(pa["hidden"], exist_ok=True)
    done_prm = {r["id"] for r in d.read_jsonl(pa["prm"])} if os.path.exists(pa["prm"]) else set()
    done_lp = {r["id"] for r in d.read_jsonl(pa["lp"])} if os.path.exists(pa["lp"]) else set()
    todo = [r for r in pb if r["id"] not in done_prm or r["id"] not in done_lp
            or not os.path.exists(f"{pa['hidden']}/{r['id']}.npz")]
    print(f"{bench}: {len(pb)} solutions, {len(todo)} to do; device {device}, fp32", flush=True)
    if not todo:
        return
    # two phases, one model in memory at a time (two fp32 1.5B models do not fit next to other apps in 16 GB)
    import gc
    t_prm = t_q = 0.0
    need_prm = [r for r in todo if r["id"] not in done_prm]
    if need_prm:
        tok_p, base, head, _ = prm.load_model()
        base, head = base.to(device), head.to(device)
        cpu_prm = None
        with open(pa["prm"], "a", encoding="utf-8") as fp:
            for k, r in enumerate(need_prm):
                steps = [s["text"] for s in r["steps"]]
                t = time.time()
                ids_p, pos = prm.build_input(tok_p, r["problem"], steps)       # = prm_step_scores.score, on `device`
                try:
                    with torch.inference_mode():
                        h = base(input_ids=torch.tensor([ids_p], device=device)).last_hidden_state[0]
                        sc = [round(float(x), 5) for x in torch.sigmoid(head(h[pos]).squeeze(-1)).cpu()]
                except torch.OutOfMemoryError:
                    # very long proofs (e.g. Hard2Verify): identical fp32 computation on CPU for this solution only
                    h = None
                    torch.cuda.empty_cache()
                    if cpu_prm is None:
                        _, b_c, h_c, _ = prm.load_model()
                        cpu_prm = (b_c.eval(), h_c.eval())
                    print(f"  PRM {r['id']}: CUDA OOM at {len(ids_p)} tokens -> CPU fp32 fallback", flush=True)
                    with torch.inference_mode():
                        h = cpu_prm[0](input_ids=torch.tensor([ids_p])).last_hidden_state[0]
                        sc = [round(float(x), 5) for x in torch.sigmoid(cpu_prm[1](h[pos]).squeeze(-1))]
                t_prm += time.time() - t
                assert len(sc) == len(steps)
                fp.write(json.dumps({"id": r["id"], "step_scores": sc, "n_tokens": len(ids_p)}) + "\n")
                fp.flush()
                if (k + 1) % 10 == 0 or k + 1 == len(need_prm):
                    print(f"  PRM {k + 1}/{len(need_prm)}: {t_prm:.0f} s ({t_prm / (k + 1):.2f} s per solution)", flush=True)
        del base, head
        gc.collect()
    need_q = [r for r in todo if r["id"] not in done_lp or not os.path.exists(f"{pa['hidden']}/{r['id']}.npz")]
    if not need_q:
        return
    tok = AutoTokenizer.from_pretrained(stl.MODEL, revision=stl.REV)
    model = AutoModelForCausalLM.from_pretrained(stl.MODEL, revision=stl.REV, dtype=torch.float32).to(device).eval()
    assert model.config.num_hidden_layers == sh.N_LAYERS
    ntok = []
    cpu_model = None
    with open(pa["lp"], "a", encoding="utf-8") as fl:
        for k, r in enumerate(need_q):
            steps = [s["text"] for s in r["steps"]]
            t = time.time()
            ids, spans = stl.build_input(tok, r["problem"], steps)
            def _run(m, dev):
                with torch.inference_mode():
                    out = m(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True)
                    logp = torch.log_softmax(out.logits[0, :-1].float(), dim=-1)
                    lp = [0.0] + logp.gather(1, torch.tensor(ids[1:], device=dev)[:, None])[:, 0].cpu().tolist()
                    hs = out.hidden_states
                    assert len(hs) == sh.N_LAYERS + 1
                    hid = {sh.MID: hs[sh.MID][0].float().cpu().numpy(), sh.FIN: hs[sh.FIN][0].float().cpu().numpy()}
                return out, logp, hs, lp, hid
            try:
                out, logp, hs, lp, hid = _run(model, device)
            except torch.OutOfMemoryError:
                # very long proofs (e.g. Hard2Verify): identical fp32 computation on CPU for this solution only
                torch.cuda.empty_cache()
                if cpu_model is None:
                    cpu_model = AutoModelForCausalLM.from_pretrained(stl.MODEL, revision=stl.REV, dtype=torch.float32).eval()
                print(f"  Qwen {r['id']}: CUDA OOM at {len(ids)} tokens -> CPU fp32 fallback", flush=True)
                out, logp, hs, lp, hid = _run(cpu_model, "cpu")
            toks = [tok.convert_tokens_to_string([x]) for x in tok.convert_ids_to_tokens(ids)]
            st = stl.step_stats(lp, toks, spans)
            vec = sh.step_vectors(hid, spans)
            del out, logp, hs
            t_q += time.time() - t
            ntok.append(len(ids))
            if r["id"] not in done_lp:
                fl.write(json.dumps({"id": r["id"], **st, "n_tokens": len(ids)}) + "\n")
                fl.flush()
            tmp = f"{pa['hidden']}/{r['id']}.tmp.npz"
            np.savez(tmp, **vec)
            os.replace(tmp, f"{pa['hidden']}/{r['id']}.npz")
            if (k + 1) % 10 == 0 or k + 1 == len(need_q):
                print(f"  Qwen {k + 1}/{len(need_q)}: {t_q:.0f} s ({t_q / (k + 1):.2f} s per solution, "
                      f"{np.mean(ntok):.0f} tokens per solution)", flush=True)


def derive(bench):
    from stage3_align import align, solution_features
    from stage4_sympy_verify import verify_record
    from stage5_claims import extract_claims
    from stage7_consistency import features
    pa = d.paths(bench)
    raw = {r["id"]: r for r in d.read_jsonl(pa["raw"])}
    pb = d.read_jsonl(pa["pb"])
    smp = {r["id"]: r for r in d.read_jsonl(pa["samples"])}
    missing = [r["id"] for r in pb if r["id"] not in smp]
    if missing:
        raise SystemExit(f"ERROR: {len(missing)} problems have no Stage 2 samples, e.g. {missing[:3]}")
    s4 = [verify_record(r) for r in pb]
    d.write_jsonl(pa["s4"], s4)
    s3 = []
    for r in pb:
        steps, _ = align(r, smp[r["id"]]["samples"])
        s3.append({"id": r["id"], "label": r["label"], **solution_features(steps), "steps": steps})
    d.write_jsonl(pa["s3"], s3)
    s4d = {r["id"]: r for r in s4}
    s7 = [features(smp[r["id"]], s4d[r["id"]], raw[r["id"]], CAP[bench]) for r in pb]
    d.write_jsonl(pa["s7"], s7)
    claims = [{"id": r["id"], "split": bench, **c} for r in pb for c in extract_claims(r["problem"], r["steps"])]
    d.write_jsonl(pa["claims"], claims)
    print(f"{bench}: s4 {len(s4)}, s3 {len(s3)}, s7 {len(s7)}, claims {len(claims)}")


def reuse(bench, source):
    """Copy already-extracted Stage 2 samples, PRM, log-prob records and hidden shards of `source` for the ids in `bench`'s
    sample (same ids, same settings), so only the remaining ids are extracted. Existing records are kept."""
    import shutil
    pa, ps = d.paths(bench), d.paths(source)
    ids = {r["id"] for r in d.read_jsonl(pa["pb"])}
    for k in ("samples", "prm", "lp"):
        have = {r["id"] for r in d.read_jsonl(pa[k])} if os.path.exists(pa[k]) else set()
        new = [r for r in d.read_jsonl(ps[k]) if r["id"] in ids and r["id"] not in have]
        seen = set()
        new = [r for r in new if not (r["id"] in seen or seen.add(r["id"]))]
        with open(pa[k], "a", encoding="utf-8") as f:
            for r in new:
                f.write(json.dumps(r) + "\n")
        print(f"{k}: {len(new)} records copied from {ps[k]}")
    os.makedirs(pa["hidden"], exist_ok=True)
    n = 0
    for i in ids:
        src, dst = f"{ps['hidden']}/{i}.npz", f"{pa['hidden']}/{i}.npz"
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            n += 1
    print(f"hidden: {n} shards copied from {ps['hidden']}")


def package(bench, out=None):
    """Only the extracted features of the sampled ids; Stage 2 records without the (benchmark) problem text."""
    pa = d.paths(bench)
    ids = [r["id"] for r in d.read_jsonl(pa["pb"])]
    out = out or f"results/second_benchmark_features_{bench}.tar.gz"
    files = {}
    smp = {r["id"]: r for r in d.read_jsonl(pa["samples"])}
    prm = {r["id"]: r for r in d.read_jsonl(pa["prm"])}
    lp = {r["id"]: r for r in d.read_jsonl(pa["lp"])}
    missing = [i for i in ids if i not in smp or i not in prm or i not in lp or not os.path.exists(f"{pa['hidden']}/{i}.npz")]
    if missing:
        raise SystemExit(f"ERROR: {len(missing)} sampled ids are not fully extracted, e.g. {missing[:3]}")
    files[pa["samples"]] = "".join(json.dumps({k: v for k, v in smp[i].items() if k != "problem"}) + "\n" for i in ids).encode()
    files[pa["prm"]] = "".join(json.dumps(prm[i]) + "\n" for i in ids).encode()
    files[pa["lp"]] = "".join(json.dumps(lp[i]) + "\n" for i in ids).encode()
    for i in ids:
        files[f"{pa['hidden']}/{i}.npz"] = open(f"{pa['hidden']}/{i}.npz", "rb").read()
    import torch, transformers
    manifest = {"benchmark": bench, "n_solutions": len(ids), "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                "files": {p: hashlib.sha256(b).hexdigest() for p, b in files.items()},
                "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
                "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"}
    files[f"results/second_benchmark_features_{bench}_manifest.json"] = json.dumps(manifest, indent=1).encode()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        for p, b in files.items():
            ti = tarfile.TarInfo(p)
            ti.size, ti.mtime = len(b), 0
            tar.addfile(ti, io.BytesIO(b))
    print(f"{len(ids)} solutions, {len(files)} files -> {out}: {os.path.getsize(out) / 2**20:.1f} MB, sha256 {sha256(out)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "prepare", "samples", "forward", "derive", "package", "reuse"])
    ap.add_argument("--bench", choices=d.ALL_BENCHES)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-max", type=int, default=0, help="prepare: seed-0 balanced subset of at most this many")
    ap.add_argument("--device", default="cpu", help="forward: cpu or cuda")
    ap.add_argument("--root", default=".", help="repository root (all paths are relative to it)")
    ap.add_argument("--out", default=None, help="package: output .tar.gz")
    ap.add_argument("--source", default="mr_gsm8k", help="reuse: benchmark whose extracted records are copied")
    a = ap.parse_args()
    os.chdir(a.root)
    benches = [a.bench] if a.bench else d.BENCHES
    if a.cmd == "fetch":
        fetch(benches)
    elif a.cmd == "prepare":
        prepare(benches, a.n_max)
    elif a.cmd == "samples":
        samples(a.bench, a.limit)
    elif a.cmd == "forward":
        forward(a.bench, a.limit, a.device)
    elif a.cmd == "reuse":
        reuse(a.bench, a.source)
    elif a.cmd == "package":
        package(a.bench, a.out)
    else:
        derive(a.bench)
