"""Feature extraction for PRM800K train/test splits using the frozen pipeline's settings.

Commands:
  prepare   sample balanced, deduplicated prm800k_train and prm800k_test -> data/processed/prm800k_{train,test}_{raw,pb}.jsonl
  samples   Stage 2: 5 samples per problem, Qwen2.5-Math-1.5B-Instruct rev aafeb0fc6f, cap 1024 tokens, seed 0
  forward   Skywork PRM step scores + Qwen token log-probs + layers 19/28 hidden states (fp32 on --device)
  derive    Stage 4 SymPy + Stage 3 alignment + Stage 7 consistency + Stage 5 claims
  package   bundle extracted features + sha256 manifest (for Colab -> local transfer)

Usage:
  python src/prm800k_extract.py prepare [--n-train 200] [--n-test 100] [--seed 0]
  python src/prm800k_extract.py samples --split prm800k_train [--limit 0]
  python src/prm800k_extract.py forward --split prm800k_train [--device cpu|cuda] [--limit 0]
  python src/prm800k_extract.py derive --split prm800k_train
  python src/prm800k_extract.py package [--split prm800k_train]
"""
import argparse, gc, hashlib, io, json, os, subprocess, sys, tarfile, time
import numpy as np
import prm800k_data as pd_mod
import second_benchmark_data as sbd

CAP = 1024


def samples(split, limit=0):
    pa = pd_mod.paths(split)
    cmd = [sys.executable, "src/stage2_generate.py", "--input", pa["pb"], "--output", pa["samples"],
           "--n", "5", "--temperature", "0.7", "--top-p", "0.95", "--max-new-tokens", str(CAP),
           "--batch-size", "2", "--seed", "0"]
    if limit:
        cmd += ["--limit", str(limit)]
    t = time.time()
    subprocess.run(cmd, check=True)
    print(f"{split} stage 2 wall time {time.time() - t:.0f} s", flush=True)


def forward(split, limit=0, device="cpu"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import prm_step_scores as prm
    import step_hidden_states as sh
    import step_token_logprob as stl

    pa = pd_mod.paths(split)
    pb = sbd.read_jsonl(pa["pb"])[:limit or None]
    os.makedirs(pa["hidden"], exist_ok=True)
    done_prm = {r["id"] for r in sbd.read_jsonl(pa["prm"])} if os.path.exists(pa["prm"]) else set()
    done_lp = {r["id"] for r in sbd.read_jsonl(pa["lp"])} if os.path.exists(pa["lp"]) else set()
    todo = [r for r in pb if r["id"] not in done_prm or r["id"] not in done_lp
            or not os.path.exists(f"{pa['hidden']}/{r['id']}.npz")]
    print(f"{split}: {len(pb)} solutions, {len(todo)} to do; device {device}, fp32", flush=True)
    if not todo:
        return

    t_prm = t_q = 0.0
    need_prm = [r for r in todo if r["id"] not in done_prm]
    if need_prm:
        tok_p, base, head, _ = prm.load_model()
        base, head = base.to(device), head.to(device)
        with open(pa["prm"], "a", encoding="utf-8") as fp:
            for k, r in enumerate(need_prm):
                steps = [s["text"] for s in r["steps"]]
                t = time.time()
                ids_p, pos = prm.build_input(tok_p, r["problem"], steps)
                with torch.inference_mode():
                    h = base(input_ids=torch.tensor([ids_p], device=device)).last_hidden_state[0]
                    sc = [round(float(x), 5) for x in torch.sigmoid(head(h[pos]).squeeze(-1)).cpu()]
                t_prm += time.time() - t
                assert len(sc) == len(steps)
                fp.write(json.dumps({"id": r["id"], "step_scores": sc, "n_tokens": len(ids_p)}) + "\n")
                fp.flush()
                if (k + 1) % 10 == 0 or k + 1 == len(need_prm):
                    print(f"  PRM {k + 1}/{len(need_prm)}: {t_prm:.0f} s ({t_prm / (k + 1):.2f} s/sol)", flush=True)
        del base, head
        gc.collect()

    need_q = [r for r in todo if r["id"] not in done_lp or not os.path.exists(f"{pa['hidden']}/{r['id']}.npz")]
    if not need_q:
        return
    tok = AutoTokenizer.from_pretrained(stl.MODEL, revision=stl.REV)
    model = AutoModelForCausalLM.from_pretrained(stl.MODEL, revision=stl.REV, dtype=torch.float32).to(device).eval()
    assert model.config.num_hidden_layers == sh.N_LAYERS
    ntok = []
    with open(pa["lp"], "a", encoding="utf-8") as fl:
        for k, r in enumerate(need_q):
            steps = [s["text"] for s in r["steps"]]
            t = time.time()
            ids, spans = stl.build_input(tok, r["problem"], steps)
            with torch.inference_mode():
                out = model(input_ids=torch.tensor([ids], device=device), output_hidden_states=True)
                logp = torch.log_softmax(out.logits[0, :-1].float(), dim=-1)
                lp = [0.0] + logp.gather(1, torch.tensor(ids[1:], device=device)[:, None])[:, 0].cpu().tolist()
                hs = out.hidden_states
                assert len(hs) == sh.N_LAYERS + 1
                hid = {sh.MID: hs[sh.MID][0].float().cpu().numpy(), sh.FIN: hs[sh.FIN][0].float().cpu().numpy()}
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
                print(f"  Qwen {k + 1}/{len(need_q)}: {t_q:.0f} s ({t_q / (k + 1):.2f} s/sol, "
                      f"{np.mean(ntok):.0f} tok/sol)", flush=True)


def derive(split):
    from stage3_align import align, solution_features
    from stage4_sympy_verify import verify_record
    from stage5_claims import extract_claims
    from stage7_consistency import features

    pa = pd_mod.paths(split)
    raw = {r["id"]: r for r in sbd.read_jsonl(pa["raw"])}
    pb = sbd.read_jsonl(pa["pb"])
    smp = {r["id"]: r for r in sbd.read_jsonl(pa["samples"])}
    missing = [r["id"] for r in pb if r["id"] not in smp]
    if missing:
        raise SystemExit(f"ERROR: {len(missing)} problems have no Stage 2 samples, e.g. {missing[:3]}")

    s4 = [verify_record(r) for r in pb]
    sbd.write_jsonl(pa["s4"], s4)
    s3 = []
    for r in pb:
        steps, _ = align(r, smp[r["id"]]["samples"])
        s3.append({"id": r["id"], "label": r["label"], **solution_features(steps), "steps": steps})
    sbd.write_jsonl(pa["s3"], s3)
    s4d = {r["id"]: r for r in s4}
    s7 = [features(smp[r["id"]], s4d[r["id"]], raw[r["id"]], CAP) for r in pb]
    sbd.write_jsonl(pa["s7"], s7)
    claims = [{"id": r["id"], "split": split, **c} for r in pb for c in extract_claims(r["problem"], r["steps"])]
    sbd.write_jsonl(pa["claims"], claims)
    print(f"{split}: s4 {len(s4)}, s3 {len(s3)}, s7 {len(s7)}, claims {len(claims)}")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package(splits, out=None):
    """Bundle extracted features (samples without problem text, prm, lp, hidden shards, manifest)."""
    out = out or "results/prm800k_features.tar.gz"
    files = {}
    counts = {}
    for split in splits:
        pa = pd_mod.paths(split)
        ids = [r["id"] for r in sbd.read_jsonl(pa["pb"])]
        smp = {r["id"]: r for r in sbd.read_jsonl(pa["samples"])}
        prm = {r["id"]: r for r in sbd.read_jsonl(pa["prm"])}
        lp = {r["id"]: r for r in sbd.read_jsonl(pa["lp"])}
        missing = [i for i in ids if i not in smp or i not in prm or i not in lp or not os.path.exists(f"{pa['hidden']}/{i}.npz")]
        if missing:
            raise SystemExit(f"ERROR: {split} missing {len(missing)} extracted ids, e.g. {missing[:3]}")
        files[pa["raw"]] = open(pa["raw"], "rb").read()
        files[pa["pb"]] = open(pa["pb"], "rb").read()
        files[pa["sample_csv"]] = open(pa["sample_csv"], "rb").read()
        files[pa["samples"]] = "".join(json.dumps({k: v for k, v in smp[i].items() if k != "problem"}) + "\n" for i in ids).encode()
        files[pa["prm"]] = "".join(json.dumps(prm[i]) + "\n" for i in ids).encode()
        files[pa["lp"]] = "".join(json.dumps(lp[i]) + "\n" for i in ids).encode()
        for i in ids:
            files[f"{pa['hidden']}/{i}.npz"] = open(f"{pa['hidden']}/{i}.npz", "rb").read()
        counts[split] = len(ids)

    import torch, transformers
    manifest = {"splits": counts, "files": {p: hashlib.sha256(b).hexdigest() for p, b in files.items()},
                "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
                "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"}
    files["results/prm800k_features_manifest.json"] = json.dumps(manifest, indent=1).encode()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        for p, b in files.items():
            ti = tarfile.TarInfo(p)
            ti.size, ti.mtime = len(b), 0
            tar.addfile(ti, io.BytesIO(b))
    print(f"{counts}, {len(files)} files -> {out}: {os.path.getsize(out) / 2**20:.1f} MB, sha256 {_sha256(out)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "samples", "forward", "derive", "package"])
    ap.add_argument("--split", choices=pd_mod.SPLITS)
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prm800k-dir", default=pd_mod.PRM800K_DIR)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    os.chdir(a.root)
    splits = [a.split] if a.split else list(pd_mod.SPLITS)
    if a.cmd == "prepare":
        pd_mod.prepare(a.n_train, a.n_test, a.seed, a.prm800k_dir)
    elif a.cmd == "samples":
        for sp in splits:
            samples(sp, a.limit)
    elif a.cmd == "forward":
        for sp in splits:
            forward(sp, a.limit, a.device)
    elif a.cmd == "derive":
        for sp in splits:
            derive(sp)
    else:
        package(splits, a.out)
