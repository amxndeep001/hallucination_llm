"""Second-benchmark loaders and step splitting (MR-GSM8K, Hard2Verify).
Run:  python tests/test_second_benchmark.py     (no model is loaded; checks on the real files run when they are present)"""
import base64, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import second_benchmark_data as d
from stage1_preprocess import split_steps


def encrypt(value, canary):
    pt = (value if isinstance(value, str) else json.dumps(value)).encode("utf-8")
    h = hashlib.sha256(canary.encode("utf-8")).digest()
    ks = (h * (len(pt) // len(h) + 1))[:len(pt)]
    return base64.b64encode(bytes(a ^ b for a, b in zip(pt, ks))).decode()


def mr_row(steps, correctness="wrong", first=2, qtype="original"):
    return {"uuid": "u", "question": "Tom has $5 and buys 2 apples at $1 each. How much is left?",
            "model_output_steps": [f"Step {k + 1}: {s}" for k, s in enumerate(steps)],
            "model_output_solution_correctness": correctness,
            "model_output_solution_first_error_step": first if correctness == "wrong" else "N/A",
            "model_output_answer_correctness": "wrong", "question_type": qtype}


def test_h2v_decryption_round_trip():
    canary = "abc_123"
    steps = ["Step 0: Let $x = 1$.", "Step 1: Then $x^2 = 1$.\n\nHence done."]
    row = {"unique_id": "IMO_2025_1-GPT-5", "canary": canary, "question": encrypt("Prove that 1 = 1.", canary),
           "model_response_by_step": encrypt(steps, canary), "human_labels": encrypt([1, 0], canary),
           "human_labels_first_error_idx": encrypt(1, canary)}
    x = d.decrypt_h2v(row)
    assert x["question"] == "Prove that 1 = 1." and x["model_response_by_step"] == steps
    assert x["human_labels"] == [1, 0] and x["human_labels_first_error_idx"] == 1
    r = d.h2v_record(7, x)
    assert r["id"] == "hard2verify-7" and r["label"] == 1 and r["generator"] == "GPT-5"
    assert r["steps"] == ["Let $x = 1$.", "Then $x^2 = 1$.\n\nHence done."]     # prefix gone, step kept whole


def test_h2v_first_error_must_match_step_labels():
    x = {"unique_id": "a-claude-sonnet-4", "question": "q", "model_response_by_step": ["Step 0: a", "Step 1: b"],
         "human_labels": [1, 0], "human_labels_first_error_idx": 0}
    try:
        d.h2v_record(0, x)
    except AssertionError:
        return
    raise AssertionError("an inconsistent first-error index was accepted")


def test_mr_labels_are_converted_to_zero_based():
    r = d.mr_record(3, mr_row(["Tom spends 2 * 1 = 2 dollars.", "He has 5 - 2 = 4 dollars left.", "#### 4"], first=2))
    assert r["id"] == "mr_gsm8k-3" and r["label"] == 1 and r["generator"] == "MetaMath-7B"
    assert r["steps"][0] == "Tom spends 2 * 1 = 2 dollars." and r["final_answer_correct"] is False
    ok = d.mr_record(0, mr_row(["a = 1", "#### 1"], correctness="correct"))
    assert ok["label"] == -1


def test_mr_split_is_reproduced_by_our_splitter():
    """MR-GSM8K steps are 'Step k: ...' lines; our Stage 1 splitter recovers exactly the benchmark's steps."""
    row = mr_row(["Tom spends 2 * 1 = <<2*1=2>>2 dollars.", "He has 5 - 2 = <<5-2=3>>3 dollars left.", "#### 3"])
    assert split_steps("\n".join(row["model_output_steps"])) == d.mr_record(0, row)["steps"]


def test_one_pipeline_step_per_benchmark_step():
    """The benchmark's own steps are kept (labels index them), even where our splitter would split a step further."""
    raw = {"id": "hard2verify-0", "split": "hard2verify", "problem": "Show $a \\le b$.", "label": 1,
           "steps": ["Assume $a > b$.\n\n1. Then $a - b > 0$.", "Thus $a = b + 1$."]}
    pb = d.to_pb(raw)
    assert [s["idx"] for s in pb["steps"]] == [0, 1] and pb["label"] == 1
    assert split_steps("\n".join(raw["steps"])) != raw["steps"]                 # our splitter alone would cut differently
    mr = d.to_pb({"id": "mr_gsm8k-0", "split": "mr_gsm8k", "problem": "It costs $18.", "label": -1, "steps": ["$18 - $3 = $15"]})
    assert "$18" in mr["problem"] and "$" in mr["steps"][0]["text"]               # GSM8K text keeps '$' as currency


def test_overlap_and_balanced_choice():
    ours = {"gsm8k-0": d.norm_text("Tom has 5 apples. He eats 2. How many are left?")}
    recs = [{"id": f"x-{k}", "problem": p, "label": lab} for k, (p, lab) in enumerate([
        ("Tom has 5 apples.  He eats 2. How many are LEFT?", 0),               # exact after normalisation
        ("Tom has 5 apples. He eats 2. How many apples are left?", 0),          # near duplicate (Jaccard >= 0.8)
        ("A train leaves at noon and travels 60 miles per hour for 3 hours.", 1)] + [
        (f"Unrelated problem number {k} about {k} cats.", -1 if k % 3 else 2) for k in range(30)])]
    ov = d.overlap(recs, ours)
    assert ov["x-0"] == "exact" and ov["x-1"] == "near" and ov["x-2"] == ""
    ch = d.choose(recs, ov, n_max=10)
    assert len(ch) == 10 and sum(r["label"] == -1 for r in ch) == 5
    assert not {"x-0", "x-1"} & {r["id"] for r in ch}
    assert [r["id"] for r in ch] == [r["id"] for r in d.choose(recs, ov, n_max=10)]  # seed 0: deterministic


def test_real_files_when_present():
    os.chdir(ROOT)
    if os.path.exists(d.MR_PATH):
        mr = d.load_raw("mr_gsm8k")
        assert len(mr) == 2999 and sum(r["label"] != -1 for r in mr) == 1571
        assert all(-1 <= r["label"] < len(r["steps"]) for r in mr)
        same = sum(split_steps("\n".join(f"Step {k + 1}: {s}" for k, s in enumerate(r["steps"]))) == r["steps"] for r in mr)
        assert same == 2987, same                                   # 12 have a step our splitter cuts further
    if os.path.exists(d.H2V_PATH):
        h = d.load_raw("hard2verify")
        assert len(h) == 200 and sum(r["label"] != -1 for r in h) == 158
        assert len({r["problem"] for r in h}) == 79
        assert all(len(r["step_labels"]) == len(r["steps"]) for r in h)
    for b, n, n_err in (("mr_gsm8k", 140, 70), ("mr_gsm8k_500", 500, 250), ("hard2verify", 200, 158)):
        p = d.paths(b)["raw"]
        if os.path.exists(p):
            recs = d.read_jsonl(p)
            assert len(recs) == n and sum(r["label"] != -1 for r in recs) == n_err
            if os.path.exists("results/rag_full_sample.csv"):
                assert not any(d.overlap(recs, d.our_problems()).values()), "a sampled problem overlaps our 1,300"


def test_500_sample_contains_the_140_unchanged():
    os.chdir(ROOT)
    a, b = d.paths("mr_gsm8k")["pb"], d.paths("mr_gsm8k_500")["pb"]
    if os.path.exists(a) and os.path.exists(b):
        small = {r["id"]: r for r in d.read_jsonl(a)}
        big = {r["id"]: r for r in d.read_jsonl(b)}
        assert len(small) == 140 and len(big) == 500 and all(big.get(i) == r for i, r in small.items())
    assert d.base("mr_gsm8k_500") == "mr_gsm8k" and d.base("hard2verify") == "hard2verify"


def test_package_holds_only_features_and_no_problem_text():
    import tarfile, tempfile
    import numpy as np
    import second_benchmark_extract as e
    old = d.paths
    with tempfile.TemporaryDirectory() as t:
        pa = {k: os.path.join(t, os.path.basename(v)) for k, v in old("hard2verify").items()}
        d.paths = lambda b: pa
        try:
            d.write_jsonl(pa["pb"], [{"id": "hard2verify-0", "problem": "SECRET PROBLEM", "steps": [], "label": 0}])
            d.write_jsonl(pa["samples"], [{"id": "hard2verify-0", "problem": "SECRET PROBLEM", "samples": [{"text": "x"}]},
                                          {"id": "hard2verify-9", "problem": "other", "samples": []}])
            d.write_jsonl(pa["prm"], [{"id": "hard2verify-0", "step_scores": [0.5]}])
            d.write_jsonl(pa["lp"], [{"id": "hard2verify-0", "lp_mean": [-1.0]}])
            os.makedirs(pa["hidden"])
            np.savez(os.path.join(pa["hidden"], "hard2verify-0.npz"), mid_mean=np.zeros((1, 4), np.float16))
            out = os.path.join(t, "pkg.tar.gz")
            e.package("hard2verify", out)
            with tarfile.open(out) as tar:
                names = tar.getnames()
                blob = b"".join(tar.extractfile(m).read() for m in tar.getmembers())
            assert len(names) == 5 and any(n.endswith("manifest.json") for n in names)
            assert b"SECRET PROBLEM" not in blob and b"hard2verify-9" not in blob     # no problem text, sampled ids only
        finally:
            d.paths = old


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
