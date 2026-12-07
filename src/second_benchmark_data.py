"""Loaders for the second-benchmark check: MR-GSM8K and Hard2Verify, in the pipeline's ProcessBench format.

Sources (downloaded once into data/external/, which .gitignore excludes; nothing from them is committed):
  MR-GSM8K     github.com/dvlab-research/MR-GSM8K @ 3f666d60dd5f2fe31d619c528076bac54f4a13b7, dataset/MR-GSM8K.json
               (MIT). 2,999 solutions by MetaMath-7B (temperature 1). Fields used: question, model_output_steps (a
               list, each item prefixed "Step k: ", k from 1), model_output_solution_correctness (manual: correct /
               wrong), model_output_solution_first_error_step (manual, 1-based: the smallest value is 1, and
               steps are prefixed from "Step 1"), model_output_answer_correctness, question_type.
  Hard2Verify  huggingface.co/datasets/Salesforce/Hard2Verify @ 8f1226246127de3775e92006435ec84781183079, test.jsonl
               (CC-BY-NC-4.0, research only). 200 solutions by GPT-5, Gemini 2.5 Pro and Claude Sonnet 4 to 79
               olympiad problems (2023-2025). Text fields are XOR-encrypted with a key derived from each row's canary
               (anti-contamination); decrypt_h2v() reimplements the published decrypt_sample (SalesforceAIResearch/
               Hard2Verify utils.py @ 9cd1eca) and the result stays in memory / data/processed (not committed).
               Fields used: question, model_response_by_step (each item prefixed "Step k: ", k from 0), human_labels
               (per step, 1 correct / 0 incorrect), human_labels_first_error_idx (0-based, -1 = no error).
Steps: the benchmark's own step list (as for ProcessBench, whose labels index its own steps), with the "Step k: "
prefix removed (ProcessBench steps carry none), then Stage 1 normalisation, equation extraction and step type.
Label: 0-based index of the first wrong step, -1 for a correct solution (ProcessBench convention).
Overlap: problems whose normalised text (NFKC, lower case, non-alphanumerics -> space) equals one of our 1,300
ProcessBench problems, or whose word-set Jaccard similarity with one is >= 0.8 (near duplicates), are excluded.
Sample: up to 500 per benchmark, seed 0, half erroneous and half correct when both classes are large enough.
"""
import base64, csv, hashlib, json, os, random, re, unicodedata
from stage1_preprocess import extract_equations, normalize, tag_step

EXT = "data/external"
P = "data/processed"
BENCHES = ["mr_gsm8k", "hard2verify"]
# mr_gsm8k_500: the originally planned seed-0 sample of 500 MR-GSM8K solutions (the committed 140 are a subset), in
# its own sb_mr_gsm8k_500_* files so the committed 140-problem files stay unchanged
EXTRA = {"mr_gsm8k_500": "mr_gsm8k"}
ALL_BENCHES = BENCHES + list(EXTRA)


def base(bench):
    return EXTRA.get(bench, bench)
MR_PATH = f"{EXT}/mr_gsm8k/MR-GSM8K.json"
H2V_PATH = f"{EXT}/hard2verify/test.jsonl"
PREFIX = re.compile(r"^\s*Step\s*\d+\s*:\s*")
NEAR_DUP = 0.8
N_MAX = 500
SEED = 0
H2V_FIELDS = ("question", "model_response_by_step", "human_labels", "human_labels_first_error_idx")
H2V_GENERATORS = ("GPT-5", "gemini-2.5-pro", "claude-sonnet-4")


def strip_prefix(step):
    return PREFIX.sub("", step, count=1).strip()


def decrypt_str(s, canary):
    """Hard2Verify field decryption: base64 -> XOR with sha256(canary) repeated -> utf-8 -> JSON if it parses."""
    if s == "":
        return ""
    ct = base64.b64decode(s)
    d = hashlib.sha256(canary.encode("utf-8")).digest()
    ks = (d * (len(ct) // len(d) + 1))[:len(ct)]
    text = bytes(a ^ b for a, b in zip(ct, ks)).decode("utf-8")
    try:
        return json.loads(text)
    except Exception:
        return text


def decrypt_h2v(row):
    return {k: (decrypt_str(v, row["canary"]) if k in H2V_FIELDS and isinstance(v, str) else v) for k, v in row.items()}


def h2v_generator(uid):
    return next(g for g in H2V_GENERATORS if uid.endswith("-" + g))


def mr_record(k, x):
    """One MR-GSM8K row -> raw ProcessBench-format record (label 0-based)."""
    wrong = x["model_output_solution_correctness"] == "wrong"
    fe = x["model_output_solution_first_error_step"]
    if wrong:
        assert isinstance(fe, int) and 1 <= fe <= len(x["model_output_steps"]), (k, fe)
    return {"id": f"mr_gsm8k-{k}", "split": "mr_gsm8k", "source_id": x["uuid"], "generator": "MetaMath-7B",
            "question_type": x["question_type"], "problem": x["question"],
            "steps": [strip_prefix(s) for s in x["model_output_steps"]],
            "label": fe - 1 if wrong else -1,
            "final_answer_correct": x["model_output_answer_correctness"] == "correct"}


def h2v_record(k, x):
    labs = x["human_labels"]
    fe = x["human_labels_first_error_idx"]
    assert fe == (labs.index(0) if 0 in labs else -1), (k, fe)
    assert len(labs) == len(x["model_response_by_step"]), k
    return {"id": f"hard2verify-{k}", "split": "hard2verify", "source_id": x["unique_id"],
            "generator": h2v_generator(x["unique_id"]), "question_type": "proof", "problem": x["question"],
            "steps": [strip_prefix(s) for s in x["model_response_by_step"]], "step_labels": labs,
            "label": fe, "final_answer_correct": None}


def load_raw(bench):
    """All records of a benchmark (raw format: problem, steps, label, final_answer_correct)."""
    bench = base(bench)
    if bench == "mr_gsm8k":
        return [mr_record(k, x) for k, x in enumerate(json.load(open(MR_PATH, encoding="utf-8")))]
    if bench == "hard2verify":
        rows = [decrypt_h2v(json.loads(l)) for l in open(H2V_PATH, encoding="utf-8") if l.strip()]
        return [h2v_record(k, x) for k, x in enumerate(rows)]
    raise ValueError(bench)


def to_pb(raw):
    """Raw record -> Stage 1 record (pb_<split>.jsonl format). GSM8K-style text keeps '$' as currency."""
    keep = raw["split"] == "mr_gsm8k"
    steps = []
    for i, s in enumerate(raw["steps"]):
        s = normalize(s, keep)
        eqs = extract_equations(s)
        steps.append({"idx": i, "text": s, "equations": eqs, "type": tag_step(s, eqs)})
    return {"id": raw["id"], "problem": normalize(raw["problem"], keep), "steps": steps, "label": raw["label"]}


def norm_text(t):
    t = unicodedata.normalize("NFKC", t).lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def our_problems(sample_csv="results/rag_full_sample.csv"):
    """Normalised problem texts of our 1,300 ProcessBench problems."""
    ids = {r["id"] for r in csv.DictReader(open(sample_csv, encoding="utf-8"))}
    out = {}
    for sp in ("gsm8k", "math", "olympiadbench", "omnimath"):
        for l in open(f"{P}/pb_{sp}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["id"] in ids:
                out[r["id"]] = norm_text(r["problem"])
    return out


def overlap(recs, ours):
    """-> {id: 'exact' | 'near' | ''} against our problems (exact normalised text, else word Jaccard >= 0.8)."""
    exact = set(ours.values())
    sets = [set(t.split()) for t in exact]
    out = {}
    for r in recs:
        n = norm_text(r["problem"])
        if n in exact:
            out[r["id"]] = "exact"
        else:
            w = set(n.split())
            out[r["id"]] = "near" if any(jaccard(w, s) >= NEAR_DUP for s in sets) else ""
    return out


def choose(recs, excluded, n_max=N_MAX, seed=SEED):
    """Seed-0 sample of up to n_max eligible records, half erroneous / half correct when possible."""
    pool = [r for r in recs if not excluded.get(r["id"])]
    err = [r for r in pool if r["label"] != -1]
    ok = [r for r in pool if r["label"] == -1]
    if len(pool) <= n_max:
        chosen = pool
    else:
        half = n_max // 2
        k_ok = min(len(ok), half)
        k_err = min(len(err), n_max - k_ok)
        k_ok = min(len(ok), n_max - k_err)
        rng = random.Random(seed)
        chosen = rng.sample(err, k_err) + rng.sample(ok, k_ok)
    order = {r["id"]: i for i, r in enumerate(recs)}
    return sorted(chosen, key=lambda r: order[r["id"]])


def paths(bench):
    return {"raw": f"{P}/sb_{bench}_raw.jsonl", "pb": f"{P}/sb_{bench}_pb.jsonl", "samples": f"{P}/sb_{bench}_samples.jsonl",
            "s3": f"{P}/sb_{bench}_s3.jsonl", "s4": f"{P}/sb_{bench}_s4.jsonl", "s7": f"{P}/sb_{bench}_s7.jsonl",
            "claims": f"{P}/sb_{bench}_claims.jsonl", "prm": f"{P}/sb_{bench}_prm.jsonl", "lp": f"{P}/sb_{bench}_lp.jsonl",
            "hidden": f"{P}/sb_{bench}_hidden", "sample_csv": f"results/second_benchmark_sample_{bench}.csv"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, recs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
