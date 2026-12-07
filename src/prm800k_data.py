"""Load and prepare balanced, deduplicated PRM800K Phase 2 splits in ProcessBench format.

Reads data/external/prm800k/data/phase2_{train,test}.jsonl (OpenAI PRM800K, MIT):
  - finish_reason == "solution":    all steps valid -> label = -1
  - finish_reason == "found_error": label = len(label.steps) - 1 (0-based index of the step rated -1),
                                    verified against question.pre_generated_steps[label]
  - "give_up" / "bad_problem" and malformed rows are skipped.

Normalises "# Answer\\n\\n<ans>" in the final step to "Answer: \\boxed{<ans>}" so Stage 2/7's
original_answer() extracts exact LaTeX answers (e.g. "\\frac{75\\pi}{2}") for SymPy equivalence.

Deduplication (no leakage):
  1. Excludes any problem matching (exact norm_text or word-set Jaccard >= 0.8) our 1,300 ProcessBench problems.
  2. Excludes any phase2_train problem matching (exact or Jaccard >= 0.8) any phase2_test problem.
  3. Keeps at most one solution per unique normalized problem, then draws a seed-0 balanced sample
     (50% erroneous, 50% correct when available) for prm800k_train and prm800k_test.
"""
import csv, json, os, random, re
import second_benchmark_data as sbd
from stage1_preprocess import extract_equations, normalize, tag_step
from stage2_generate import normalize_answer
from stage7_consistency import equivalent

PRM800K_DIR = os.path.join(sbd.EXT, "prm800k", "data")
P = sbd.P
SPLITS = ("prm800k_train", "prm800k_test")
PHASE_FILES = {"prm800k_train": "phase2_train.jsonl", "prm800k_test": "phase2_test.jsonl"}
ANSWER_BLOCK = re.compile(r"#\s*Answer\s*\n+\s*(.+?)\s*$", re.S)


def paths(split):
    return {
        "raw": f"{P}/{split}_raw.jsonl",
        "pb": f"{P}/{split}_pb.jsonl",
        "samples": f"{P}/{split}_samples.jsonl",
        "s3": f"{P}/{split}_s3.jsonl",
        "s4": f"{P}/{split}_s4.jsonl",
        "s7": f"{P}/{split}_s7.jsonl",
        "claims": f"{P}/{split}_claims.jsonl",
        "prm": f"{P}/{split}_prm.jsonl",
        "lp": f"{P}/{split}_lp.jsonl",
        "hidden": f"{P}/{split}_hidden",
        "sample_csv": f"results/{split}_sample.csv",
    }


def _rewrite_answer_step(step):
    """Turn trailing '# Answer\\n\\nX' into 'Answer: \\boxed{X}' unless already boxed."""
    if "\\boxed{" in step:
        return step
    m = ANSWER_BLOCK.search(step)
    if not m:
        return step
    ans = m.group(1).strip()
    return ANSWER_BLOCK.sub(lambda _: f"Answer: \\boxed{{{ans}}}", step)


def parse_phase2_record(idx, row, split):
    """One PRM800K Phase 2 JSON object -> raw ProcessBench-format record, or None if unusable."""
    lb = row.get("label") or {}
    fr = lb.get("finish_reason")
    if fr not in ("solution", "found_error"):
        return None
    q = row.get("question") or {}
    pgs = q.get("pre_generated_steps")
    steps = lb.get("steps")
    if not pgs or not steps or len(steps) > len(pgs):
        return None

    if fr == "solution":
        if len(steps) != len(pgs):
            return None
        if any(st.get("completions") and st["completions"][0].get("rating") == -1 for st in steps):
            return None
        label = -1
    else:
        k = len(steps) - 1
        comps = steps[k].get("completions") or []
        if not comps or comps[0].get("text") != pgs[k] or comps[0].get("rating") != -1:
            return None
        label = k

    clean_steps = [s.strip() for s in pgs]
    clean_steps[-1] = _rewrite_answer_step(clean_steps[-1])

    pre_ans = q.get("pre_generated_answer")
    gt_ans = q.get("ground_truth_answer")
    return {
        "id": f"{split}-{idx}",
        "split": split,
        "source_id": f"{split}:{idx}",
        "generator": "prm800k_generator",
        "question_type": "math",
        "problem": q["problem"],
        "steps": clean_steps,
        "label": label,
        "pre_generated_answer": None if pre_ans is None else str(pre_ans),
        "ground_truth_answer": None if gt_ans is None else str(gt_ans),
        "final_answer_correct": None,
    }


def _finalize_answers(recs):
    out = []
    for r in recs:
        r = dict(r)
        pa_s, gt_s = r.pop("pre_generated_answer", None), r.pop("ground_truth_answer", None)
        if r.get("final_answer_correct") is None and pa_s is not None and gt_s is not None:
            r["final_answer_correct"] = equivalent(normalize_answer(pa_s), normalize_answer(gt_s))
        out.append(r)
    return out


def load_raw_split(split, prm800k_dir=PRM800K_DIR):
    path = os.path.join(prm800k_dir, PHASE_FILES[split])
    out = []
    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            rec = parse_phase2_record(idx, json.loads(line), split)
            if rec is not None:
                out.append(rec)
    return out


def to_pb(raw):
    """Raw record -> Stage 1 record (MATH convention: keep_dollar=False)."""
    steps = []
    for i, s in enumerate(raw["steps"]):
        s_norm = normalize(s, keep_dollar=False)
        eqs = extract_equations(s_norm)
        steps.append({"idx": i, "text": s_norm, "equations": eqs, "type": tag_step(s_norm, eqs)})
    return {"id": raw["id"], "problem": normalize(raw["problem"], keep_dollar=False),
            "steps": steps, "label": raw["label"]}


def _build_exclusion_index(texts):
    exact = set(texts)
    word_sets = [set(t.split()) for t in exact]
    return exact, word_sets


def _is_excluded(norm_p, exact, word_sets):
    if norm_p in exact:
        return True
    w = set(norm_p.split())
    lw = len(w)
    if not lw:
        return False
    lo, hi = 0.8 * lw, 1.25 * lw
    return any(lo <= len(s) <= hi and sbd.jaccard(w, s) >= sbd.NEAR_DUP for s in word_sets)


def sample_unique_problems(recs, exclude_exact, exclude_sets, n_max, seed=0):
    """Keep at most one solution per unique normalized problem (preferring seed-0 random choice),
    excluding any problem matching exclude_exact / exclude_sets, then return a balanced sample of <= n_max."""
    by_prob = {}
    for r in recs:
        by_prob.setdefault(sbd.norm_text(r["problem"]), []).append(r)

    rng = random.Random(seed)
    unique_recs = [rng.choice(sols) for np_txt, sols in by_prob.items()
                   if not _is_excluded(np_txt, exclude_exact, exclude_sets)]
    err = [r for r in unique_recs if r["label"] != -1]
    ok = [r for r in unique_recs if r["label"] == -1]

    if len(unique_recs) <= n_max:
        chosen = unique_recs
    else:
        half = n_max // 2
        k_ok = min(len(ok), half)
        k_err = min(len(err), n_max - k_ok)
        k_ok = min(len(ok), n_max - k_err)
        chosen = rng.sample(err, k_err) + rng.sample(ok, k_ok)

    order = {r["id"]: i for i, r in enumerate(recs)}
    return _finalize_answers(sorted(chosen, key=lambda r: order[r["id"]]))


def write_split(split, chosen):
    pa = paths(split)
    sbd.write_jsonl(pa["raw"], chosen)
    sbd.write_jsonl(pa["pb"], [to_pb(r) for r in chosen])
    os.makedirs(os.path.dirname(pa["sample_csv"]), exist_ok=True)
    with open(pa["sample_csv"], "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "source_id", "split", "generator", "question_type", "label",
                                          "erroneous", "n_steps", "final_answer_correct"])
        w.writeheader()
        for r in chosen:
            w.writerow({"id": r["id"], "source_id": r["source_id"], "split": split, "generator": r["generator"],
                        "question_type": r["question_type"], "label": r["label"], "erroneous": r["label"] != -1,
                        "n_steps": len(r["steps"]), "final_answer_correct": r["final_answer_correct"]})


def prepare(n_train=200, n_test=100, seed=0, prm800k_dir=PRM800K_DIR):
    ours = sbd.our_problems()
    pb_exact, pb_sets = _build_exclusion_index(ours.values())

    raw_test = load_raw_split("prm800k_test", prm800k_dir)
    chosen_test = sample_unique_problems(raw_test, pb_exact, pb_sets, n_test, seed=seed)

    # Exclude both ProcessBench 1,300 AND all phase2_test problems from phase2_train
    test_texts = [sbd.norm_text(r["problem"]) for r in raw_test]
    train_excl_exact, train_excl_sets = _build_exclusion_index(list(pb_exact) + test_texts)

    raw_train = load_raw_split("prm800k_train", prm800k_dir)
    chosen_train = sample_unique_problems(raw_train, train_excl_exact, train_excl_sets, n_train, seed=seed)

    write_split("prm800k_train", chosen_train)
    write_split("prm800k_test", chosen_test)
    for sp, ch in (("prm800k_train", chosen_train), ("prm800k_test", chosen_test)):
        n_err = sum(r["label"] != -1 for r in ch)
        print(f"{sp}: {len(ch)} unique problems ({n_err} erroneous, {len(ch) - n_err} correct) -> {paths(sp)['pb']}")
    return chosen_train, chosen_test
