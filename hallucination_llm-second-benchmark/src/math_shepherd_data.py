"""Load and prepare balanced, task-stratified, deduplicated Math-Shepherd splits in ProcessBench format.

Reads data/external/math-shepherd/math-shepherd.jsonl (peiyi9979/Math-Shepherd, 444,655 solutions across GSM8K & MATH):
  - input: "<problem> Step 1: <s1> ки\\nStep 2: <s2> ки\\n... Step K: <sK> ки"
  - label: identical text with each 'ки' marker replaced by '+' (valid step) or '-' (cannot reach correct answer).
  - ProcessBench label convention: 0-based index of the first '-' step, or -1 if all steps are '+'.
  - Strips leading 'Step k:' prefixes (matching ProcessBench / MR-GSM8K / Hard2Verify conventions) and normalises
    trailing 'The answer is: <ans>' in the final step to 'The answer is: \\boxed{<ans>}' (when not already boxed) so
    Stage 2/7's original_answer() extracts exact LaTeX / numeric answers.
  - Excludes synthetic MetaMath reverse-variable ('unknown variable') augmented prompts.

Deduplication (zero leakage):
  1. Excludes any problem matching (exact norm_text or word-set Jaccard >= 0.8) our 1,300 ProcessBench problems,
     any committed PRM800K train/test problem, or any committed MR-GSM8K sample problem.
  2. Keeps at most one solution per unique normalized problem, stratified equally across tasks (GSM8K & MATH)
     and classes (50% erroneous, 50% correct).
  3. Enforces zero exact or near-duplicate (Jaccard >= 0.8) overlap between math_shepherd_train and math_shepherd_test.
"""
import csv, json, os, random, re
import second_benchmark_data as sbd
from stage1_preprocess import extract_equations, normalize, tag_step

MS_PATH = os.path.join(sbd.EXT, "math-shepherd", "math-shepherd.jsonl")
P = sbd.P
SPLITS = ("math_shepherd_train", "math_shepherd_test")
TASKS = ("GSM8K", "MATH")
STEP1_RE = re.compile(r"(?:^|\s)Step 1:\s*")
ANSWER_TAIL_RE = re.compile(r"(The answer is:\s*)(.+?)\s*$", re.S | re.I)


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


def _rewrite_answer_tail(step):
    """Wrap trailing 'The answer is: X' as 'The answer is: \\boxed{X}' unless already boxed."""
    if "\\boxed{" in step:
        return step
    m = ANSWER_TAIL_RE.search(step)
    if not m:
        return step
    prefix, ans = m.group(1), m.group(2).strip().rstrip(".")
    if not ans:
        return step
    return ANSWER_TAIL_RE.sub(lambda _: f"{prefix}\\boxed{{{ans}}}", step)


def parse_ms_record(idx, row, split="math_shepherd"):
    """One Math-Shepherd JSON object -> raw ProcessBench-format record, or None if malformed / synthetic FOBAR."""
    inp = row.get("input") or ""
    lbl = row.get("label") or ""
    task = row.get("task") or "MATH"
    if task not in TASKS:
        return None

    m = STEP1_RE.search(inp)
    if not m or not lbl.startswith(inp[:m.start()]):
        return None
    prob = inp[:m.start()].strip()
    if not prob or "unknown variable" in prob.lower():
        return None

    sol_inp = inp[m.start():].strip()
    sol_lbl = lbl[m.start():].strip()
    parts = sol_inp.split("ки")
    if len(parts) < 2 or parts[-1].strip() != "":
        return None

    steps_raw = parts[:-1]
    pos = 0
    tags = []
    for st in steps_raw:
        if not sol_lbl.startswith(st, pos):
            return None
        pos += len(st)
        if pos >= len(sol_lbl) or sol_lbl[pos] not in ("+", "-"):
            return None
        tags.append(sol_lbl[pos])
        pos += 1
    if pos != len(sol_lbl):
        return None

    clean_steps = [sbd.strip_prefix(s.strip()) for s in steps_raw]
    if any(not s for s in clean_steps):
        return None
    clean_steps[-1] = _rewrite_answer_tail(clean_steps[-1])

    label = tags.index("-") if "-" in tags else -1
    return {
        "id": f"{split}-{idx}",
        "split": split,
        "source_id": f"math_shepherd:{idx}",
        "generator": "math_shepherd_mistral",
        "question_type": task,
        "problem": prob,
        "steps": clean_steps,
        "step_labels": [1 if t == "+" else 0 for t in tags],
        "label": label,
        "final_answer_correct": (tags[-1] == "+"),
    }


def to_pb(raw):
    """Raw record -> Stage 1 record (GSM8K keeps '$' currency; MATH strips '$' math delimiters)."""
    keep = raw.get("question_type") == "GSM8K"
    steps = []
    for i, s in enumerate(raw["steps"]):
        s_norm = normalize(s, keep_dollar=keep)
        eqs = extract_equations(s_norm)
        steps.append({"idx": i, "text": s_norm, "equations": eqs, "type": tag_step(s_norm, eqs)})
    return {
        "id": raw["id"],
        "problem": normalize(raw["problem"], keep_dollar=keep),
        "steps": steps,
        "label": raw["label"],
    }


def _build_exclusion_index(texts):
    exact = {t for t in texts if t}
    by_len = {}
    for t in exact:
        w = frozenset(t.split())
        if w:
            by_len.setdefault(len(w), []).append(w)
    return exact, by_len


def _is_excluded(norm_p, exact, by_len):
    if norm_p in exact:
        return True
    w = set(norm_p.split())
    lw = len(w)
    if not lw:
        return True
    lo, hi = int(0.8 * lw), int(1.25 * lw) + 1
    for L in range(max(1, lo), hi + 1):
        for s in by_len.get(L, ()):
            if sbd.jaccard(w, s) >= sbd.NEAR_DUP:
                return True
    return False


def _add_to_exclusion(norm_p, exact, by_len):
    exact.add(norm_p)
    w = frozenset(norm_p.split())
    if w:
        by_len.setdefault(len(w), []).append(w)


def external_exclusion_texts():
    """All normalized problem texts from ProcessBench (1,300), PRM800K (300), and MR-GSM8K (500) if present."""
    texts = list(sbd.our_problems().values())
    for extra_path in (
        f"{P}/prm800k_train_raw.jsonl",
        f"{P}/prm800k_test_raw.jsonl",
        f"{P}/sb_mr_gsm8k_500_raw.jsonl",
    ):
        if os.path.exists(extra_path):
            for r in sbd.read_jsonl(extra_path):
                texts.append(sbd.norm_text(r["problem"]))
    return texts


def load_unique_by_bucket(ms_path=MS_PATH, seed=0):
    """Group all valid Math-Shepherd records by normalized problem text (one chosen solution per unique problem,
    randomly selected with seed), partitioned into {(task, is_err): [(norm_p, rec), ...]}."""
    by_prob = {}
    with open(ms_path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            rec = parse_ms_record(idx, json.loads(line))
            if rec is not None:
                np_txt = sbd.norm_text(rec["problem"])
                if np_txt:
                    by_prob.setdefault(np_txt, []).append(rec)

    rng = random.Random(seed)
    buckets = {(t, err): [] for t in TASKS for err in (True, False)}
    for np_txt in sorted(by_prob):
        chosen_sol = rng.choice(by_prob[np_txt])
        buckets[(chosen_sol["question_type"], chosen_sol["label"] != -1)].append((np_txt, chosen_sol))
    for k in buckets:
        rng.shuffle(buckets[k])
    return buckets


def sample_disjoint_splits(buckets, excl_texts, n_train=200, n_test=100):
    """Draw balanced, task-stratified test and train splits with zero exact or Jaccard>=0.8 overlap
    against excl_texts or against each other."""
    exact, by_len = _build_exclusion_index(excl_texts)

    def draw_for_split(split_name, n_total):
        per_task = n_total // len(TASKS)
        rem = n_total - per_task * len(TASKS)
        chosen = []
        for t_idx, task in enumerate(TASKS):
            n_task = per_task + (1 if t_idx < rem else 0)
            n_err_target = n_task // 2
            n_ok_target = n_task - n_err_target
            for is_err, target in ((True, n_err_target), (False, n_ok_target)):
                got = 0
                pool = buckets[(task, is_err)]
                while pool and got < target:
                    np_txt, rec = pool.pop()
                    if _is_excluded(np_txt, exact, by_len):
                        continue
                    _add_to_exclusion(np_txt, exact, by_len)
                    r = dict(rec)
                    src_idx = r["source_id"].split(":", 1)[1]
                    r["id"] = f"{split_name}-{src_idx}"
                    r["split"] = split_name
                    chosen.append(r)
                    got += 1
        return sorted(chosen, key=lambda r: int(r["source_id"].split(":", 1)[1]))

    # Draw test first, adding every chosen test problem into the exclusion index before drawing train
    chosen_test = draw_for_split("math_shepherd_test", n_test)
    chosen_train = draw_for_split("math_shepherd_train", n_train)
    return chosen_train, chosen_test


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


def prepare(n_train=200, n_test=100, seed=0, ms_path=MS_PATH):
    excl = external_exclusion_texts()
    buckets = load_unique_by_bucket(ms_path=ms_path, seed=seed)
    chosen_train, chosen_test = sample_disjoint_splits(buckets, excl, n_train=n_train, n_test=n_test)
    write_split("math_shepherd_train", chosen_train)
    write_split("math_shepherd_test", chosen_test)
    for sp, ch in (("math_shepherd_train", chosen_train), ("math_shepherd_test", chosen_test)):
        n_err = sum(r["label"] != -1 for r in ch)
        n_gsm = sum(r["question_type"] == "GSM8K" for r in ch)
        print(f"{sp}: {len(ch)} unique problems ({n_err} erroneous, {len(ch) - n_err} correct; "
              f"{n_gsm} GSM8K, {len(ch) - n_gsm} MATH) -> {paths(sp)['pb']}")
    return chosen_train, chosen_test
