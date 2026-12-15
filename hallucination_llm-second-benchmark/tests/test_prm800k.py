"""Tests for PRM800K Phase 2 parsing, deduplication, no-leakage training/evaluation, and Colab notebook."""
import json, os, re, subprocess, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import prm800k_data as p8d
import prm800k_train_eval as p8e
import second_benchmark_data as sbd
from stage2_check import original_answer


def test_parse_phase2_solution_and_error():
    sol_row = {
        "question": {
            "problem": "Compute $2+3$.",
            "ground_truth_answer": "5",
            "pre_generated_steps": ["Add 2 and 3.", "# Answer\n\n5"],
            "pre_generated_answer": "5",
        },
        "label": {
            "finish_reason": "solution",
            "steps": [
                {"completions": [{"text": "Add 2 and 3.", "rating": 1}], "chosen_completion": 0},
                {"completions": [{"text": "# Answer\n\n5", "rating": 1}], "chosen_completion": 0},
            ],
        },
    }
    rec = p8d._finalize_answers([p8d.parse_phase2_record(0, sol_row, "prm800k_train")])[0]
    assert rec["label"] == -1
    assert rec["final_answer_correct"] is True
    assert original_answer(rec) == "5"

    err_row = {
        "question": {
            "problem": "What is $\\frac{1}{2} + \\frac{1}{3}$?",
            "ground_truth_answer": "\\frac{5}{6}",
            "pre_generated_steps": ["Common denom is 6.", "Sum is 2/6.", "Thus 1/3.", "# Answer\n\n\\frac{1}{3}"],
            "pre_generated_answer": "\\frac{1}{3}",
        },
        "label": {
            "finish_reason": "found_error",
            "steps": [
                {"completions": [{"text": "Common denom is 6.", "rating": 1}], "chosen_completion": 0},
                {"completions": [{"text": "Sum is 2/6.", "rating": -1}], "chosen_completion": None},
            ],
        },
    }
    rec_e = p8d._finalize_answers([p8d.parse_phase2_record(1, err_row, "prm800k_test")])[0]
    assert rec_e["label"] == 1
    assert rec_e["final_answer_correct"] is False
    assert original_answer(rec_e) == "\\frac{1}{3}"


def test_sample_unique_excludes_overlap_and_balances():
    recs = [
        {"id": "t-0", "problem": "Find x if x+1=2.", "label": -1},
        {"id": "t-1", "problem": "Find x if x+1=2.", "label": 0},     # duplicate problem
        {"id": "t-2", "problem": "Overlap problem here.", "label": -1},
        {"id": "t-3", "problem": "Unique erroneous one.", "label": 0},
        {"id": "t-4", "problem": "Unique correct one.", "label": -1},
    ]
    ex_exact, ex_sets = p8d._build_exclusion_index([sbd.norm_text("Overlap problem here.")])
    chosen = p8d.sample_unique_problems(recs, ex_exact, ex_sets, n_max=10, seed=0)
    probs = {sbd.norm_text(r["problem"]) for r in chosen}
    assert sbd.norm_text("Overlap problem here.") not in probs
    assert len(chosen) == len(probs) == 3


def test_prm800k_train_eval_synthetic_no_leakage():
    rng = np.random.default_rng(0)

    def make_split(split, n):
        recs, sols, H, prm = [], [], {}, {}
        for i in range(n):
            err = i < n // 2
            lbl = 1 if err else -1
            nid = f"{split}-{i}"
            # Feature shift between erroneous and correct solutions / steps
            r = {f: float(rng.normal(0.5 if err else -0.5, 0.4)) for f in p8e.SCORES["ALL + PRM"]}
            r.update({"id": nid, "split": split, "label": lbl, "final_answer_correct": not err})
            recs.append(r)
            prm[nid] = [0.9, 0.2 if err else 0.9, 0.8]
            rows = []
            for st in range(3):
                row = {f: float(rng.normal(1.0 if (err and st == 1) else 0.0, 0.3)) for f in p8e.FP}
                rows.append(row)
            H[nid] = np.array([[float(rng.normal(1.5 if (err and st == 1) else 0.0, 0.5)) for _ in range(32)]
                               for st in range(3)], dtype=np.float32)
            sols.append({"id": nid, "split": split, "label": lbl, "n": 3, "question_type": "math",
                         "generator": "prm800k", "invisible": (i % 2 == 0) if err else None, "rows": rows})
        return recs, sols, H, prm

    tr_recs, tr_sols, tr_H, tr_prm = make_split("prm800k_train", 24)
    te_recs, te_sols, te_H, te_prm = make_split("prm800k_test", 12)
    models, oof_sc, oof_st = p8e.train_on_prm800k(tr_recs, tr_sols, tr_H, tr_prm)
    te_sc, te_st = p8e.apply_prm800k_models(models, te_recs, te_sols, te_H, te_prm)
    lines = []
    tr_rows, _ = p8e.evaluate_split("prm800k_train_cv5", tr_recs, tr_sols, oof_sc, oof_st, models["thresholds"], lines.append)
    assert any(r["section"] == "protocol" and r["metric"] == "f1" for r in tr_rows)
    rows, deltas = p8e.evaluate_split("prm800k_test", te_recs, te_sols, te_sc, te_st, models["thresholds"], lines.append)
    assert any(r["section"] == "detection" and r["method"] == "ALL + PRM" and r["value"] > 0.8 for r in rows)
    assert any(d["section"] == "localisation" and d["method"] == "(f') + probe" for d in deltas)


def test_prm800k_colab_notebook_valid():
    nb_path = os.path.join(ROOT, "colab", "prm800k_colab.ipynb")
    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)
    assert nb["nbformat"] == 4 and nb["cells"]
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
            compile("".join(c["source"]), f"cell {i}", "exec")
    text = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "src/prm800k_extract.py" in text and "src/prm800k_train_eval.py" in text
    assert not re.search(r"hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}", text)
