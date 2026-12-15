"""Tests for Math-Shepherd parsing, task-balanced deduplication, zero train/test leakage, and evaluation."""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import math_shepherd_data as msd
import prm800k_train_eval as p8e
import second_benchmark_data as sbd
from stage2_check import original_answer


def test_parse_ms_record_gsm8k_and_math():
    gsm_ok = {
        "input": "Janet buys 3 apples at $2 each. How much does she pay? Step 1: 3 * 2 = 6. ки\nStep 2: Total is $6. The answer is: 6 ки",
        "label": "Janet buys 3 apples at $2 each. How much does she pay? Step 1: 3 * 2 = 6. +\nStep 2: Total is $6. The answer is: 6 +",
        "task": "GSM8K",
    }
    rec = msd.parse_ms_record(0, gsm_ok, "math_shepherd_train")
    assert rec is not None
    assert rec["label"] == -1
    assert rec["final_answer_correct"] is True
    assert original_answer(rec) == "6"
    pb = msd.to_pb(rec)
    assert "$2" in pb["problem"]  # GSM8K keeps '$' as currency

    math_err = {
        "input": "Compute $\\frac{1}{2} + \\frac{1}{3}$. Step 1: Common denom is 6. ки\nStep 2: Sum is $\\frac{2}{6}$. ки\nStep 3: Simplify. The answer is: \\frac{1}{3} ки",
        "label": "Compute $\\frac{1}{2} + \\frac{1}{3}$. Step 1: Common denom is 6. +\nStep 2: Sum is $\\frac{2}{6}$. -\nStep 3: Simplify. The answer is: \\frac{1}{3} -",
        "task": "MATH",
    }
    rec_e = msd.parse_ms_record(1, math_err, "math_shepherd_test")
    assert rec_e is not None
    assert rec_e["label"] == 1
    assert rec_e["final_answer_correct"] is False
    assert original_answer(rec_e) == "\\frac{1}{3}"

    # Synthetic MetaMath FOBAR 'unknown variable' prompts must be filtered out
    fobar = {
        "input": "If X + 2 = 5, the answer is 3. What is the value of unknown variable X? Step 1: X = 3. The answer is: 3 ки",
        "label": "If X + 2 = 5, the answer is 3. What is the value of unknown variable X? Step 1: X = 3. The answer is: 3 +",
        "task": "GSM8K",
    }
    assert msd.parse_ms_record(2, fobar) is None


def test_sample_disjoint_splits_balances_and_prevents_leakage():
    buckets = {(t, e): [] for t in msd.TASKS for e in (True, False)}
    idx = 0
    for task in msd.TASKS:
        for is_err in (True, False):
            for k in range(10):
                prob = f"Distinct {task} problem number {k} with unique words alpha{idx} beta{idx} gamma{idx}."
                rec = {
                    "id": f"ms-{idx}",
                    "split": "math_shepherd",
                    "source_id": f"math_shepherd:{idx}",
                    "generator": "math_shepherd_mistral",
                    "question_type": task,
                    "problem": prob,
                    "steps": ["First step.", "The answer is: \\boxed{42}"],
                    "label": 0 if is_err else -1,
                    "final_answer_correct": not is_err,
                }
                buckets[(task, is_err)].append((sbd.norm_text(prob), rec))
                idx += 1

    # Inject one external overlap problem
    overlap_prob = buckets[("GSM8K", True)][-1][0]
    tr, te = msd.sample_disjoint_splits(buckets, [overlap_prob], n_train=16, n_test=8)
    assert len(tr) == 16 and len(te) == 8
    assert sum(r["label"] != -1 for r in tr) == 8
    assert sum(r["label"] != -1 for r in te) == 4
    assert sum(r["question_type"] == "GSM8K" for r in tr) == 8
    assert sum(r["question_type"] == "MATH" for r in tr) == 8

    tr_norms = [sbd.norm_text(r["problem"]) for r in tr]
    te_norms = [sbd.norm_text(r["problem"]) for r in te]
    assert overlap_prob not in tr_norms and overlap_prob not in te_norms
    for a in tr_norms:
        for b in te_norms:
            assert a != b and sbd.jaccard(set(a.split()), set(b.split())) < sbd.NEAR_DUP


def test_math_shepherd_train_eval_synthetic():
    rng = np.random.default_rng(7)

    def make_split(split, n):
        recs, sols, H, prm = [], [], {}, {}
        for i in range(n):
            err = i < n // 2
            lbl = 1 if err else -1
            nid = f"{split}-{i}"
            qtype = "GSM8K" if i % 2 == 0 else "MATH"
            r = {f: float(rng.normal(0.6 if err else -0.6, 0.35)) for f in p8e.SCORES["ALL + PRM"]}
            r.update({"id": nid, "split": split, "label": lbl, "final_answer_correct": not err})
            recs.append(r)
            prm[nid] = [0.92, 0.18 if err else 0.89, 0.85]
            rows = [{f: float(rng.normal(1.1 if (err and st == 1) else 0.0, 0.3)) for f in p8e.FP} for st in range(3)]
            H[nid] = np.array([[float(rng.normal(1.4 if (err and st == 1) else 0.0, 0.4)) for _ in range(32)]
                               for st in range(3)], dtype=np.float32)
            sols.append({"id": nid, "split": split, "label": lbl, "n": 3, "question_type": qtype,
                         "generator": "math_shepherd_mistral", "invisible": (i % 2 == 0) if err else None, "rows": rows})
        return recs, sols, H, prm

    tr_recs, tr_sols, tr_H, tr_prm = make_split("math_shepherd_train", 24)
    te_recs, te_sols, te_H, te_prm = make_split("math_shepherd_test", 12)
    models, oof_sc, oof_st = p8e.train_on_prm800k(tr_recs, tr_sols, tr_H, tr_prm)
    te_sc, te_st = p8e.apply_prm800k_models(models, te_recs, te_sols, te_H, te_prm)
    lines = []
    tr_rows, _ = p8e.evaluate_split("math_shepherd_train_cv5", tr_recs, tr_sols, oof_sc, oof_st, models["thresholds"], lines.append)
    te_rows, _ = p8e.evaluate_split("math_shepherd_test", te_recs, te_sols, te_sc, te_st, models["thresholds"], lines.append)
    assert any(r["section"] == "protocol" and r["metric"] == "f1" for r in tr_rows)
    assert any(r["section"] == "detection" and r["method"] == "ALL + PRM" and r["value"] > 0.8 for r in te_rows)
