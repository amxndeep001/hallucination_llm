"""Nested selection: outer test rows never enter selection or fitting; no candidate feature is label-derived.
Run:  python tests/test_nested_selection.py"""
import os, random, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import nested_selection as ns
import final_protocol as fp
from evaluate_all import FORBIDDEN

LABELISH = {"label", "final_answer_correct", "true_step", "target", "first_wrong", "stratum", "half", "split"}


def synthetic_sols(n=120, seed=0):
    rng = random.Random(seed)
    sols = []
    for k in range(n):
        sp = ns.SPLITS[k % 4]
        n_steps = rng.randint(3, 7)
        lab = rng.randrange(n_steps)
        rows = [{"x": rng.random() + (1.0 if j == lab else 0.0), "z": rng.random()} for j in range(n_steps)]
        sols.append({"id": f"{sp}-{k}", "split": sp, "label": lab, "rows": rows})
    return sols


def test_outer_test_rows_never_used_for_selection_or_fitting_steps():
    sols = synthetic_sols()
    calls = []

    def audit(outer_test, used):
        assert not set(outer_test) & set(used), "an outer test row was used"
        calls.append(len(used))

    variants = {"one": ["x"], "two": ["x", "z"]}
    pred, chosen = ns.nested_steps(sols, 0, variants=variants, audit=audit)
    assert len(pred) == len(sols) and len(chosen) == 5 and calls        # every solution predicted once, out of fold
    assert all(c in variants for c in chosen)


def test_outer_test_rows_never_used_for_selection_or_fitting_score():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    X = {c: rng.normal(size=(200, 3)) + y[:, None] * (k + 1) * 0.3 for k, c in enumerate(ns.SCORE_CANDIDATES)}
    seen = []

    def audit(outer_test, used):
        assert not set(outer_test) & set(used), "an outer test row was used"
        seen.append(1)

    p, chosen = ns.nested_score(X, y, audit=audit)
    assert p.shape == (200,) and len(chosen) == ns.N_SPLITS * ns.N_REPEATS and seen


def test_no_candidate_feature_is_label_derived():
    feats = {f for v in ns.VARIANTS.values() for f in v} | {f for v in fp.SCORES.values() for f in v}
    for f in feats:
        assert f not in FORBIDDEN and not any(t in f for t in LABELISH), f


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
