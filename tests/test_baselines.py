"""External-style baselines (semantic entropy only, SelfCheck-NLI-style): no label-derived input.  Run:  python tests/test_baselines.py"""
import ast, inspect, json, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import evaluate_baselines as eb
from evaluate_all import FORBIDDEN
from stage7_consistency import semantic_entropy

LABELISH = {"label", "final_answer_correct", "stratum", "half", "target", "y"}


def names_in(fn):
    tree = ast.parse(inspect.getsource(fn))
    out = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    out |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    return out | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {a.arg for a in ast.walk(tree) if isinstance(a, ast.arg)}


def test_baseline_features_are_not_label_columns():
    for f in eb.SE + eb.SELFCHECK:
        assert f not in FORBIDDEN | LABELISH, f
    eb.check_no_leakage(eb.SETS)


def test_selfcheck_reads_only_nli_probabilities():
    assert not names_in(eb.selfcheck_scores) & LABELISH
    recs = [{"key": "x-0|0.0", "id": "x-0", "label": 3, "final_answer_correct": False,     # extra fields are ignored
             "per_sample": {"0": [0.6, 0.2, 0.2], "1": [0.0, 1.0, 0.0], "2": [0.1, 0.1, 0.8]}},
            {"key": "x-0|1.0", "id": "x-0", "per_sample": {"0": [0.5, 0.0, 0.5]}}]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        f.write("\n".join(json.dumps(r) for r in recs))
    try:
        s = eb.selfcheck_scores(f.name)
        recs[0]["label"], recs[0]["final_answer_correct"] = -1, True                   # flipping labels changes nothing
        with open(f.name, "w") as g:
            g.write("\n".join(json.dumps(r) for r in recs))
        assert eb.selfcheck_scores(f.name) == s
    finally:
        os.unlink(f.name)
    claim0 = (0.2 / 0.8 + 0.8 / 0.9) / 2                  # sample 1 has pe + pc = 0 and is skipped
    assert abs(s["x-0"] - (claim0 + 0.5) / 2) < 1e-12


def test_semantic_entropy_uses_cluster_sizes_only():
    assert list(inspect.signature(semantic_entropy).parameters) == ["sizes"]
    assert not names_in(semantic_entropy) & LABELISH
    assert semantic_entropy([5]) == 0.0


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
