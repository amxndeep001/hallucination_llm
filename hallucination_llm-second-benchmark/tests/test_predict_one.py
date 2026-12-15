"""predict_one.py: JSON for one id, same prediction as the demo, prediction block independent of the label.
Run:  python -m pytest -q tests/test_predict_one.py"""
import json, os, sys, warnings
import pytest
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
_DEMO = None


def demo():
    global _DEMO
    if _DEMO is None:
        warnings.filterwarnings("ignore")
        cwd = os.getcwd()
        os.chdir(ROOT)
        try:
            import demo_first_wrong_step as d
            _DEMO = d.Demo()
        finally:
            os.chdir(cwd)
    return _DEMO


def run(sid):
    import predict_one
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        return predict_one.predict(demo(), sid)
    finally:
        os.chdir(cwd)


def test_erroneous_matches_demo_and_is_json():
    out = run("gsm8k-147")
    json.loads(json.dumps(out))
    p = out["prediction"]
    assert p["predicted_first_wrong_step"] == demo().predict_rows("gsm8k-147", demo().rows_for("gsm8k-147"))[0] == 1
    assert p["prediction_model"] == "held-out fold model"
    assert len(p["steps"]) == out["n_steps"] == 4
    assert sum(s["prob_first_error_here"] for s in p["steps"]) <= 1 + 1e-3        # P(first error at k); the rest = no error
    assert out["ground_truth"] == {"has_error": True, "first_wrong_step": 1, "verdict": "exact"}


def test_correct_solution_uses_full_model():
    out = run("gsm8k-200")
    assert out["ground_truth"]["has_error"] is False
    assert out["prediction"]["prediction_model"] == "model fitted on all erroneous solutions"


def test_prediction_ignores_the_label():
    d = demo()
    sid = "math-191"
    base = run(sid)["prediction"]
    true_label = d.s3[sid]["label"]
    try:
        for fake in (-1, 0, 1, 2):
            d.s3[sid]["label"] = fake
            assert run(sid)["prediction"] == base, fake
    finally:
        d.s3[sid]["label"] = true_label


def test_unknown_id():
    with pytest.raises(KeyError):
        run("nope-1")
