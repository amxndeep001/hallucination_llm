"""Error analysis: no label-derived column is used as a feature or step descriptor.  Run:  python tests/test_error_analysis.py"""
import inspect, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import error_analysis as ea
import step_localisation_learned as sl

LABELISH = {"label", "final_answer_correct", "true_step", "first_wrong", "target"}
DESCRIPTORS = [ea.step_signals, ea.label_numbers, ea.zero_support_numbers, ea.sympy_verdict, ea.strip_labels]


def test_localiser_features_are_the_committed_label_free_set():
    feats = sl.VARIANTS[ea.VARIANT]
    assert feats == sl.POSITION + sl.STAGE3
    assert not any(t in f for f in feats for t in LABELISH)


def test_descriptors_take_no_label():
    for fn in DESCRIPTORS:
        params = set(inspect.signature(fn).parameters)
        assert not params & LABELISH, (fn.__name__, params)
        src = inspect.getsource(fn)
        assert '["label"]' not in src and "['label']" not in src and "final_answer_correct" not in src, fn.__name__


def test_descriptors_on_a_step():
    step = {"text": "Substituting (1) into (4): 6n^2 + 4n = x \\tag{5}", "equations": []}
    assert ea.label_numbers(step, "Find n.") == ["5"]                 # the 5 exists only as an equation tag
    assert ea.label_numbers({"text": "So x = 38.", "equations": ["x = 38"]}, "Find x.") == []
    s3 = {"n_key": 0}
    s4 = {"equations": [{"equation": "2 = 2", "status": "skip"}]}
    assert ea.step_signals(s3, s4) == (False, False)                  # skipped equations are not a SymPy check


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
