"""Demo of the first wrong step: runs on one id and never shows the label before the prediction.  Run:  python tests/test_demo.py"""
import inspect, os, sys, warnings
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
SID = "gsm8k-147"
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


def test_runs_and_ground_truth_comes_last():
    out = demo().show(SID)
    assert out.count("GROUND TRUTH") == 1
    i_pred, i_truth = out.index("PREDICTED FIRST WRONG STEP"), out.index("GROUND TRUTH")
    assert i_pred < i_truth and out.index("WHY STEP") < i_truth
    before = out[:i_truth].lower()
    assert "ground truth" not in before and "verdict" not in before and "label" not in before
    assert out.rstrip().splitlines()[-1].startswith("GROUND TRUTH")


def test_everything_before_the_ground_truth_ignores_the_label():
    d = demo()
    import step_localisation_learned as sl
    base = d.render(SID)
    true_label = d.s3[SID]["label"]
    try:
        for fake in (-1, 0, 2, 3):                                    # any label gives the same prediction text
            d.s3[SID]["label"] = fake
            assert d.render(SID) == base, fake
    finally:
        d.s3[SID]["label"] = true_label
    src = inspect.getsource(type(d).render) + inspect.getsource(type(d).reason) + inspect.getsource(type(d).predict_rows)
    assert '"label"' not in src and "['label']" not in src


def test_heldout_model_never_trained_on_the_demo_solution():
    d = demo()
    import numpy as np
    from sklearn.model_selection import StratifiedKFold
    import step_localisation_learned as sl
    sols = d.err_sols
    strata = np.array([s["split"] for s in sols])
    for tr, te in StratifiedKFold(n_splits=sl.N_FOLDS, shuffle=True, random_state=sl.SEED).split(np.zeros(len(sols)), strata):
        ids_te = {sols[i]["id"] for i in te}
        if SID in ids_te:
            assert SID not in {sols[i]["id"] for i in tr}
            assert all(d.models[sols[i]["id"]] is d.models[SID] for i in te)   # one fold model, fitted without it


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
