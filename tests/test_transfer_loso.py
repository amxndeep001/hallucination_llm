"""Leave-one-split-out transfer: the held-out split's rows are never in the training set.  Run:  python tests/test_transfer_loso.py"""
import inspect, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import transfer_loso as tl


def test_folds_hold_out_exactly_one_split():
    rng = np.random.default_rng(0)
    splits = list(rng.choice(tl.SPLITS, 500))
    seen = []
    for s, tr, te in tl.loso_folds(splits):
        assert all(splits[i] == s for i in te) and all(splits[i] != s for i in tr)
        assert not set(tr) & set(te) and len(tr) + len(te) == len(splits)
        seen.append(s)
    assert seen == tl.SPLITS


def test_real_ids_never_cross():
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        import step_localisation_learned as sl
        sols, _ = sl.load()
    finally:
        os.chdir(cwd)
    ids = [s["id"] for s in sols]
    for s, tr, te in tl.loso_folds([x["split"] for x in sols]):
        train_ids, test_ids = {ids[i] for i in tr}, {ids[i] for i in te}
        assert not train_ids & test_ids
        assert all(i.startswith(s + "-") for i in test_ids) and not any(i.startswith(s + "-") for i in train_ids)


def test_models_are_fitted_on_training_indices_only():
    src = inspect.getsource(tl)
    assert "MODELS[m]().fit(X[tr], y[tr]).predict_proba(X[te])" in src     # solution level
    assert "clf = fit_steps(ss, tr, feats)" in src                          # step level
    assert "for i in te:" in src.split("clf = fit_steps(ss, tr, feats)")[1][:120]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
