"""Learned step localiser: no feature column equals or is derived from the label.  Run:  python tests/test_step_localisation.py
1. step_features() takes no label argument and its feature names contain no target field.
2. On the real data, no feature column equals the target (or its complement) over the training rows.
3. The per-step Stage 3 records the features are built from hold no label-derived field."""
import inspect, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))


def _load():
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        import step_localisation_learned as m
        return m, m.load()[0]
    finally:
        os.chdir(cwd)


def test_feature_names_and_signature():
    import step_localisation_learned as m
    params = set(inspect.signature(m.step_features).parameters)
    assert not params & {"label", "y", "target", "first_wrong_step"}, params
    for f in m.FEATURES:
        assert not any(t in f for t in ("label", "target", "final_answer", "first_wrong", "is_error")), f


def test_no_feature_column_equals_the_target():
    m, sols = _load()
    rows = [(row, int(k == s["label"])) for s in sols for k, row in enumerate(s["rows"][:s["label"] + 1])]
    y = np.array([t for _, t in rows])
    for f in m.FEATURES:
        x = np.array([r[f] for r, _ in rows])
        assert not np.array_equal(x, y) and not np.array_equal(x, 1 - y), f
        assert abs(np.corrcoef(x, y)[0, 1]) < 0.9 if x.std() > 0 else True, f


def test_step_inputs_carry_no_label():
    """The per-step records step_features() reads hold only pipeline outputs, nothing derived from the label."""
    m, sols = _load()
    allowed_s3 = {"idx", "key_numbers", "support_mean", "support_min", "n_key"}
    for s in sols:
        for st in s["s3_steps"]:
            assert set(st) <= allowed_s3, set(st) - allowed_s3
        assert all(set(r) == set(m.FEATURES) for r in s["rows"])


def test_seed_script_reproduces_seed_0():
    """step_localisation_seeds.py with fold seed 0 gives the committed (b) first-error result, pooled."""
    import csv
    from step_localisation_seeds import VARIANT, cv_first_rule
    m, sols = _load()
    pred = cv_first_rule(sols, m.VARIANTS[VARIANT], 0)
    ex, wi = m.score(sols, [pred[s["id"]] for s in sols])
    with open(os.path.join(ROOT, "results", "step_localisation_learned.csv"), encoding="utf-8") as f:
        ref = next(r for r in csv.DictReader(f) if r["group"] == "pooled" and r["method"] == f"{VARIANT} [first]")
    assert (round(100 * ex.mean(), 1), round(100 * wi.mean(), 1)) == (float(ref["exact_pct"]), float(ref["within_one_pct"]))


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
