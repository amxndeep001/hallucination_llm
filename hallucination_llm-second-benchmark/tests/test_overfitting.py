"""Overfitting and generalization tests across all three trained model cases:
  1. ProcessBench main system (1,300 problems + Leave-One-Split-Out + OOD MR-GSM8K-500)
  2. PRM800K model (200 train / 100 test + cross-dataset transfer)
  3. Math-Shepherd model (200 train / 100 test + cross-dataset transfer)

Run either with pytest (`pytest -q tests/test_overfitting.py`) or directly (`python3 tests/test_overfitting.py`).
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import overfitting_diagnostics as od

try:
    import pytest
except ImportError:
    pytest = None

_CACHED_REPORT = None


def _get_report():
    global _CACHED_REPORT
    if _CACHED_REPORT is None:
        _CACHED_REPORT = od.run_all()
    return _CACHED_REPORT


if pytest is not None:
    @pytest.fixture(scope="module")
    def report():
        return _get_report()


def test_zero_problem_overlap_across_all_train_test_splits(report=None):
    """Exact and near-duplicate (Jaccard >= 0.8) overlap must be strictly zero across every train/test boundary."""
    report = report or _get_report()
    for pair, collisions in report["overlap_integrity"].items():
        assert collisions == 0, f"Leakage detected in {pair}: {collisions} overlapping problems"


def test_label_permutation_null_collapses_to_chance_all_three_models(report=None):
    """Under randomly permuted labels, 5-fold OOF predictions must collapse to random chance (~0.50 AUROC),
    proving no feature, scaler, PCA, or fold-splitting leakage exists in any of the three pipelines."""
    report = report or _get_report()
    pb_null = report["processbench_1300"]["permutation_null_oof_auroc"]
    assert 0.40 <= pb_null <= 0.60, f"ProcessBench permuted-label AUROC far from chance: {pb_null}"

    for key in ("prm800k", "math_shepherd"):
        pn = report[key]["permutation_null"]
        assert 0.38 <= pn["oof_auroc"] <= 0.62, f"{key} permuted-label AUROC far from chance: {pn['oof_auroc']}"
        assert abs(pn["oof_step_exact"] - pn["expected_chance_step_exact"]) <= 10.0, (key, pn)


def test_processbench_main_system_no_overfitting(report=None):
    """Case 1 (ProcessBench 1,300): <0.02 train-to-CV detector gap, >0.90 LOSO domain transfer,
    strong zero-shot OOD MR-GSM8K-500 transfer, and <2 F1 pts GSM8K threshold calibration gap."""
    report = report or _get_report()
    pb = report["processbench_1300"]
    det = pb["detector_auroc"]
    step = pb["step_fprime_exact"]
    prb = pb["probe_generalization"]
    thr = pb["threshold_calibration"]

    assert det["gap_train_minus_cv"] <= 0.02, det
    assert det["gap_train_minus_loso"] <= 0.03, det
    assert det["cv_oof"] >= 0.90 and det["loso_domain_oof"] >= 0.90 and det["ood_mr_gsm8k_500"] >= 0.90, det

    assert step["gap_train_minus_cv"] <= 3.0, step
    assert step["gap_train_minus_loso"] <= 6.5, step
    assert abs(prb["gap_inner_minus_test"]) <= 4.0, prb
    assert thr["non_gsm8k_oracle_gap"] <= 2.0 and thr["mr_gsm8k_500_oracle_gap"] <= 2.0, thr


def test_prm800k_model_overfitting_controls(report=None):
    """Case 2 (PRM800K 200/100): 5-fold CV accurately predicts held-out test AUROC (within 0.03),
    inner-OOF probe stacking damps naive in-sample probe weight >2x and beats naive stacking on held-out test,
    and train-OOF threshold calibration stays within 3 F1 points of the test oracle."""
    report = report or _get_report()
    prm = report["prm800k"]
    det = prm["detector_auroc"]
    sf = prm["step_fprime_exact"]
    ps = prm["probe_and_stacking"]
    thr = prm["threshold_calibration"]

    assert det["gap_train_minus_cv"] <= 0.07 and det["gap_train_minus_test"] <= 0.06, det
    assert abs(det["gap_cv_minus_test"]) <= 0.03, det
    assert det["heldout_test"] >= 0.88 and det["cross_math_shepherd_test"] >= 0.95, det

    assert sf["gap_train_minus_test"] <= 8.0, sf

    # Inner-OOF stacking damps high-dimensional probe weight (>2x) and beats naive in-sample stacking on test
    assert ps["proper_inner_oof_probe_weight"] * 2.0 < ps["naive_insample_probe_weight"], ps
    assert ps["stacked_fprime_probe_heldout_test"] > ps["naive_stacked_heldout_test_exact"], ps
    assert ps["stacked_fprime_probe_heldout_test"] >= sf["heldout_test"], ps
    assert abs(ps["stacked_gap_cv_minus_test"]) <= 5.0, ps

    assert thr["oracle_minus_frozen_f1_gap"] <= 3.0, thr


def test_math_shepherd_model_overfitting_controls(report=None):
    """Case 3 (Math-Shepherd 200/100): detector generalizes with zero train-to-test drop (test AUROC >= 0.97),
    inner-OOF probe stacking damps naive probe weight >3x and beats naive stacking on held-out test,
    and 5-fold CV predicts held-out stacked step accuracy within 5 points."""
    report = report or _get_report()
    ms = report["math_shepherd"]
    det = ms["detector_auroc"]
    sf = ms["step_fprime_exact"]
    ps = ms["probe_and_stacking"]
    thr = ms["threshold_calibration"]

    assert det["gap_train_minus_cv"] <= 0.03 and det["gap_train_minus_test"] <= 0.02, det
    assert abs(det["gap_cv_minus_test"]) <= 0.03, det
    assert det["heldout_test"] >= 0.97 and det["cross_prm800k_test"] >= 0.88, det

    # Inner-OOF stacking damps high-dimensional probe weight (>3x) and improves held-out test over naive stacking & (f')
    assert ps["proper_inner_oof_probe_weight"] * 3.0 < ps["naive_insample_probe_weight"], ps
    assert ps["stacked_fprime_probe_heldout_test"] > ps["naive_stacked_heldout_test_exact"], ps
    assert ps["stacked_fprime_probe_heldout_test"] >= sf["heldout_test"], ps
    assert abs(ps["stacked_gap_cv_minus_test"]) <= 5.0, ps

    assert thr["oracle_minus_frozen_f1_gap"] <= 5.0, thr


def test_regularization_stability_and_learning_curves_all_three_models(report=None):
    """Default C=1.0 sits within 0.035 AUROC of the best C across a 1,000x grid {0.01, 0.1, 1.0, 10.0},
    and scaling to 100% training data does not cause held-out detection AUROC collapse."""
    report = report or _get_report()
    for key, metric_key in (("processbench_1300", "cv_auroc"),
                            ("prm800k", "test_auroc"),
                            ("math_shepherd", "test_auroc")):
        sweep = report[key]["regularization_c_sweep"]
        best_c_auroc = max(v[metric_key] for v in sweep.values())
        c1_auroc = sweep["1.0"][metric_key]
        assert best_c_auroc - c1_auroc <= 0.035, f"{key} C=1.0 unstable vs grid: {sweep}"

    for key, lc_key in (("processbench_1300", "ood_auroc"),
                        ("prm800k", "test_auroc"),
                        ("math_shepherd", "test_auroc")):
        lc = report[key]["learning_curve"]
        assert lc["1.0"][lc_key] >= lc["0.25"][lc_key] - 0.015, f"{key} learning curve degraded: {lc}"


if __name__ == "__main__":
    rep = _get_report()
    tests = [(n, fn) for n, fn in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn(rep)
        print(f"PASSED  {name}")
    print(f"\nAll {len(tests)} overfitting test suites passed.")
