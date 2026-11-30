"""PRM step feature: no feature column is label-derived; one score per pipeline step.  Run:  python tests/test_prm_feature.py
No model is loaded."""
import inspect, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import prm_feature_eval as pe
import prm_step_scores as ps
from evaluate_all import FORBIDDEN

LABELISH = {"label", "final_answer_correct", "true_step", "target", "first_wrong"}


def test_prm_features_are_not_label_columns():
    for f in pe.PRM + ["prm_mean"]:
        assert f not in FORBIDDEN and not any(t in f for t in LABELISH), f
    for fn in (pe.prm_step_features, pe.first_below, pe.largest_drop, ps.build_input, ps.score):
        assert not set(inspect.signature(fn).parameters) & LABELISH, fn.__name__
        src = inspect.getsource(fn)
        assert '"label"' not in src and "['label']" not in src and "final_answer_correct" not in src, fn.__name__


def test_scorer_reads_only_problem_and_step_texts():
    src = inspect.getsource(ps)
    main = src.split('if __name__ == "__main__":', 1)[1]
    assert '["label"]' not in main and "final_answer_correct" not in main
    assert 'pb[i]["problem"]' in main and '[s["text"] for s in pb[i]["steps"]]' in main


def test_step_features_and_rules():
    f = pe.prm_step_features([0.9, 0.8, 0.2, 0.3])
    assert [round(x["prm_drop"], 6) for x in f] == [0.1, 0.1, 0.6, -0.1]          # step 0 compared with 1.0
    assert pe.largest_drop([0.9, 0.8, 0.2, 0.3]) == 2
    assert pe.first_below([0.9, 0.8, 0.2, 0.3], 0.5) == 2 and pe.first_below([0.9], 0.5) is None


class FakeTok:
    bos_token = "<s>"

    def encode(self, s):
        return [10 if ch == "\n" else 1 for ch in s]                                # one id per character


def test_one_separator_per_pipeline_step():
    ids, pos = ps.build_input(FakeTok(), "p", ["a\nb", "", "cd"])                  # a step with a line break
    assert len(pos) == 3 and all(ids[q] == 10 for q in pos)
    assert pos == [8, 9, 12]               # "<s>p\n" = ids 0-4; "a\nb" = 5-7, sep 8; "" -> sep 9; "cd" = 10-11, sep 12


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
