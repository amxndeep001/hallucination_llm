"""Hidden-state probe: no label-derived feature; the held-out fold never fits the PCA or the probe; one hidden-state row per
step.  Run:  python tests/test_probe.py     (no model is loaded)"""
import inspect, json, os, random, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import probe_eval as pe
import step_hidden_states as sh
from evaluate_all import FORBIDDEN

LABELISH = {"label", "final_answer_correct", "true_step", "target", "first_wrong", "stratum", "half"}


def test_no_feature_is_label_derived():
    for f in pe.FP + ["probe"]:
        assert f not in FORBIDDEN and not any(t in f for t in LABELISH), f
    for fn in (sh.step_vectors, sh.extract, pe.probe_logit, pe.first_error_from_logit):
        assert not set(inspect.signature(fn).parameters) & LABELISH, fn.__name__
        src = inspect.getsource(fn)
        assert '"label"' not in src and "final_answer_correct" not in src, fn.__name__
    main = inspect.getsource(sh).split('if __name__ == "__main__":', 1)[1]
    assert '["label"]' not in main


def synthetic(n=60, d=12, seed=0):
    rng = random.Random(seed)
    nrs = np.random.default_rng(seed)
    sols, H = [], {}
    for k in range(n):
        sp = pe.SPLITS[k % 4]
        ns = rng.randint(3, 6)
        lab = rng.randrange(ns)
        sid = f"{sp}-{k}"
        H[sid] = nrs.normal(size=(ns, d)).astype(np.float16)
        H[sid][lab] += 2.0
        rows = [{f: rng.random() for f in pe.FP} for _ in range(ns)]
        sols.append({"id": sid, "split": sp, "label": lab, "rows": rows})
    return sols, H


def test_held_out_fold_never_fits_pca_or_probe():
    sols, H = synthetic()
    calls = []

    def audit(test, used):
        assert not set(test) & set(used), "a held-out solution was used to fit the PCA / probe or the step model"
        calls.append(len(used))

    alone, stacked = pe.run_seed(sols, H, 0, audit=audit)
    assert len(alone) == len(stacked) == len(sols) and calls
    # every fit_probe call passes through the audit: outer full probe + 5 inner probes + the step model, per outer fold
    assert len(calls) == 5 * (1 + 5 + 1)


def test_one_hidden_row_per_step():
    hidden = {sh.MID: np.random.default_rng(0).normal(size=(20, 4)), sh.FIN: np.random.default_rng(1).normal(size=(20, 4))}
    spans = [(5, 8), (9, 9), (10, 14)]                         # an empty step is still one row
    v = sh.step_vectors(hidden, spans)
    assert all(m.shape == (3, 4) and m.dtype == np.float16 for m in v.values())
    assert np.allclose(v["mid_last"][0], hidden[sh.MID][7].astype(np.float16))
    path = os.path.join(ROOT, "data", "processed", "step_hidden_states.npz")
    if os.path.exists(path):                                   # the full file is not committed; checked when present
        z = np.load(path)
        ids, step = z["ids"], z["step"]
        n_steps = {}
        for sp in pe.SPLITS:
            for l in open(os.path.join(ROOT, "data", "processed", f"pb_{sp}.jsonl"), encoding="utf-8"):
                r = json.loads(l)
                n_steps[r["id"]] = len(r["steps"])
        counts = {}
        for i in ids:
            counts[str(i)] = counts.get(str(i), 0) + 1
        assert len(counts) == 1300 and all(counts[i] == n_steps[i] for i in counts)
        assert all(z[k].shape[0] == len(ids) for k in sh.KEYS)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
