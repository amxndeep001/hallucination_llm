"""Probe validation controls: TF-IDF and SVD see training folds only; held-out generators never appear in training.
Run:  python tests/test_probe_validation.py"""
import os, random, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import probe_validation as pv


def synthetic(n=80, seed=0):
    rng = random.Random(seed)
    sols = []
    for k in range(n):
        sp = pv.SPLITS[k % 4]
        ns = rng.randint(3, 6)
        lab = rng.randrange(ns)
        gen = pv.GENERATORS[k % len(pv.GENERATORS)]
        texts = [f"step {j} {'wrong' if j == lab else 'fine'} " + " ".join(f"w{rng.randrange(500)}" for _ in range(12))
                 for j in range(ns)]                       # a vocabulary large enough for 64 SVD components
        sols.append({"id": f"{sp}-{k}", "split": sp, "label": lab, "n": ns, "generator": gen, "visible": bool(k % 2),
                     "F": np.random.default_rng(k).normal(size=(ns, len(pv.FP))), "pos": np.array([[j / ns, ns] for j in range(ns)]),
                     "texts": texts})
    return sols


def test_tfidf_and_svd_fitted_on_training_steps_only():
    sols = synthetic()
    train = np.arange(0, 60)
    for i in range(60, 80):                                    # words that exist only in held-out solutions
        sols[i]["texts"] = [t + " heldoutonlytoken" for t in sols[i]["texts"]]
    probe = pv.LexicalProbe()
    score = probe.fit(sols, train)
    vocab = probe.clf[0].vocabulary_
    assert not any("heldoutonlytoken" in w for w in vocab), "the TF-IDF vocabulary saw held-out text"
    assert probe.clf[1].components_.shape[1] == len(vocab)      # SVD fitted on the training TF-IDF space
    assert len(score(sols[70])) == sols[70]["n"]                # one score per step of a held-out solution


def test_lexical_and_hidden_stacking_never_use_the_test_fold():
    sols = synthetic()
    H = {s["id"]: np.random.default_rng(len(s["id"])).normal(size=(s["n"], 16)).astype(np.float16) for s in sols}

    def audit(test, used):
        assert not set(test) & set(used)
    for probe in (pv.LexicalProbe(), pv.HiddenProbe(H)):
        alone, stacked = pv.run_probe(sols, probe, 0, audit=audit)
        assert len(alone) == len(stacked) == len(sols)


def test_held_out_generators_never_in_training():
    sols = synthetic(n=120)
    folds = pv.family_folds(sols)
    assert [f for f, _, _ in folds] == list(pv.FAMILIES)
    for fam, tr, te in folds:
        gen_te = {sols[i]["generator"] for i in te}
        gen_tr = {sols[i]["generator"] for i in tr}
        assert gen_te and not gen_te & gen_tr and gen_te <= set(pv.FAMILIES[fam])
        assert len(tr) + len(te) == len(sols)

    def audit(test, used):
        assert not set(test) & set(used), "a held-out generator's solution was used for fitting"
    H = {s["id"]: np.random.default_rng(len(s["id"])).normal(size=(s["n"], 16)).astype(np.float16) for s in sols}
    pv.run_probe(sols, pv.HiddenProbe(H), 0, folds=[(tr, te) for _, tr, te in folds], audit=audit)


def test_every_generator_has_a_family():
    assert len(pv.GENERATORS) == len(set(pv.GENERATORS)) == 12
    assert set(pv.FAMILY_OF) == set(pv.GENERATORS)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
