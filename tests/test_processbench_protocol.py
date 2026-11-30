"""ProcessBench protocol: the protocol threshold is chosen on GSM8K rows only.  Run:  python tests/test_processbench_protocol.py"""
import copy, inspect, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import processbench_protocol as pp

RULE = pp.RULES[0]


def synthetic(seed=0):
    rng = random.Random(seed)
    sols = []
    for sp in pp.SPLITS:
        for k in range(40):
            lab = -1 if rng.random() < 0.5 else rng.randrange(4)
            sols.append({"id": f"{sp}-{k}", "split": sp, "label": lab, "score": rng.random(),
                         "steps": {r: (rng.randrange(4) if lab != -1 else None) for r in pp.RULES}})
    return sols


def test_threshold_ignores_other_splits():
    sols = synthetic()
    t = pp.gsm8k_threshold(sols, RULE)
    other = copy.deepcopy(sols)
    rng = random.Random(1)
    for s in other:
        if s["split"] != "gsm8k":                                 # scramble every non-GSM8K row
            s["score"], s["label"] = rng.random(), rng.choice([-1, 0, 1, 2, 3])
            s["steps"] = {r: rng.randrange(4) for r in pp.RULES}
    assert pp.gsm8k_threshold(other, RULE) == t
    assert pp.gsm8k_threshold([s for s in sols if s["split"] != "gsm8k"] + [s for s in sols if s["split"] == "gsm8k"], RULE) == t


def test_threshold_depends_on_gsm8k_rows():
    sols = synthetic()
    t = pp.gsm8k_threshold(sols, RULE)
    changed = copy.deepcopy(sols)
    for s in changed:
        if s["split"] == "gsm8k":
            s["label"], s["score"] = (0, 0.99) if s["label"] == -1 else (-1, 0.99)   # invert GSM8K
    assert pp.gsm8k_threshold(changed, RULE) != t


def test_protocol_uses_gsm8k_threshold():
    src = inspect.getsource(pp)
    assert "t_g = gsm8k_threshold(sols, rule)" in src
    assert 'thr = {sp: t_g for sp, _ in groups}' in src or "{sp: t_g for sp, _ in groups}" in src


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
