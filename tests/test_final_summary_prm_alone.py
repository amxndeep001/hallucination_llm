"""PRM-alone protocol rows: the addendum matches its source, the PRM-alone score and steps never read the label, and the
flag threshold depends only on GSM8K rows.  Run:  python tests/test_final_summary_prm_alone.py"""
import copy, csv, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import protocol_prm_alone as pa
from processbench_protocol import gsm8k_threshold


def test_addendum_matches_source():
    with open(os.path.join(ROOT, "results", "final_summary_prm_alone.csv"), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(ROOT, "results", "final_summary.csv"), encoding="utf-8", newline="") as f:
        master = {r["key"] for r in csv.DictReader(f)}
    assert rows and not master & {r["key"] for r in rows}
    src = list(csv.DictReader(open(os.path.join(ROOT, rows[0]["source_file"]), encoding="utf-8", newline="")))
    for r in rows:
        sel = json.loads(r["selector"])
        hits = [x for x in src if all(x.get(k) == v for k, v in sel.items())]
        assert len(hits) == 1 and r["value"] == hits[0][r["value_column"]], r["key"]
        if r["ci_low_column"]:
            assert (r["ci_low"], r["ci_high"]) == (hits[0][r["ci_low_column"]], hits[0][r["ci_high_column"]])


def test_score_and_steps_ignore_labels():
    rng = random.Random(0)
    prm = {f"{sp}-{k}": [rng.random() for _ in range(rng.randint(2, 6))] for sp in pa.SPLITS for k in range(10)}
    splits = {i: i.rsplit("-", 1)[0] for i in prm}
    lab1 = {i: rng.choice([-1, 0, 1]) for i in prm}
    lab2 = {i: rng.choice([-1, 0, 1]) for i in prm}
    a = pa.build_solutions(prm, lab1, splits, 0.5)
    b = pa.build_solutions(prm, lab2, splits, 0.5)
    assert [(x["score"], x["steps"]) for x in a] == [(x["score"], x["steps"]) for x in b]


def test_flag_threshold_uses_gsm8k_rows_only():
    rng = random.Random(1)
    prm = {f"{sp}-{k}": [rng.random() for _ in range(4)] for sp in pa.SPLITS for k in range(30)}
    splits = {i: i.rsplit("-", 1)[0] for i in prm}
    labels = {i: rng.choice([-1, 0, 1, 2]) for i in prm}
    sols = pa.build_solutions(prm, labels, splits, 0.5)
    t = gsm8k_threshold(sols, "first below t")
    other = copy.deepcopy(sols)
    for s in other:
        if s["split"] != "gsm8k":
            s["score"], s["label"] = rng.random(), rng.choice([-1, 0, 3])
    assert gsm8k_threshold(other, "first below t") == t


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
