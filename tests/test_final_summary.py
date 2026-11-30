"""results/final_summary.csv: every row's value (and interval) matches its source file.  Run:  python tests/test_final_summary.py
The check re-reads each source independently of src/final_summary.py's lookup()."""
import csv, json, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
SUMMARY = os.path.join(ROOT, "results", "final_summary.csv")


def rows():
    with open(SUMMARY, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_every_value_matches_its_source():
    rs = rows()
    assert len(rs) > 300 and len({r["key"] for r in rs}) == len(rs)
    cache = {}
    for r in rs:
        path = os.path.join(ROOT, r["source_file"])
        sel = json.loads(r["selector"])
        if path.endswith(".txt"):
            m = re.search(sel["regex"], open(path, encoding="utf-8").read(), re.M)
            assert m, r["key"]
            got = [m.group(g) for g in sel["groups"]]
            assert [r["value"], r["ci_low"], r["ci_high"]] == got, (r["key"], got)
            continue
        if path not in cache:
            with open(path, encoding="utf-8", newline="") as f:
                cache[path] = list(csv.DictReader(f))
        hits = [x for x in cache[path] if all(x.get(k) == v for k, v in sel.items())]
        assert len(hits) == 1, (r["key"], len(hits))
        src = hits[0]
        assert r["value"] == src[r["value_column"]], (r["key"], r["value"], src[r["value_column"]])
        assert r["value"] != "", r["key"]
        if r["ci_low_column"]:
            assert r["ci_low"] == src[r["ci_low_column"]] and r["ci_high"] == src[r["ci_high_column"]], r["key"]


def test_headline_numbers_present():
    by = {r["key"]: r["value"] for r in rows()}
    assert by["det.auroc.all.pooled"] == "0.897" and by["det.auroc.all_prm.pooled"] == "0.916"
    assert by["protocol.f1.all.b.gsm8k_thr.mean"] == "42.8"
    assert by["audit.precision_at_1"] == "18.0"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
