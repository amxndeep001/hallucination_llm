"""results/final_summary_probe.csv: every row matches its source file; keys never clash with the master.
Run:  python tests/test_final_summary_probe.py"""
import csv, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")


def test_probe_addendum_matches_sources():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "final_summary_probe.csv"), encoding="utf-8", newline="")))
    master = {r["key"] for r in csv.DictReader(open(os.path.join(ROOT, "results", "final_summary.csv"), encoding="utf-8"))}
    assert rows and len({r["key"] for r in rows}) == len(rows) and not master & {r["key"] for r in rows}
    cache = {}
    for r in rows:
        path = os.path.join(ROOT, r["source_file"])
        if path not in cache:
            cache[path] = list(csv.DictReader(open(path, encoding="utf-8", newline="")))
        sel = json.loads(r["selector"])
        hits = [x for x in cache[path] if all(x.get(k) == v for k, v in sel.items())]
        assert len(hits) == 1 and r["value"] == hits[0][r["value_column"]], r["key"]
        if r["ci_low_column"]:
            assert r["ci_low"] == hits[0][r["ci_low_column"]], r["key"]


if __name__ == "__main__":
    test_probe_addendum_matches_sources()
    print("ok  test_probe_addendum_matches_sources\n1 tests passed")
