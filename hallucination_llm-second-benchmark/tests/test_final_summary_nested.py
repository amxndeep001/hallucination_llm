"""results/final_summary_nested.csv: every row matches results/nested_selection.csv; keys never clash with the master.
Run:  python tests/test_final_summary_nested.py"""
import csv, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")


def test_nested_addendum_matches_source():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "final_summary_nested.csv"), encoding="utf-8", newline="")))
    master = {r["key"] for r in csv.DictReader(open(os.path.join(ROOT, "results", "final_summary.csv"), encoding="utf-8"))}
    assert rows and not master & {r["key"] for r in rows}
    src = list(csv.DictReader(open(os.path.join(ROOT, "results", "nested_selection.csv"), encoding="utf-8", newline="")))
    for r in rows:
        sel = json.loads(r["selector"])
        hits = [x for x in src if all(x.get(k) == v for k, v in sel.items())]
        assert len(hits) == 1 and r["value"] == hits[0]["value"], r["key"]
        if r["ci_low_column"]:
            assert (r["ci_low"], r["ci_high"]) == (hits[0]["low"], hits[0]["high"]), r["key"]


if __name__ == "__main__":
    test_nested_addendum_matches_source()
    print("ok  test_nested_addendum_matches_source\n1 tests passed")
