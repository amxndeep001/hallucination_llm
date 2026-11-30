"""Full RAG run (all 1,300 sampled problems): the pilot claims must be reproduced exactly.  Run:  python tests/test_rag_full.py

1. Stage 5 claims recomputed now for the 150 pilot solutions (+ sanity ids) equal data/processed/rag_pilot_claims.jsonl.
2. If data/processed/rag_full_claims.jsonl exists (not committed; written by stage5_claims.py --sample
   results/rag_full_sample.csv), its claims for those ids equal the pilot file, record for record and in order.
3. results/rag_full_sample.csv lists exactly the s7_<split> ids and keeps the pilot DEV/TEST halves.
No model is loaded."""
import csv, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from stage5_claims import SPLITS, extract_claims, load_pb, pilot_ids, split_of

P = os.path.join(ROOT, "data", "processed")
PILOT_CSV = os.path.join(ROOT, "results", "rag_pilot_sample.csv")
FULL_CSV = os.path.join(ROOT, "results", "rag_full_sample.csv")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def by_id(records):
    out = {}
    for r in records:
        out.setdefault(r["id"], []).append(r)
    return out


def pilot_claims():
    return by_id(read_jsonl(os.path.join(P, "rag_pilot_claims.jsonl")))


def test_pilot_claims_are_reproduced_from_pb():
    pilot = pilot_claims()
    ids = pilot_ids(PILOT_CSV)
    assert set(ids) == set(pilot), "the pilot claims file covers the pilot sample + sanity ids"
    cwd = os.getcwd()
    os.chdir(ROOT)                                          # load_pb reads data/processed/ relative to the root
    try:
        pb = load_pb(ids)
    finally:
        os.chdir(cwd)
    for i in ids:
        now = [{"id": i, "split": split_of(i), **c} for c in extract_claims(pb[i]["problem"], pb[i]["steps"])]
        assert now == pilot[i], i


def test_full_claims_match_pilot_for_pilot_ids():
    path = os.path.join(P, "rag_full_claims.jsonl")
    if not os.path.exists(path):
        print("    (skipped: data/processed/rag_full_claims.jsonl not built)")
        return
    full, pilot = by_id(read_jsonl(path)), pilot_claims()
    for i, cl in pilot.items():
        assert full.get(i) == cl, i
    print(f"    {len(pilot)} pilot solutions, {sum(map(len, pilot.values()))} claims identical in the full file")


def test_full_sample_is_every_sampled_problem():
    with open(FULL_CSV, encoding="utf-8", newline="") as f:
        full = list(csv.DictReader(f))
    with open(PILOT_CSV, encoding="utf-8", newline="") as f:
        pilot = list(csv.DictReader(f))
    s7 = [r["id"] for sp in SPLITS for r in read_jsonl(os.path.join(P, f"s7_{sp}.jsonl"))]
    assert [r["id"] for r in full] == s7 and len(s7) == 1300
    assert list(full[0]) == list(pilot[0]), "same columns as the pilot sample"
    f_by = {r["id"]: r for r in full}
    for r in pilot:
        assert f_by[r["id"]] == r, r["id"]                  # every column, incl. stratum and half, unchanged
    assert sum(r["half"] != "none" for r in full) == len(pilot)


def test_b_features_contain_no_label():
    """The source-B feature file and the code that builds it never carry the human label or the answer flag."""
    import ast
    from evaluate_all import FORBIDDEN
    from rag_full_b_features import COLUMNS, FEATURES
    targets = {"label", "final_answer_correct", "stratum", "half", "split"}
    assert not (set(COLUMNS) - {"id"}) & (FORBIDDEN | targets)
    assert not set(FEATURES) & (FORBIDDEN | targets)
    src = open(os.path.join(ROOT, "src", "rag_full_b_features.py"), encoding="utf-8").read()
    code = ast.parse(src)
    used = {n.value for n in ast.walk(code) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    used |= {n.attr for n in ast.walk(code) if isinstance(n, ast.Attribute)}
    used |= {n.id for n in ast.walk(code) if isinstance(n, ast.Name)}
    assert not used & {"label", "final_answer_correct", "rag_full_sample.csv", "results/rag_full_sample.csv"}
    path = os.path.join(P, "rag_full_b_features.jsonl")
    if not os.path.exists(path):
        print("    (feature file not built: checked the code only)")
        return
    recs = read_jsonl(path)
    assert len(recs) == 1300
    for r in recs:
        assert list(r) == COLUMNS, list(r)                  # exactly id + B scores + claim count, nothing else


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
