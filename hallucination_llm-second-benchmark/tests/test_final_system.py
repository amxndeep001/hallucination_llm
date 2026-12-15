"""Frozen final system: the config reproduces the headline numbers, and every model revision matches the code.
Run:  python tests/test_final_system.py"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))


def in_root(fn):
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        return fn()
    finally:
        os.chdir(cwd)


def test_config_reproduces_headline_numbers():
    import final_system as fs
    got, ref = in_root(fs.compute), in_root(fs.committed)
    for k, v in ref.items():
        assert got[k] == v, (k, got[k], v)


def test_revisions_match_code_and_inferred_is_marked():
    import prm_step_scores as ps, stage2_generate as s2, stage6_evidence as s6, step_embed_support as se, step_token_logprob as stl
    cfg = json.load(open(os.path.join(ROOT, "configs", "final_system.json"), encoding="utf-8"))
    revs = {(m["repo"], m["role"]): m for m in cfg["models"]}
    expected = {s2.MODEL_REVISION, stl.REV, s6.NLI_REVISION, se.REV, s6.EMBED_REVISION, ps.REV}
    assert {m["revision"] for m in cfg["models"]} == expected
    assert all(len(m["revision"]) == 40 and m["licence"] for m in cfg["models"])
    inferred = [m for m in cfg["models"] if m["status"] == "inferred"]
    assert len(inferred) == 1 and inferred[0]["revision"] == s2.MODEL_REVISION and "how_determined" in inferred[0]
    assert cfg["environment"]["hardware"]["device"] == "cpu"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
