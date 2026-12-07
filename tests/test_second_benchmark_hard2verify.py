"""Hard2Verify result: the package check, the committed result files, and what must stay out of git."""
import csv, hashlib, io, json, os, subprocess, sys, tarfile
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import second_benchmark_verify_package as vp


def _package(path, tamper=False, drop_hidden=False):
    pre = "data/processed/sb_hard2verify"
    ids = ["hard2verify-0", "hard2verify-1"]
    files = {f"{pre}_{k}.jsonl": "".join(json.dumps({"id": i}) + "\n" for i in ids).encode() for k in ("samples", "prm", "lp")}
    for i in ids[:1] if drop_hidden else ids:
        files[f"{pre}_hidden/{i}.npz"] = b"npz-" + i.encode()
    man = {"benchmark": "hard2verify", "n_solutions": 2, "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
           "files": {p: hashlib.sha256(b).hexdigest() for p, b in files.items()}}
    files["results/second_benchmark_features_hard2verify_manifest.json"] = json.dumps(man).encode()
    if tamper:
        files[f"{pre}_prm.jsonl"] += b"\n"
    with tarfile.open(path, "w:gz") as tf:
        for p, b in files.items():
            ti = tarfile.TarInfo(p)
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))


def test_package_check_accepts_intact_and_rejects_damaged(tmp_path):
    good, bad, short, broken = (tmp_path / f"{n}.tar.gz" for n in ("good", "bad", "short", "broken"))
    _package(good)
    _package(bad, tamper=True)
    _package(short, drop_hidden=True)
    broken.write_bytes(good.read_bytes()[:40])
    assert vp.check(str(good))[0]
    ok, lines = vp.check(str(bad))
    assert not ok and any("sha256 differs" in l and "sb_hard2verify_prm.jsonl" in l for l in lines)
    assert not vp.check(str(short))[0]
    assert not vp.check(str(broken))[0]


def _rows(path):
    return list(csv.DictReader(open(os.path.join(ROOT, path), encoding="utf-8")))


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "results/second_benchmark_hard2verify.csv")), reason="no result")
def test_hard2verify_result_counts_and_readings():
    rows = _rows("results/second_benchmark_hard2verify.csv")
    get = lambda **k: [r for r in rows if all(r[a] == b for a, b in k.items())]
    v = lambda **k: float(get(**k)[0]["value"])
    assert v(section="sample", metric="n_solutions") == 200
    assert v(section="sample", metric="n_erroneous") == 158 and v(section="sample", metric="n_correct") == 42
    gens = get(section="localisation", method="(f')", metric="exact")
    assert sorted(r["group"] for r in gens if r["group"].startswith("generator=")) == [
        "generator=GPT-5", "generator=claude-sonnet-4", "generator=gemini-2.5-pro"]
    assert sum(int(r["n"]) for r in gens if r["group"].startswith("generator=")) == 158
    inv = [r for r in gens if r["group"] in ("invisible", "visible")]
    assert sum(int(r["n"]) for r in inv) == 158
    deltas = _rows("results/second_benchmark_hard2verify_delta.csv")
    d_inv = next(r for r in deltas if r["method"] == "(f') + probe" and r["vs"] == "(f')" and r["group"] == "invisible")
    met = float(d_inv["delta"]) >= 4 and float(d_inv["ci_low"]) > 0
    assert v(section="reading", group="invisible", metric="secondary_met") == float(met)
    d_all = next(r for r in deltas if r["method"] == "(f') + probe" and r["vs"] == "(f')" and r["group"] == "erroneous")
    primary = float(d_all["delta"]) >= 3 and float(d_all["ci_low"]) > 0
    assert v(section="reading", group="erroneous", metric="transfers") <= float(primary)


def test_no_hard2verify_data_package_or_npz_in_git():
    try:
        tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    except Exception:
        pytest.skip("git not available")
    assert not [p for p in tracked if p.endswith(".npz") or p.endswith(".tar.gz") or p.endswith(".zip")]
    assert not [p for p in tracked if p.startswith("data/processed/sb_hard2verify") or p.startswith("data/external/")]
