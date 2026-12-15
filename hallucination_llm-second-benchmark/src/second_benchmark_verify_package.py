"""Check a feature package made on Colab (second_benchmark_extract.py package) before it is unpacked.

The archive must list without errors and hold no absolute or '..' path; every file named in the manifest
(results/second_benchmark_features_<bench>_manifest.json inside the package) must be present with the sha256 the
manifest gives; no other file may be present; and the samples / PRM / log-prob files and the hidden-state shards must
hold the same n_solutions ids, whose sha256 matches the manifest's ids_sha256.

Usage:  python src/second_benchmark_verify_package.py [PACKAGE] [--bench hard2verify] [--log FILE]
Exit status 0 when everything matches, 1 otherwise (and the failing files are printed).
"""
import argparse, hashlib, json, os, tarfile


def check(package, bench="hard2verify"):
    """-> (ok, lines). Reads members in memory; nothing is extracted to disk."""
    lines, problems = [], []
    mpath = f"results/second_benchmark_features_{bench}_manifest.json"
    try:
        with tarfile.open(package, "r:gz") as tf:
            members = tf.getmembers()
            data = {m.name: tf.extractfile(m).read() for m in members if m.isfile()}
    except Exception as e:                                          # damaged or unreadable archive
        return False, [f"archive could not be read: {type(e).__name__}: {e}"]
    lines.append(f"archive reads without errors: {len(members)} members")
    unsafe = [m.name for m in members if m.name.startswith("/") or ".." in m.name.split("/") or not m.isfile()]
    if unsafe:
        problems.append(f"unsafe or non-file members: {unsafe[:5]}")
    if mpath not in data:
        return False, lines + [f"manifest {mpath} missing"]
    man = json.loads(data[mpath])
    files = man["files"]
    missing = [p for p in files if p not in data]
    bad = [p for p in files if p in data and hashlib.sha256(data[p]).hexdigest() != files[p]]
    extra = [p for p in data if p not in files and p != mpath]
    lines.append(f"manifest files {len(files)}: sha256 differs {len(bad)}, missing {len(missing)}, not in manifest {len(extra)}")
    for name, lst in (("sha256 differs", bad), ("missing", missing), ("not in manifest", extra)):
        if lst:
            problems.append(f"{name}: {lst}")
    pre = f"data/processed/sb_{bench}"
    ids = {}
    for k in ("samples", "prm", "lp"):
        b = data.get(f"{pre}_{k}.jsonl", b"")
        ids[k] = [json.loads(l)["id"] for l in b.decode("utf-8").splitlines() if l.strip()]
    hidden = sorted(p[len(pre) + len("_hidden/"):-4] for p in data if p.startswith(f"{pre}_hidden/") and p.endswith(".npz"))
    n = man["n_solutions"]
    same = len({frozenset(v) for v in ids.values()} | {frozenset(hidden)}) == 1
    counts = {**{k: len(v) for k, v in ids.items()}, "hidden": len(hidden)}
    id_hash = hashlib.sha256("\n".join(ids["samples"]).encode()).hexdigest() == man.get("ids_sha256")
    lines.append(f"solutions: manifest n_solutions {n}; {counts}; same ids in every file {same}; ids_sha256 matches {id_hash}")
    if not (same and id_hash and all(c == n for c in counts.values()) and len(set(ids["samples"])) == n):
        problems.append("solution ids or counts do not match the manifest")
    lines.append("extraction environment: " + ", ".join(f"{k} {man[k]}" for k in ("torch", "transformers", "numpy", "cuda")
                                                         if k in man))
    lines += problems
    return not problems, lines


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("package", nargs="?", default=os.path.expanduser("~/Downloads/second_benchmark_features_hard2verify.tar.gz"))
    ap.add_argument("--bench", default="hard2verify")
    ap.add_argument("--expect-n", type=int, default=200)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    ok, lines = check(a.package, a.bench)
    if ok and a.expect_n is not None and f"manifest n_solutions {a.expect_n};" not in " ".join(lines):
        ok, lines = False, lines + [f"expected {a.expect_n} solutions"]
    out = [f"===== Feature package check: {os.path.basename(a.package)} ({os.path.getsize(a.package) / 2**20:.1f} MB)"] + \
          [f"  {x}" for x in lines] + [f"RESULT: {'all files match the manifest' if ok else 'MISMATCH, do not use'}"]
    print("\n".join(out))
    if a.log:
        with open(a.log, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
    raise SystemExit(0 if ok else 1)
