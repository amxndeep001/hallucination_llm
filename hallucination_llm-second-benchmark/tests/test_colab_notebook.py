"""colab/hard2verify_colab.ipynb: valid notebook JSON, no token or key in it, and every repository file it names exists."""
import json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "colab", "hard2verify_colab.ipynb")

SECRET_PATTERNS = [
    r"gh[pousr]_[A-Za-z0-9]{20,}",                     # GitHub tokens
    r"github_pat_[A-Za-z0-9_]{20,}",
    r"hf_[A-Za-z0-9]{20,}",                            # Hugging Face
    r"sk-[A-Za-z0-9_-]{20,}",                          # OpenAI / Anthropic style keys
    r"AKIA[0-9A-Z]{16}",                               # AWS
    r"AIza[0-9A-Za-z_-]{35}",                          # Google
    r"xox[abprs]-[A-Za-z0-9-]{10,}",                   # Slack
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"https?://[^/\s:@\"']+:[^/\s@\"']+@",             # credentials in a URL
    r"(?i)\b(token|api_?key|secret|password|passwd)\b\s*[:=]\s*[\"'][^\"'{}\s]{8,}[\"']",
    r"(?i)authorization:\s*(basic|bearer)\s+[A-Za-z0-9+/=._-]{12,}",
]
INSTALLED = {"torch", "transformers", "tokenizers", "safetensors", "huggingface_hub", "numpy", "google"}


def notebook():
    with open(NB, encoding="utf-8") as f:
        return json.load(f)


def sources(nb, kind=None):
    return ["".join(c["source"]) for c in nb["cells"] if kind is None or c["cell_type"] == kind]


def tracked():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return set(out.splitlines())
    except (OSError, subprocess.CalledProcessError):
        return None


def test_valid_notebook_json():
    nb = notebook()
    assert nb["nbformat"] == 4 and nb["cells"]
    assert nb["cells"][0]["cell_type"] == "markdown"
    assert all(c["cell_type"] in ("markdown", "code") for c in nb["cells"])
    for c in nb["cells"]:
        assert isinstance(c["source"], list) and all(isinstance(s, str) for s in c["source"])
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None      # committed without outputs
    for i, s in enumerate(sources(nb, "code")):
        compile(s, f"code cell {i}", "exec")                               # plain Python, no shell magics
    first = sources(nb, "code")[0]
    assert "nvidia-smi" in first and "MIN_GB = 15" in first and "raise RuntimeError" in first


def test_no_token_or_key():
    raw = open(NB, encoding="utf-8").read()
    for p in SECRET_PATTERNS:
        m = re.search(p, raw)
        assert m is None, f"secret-like string matching {p!r}: {m.group(0)[:12]}..."
    code = "\n".join(sources(notebook(), "code"))
    assert "getpass.getpass(" in code                                      # tokens only ever typed at runtime


def test_references_only_existing_files():
    nb = notebook()
    text = "\n".join(sources(nb))
    files = tracked()
    exists = (lambda p: p in files) if files is not None else (lambda p: os.path.exists(os.path.join(ROOT, p)))
    top = {p.split("/")[0] for p in files} if files is not None else set(os.listdir(ROOT))
    refs = set(re.findall(r"(?<![\w/.{}-])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.(?:py|txt|md|json|jsonl|csv|ipynb|npz))\b",
                          text))
    repo_refs = {r for r in refs if r.split("/")[0] in top}
    assert "src/second_benchmark_extract.py" in repo_refs and "requirements-colab-second-benchmark.txt" in repo_refs
    missing = sorted(r for r in repo_refs if not exists(r))
    assert not missing, f"notebook names files that are not in the repository: {missing}"
    # modules imported in the notebook: standard library, the pinned packages, Colab, or a module in src/
    for s in sources(nb, "code"):
        mods = re.findall(r"^\s*from (\w+)[\w.]* import", s, re.M)
        for names in re.findall(r"^\s*import ([\w., ]+)$", s, re.M):
            mods += [n.strip().split(" as ")[0].split(".")[0] for n in names.split(",")]
        for mod in mods:
            if mod in sys.stdlib_module_names or mod in INSTALLED:
                continue
            assert exists(f"src/{mod}.py"), f"imports {mod}, which is not in src/"
