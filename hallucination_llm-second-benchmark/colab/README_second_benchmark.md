# Hard2Verify features on Colab (GPU)

This extracts the Hard2Verify features on a Colab GPU. Stage 2 sampling with a 1,024-token cap takes too long on the
Mac's CPU. Every setting is the one used locally: Qwen2.5-Math-1.5B-Instruct at revision aafeb0fc6f and the Skywork PRM
at revision 98d69606, temperature 0.7, top-p 0.95, seed 0, 5 samples, a 1,024-token cap and batch size 2. Only the
device changes:

- Stage 2 uses fp16 on the GPU, as the committed Colab splits did (`stage2_generate.py` picks the GPU itself).
- The forward pass uses fp32 on `--device cuda`. GPU fp32 can differ from CPU fp32 in the last floating-point digits.

Runtime: T4 GPU. Expected time for all 200 solutions: Stage 2 about 1–1.5 h and the forward pass about 10 min (an
estimate, not measured). Both steps are resumable, so after a disconnect re-run the same command. If the session cannot
finish all 200, run `prepare` with `--n-max N` and N ≥ 84 before `samples`. That takes a seed-0 subset balanced between
erroneous and correct solutions, and it keeps all 42 correct ones.

Run these commands in order, one per Colab cell, from the repository root:

```bash
# 0. code and pinned packages
!git clone -b second-benchmark https://github.com/amxndeep001/hallucination_llm.git
%cd hallucination_llm
!pip install -q --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements-colab-second-benchmark.txt
!python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"

# 1. fetch: the Hard2Verify test file at its pinned revision (1.5 MB) -> data/external/hard2verify/test.jsonl
!HF_HUB_DISABLE_XET=1 python src/second_benchmark_extract.py fetch --bench hard2verify

# 2. prepare: all 200 solutions (158 erroneous, 42 correct; no overlap with our 1,300 ProcessBench problems)
!python src/second_benchmark_extract.py prepare --bench hard2verify
#    or, only if time is short:  prepare --bench hard2verify --n-max 120

# 3. samples: Stage 2, 5 samples per problem (optional timing first: add --limit 20, then re-run without it)
!HF_HUB_DISABLE_XET=1 python src/second_benchmark_extract.py samples --bench hard2verify

# 4. forward: PRM step scores, token log-probs, hidden states (layers 19 and 28)
!HF_HUB_DISABLE_XET=1 python src/second_benchmark_extract.py forward --bench hard2verify --device cuda

# 5. package: ONLY the extracted features -> results/second_benchmark_features_hard2verify.tar.gz (about 22 MB)
!python src/second_benchmark_extract.py package --bench hard2verify
from google.colab import files; files.download("results/second_benchmark_features_hard2verify.tar.gz")
```

The package holds the Stage 2 samples with the problem text removed, the PRM step scores, the token log-prob features,
one hidden-state shard per solution and a manifest with a sha256 for each file. It holds no decrypted benchmark text.

Back on the Mac, from the repository root:

```bash
python src/second_benchmark_extract.py prepare --bench hard2verify    # same --n-max as on Colab, if one was used
tar xzf ~/Downloads/second_benchmark_features_hard2verify.tar.gz      # overwrites the local partial sb_hard2verify_* files
python src/second_benchmark_extract.py derive --bench hard2verify     # Stage 3 / 4 / 5 / 7 on CPU
python src/second_benchmark_eval.py --benches mr_gsm8k hard2verify
```
