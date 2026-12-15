"""Second benchmark, steps 0 and 1 (no model).

Step 0  per held-out generator family, from the committed generator control (results/probe_generator.csv and
        results/probe_generator_delta.csv; no new compute): solutions, erroneous solutions, and (f') + probe minus (f')
        exact match (layer 19 mean; mean over fold seeds 0-9, seed range, and the number of seeds whose paired bootstrap
        interval is above / below zero). The per-seed interval bounds were not stored, only those counts.
Step 1  MR-GSM8K and Hard2Verify: licence, size, label format, step format and whether our Stage 1 splitter
        (stage1_preprocess.split_steps on the steps joined by newlines, "Step k: " prefixes kept) reproduces the
        benchmark's split, generators, and overlap with our 1,300 ProcessBench problems.
Writes results/second_benchmark_inspect.csv and results/logs/second_benchmark_inspect.txt
"""
import csv, os
from collections import Counter
import second_benchmark_data as d
from stage1_preprocess import split_steps

FAMILIES = ["Llama-3.1", "Meta-Llama-3", "Qwen2", "Qwen2.5", "Qwen2.5-Math"]
INFO = {
    "mr_gsm8k": {"source": "github.com/dvlab-research/MR-GSM8K @ 3f666d60dd5f2fe31d619c528076bac54f4a13b7 (dataset/MR-GSM8K.json, 5.6 MB)",
                 "licence": "MIT", "research_use": "yes (MIT: any use with attribution)",
                 "label_format": "first-error step index (manual), 1-based in the file (converted to 0-based); "
                                 "solution correctness (manual); no per-step labels",
                 "generators": "MetaMath-7B, temperature 1 (paper section 3.1)",
                 "step_format": "list of 'Step k: ...' strings, k from 1 (one line each)"},
    "hard2verify": {"source": "huggingface.co/datasets/Salesforce/Hard2Verify @ 8f1226246127de3775e92006435ec84781183079 (test.jsonl, 1.5 MB, "
                                 "fields XOR-encrypted, key from each row's canary)",
                    "licence": "CC-BY-NC-4.0", "research_use": "yes, non-commercial research only (card: 'for research purposes "
                                                                "only'; 'should not be used to develop competing products')",
                    "label_format": "per-step human labels (1 correct / 0 incorrect) and the first-error index (0-based, -1 none)",
                    "generators": "GPT-5, Gemini 2.5 Pro, Claude Sonnet 4 (from unique_id)",
                    "step_format": "list of 'Step k: ...' strings, k from 0 (a step can span several paragraphs)"},
}


def step0(log, rows):
    g = list(csv.DictReader(open("results/probe_generator.csv", encoding="utf-8")))
    dl = list(csv.DictReader(open("results/probe_generator_delta.csv", encoding="utf-8")))
    mix = [r for r in g if r["method"] == "mix"]
    log("## Step 0: held-out generator families (committed generator control, layer 19 mean, leave-one-family-out)\n")
    log("| held-out family | solutions | erroneous | (f') exact | (f') + probe exact | difference, mean over seeds (range) | "
        "seeds with paired CI > 0 / < 0 |")
    log("|---|---|---|---|---|---|---|")
    from probe_validation import FAMILY_OF
    for fam in FAMILIES:
        n = sum(int(r["value"]) for r in mix if FAMILY_OF[r["setting"]] == fam)
        grp = f"held-out {fam}"
        fpr = next(r for r in g if r["control"] == "generator LOGO" and r["method"] == "(f')" and r["group"] == grp and r["metric"] == "exact")
        pr = next(r for r in g if r["control"] == "generator LOGO" and r["method"] == "(f') + probe" and r["setting"] == "mid_mean"
                  and r["group"] == grp and r["metric"] == "exact")
        dd = next(r for r in dl if r["control"] == "generator LOGO" and r["setting"] == "mid_mean" and r["group"] == grp
                  and r["metric"] == "exact")
        n_err = int(fpr["n"])
        log(f"| {fam} | {n} | {n_err} | {float(fpr['value']):.1f} | {float(pr['value']):.1f} | {float(dd['delta_mean']):+.1f} "
            f"({float(dd['delta_min']):+.1f} to {float(dd['delta_max']):+.1f}) | {dd['seeds_ci_above_0']} / {dd['seeds_ci_below_0']} |")
        for metric, v in (("n_solutions", n), ("n_erroneous", n_err), ("f_prime_exact", fpr["value"]),
                          ("f_prime_probe_exact", pr["value"]), ("delta_mean", dd["delta_mean"]), ("delta_min", dd["delta_min"]),
                          ("delta_max", dd["delta_max"]), ("seeds_ci_above_0", dd["seeds_ci_above_0"]),
                          ("seeds_ci_below_0", dd["seeds_ci_below_0"])):
            rows.append({"step": "0", "benchmark": "processbench", "item": fam, "metric": metric, "value": v})
    log("\nThe committed log stores, per seed, only whether the paired bootstrap interval lies above or below zero; "
        "0 / 0 means every seed's interval contains zero.")


def step1(log, rows):
    ours = d.our_problems()
    log("\n## Step 1: candidate benchmarks\n")
    for b in d.BENCHES:
        recs = d.load_raw(b)
        ov = d.overlap(recs, ours)
        prefixed = [[f"Step {k + (1 if b == 'mr_gsm8k' else 0)}: {s}" for k, s in enumerate(r["steps"])] for r in recs]
        same = sum(split_steps("\n".join(p)) == r["steps"] for p, r in zip(prefixed, recs))
        n_err = sum(r["label"] != -1 for r in recs)
        gens = Counter(r["generator"] for r in recs)
        qt = Counter(r["question_type"] for r in recs)
        n_prob = len({d.norm_text(r["problem"]) for r in recs})
        n_ex = sum(v == "exact" for v in ov.values())
        n_near = sum(v == "near" for v in ov.values())
        n_ex_prob = len({d.norm_text(r["problem"]) for r in recs if ov[r["id"]] == "exact"})
        info = INFO[b]
        log(f"### {b}\n")
        for k in ("source", "licence", "research_use", "label_format", "generators", "step_format"):
            log(f"- {k.replace('_', ' ')}: {info[k]}")
        log(f"- size: {len(recs)} solutions to {n_prob} distinct problems; {n_err} erroneous, {len(recs) - n_err} correct; "
            f"types {dict(qt)}; generators {dict(gens)}")
        log(f"- our splitter reproduces the benchmark's split on {same} of {len(recs)} solutions "
            f"({100 * same / len(recs):.1f}%); the pipeline uses the benchmark's own steps (as for ProcessBench), prefix removed")
        log(f"- overlap with our 1,300 ProcessBench problems: {n_ex} solutions ({n_ex_prob} distinct problems) by exact normalised "
            f"text, {n_near} more near-duplicates (word Jaccard >= {d.NEAR_DUP}); all excluded from the sample")
        log(f"- usable (research use allowed and first-error / per-step labels): YES\n")
        for metric, v in (("licence", info["licence"]), ("n_solutions", len(recs)), ("n_problems", n_prob),
                          ("n_erroneous", n_err), ("splitter_reproduces", same), ("overlap_exact_solutions", n_ex),
                          ("overlap_exact_problems", n_ex_prob), ("overlap_near_solutions", n_near), ("usable", "yes")):
            rows.append({"step": "1", "benchmark": b, "item": "", "metric": metric, "value": v})
        rows += [{"step": "1", "benchmark": b, "item": g, "metric": "n_solutions_by_generator", "value": c} for g, c in gens.items()]


if __name__ == "__main__":
    lines, rows = [], []
    log = lambda x="": (print(x, flush=True), lines.append(x))
    log("===== Second benchmark: steps 0 and 1")
    step0(log, rows)
    step1(log, rows)
    with open("results/second_benchmark_inspect.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "benchmark", "item", "metric", "value"])
        w.writeheader()
        w.writerows(rows)
    os.makedirs("results/logs", exist_ok=True)
    with open("results/logs/second_benchmark_inspect.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
