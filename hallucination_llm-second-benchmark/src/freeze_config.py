"""Write configs/final_system.json: everything needed to reproduce the final system, read from code and result files.

No number is typed here: feature lists, model settings, folds, repeats, seeds and revisions are imported from the
pipeline code; headline numbers are read from results/final_summary.csv; licences and the evidence for the inferred
sampling revision come from the Hugging Face Hub API (metadata only) and from git log; versions and hardware from the
running environment.

Usage:
  python src/freeze_config.py [--out configs/final_system.json]
"""
import argparse, csv, json, os, platform, subprocess, sys
from datetime import date

import final_protocol as fp
import prm_step_scores as ps
import stage2_generate as s2
import stage6_evidence as s6
import step_embed_support as se
import step_features_eval as sfe
import step_localisation_learned as sl
import step_token_logprob as stl
from stage7_evaluate import MODELS, N_BOOT, N_REPEATS, N_SPLITS, SEED

HEADLINE = {"error_score_auroc_pooled": "det.auroc.all_prm.pooled", "step_exact_pooled": "loc.exact.f_prime.pooled",
            "step_within_one_pooled": "loc.within_one.f_prime.pooled",
            "protocol_mean_f1": "protocol.f1.all_prm.f_prime.gsm8k_thr.mean"}


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def lr_settings():
    lr = MODELS["LR"]()
    return {"pipeline": [type(s).__name__ for _, s in lr.steps],
            "logistic_regression": {k: v for k, v in lr.steps[-1][1].get_params().items() if k in ("C", "max_iter", "penalty", "solver")}}


def hub(repo, revision):
    """Licence tag and the commit date of a revision (metadata only, nothing downloaded)."""
    from huggingface_hub import list_repo_commits, model_info
    info = model_info(repo, revision=revision)
    lic = next((t.split(":", 1)[1] for t in (info.tags or []) if t.startswith("license:")), None)
    commits = list_repo_commits(repo)
    c = next(c for c in commits if c.commit_id == revision)
    return {"licence": lic, "revision_commit_date": str(c.created_at.date()),
            "is_current_main": commits[0].commit_id == revision, "main_unchanged_since": str(commits[0].created_at.date())}


def headline():
    by = {r["key"]: r for r in csv.DictReader(open("results/final_summary.csv", encoding="utf-8"))}
    return {name: {"key": k, "value": by[k]["value"], "ci_low": by[k]["ci_low"], "ci_high": by[k]["ci_high"],
                   "interval_type": by[k]["interval_type"], "source_file": by[k]["source_file"]} for name, k in HEADLINE.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="configs/final_system.json")
    a = ap.parse_args()
    import numpy, sklearn, torch, transformers, sentence_transformers
    sample = list(csv.DictReader(open("results/rag_full_sample.csv", encoding="utf-8")))
    per_split = {sp: sum(r["split"] == sp for r in sample) for sp in fp.SPLITS}
    samples_commit = sh("git", "log", "-1", "--format=%h %ad", "--date=short", "--", "data/processed/samples_math.jsonl")

    qwen = s2.MODEL_REVISION
    assert stl.REV == qwen, "the log-prob pass and the sampler should use the same Qwen revision"
    models = [
        {"role": "Stage 2 sampler (5 samples per problem)", "repo": "Qwen/Qwen2.5-Math-1.5B-Instruct", "revision": qwen,
         "status": "inferred", "pinned_in": "src/stage2_generate.py MODEL_REVISION (--revision default)",
         "how_determined": (f"Stage 2 did not pin a revision; the samples were committed {samples_commit} (git log). "
                            "huggingface_hub.list_repo_commits shows this commit has been the Hub main since "
                            "{main_unchanged_since}, so it is the revision that was loaded.")},
        {"role": "token log-prob pass (step_token_logprob.py)", "repo": stl.MODEL, "revision": stl.REV, "status": "pinned",
         "pinned_in": "src/step_token_logprob.py REV"},
        {"role": "NLI for sources A / A2 / B / D (stage6_evidence.py)", "repo": s6.DEFAULT_MODEL, "revision": s6.NLI_REVISION,
         "status": "recorded", "pinned_in": "src/stage6_evidence.py NLI_REVISION (--revision default); requirements-rag.txt"},
        {"role": "embedding step support and Stage 6 retrieval", "repo": se.MODEL, "revision": se.REV, "status": "recorded",
         "pinned_in": "src/step_embed_support.py REV; src/stage6_evidence.py EMBED_REVISION; requirements-rag.txt"},
        {"role": "process reward model (step scores)", "repo": ps.REPO, "revision": ps.REV, "status": "pinned",
         "pinned_in": "src/prm_step_scores.py REV", "licence_name": "Skywork Community License"},
    ]
    assert s6.EMBED_REVISION == se.REV
    for m in models:
        h = hub(m["repo"], m["revision"])
        m["licence"] = m.pop("licence_name", None) or h["licence"]
        m["revision_commit_date"] = h["revision_commit_date"]
        if "how_determined" in m:
            assert h["is_current_main"], "the inferred revision must still be the Hub main"
            m["how_determined"] = m["how_determined"].format(main_unchanged_since=h["main_unchanged_since"])

    cfg = {
        "name": "final-system-v1",
        "created": str(date.today()),
        "built_from_commit": sh("git", "rev-parse", "HEAD"),
        "sample": {"file": "results/rag_full_sample.csv", "n_problems": len(sample), "per_split": per_split,
                   "erroneous_solutions": sum(r["label"] != "-1" for r in sample),
                   "problem_ids_from": "data/processed/s7_<split>.jsonl (Stage 2 sampled problems, seed 0)"},
        "error_score": {"name": "ALL + PRM mean", "features": fp.SCORES["ALL + PRM mean"],
                        "prm_mean": "mean of the per-step Skywork PRM scores (data/processed/prm_skywork_steps.jsonl)",
                        "model": lr_settings(), "cv": {"type": "RepeatedStratifiedKFold over all problems, pooled",
                                                       "n_splits": N_SPLITS, "n_repeats": N_REPEATS, "random_state": SEED},
                        "prediction": "out-of-fold probability averaged over the repeats",
                        "bootstrap": {"resamples": N_BOOT, "seed": SEED}, "code": "src/final_protocol.py, src/stage7_evaluate.py"},
        "step_model": {"name": "(f') (b) + PRM + LP", "features": sfe.VARIANTS["(f') (b) + PRM + LP"],
                       "model": lr_settings(), "training_rows": "steps 0 .. the true first wrong step of each training solution",
                       "decision_rule": "first-error rule: argmax_k h_k * prod_{j<k} (1 - h_j), ties -> earliest step",
                       "cv": {"type": "StratifiedKFold over the erroneous solutions, stratified by split, shuffle",
                              "n_splits": sl.N_FOLDS, "fold_seeds_reported": sfe.SEEDS, "fold_seed_for_protocol": 0},
                       "code": "src/step_localisation_learned.py, src/step_localisation_seeds.py, src/step_features_eval.py"},
        "protocol": {"flag": "solution flagged if error score > threshold",
                     "threshold": "maximises F1 (acc erroneous, acc correct) on the GSM8K rows only, ties -> lowest; applied to every split",
                     "upper_bound": "threshold chosen per split (reported separately)",
                     "metrics": "acc on erroneous = flagged and exact first wrong step; acc on correct = not flagged; F1 = harmonic mean; mean F1 over 4 splits",
                     "code": "src/processbench_protocol.py, src/final_protocol.py"},
        "seeds": {"cv_and_bootstrap": SEED, "step_fold_seeds": sfe.SEEDS, "protocol_step_fold_seed": 0},
        "models": models,
        "headline": headline(),
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
                        "scikit_learn": sklearn.__version__, "numpy": numpy.__version__,
                        "sentence_transformers": sentence_transformers.__version__,
                        "hardware": {"chip": sh("sysctl", "-n", "machdep.cpu.brand_string"), "device": "cpu",
                                     "cores": os.cpu_count(), "memory_gb": int(sh("sysctl", "-n", "hw.memsize")) // 2**30,
                                     "os": platform.platform()}},
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"-> {a.out}")
