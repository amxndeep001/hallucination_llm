"""Quantified error analysis of first-wrong-step localisation (existing outputs only; nothing is refitted except the
committed held-out localiser, recomputed exactly as step_localisation_learned.cv_predict, seed 0).

Erroneous sampled solutions only (777). Predictions: variant (b), first-error rule, held out.
The ground truth is used only to choose WHICH step is described (the true first wrong step) and to score; the step
descriptors below (step_signals, label_numbers, key-number shares) are functions of the step and samples only.

1. Visibility of the TRUE first wrong step:
     (a) no key number       Stage 3 sees no number to check (n_key == 0)
     (b) no SymPy check      no equation of the step was checked by SymPy (pass or fail); skipped equations do not count
     (c) neither             invisible to both signals
     (d) at least one        visible to Stage 3 or SymPy
2. Exact-match rate of the localiser for solutions whose true first wrong step is in (c) vs (d).
3. Predicted steps whose key numbers rest on a LaTeX label or equation number: \\tag{N}, \\label{..N..},
   \\eqref / \\ref{..N..}, or a reference like "equation (N)" / "eq. (N)" / "(N)" after the word equation(s). A key number
   rests on a label if it disappears when those spans are removed from the step (Stage 3 key_numbers recomputed on
   the cleaned step). Count, share and the exact-match rate of those solutions.
4. False-alarm pattern: clear misses (|predicted - true| >= 2) with the predicted step BEFORE the true first wrong
   step (so by the ProcessBench label it is a correct step). For each key number of the predicted step found in 0/5
   samples: correct by SymPy (an equation whose result is that number passed), incorrect by SymPy (it failed), or not
   checked (no SymPy-checked equation gives that number).

Usage:
  python src/error_analysis.py [--out results/error_analysis.csv] [--cases results/error_analysis_cases.csv]
        [--log results/logs/error_analysis.txt]
"""
import argparse, csv, json, os, re, warnings
from collections import Counter
from stage3_align import _clean, equation_result, extract_numbers, key_numbers
from stage4_precision import wilson
import step_localisation_learned as sl

P = "data/processed"
SPLITS = sl.SPLITS
VARIANT = "(b) position + Stage 3 + SymPy + type"
_LABEL = re.compile(r"\\tag\*?\s*\{[^{}]*\}|\\label\s*\{[^{}]*\}|\\(?:eq)?ref\s*\{[^{}]*\}"
                    r"|(?i:\b(?:equations?|eqs?\.?)\s*)\(\s*\d+[a-z]?\s*\)(?:\s*(?:and|,|&)\s*\(\s*\d+[a-z]?\s*\))*")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def step_signals(s3_step, s4_step):
    """(has key number, has a SymPy-checked equation) of one step. No label involved."""
    return s3_step["n_key"] > 0, any(e["status"] in ("pass", "fail") for e in s4_step["equations"])


def strip_labels(text):
    return _LABEL.sub(" ", text)


def label_numbers(pb_step, problem):
    """Key numbers of the step that exist only because of a LaTeX label / equation number."""
    probnums = extract_numbers(problem)
    keys, _, _ = key_numbers(pb_step, probnums)
    clean = {"text": strip_labels(pb_step["text"]), "equations": [strip_labels(e) for e in pb_step.get("equations") or []]}
    kept, _, _ = key_numbers(clean, probnums)
    kept_labels = {k for k, _ in kept}
    return [k for k, _ in keys if k not in kept_labels]


def zero_support_numbers(pb_step, problem, samples):
    probnums = extract_numbers(problem)
    keys, _, _ = key_numbers(pb_step, probnums)
    sn = [extract_numbers(s["text"]) for s in samples]
    return [(lab, cand) for lab, cand in keys if not any(cand & x for x in sn)]


def sympy_verdict(cand, s4_step):
    """correct / incorrect by SymPy if a checked equation has this number as its result, else not checked."""
    statuses = []
    for e in s4_step["equations"]:
        if e["status"] not in ("pass", "fail"):
            continue
        r = equation_result(e["equation"])
        if r and r[1] & cand:
            statuses.append(e["status"])
    if not statuses:
        return "not checked"
    return "incorrect (SymPy)" if "fail" in statuses else "correct (SymPy)"


def pct(k, n):
    return 100 * k / n if n else float("nan")


def ci(k, n):
    lo, hi = wilson(k, n) if n else (float("nan"), float("nan"))
    return 100 * lo, 100 * hi


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/error_analysis.csv")
    ap.add_argument("--cases", default="results/error_analysis_cases.csv")
    ap.add_argument("--log", default="results/logs/error_analysis.txt")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    sols, _ = sl.load()
    pred = sl.cv_predict(sols, sl.VARIANTS[VARIANT])
    pb, s4, samples = {}, {}, {}
    for sp in SPLITS:
        pb.update({r["id"]: r for r in read_jsonl(f"{P}/pb_{sp}.jsonl")})
        s4.update({r["id"]: r for r in read_jsonl(f"{P}/s4_{sp}.jsonl")})
        samples.update({r["id"]: r for r in read_jsonl(f"{P}/samples_{sp}.jsonl")})

    cases = []
    for s in sols:
        sid, t, k = s["id"], s["label"], pred[s["id"]]["first"]
        has_key, has_sym = step_signals(s["s3_steps"][t], s4[sid]["sympy"]["steps"][t])
        lab_nums = label_numbers(pb[sid]["steps"][k], pb[sid]["problem"])
        zero = zero_support_numbers(pb[sid]["steps"][k], pb[sid]["problem"], samples[sid]["samples"])
        verdicts = [sympy_verdict(c, s4[sid]["sympy"]["steps"][k]) for _, c in zero]
        d = k - t
        cases.append({"id": sid, "split": s["split"], "n_steps": len(s["rows"]), "true_step": t, "predicted_step": k,
                      "outcome": "exact" if d == 0 else "within one" if abs(d) == 1 else "clear miss (before)" if d < 0
                      else "clear miss (after)",
                      "true_has_key_number": has_key, "true_has_sympy_check": has_sym,
                      "visibility": "visible" if (has_key or has_sym) else "invisible",
                      "pred_label_numbers": " ".join(lab_nums),
                      "pred_zero_support_numbers": " ".join(l for l, _ in zero),
                      "pred_zero_support_sympy": "; ".join(verdicts)})

    lines, rows = [], []
    log = lambda s="": (print(s), lines.append(s))
    groups = [(sp, [c for c in cases if c["split"] == sp]) for sp in SPLITS] + [("pooled", cases)]
    log(f"===== Error analysis of first-wrong-step localisation: {len(cases)} erroneous sampled solutions; "
        f"localiser = {VARIANT}, first-error rule, held-out (5-fold, seed 0)")
    log("The ground truth only selects the step described and scores the prediction; no descriptor uses it.")

    log("\n## 1. Visibility of the TRUE first wrong step (% of erroneous solutions)\n")
    log("| group | n | (a) no key number | (b) no SymPy check | (c) neither (invisible) | (d) at least one signal |")
    log("|---|---|---|---|---|---|")
    for g, cs in groups:
        n = len(cs)
        va = sum(not c["true_has_key_number"] for c in cs)
        vb = sum(not c["true_has_sympy_check"] for c in cs)
        vc = sum(c["visibility"] == "invisible" for c in cs)
        log(f"| {g} | {n} | {pct(va, n):.1f} | {pct(vb, n):.1f} | {pct(vc, n):.1f} | {pct(n - vc, n):.1f} |")
        for m, v in (("a_no_key_number", va), ("b_no_sympy_check", vb), ("c_invisible", vc), ("d_visible", n - vc)):
            rows.append({"section": "1 visibility of true first wrong step", "group": g, "metric": m, "count": v, "n": n,
                         "pct": round(pct(v, n), 1)})

    log("\n## 2. Exact match of the localiser by visibility of the true first wrong step\n")
    log("| group | invisible: exact / n | invisible exact % [95% CI] | visible: exact / n | visible exact % [95% CI] "
        "| misses with an invisible true step |")
    log("|---|---|---|---|---|---|")
    for g, cs in groups:
        inv = [c for c in cs if c["visibility"] == "invisible"]
        vis = [c for c in cs if c["visibility"] == "visible"]
        ei, ev = sum(c["outcome"] == "exact" for c in inv), sum(c["outcome"] == "exact" for c in vis)
        miss = [c for c in cs if c["outcome"] != "exact"]
        mi = sum(c["visibility"] == "invisible" for c in miss)
        li, hi_ = ci(ei, len(inv))
        lv, hv = ci(ev, len(vis))
        log(f"| {g} | {ei} / {len(inv)} | {pct(ei, len(inv)):.1f} [{li:.1f}, {hi_:.1f}] | {ev} / {len(vis)} | "
            f"{pct(ev, len(vis)):.1f} [{lv:.1f}, {hv:.1f}] | {mi} of {len(miss)} ({pct(mi, len(miss)):.1f}%) |")
        rows += [{"section": "2 exact match by visibility", "group": g, "metric": "exact_invisible", "count": ei,
                  "n": len(inv), "pct": round(pct(ei, len(inv)), 1)},
                 {"section": "2 exact match by visibility", "group": g, "metric": "exact_visible", "count": ev,
                  "n": len(vis), "pct": round(pct(ev, len(vis)), 1)},
                 {"section": "2 exact match by visibility", "group": g, "metric": "misses_with_invisible_true_step",
                  "count": mi, "n": len(miss), "pct": round(pct(mi, len(miss)), 1)}]

    log("\n## 3. Predicted steps whose key numbers rest on a LaTeX label / equation number (\\tag, \\label, \\ref, "
        "'equation (N)')\n")
    log("| group | n | predicted steps with a label-derived key number | share % | exact match of those |")
    log("|---|---|---|---|---|")
    for g, cs in groups:
        lab = [c for c in cs if c["pred_label_numbers"]]
        el = sum(c["outcome"] == "exact" for c in lab)
        log(f"| {g} | {len(cs)} | {len(lab)} | {pct(len(lab), len(cs)):.1f} | {el} / {len(lab)}"
            + (f" ({pct(el, len(lab)):.1f}%)" if lab else "") + " |")
        rows += [{"section": "3 label-derived key numbers in predicted step", "group": g, "metric": "count",
                  "count": len(lab), "n": len(cs), "pct": round(pct(len(lab), len(cs)), 1)},
                 {"section": "3 label-derived key numbers in predicted step", "group": g, "metric": "exact_of_those",
                  "count": el, "n": len(lab), "pct": round(pct(el, len(lab)), 1) if lab else ""}]
    ex = [c for c in cases if c["pred_label_numbers"]]
    log("cases: " + ", ".join(f"{c['id']} (numbers {c['pred_label_numbers']}; {c['outcome']})" for c in ex))

    log("\n## 4. False alarms: clear misses with the predicted step BEFORE the true first wrong step\n")
    before = [c for c in cases if c["outcome"] == "clear miss (before)"]
    after = [c for c in cases if c["outcome"] == "clear miss (after)"]
    log(f"clear misses: {len(before) + len(after)} ({len(before)} before the true step, {len(after)} after)")
    with_zero = [c for c in before if c["pred_zero_support_numbers"]]
    log(f"of the {len(before)} 'before' misses, {len(with_zero)} ({pct(len(with_zero), len(before)):.1f}%) have a key "
        f"number in 0/5 samples in the predicted step")
    v = Counter()
    for c in with_zero:
        vs = c["pred_zero_support_sympy"].split("; ")
        v["incorrect (SymPy)" if "incorrect (SymPy)" in vs else "correct (SymPy)" if "correct (SymPy)" in vs
          else "not checked"] += 1
    log("| per solution (its 0/5 key numbers) | count | % of those with a 0/5 number |")
    log("|---|---|---|")
    for key in ("correct (SymPy)", "incorrect (SymPy)", "not checked"):
        log(f"| {key} | {v[key]} | {pct(v[key], len(with_zero)):.1f} |")
        rows.append({"section": "4 false alarms before the true step", "group": "pooled", "metric": key,
                     "count": v[key], "n": len(with_zero), "pct": round(pct(v[key], len(with_zero)), 1)})
    rows += [{"section": "4 false alarms before the true step", "group": "pooled", "metric": m, "count": k, "n": len(cases),
              "pct": round(pct(k, len(cases)), 1)}
             for m, k in (("clear_miss_before", len(before)), ("clear_miss_after", len(after)),
                          ("before_with_zero_support_number", len(with_zero)))]
    per = Counter(c["split"] for c in before)
    log("'before' misses per split: " + ", ".join(f"{sp} {per[sp]}" for sp in SPLITS))

    log("\n## 4b. What the predicted step looks like in clear misses (lowest Stage 3 support of its key numbers)\n")
    sid_sol = {s["id"]: s for s in sols}

    def min_share(c):
        st = sid_sol[c["id"]]["s3_steps"][c["predicted_step"]]
        return None if st["support_min"] is None else round(5 * st["support_min"])

    log("| clear miss | n | no key number | lowest support 0/5 | 1-2/5 | 3-5/5 | predicted step has a SymPy failure |")
    log("|---|---|---|---|---|---|---|")
    for name, cs in (("before the true step", before), ("after the true step", after)):
        ms = [min_share(c) for c in cs]
        fails = sum(s4[c["id"]]["sympy"]["steps"][c["predicted_step"]]["sympy_status"] == "fail" for c in cs)
        cnt = {"none": sum(m is None for m in ms), "0": sum(m == 0 for m in ms),
               "1-2": sum(m is not None and 1 <= m <= 2 for m in ms), "3-5": sum(m is not None and m >= 3 for m in ms)}
        log(f"| {name} | {len(cs)} | " + " | ".join(f"{cnt[k]} ({pct(cnt[k], len(cs)):.0f}%)" for k in ("none", "0", "1-2", "3-5"))
            + f" | {fails} ({pct(fails, len(cs)):.0f}%) |")
        for k, val in cnt.items():
            rows.append({"section": "4b predicted step in clear misses", "group": name, "metric": f"lowest_support_{k}",
                         "count": val, "n": len(cs), "pct": round(pct(val, len(cs)), 1)})
        rows.append({"section": "4b predicted step in clear misses", "group": name, "metric": "sympy_fail",
                     "count": fails, "n": len(cs), "pct": round(pct(fails, len(cs)), 1)})
    inv_after = sum(c["visibility"] == "invisible" for c in after)
    log(f"'after' misses whose true first wrong step is invisible to both signals: {inv_after} of {len(after)} "
        f"({pct(inv_after, len(after)):.1f}%)")
    rows.append({"section": "4b predicted step in clear misses", "group": "after the true step",
                 "metric": "true_step_invisible", "count": inv_after, "n": len(after), "pct": round(pct(inv_after, len(after)), 1)})

    n_steps_all = sum(len(s["rows"]) for s in sols)
    n_lab_all = sum(bool(label_numbers(pb[s["id"]]["steps"][k], pb[s["id"]]["problem"]))
                    for s in sols for k in range(len(s["rows"])))
    log(f"\ncontext for 3: over all {n_steps_all} steps of the 777 solutions, {n_lab_all} steps have a label-derived key number")
    rows.append({"section": "3 label-derived key numbers in predicted step", "group": "all steps", "metric": "steps_with_label_number",
                 "count": n_lab_all, "n": n_steps_all, "pct": round(pct(n_lab_all, n_steps_all), 2)})

    log("\n## Outcomes\n")
    oc = Counter(c["outcome"] for c in cases)
    for o in ("exact", "within one", "clear miss (before)", "clear miss (after)"):
        log(f"  {o}: {oc[o]} ({pct(oc[o], len(cases)):.1f}%)")
        rows.append({"section": "outcomes", "group": "pooled", "metric": o, "count": oc[o], "n": len(cases),
                     "pct": round(pct(oc[o], len(cases)), 1)})

    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    for path, rs in ((a.out, rows), (a.cases, cases)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        log(f"-> {path}")
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
