"""Is the hidden-state probe's gain a real reading of the reasoning or a shortcut? Controls fixed before any result.

PRE-REGISTERED READING (verbatim): the gain is "not a shortcut" if (f') + probe still improves exact match by at least +4
points pooled over (f'), with the paired interval above zero on at least 8 of 10 seeds, under leave-one-generator-out AND
the lexical control reaches less than half of the hidden-state gain.

Shared core (identical maths to src/probe_eval.py, vectorised; reproduction of its committed numbers is checked):
  probe pipelines   hidden: StandardScaler -> PCA(64, random_state 0) -> LogisticRegression(C=0.1)
                    lexical: TfidfVectorizer(word 1-2 grams) -> TruncatedSVD(64, random_state 0) -> StandardScaler ->
                             LogisticRegression(C=0.1); the whole pipeline is fitted on training steps only
  stacking          per outer fold: probe fitted on the outer training rows scores the test fold; inner StratifiedKFold(5,
                    shuffle, random_state = seed) over the outer training solutions gives their out-of-fold scores; (f') +
                    probe (StandardScaler + LogisticRegression(C=1)) is fitted on the outer training rows; first-error rule
  outer folds       StratifiedKFold(5, shuffle, fold seeds 0-9) by solution, stratified by split (the committed folds), or
                    leave-one-generator-family-out
Controls (subcommands; each writes results/probe_<control>.csv, _delta.csv and results/logs/probe_<control>.txt):
  lexical    the step's own text instead of hidden states
  generator  (a) generator mix and error rate; (b) leave-one-generator-family-out: 5 folds, each holding out one whole
             family (Llama-3.1, Meta-Llama-3, Qwen2, Qwen2.5, Qwen2.5-Math), fold seeds 0-9 drive the inner folds;
             (c) generator identity (one-hot of the 12 generators) + position (rel_pos, n_steps) only, committed folds
  random     hidden states of a randomly initialised Qwen2.5-Math-1.5B-Instruct-shaped model (step_hidden_states_random.py)
  nested     nested selection over the four probe settings (inner 5-fold on the outer training solutions picks the setting
             by (f') + probe exact match, itself stacked without leakage); nested-selected vs the best fixed setting
  protocol   ProcessBench protocol with the ALL + PRM error score and (f') + probe (each setting, fold seed 0)
  summary    results/final_summary_probe.csv, every value read from the CSVs above and results/probe*.csv

Usage:
  python src/probe_validation.py {lexical,generator,random,nested,protocol,summary}
"""
import argparse, csv, json, os, sys, warnings
from collections import Counter
import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from error_analysis import step_signals
from prm_feature_eval import prm_step_features
from step_features_eval import EMB, LP, VARIANTS
import step_localisation_learned as sl

P = "data/processed"
SPLITS = ["gsm8k", "math", "olympiadbench", "omnimath"]
SEEDS = list(range(10))
SETTINGS = ["mid_last", "mid_mean", "fin_last", "fin_mean"]
SETTING_NAMES = {"mid_last": "layer 19, last token", "mid_mean": "layer 19, mean", "fin_last": "layer 28, last token",
                 "fin_mean": "layer 28, mean", "lexical": "TF-IDF 1-2 grams + SVD 64"}
BEST = "mid_mean"
FP = VARIANTS["(f') (b) + PRM + LP"]
FAMILIES = {"Llama-3.1": ["Llama-3.1-8B-Instruct", "Llama-3.1-70B-Instruct"],
            "Meta-Llama-3": ["Meta-Llama-3-8B-Instruct", "Meta-Llama-3-70B-Instruct"],
            "Qwen2": ["Qwen2-1.5B-Instruct", "Qwen2-7B-Instruct", "Qwen2-72B-Instruct"],
            "Qwen2.5": ["Qwen2.5-1.5B-Instruct", "Qwen2.5-7B-Instruct", "Qwen2.5-72B-Instruct"],
            "Qwen2.5-Math": ["Qwen2.5-Math-7B-Instruct", "Qwen2.5-Math-72B-Instruct"]}
FAMILY_OF = {g: f for f, gs in FAMILIES.items() for g in gs}
GENERATORS = [g for gs in FAMILIES.values() for g in gs]
RESULT_COLS = ["control", "method", "setting", "group", "metric", "value", "low", "high", "interval_type", "n"]
DELTA_COLS = ["control", "method", "vs", "setting", "group", "metric", "delta_mean", "delta_min", "delta_max",
              "seeds_ci_above_0", "seeds_ci_below_0", "ci_low", "ci_high"]


# ------------------------------------------------------------------ data
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f) if r}


def load_data():
    """Erroneous solutions with (f') feature matrices, step texts, generator, visibility of the true step."""
    prm = {i: r["step_scores"] for i, r in read_jsonl(f"{P}/prm_skywork_steps.jsonl").items()}
    lp = read_jsonl(f"{P}/step_token_logprob.jsonl")
    emb = read_jsonl(f"{P}/step_embed_support.jsonl")
    raw, pb, s4 = {}, {}, {}
    for sp in SPLITS:
        raw.update(read_jsonl(f"data/raw/processbench_{sp}.jsonl"))
        pb.update(read_jsonl(f"{P}/pb_{sp}.jsonl"))
        s4.update(read_jsonl(f"{P}/s4_{sp}.jsonl"))
    sols, _ = sl.load()
    out = []
    for s in sols:
        pf = prm_step_features(prm[s["id"]])
        rows = [{**r, **pf[j], **{k: lp[s["id"]][k][j] for k in LP}, **{k: emb[s["id"]][k][j] for k in EMB}}
                for j, r in enumerate(s["rows"])]
        out.append({"id": s["id"], "split": s["split"], "label": s["label"], "n": len(rows),
                    "F": np.array([[r[f] for f in FP] for r in rows]),
                    "pos": np.array([[r["rel_pos"], r["n_steps"]] for r in rows]),
                    "texts": [st["text"] for st in pb[s["id"]]["steps"]],
                    "generator": raw[s["id"]]["generator"],
                    "visible": any(step_signals(s["s3_steps"][s["label"]], s4[s["id"]]["sympy"]["steps"][s["label"]]))})
    return out


def load_hidden(path, setting):
    with np.load(path) as zf:
        ids, step, M = zf["ids"], zf["step"], zf[setting]
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    ends = np.r_[starts[1:], len(ids)]
    out = {}
    for a, b in zip(starts, ends):
        assert (step[a:b] == np.arange(b - a)).all()
        out[str(ids[a])] = M[a:b]
    return out


# ------------------------------------------------------------------ probe sources
class HiddenProbe:
    def __init__(self, H):
        self.H = H

    def fit(self, sols, idx, audit=None):
        if audit:
            audit(set(idx))
        X = np.concatenate([self.H[sols[i]["id"]][:sols[i]["label"] + 1] for i in idx]).astype(np.float32)
        y = np.concatenate([np.eye(1, sols[i]["label"] + 1, sols[i]["label"])[0] for i in idx]).astype(int)
        clf = make_pipeline(StandardScaler(), PCA(n_components=min(64, X.shape[1]), random_state=0),
                            LogisticRegression(C=0.1, max_iter=5000)).fit(X, y)
        return lambda sol: clf.decision_function(np.asarray(self.H[sol["id"]], dtype=np.float32))


class LexicalProbe:
    """TF-IDF and SVD are part of the pipeline, so they are fitted on the training steps only."""

    def fit(self, sols, idx, audit=None):
        if audit:
            audit(set(idx))
        X = [t for i in idx for t in sols[i]["texts"][:sols[i]["label"] + 1]]
        y = np.concatenate([np.eye(1, sols[i]["label"] + 1, sols[i]["label"])[0] for i in idx]).astype(int)
        clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), TruncatedSVD(n_components=64, random_state=0),
                            StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(X, y)
        self.clf = clf                                          # kept for the tests (vocabulary = training steps only)
        return lambda sol: clf.decision_function(sol["texts"])


# ------------------------------------------------------------------ step model
def first_error(h):
    return int(np.argmax(sl.first_error_probs(h)))


def fit_step_lr(sols, idx, mats, audit=None):
    """mats(sol) -> (n_steps, d) feature matrix. StandardScaler + LogisticRegression(C=1), rows 0 .. label."""
    if audit:
        audit(set(idx))
    X = np.concatenate([mats(sols[i])[:sols[i]["label"] + 1] for i in idx])
    y = np.concatenate([np.eye(1, sols[i]["label"] + 1, sols[i]["label"])[0] for i in idx]).astype(int)
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X, y)


def predict_steps(clf, sols, idx, mats):
    X = [mats(sols[i]) for i in idx]
    h = clf.predict_proba(np.concatenate(X))[:, 1]
    assert np.isfinite(h).all()
    out, a = {}, 0
    for i, x in zip(idx, X):
        out[sols[i]["id"]] = first_error(h[a:a + len(x)])
        a += len(x)
    return out


def stacked_fold(sols, tr, te, seed, probe, audit=None):
    """Probe alone and (f') + probe for the test solutions of one outer fold (probe_eval.run_seed, vectorised)."""
    tr, te = np.asarray(tr), np.asarray(te)
    full = probe.fit(sols, tr, audit)
    z_te = {sols[i]["id"]: full(sols[i]) for i in te}
    alone = {k: first_error(1 / (1 + np.exp(-v))) for k, v in z_te.items()}
    z_tr = {}
    strata = [sols[i]["split"] for i in tr]
    for itr, ite in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(tr)), strata):
        f = probe.fit(sols, tr[itr], audit)
        for i in tr[ite]:
            z_tr[sols[i]["id"]] = f(sols[i])
    z = {**z_tr, **z_te}
    mats = lambda s: np.column_stack([s["F"], z[s["id"]].astype(np.float64)])
    clf = fit_step_lr(sols, tr, mats, audit)
    return alone, predict_steps(clf, sols, te, mats)


def outer_folds(sols, seed):
    strata = np.array([s["split"] for s in sols])
    return list(StratifiedKFold(n_splits=sl.N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(sols)), strata))


def family_folds(sols):
    """Leave one generator family out: held-out generators never appear in training."""
    fam = np.array([FAMILY_OF[s["generator"]] for s in sols])
    folds = []
    for f in FAMILIES:
        te, tr = np.flatnonzero(fam == f), np.flatnonzero(fam != f)
        assert not {sols[i]["generator"] for i in te} & {sols[i]["generator"] for i in tr}
        folds.append((f, tr, te))
    return folds


def run_probe(sols, probe, seed, folds=None, audit=None):
    alone, stacked = {}, {}
    for tr, te in (folds if folds is not None else outer_folds(sols, seed)):
        hook = (lambda used, te=frozenset(te): audit(te, used)) if audit else None
        a_, s_ = stacked_fold(sols, tr, te, seed, probe, hook)
        alone.update(a_)
        stacked.update(s_)
    return alone, stacked


def run_fixed(sols, mats, folds):
    pred = {}
    for tr, te in folds:
        pred.update(predict_steps(fit_step_lr(sols, tr, mats), sols, te, mats))
    return pred


# ------------------------------------------------------------------ reporting
def hits(ss, pred):
    lab = np.array([s["label"] for s in ss])
    q = np.array([pred[s["id"]] for s in ss])
    return (q == lab).astype(float), (np.abs(q - lab) <= 1).astype(float)


def groups_of(sols, extra=()):
    g = [(sp, [s for s in sols if s["split"] == sp]) for sp in SPLITS] + [("pooled", sols)]
    g += [("invisible", [s for s in sols if not s["visible"]]), ("visible", [s for s in sols if s["visible"]])]
    return g + list(extra)


def summarise(control, method, setting, by_seed, groups, log, label=None):
    rows, cells = [], []
    for g, ss in groups:
        ex = np.array([100 * hits(ss, by_seed[sd])[0].mean() for sd in by_seed])
        wi = np.array([100 * hits(ss, by_seed[sd])[1].mean() for sd in by_seed])
        cells.append(f"{ex.mean():.1f} / {wi.mean():.1f}")
        for m, v in (("exact", ex), ("within_one", wi)):
            rows.append({"control": control, "method": method, "setting": setting, "group": g, "metric": m,
                         "value": round(v.mean(), 1), "low": round(v.min(), 1) if len(v) > 1 else "",
                         "high": round(v.max(), 1) if len(v) > 1 else "", "interval_type": "seed range" if len(v) > 1 else "",
                         "n": len(ss)})
    log(f"| {label or method} | " + " | ".join(cells) + " |")
    return rows


def paired(control, method, vs, setting, a_by_seed, b_by_seed, groups, log, label=None):
    rows, cells = [], []
    for g, ss in groups:
        n = len(ss)
        rng = np.random.default_rng(0)
        boots = [rng.integers(0, n, n) for _ in range(2000)]
        d, up, dn = [], 0, 0
        for sd in a_by_seed:
            ha, hb = hits(ss, a_by_seed[sd])[0], hits(ss, b_by_seed[sd])[0]
            bd = [ha[i].mean() - hb[i].mean() for i in boots]
            d.append(100 * (ha.mean() - hb.mean()))
            up += np.percentile(bd, 2.5) > 0
            dn += np.percentile(bd, 97.5) < 0
        d = np.array(d)
        cells.append(f"{d.mean():+.1f} ({up}" + (f", -{dn}" if dn else "") + ")")
        rows.append({"control": control, "method": method, "vs": vs, "setting": setting, "group": g, "metric": "exact",
                     "delta_mean": round(d.mean(), 1), "delta_min": round(d.min(), 1), "delta_max": round(d.max(), 1),
                     "seeds_ci_above_0": int(up), "seeds_ci_below_0": int(dn), "ci_low": "", "ci_high": ""})
    log(f"| {label or method} | " + " | ".join(cells) + " |")
    return rows


def write(control, rows, deltas, lines):
    os.makedirs("results/logs", exist_ok=True)
    for path, rs, cols in ((f"results/probe_{control}.csv", rows, RESULT_COLS), (f"results/probe_{control}_delta.csv", deltas, DELTA_COLS)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rs)
        lines.append(f"-> {path}")
    with open(f"results/logs/probe_{control}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(lines[-1])


def logger():
    lines = []
    return lines, (lambda x="": (print(x, flush=True), lines.append(x)))


def header(log, title):
    log(f"===== {title}")
    log("PRE-REGISTERED READING: the gain is \"not a shortcut\" if (f') + probe still improves exact match by at least +4 "
        "points pooled over (f'), with the paired interval above zero on at least 8 of 10 seeds, under leave-one-generator-out "
        "AND the lexical control reaches less than half of the hidden-state gain.")


def committed_probe_check(sols, fixed, best_stacked):
    ref = {(r["method"], r["setting"], r["group"], r["metric"]): r for r in csv.DictReader(open("results/probe.csv", encoding="utf-8"))
           if r["section"] == "localisation"}
    v_f = np.mean([100 * hits(sols, fixed[sd])[0].mean() for sd in SEEDS])
    v_p = np.mean([100 * hits(sols, best_stacked[sd])[0].mean() for sd in SEEDS])
    assert round(v_f, 1) == float(ref[("(f')", "", "pooled", "exact")]["mean"]), v_f
    assert round(v_p, 1) == float(ref[("(f') + probe", BEST, "pooled", "exact")]["mean"]), v_p
    return v_f, v_p


# ------------------------------------------------------------------ controls
def control_lexical():
    sols = load_data()
    lines, log = logger()
    header(log, "Lexical control: the step's own words instead of hidden states (TF-IDF 1-2 grams, SVD 64, fitted on training steps only)")
    fmat = lambda s: s["F"]
    fixed = {sd: run_fixed(sols, fmat, outer_folds(sols, sd)) for sd in SEEDS}
    H = load_hidden(f"{P}/step_hidden_states.npz", BEST)
    hid = {sd: run_probe(sols, HiddenProbe(H), sd)[1] for sd in SEEDS}
    v_f, v_p = committed_probe_check(sols, fixed, hid)
    log(f"reproduced: (f') {v_f:.1f}, (f') + probe [{SETTING_NAMES[BEST]}] {v_p:.1f} (results/probe.csv)")
    lex_alone, lex_stacked = {}, {}
    for sd in SEEDS:
        lex_alone[sd], lex_stacked[sd] = run_probe(sols, LexicalProbe(), sd)
    groups = groups_of(sols)
    log("\n## Exact / within one %, mean over fold seeds 0-9\n")
    log("| system | " + " | ".join(g for g, _ in groups) + " |")
    log("|---|" + "---|" * len(groups))
    rows = summarise("lexical", "(f')", "", fixed, groups, log)
    rows += summarise("lexical", "(f') + probe", BEST, hid, groups, log, f"(f') + probe [{SETTING_NAMES[BEST]}]")
    rows += summarise("lexical", "lexical alone", "lexical", lex_alone, groups, log)
    rows += summarise("lexical", "(f') + lexical", "lexical", lex_stacked, groups, log)
    log("\n## Paired difference in exact match vs (f'), points: mean over seeds (seeds with CI > 0, CI < 0)\n")
    log("| system | " + " | ".join(g for g, _ in groups) + " |")
    log("|---|" + "---|" * len(groups))
    deltas = paired("lexical", "(f') + probe", "(f')", BEST, hid, fixed, groups, log, f"(f') + probe [{SETTING_NAMES[BEST]}]")
    deltas += paired("lexical", "(f') + lexical", "(f')", "lexical", lex_stacked, fixed, groups, log)
    deltas += paired("lexical", "(f') + lexical", "(f') + probe", "lexical", lex_stacked, hid, groups, log, "(f') + lexical vs (f') + probe")
    g_h = next(d["delta_mean"] for d in deltas if d["method"] == "(f') + probe" and d["group"] == "pooled")
    g_l = next(d["delta_mean"] for d in deltas if d["method"] == "(f') + lexical" and d["vs"] == "(f')" and d["group"] == "pooled")
    share = g_l / g_h if g_h else float("nan")
    log(f"\nlexical gain {g_l:+.1f} vs hidden-state gain {g_h:+.1f} pooled = {100 * share:.0f}% of it -> "
        f"{'less than half' if share < 0.5 else 'NOT less than half'} (pre-registered condition 2)")
    deltas.append({"control": "lexical", "method": "lexical gain as share of hidden-state gain", "vs": "(f')", "setting": "lexical",
                   "group": "pooled", "metric": "exact", "delta_mean": round(share, 3), "delta_min": "", "delta_max": "",
                   "seeds_ci_above_0": "", "seeds_ci_below_0": "", "ci_low": "", "ci_high": "less than half" if share < 0.5 else "not less than half"})
    write("lexical", rows, deltas, lines)


def control_generator():
    sols = load_data()
    lines, log = logger()
    header(log, "Generator control (field 'generator' is present in ProcessBench)")
    raw = {}
    for sp in SPLITS:
        raw.update(read_jsonl(f"data/raw/processbench_{sp}.jsonl"))
    allids = [r["id"] for sp in SPLITS for r in map(json.loads, open(f"{P}/s7_{sp}.jsonl", encoding="utf-8"))]
    log("\n## (a) Generator mix per split (all 1,300 sampled problems) and error rate per generator\n")
    log("| generator | family | " + " | ".join(SPLITS) + " | all | erroneous | error rate |")
    log("|---|---|" + "---|" * (len(SPLITS) + 3))
    rows = []
    for g in GENERATORS:
        per = [sum(raw[i]["generator"] == g and i.startswith(sp + "-") for i in allids) for sp in SPLITS]
        n = sum(per)
        e = sum(raw[i]["generator"] == g and raw[i]["label"] != -1 for i in allids)
        log(f"| {g} | {FAMILY_OF[g]} | " + " | ".join(map(str, per)) + f" | {n} | {e} | {e / n:.2f} |")
        rows += [{"control": "generator", "method": "mix", "setting": g, "group": sp, "metric": "count", "value": c,
                  "low": "", "high": "", "interval_type": "", "n": ""} for sp, c in zip(SPLITS, per)]
        rows.append({"control": "generator", "method": "error rate", "setting": g, "group": "all", "metric": "error_rate",
                     "value": round(e / n, 3), "low": "", "high": "", "interval_type": "", "n": n})
    log("\nGrouping for leave-one-generator-out (fixed in advance): one fold per model family, so a held-out family's "
        "generators never appear in training: " + "; ".join(f"{f} = {', '.join(gs)}" for f, gs in FAMILIES.items()))

    folds = family_folds(sols)
    fmat = lambda s: s["F"]
    fixed_one = run_fixed(sols, fmat, [(tr, te) for _, tr, te in folds])
    fixed = {sd: fixed_one for sd in SEEDS}                    # (f') does not depend on the seed under fixed folds
    fam_groups = [(f"held-out {f}", [sols[i] for i in te]) for f, _, te in folds]
    groups = groups_of(sols, fam_groups)
    probes = {}
    for k in SETTINGS:
        H = load_hidden(f"{P}/step_hidden_states.npz", k)
        probes[k] = {sd: run_probe(sols, HiddenProbe(H), sd, folds=[(tr, te) for _, tr, te in folds])[1] for sd in SEEDS}
        log(f"  LOGO {SETTING_NAMES[k]}: done")
    log("\n## (b) Leave-one-generator-family-out: exact / within one %, mean over fold seeds 0-9 (seeds drive the inner folds)\n")
    log("| system | " + " | ".join(g for g, _ in groups) + " |")
    log("|---|" + "---|" * len(groups))
    rows += summarise("generator LOGO", "(f')", "", fixed, groups, log)
    for k in SETTINGS:
        rows += summarise("generator LOGO", "(f') + probe", k, probes[k], groups, log, f"(f') + probe [{SETTING_NAMES[k]}]")
    log("\n## Paired difference vs (f') under LOGO, exact, points: mean over seeds (seeds with CI > 0, CI < 0)\n")
    log("| system | " + " | ".join(g for g, _ in groups) + " |")
    log("|---|" + "---|" * len(groups))
    deltas = []
    for k in SETTINGS:
        deltas += paired("generator LOGO", "(f') + probe", "(f')", k, probes[k], fixed, groups, log, f"(f') + probe [{SETTING_NAMES[k]}]")
    d = next(x for x in deltas if x["setting"] == BEST and x["group"] == "pooled")
    ok1 = d["delta_mean"] >= 4.0 and d["seeds_ci_above_0"] >= 8
    log(f"\npre-registered condition 1 ({SETTING_NAMES[BEST]}): {d['delta_mean']:+.1f} points pooled, interval above zero on "
        f"{d['seeds_ci_above_0']}/10 seeds -> {'MET' if ok1 else 'NOT met'}")
    deltas.append({"control": "generator LOGO", "method": "pre-registered condition 1", "vs": "(f')", "setting": BEST,
                   "group": "pooled", "metric": "exact", "delta_mean": d["delta_mean"], "delta_min": "", "delta_max": "",
                   "seeds_ci_above_0": d["seeds_ci_above_0"], "seeds_ci_below_0": "", "ci_low": "", "ci_high": "met" if ok1 else "not met"})

    log("\n## (c) Generator identity + position only (one-hot of 12 generators, rel_pos, n_steps), committed folds, seeds 0-9\n")
    onehot = lambda s: np.column_stack([s["pos"], np.tile(np.eye(len(GENERATORS))[GENERATORS.index(s["generator"])], (s["n"], 1))])
    gen_pos = {sd: run_fixed(sols, onehot, outer_folds(sols, sd)) for sd in SEEDS}
    pos_only = {sd: run_fixed(sols, lambda s: s["pos"], outer_folds(sols, sd)) for sd in SEEDS}
    H = load_hidden(f"{P}/step_hidden_states.npz", BEST)
    alone = {sd: run_probe(sols, HiddenProbe(H), sd)[0] for sd in SEEDS}
    g2 = groups_of(sols)
    log("| system | " + " | ".join(g for g, _ in g2) + " |")
    log("|---|" + "---|" * len(g2))
    rows += summarise("generator identity", "position only", "", pos_only, g2, log)
    rows += summarise("generator identity", "generator + position", "", gen_pos, g2, log)
    rows += summarise("generator identity", "probe alone", BEST, alone, g2, log, f"probe alone [{SETTING_NAMES[BEST]}]")
    log("\n| paired | " + " | ".join(g for g, _ in g2) + " |")
    log("|---|" + "---|" * len(g2))
    deltas += paired("generator identity", "generator + position", "position only", "", gen_pos, pos_only, g2, log, "generator + position minus position")
    deltas += paired("generator identity", "probe alone", "generator + position", BEST, alone, gen_pos, g2, log, "probe alone minus generator + position")
    write("generator", rows, deltas, lines)


def control_random():
    sols = load_data()
    lines, log = logger()
    header(log, "Random-network control: the same probe on a randomly initialised model of the same architecture")
    fixed = {sd: run_fixed(sols, lambda s: s["F"], outer_folds(sols, sd)) for sd in SEEDS}
    groups = groups_of(sols)
    rows, deltas, res = [], [], {}
    for kind, path in (("trained", f"{P}/step_hidden_states.npz"), ("random", f"{P}/step_hidden_states_random.npz")):
        for k in SETTINGS:
            H = load_hidden(path, k)
            res[(kind, k)] = [dict(), dict()]
            for sd in SEEDS:
                res[(kind, k)][0][sd], res[(kind, k)][1][sd] = run_probe(sols, HiddenProbe(H), sd)
            log(f"  {kind} {SETTING_NAMES[k]}: done")
    committed_probe_check(sols, fixed, res[("trained", BEST)][1])
    log("trained-model rows reproduce results/probe.csv")
    log("\n## Exact / within one %, mean over fold seeds 0-9\n")
    log("| system | " + " | ".join(g for g, _ in groups) + " |")
    log("|---|" + "---|" * len(groups))
    rows += summarise("random network", "(f')", "", fixed, groups, log)
    for kind in ("trained", "random"):
        for k in SETTINGS:
            rows += summarise("random network", f"probe alone, {kind} weights", k, res[(kind, k)][0], groups, log,
                              f"probe alone, {kind} [{SETTING_NAMES[k]}]")
            rows += summarise("random network", f"(f') + probe, {kind} weights", k, res[(kind, k)][1], groups, log,
                              f"(f') + probe, {kind} [{SETTING_NAMES[k]}]")
    log("\n## Paired difference in exact match, points (seeds with CI > 0, CI < 0)\n")
    log("| comparison | " + " | ".join(g for g, _ in groups) + " |")
    log("|---|" + "---|" * len(groups))
    for k in SETTINGS:
        deltas += paired("random network", "(f') + probe, random weights", "(f')", k, res[("random", k)][1], fixed, groups, log,
                         f"(f') + random probe minus (f') [{SETTING_NAMES[k]}]")
        deltas += paired("random network", "(f') + probe, trained weights", "(f') + probe, random weights", k,
                         res[("trained", k)][1], res[("random", k)][1], groups, log, f"trained minus random [{SETTING_NAMES[k]}]")
    write("random", rows, deltas, lines)


def inner_score(sols, tr, seed, probe):
    """Exact match of (f') + probe by an inner 5-fold over the given training solutions (stacked, no leakage)."""
    tr = np.asarray(tr)
    strata = [sols[i]["split"] for i in tr]
    hit = 0
    for itr, ite in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(tr)), strata):
        _, st = stacked_fold(sols, tr[itr], tr[ite], seed, probe)
        hit += sum(st[sols[i]["id"]] == sols[i]["label"] for i in tr[ite])
    return hit / len(tr)


def control_nested():
    sols = load_data()
    lines, log = logger()
    header(log, "Nested selection over the four probe settings (inner 5-fold picks the setting by (f') + probe exact match)")
    Hs = {k: load_hidden(f"{P}/step_hidden_states.npz", k) for k in SETTINGS}
    fixed_f = {sd: run_fixed(sols, lambda s: s["F"], outer_folds(sols, sd)) for sd in SEEDS}
    fixed = {k: {sd: run_probe(sols, HiddenProbe(Hs[k]), sd)[1] for sd in SEEDS} for k in SETTINGS}
    committed_probe_check(sols, fixed_f, fixed[BEST])
    nested, choices = {}, Counter()
    for sd in SEEDS:
        nested[sd] = {}
        for tr, te in outer_folds(sols, sd):
            sc = {k: inner_score(sols, tr, sd, HiddenProbe(Hs[k])) for k in SETTINGS}
            best = max(SETTINGS, key=lambda k: (sc[k], -SETTINGS.index(k)))
            choices[best] += 1
            nested[sd].update({sols[i]["id"]: fixed[best][sd][sols[i]["id"]] for i in te})   # same outer fold, same fit
        log(f"  seed {sd}: done")
    groups = groups_of(sols)
    best_fixed = max(SETTINGS, key=lambda k: np.mean([hits(sols, fixed[k][sd])[0].mean() for sd in SEEDS]))
    log(f"\nchosen setting over {len(SEEDS) * sl.N_FOLDS} outer folds: " + ", ".join(f"{SETTING_NAMES[k]} {choices[k]}" for k in SETTINGS)
        + f"; best fixed setting: {SETTING_NAMES[best_fixed]}")
    log("\n## Exact / within one %, mean over fold seeds 0-9\n")
    log("| system | " + " | ".join(g for g, _ in groups) + " |")
    log("|---|" + "---|" * len(groups))
    rows = summarise("nested settings", "(f')", "", fixed_f, groups, log)
    rows += summarise("nested settings", "(f') + probe, nested-selected setting", "nested", nested, groups, log)
    for k in SETTINGS:
        rows += summarise("nested settings", "(f') + probe, fixed setting", k, fixed[k], groups, log, f"(f') + probe [{SETTING_NAMES[k]}]")
    rows += [{"control": "nested settings", "method": "times chosen", "setting": k, "group": "pooled", "metric": "count",
              "value": choices[k], "low": "", "high": "", "interval_type": "", "n": len(SEEDS) * sl.N_FOLDS} for k in SETTINGS]
    log("\n## Paired, exact, points (seeds with CI > 0, CI < 0)\n")
    log("| comparison | " + " | ".join(g for g, _ in groups) + " |")
    log("|---|" + "---|" * len(groups))
    deltas = paired("nested settings", "selection optimism: best fixed minus nested", "nested", best_fixed, fixed[best_fixed], nested,
                    groups, log, f"optimism: {SETTING_NAMES[best_fixed]} minus nested")
    deltas += paired("nested settings", "nested minus (f')", "(f')", "nested", nested, fixed_f, groups, log, "nested minus (f')")
    write("nested", rows, deltas, lines)


def control_protocol():
    from sklearn.metrics import roc_auc_score
    from evaluate_all import load as load_split
    from processbench_protocol import best_threshold, gsm8k_threshold, metrics
    from stage7_evaluate import boot_idx, evaluate_set, matrix
    import final_protocol as fpm
    sols = load_data()
    lines, log = logger()
    header(log, "ProcessBench protocol with the ALL + PRM error score and (f') + probe (fold seed 0), threshold chosen on GSM8K only")
    prm = {i: r["step_scores"] for i, r in read_jsonl(f"{P}/prm_skywork_steps.jsonl").items()}
    recs = []
    for sp in SPLITS:
        for r in load_split(sp, "")["recs"]:
            r["prm_mean"] = float(np.mean(prm[r["id"]]))
            recs.append(r)
    y = np.array([r["label"] != -1 for r in recs], dtype=int)
    p = evaluate_set(matrix(recs, fpm.SCORES["ALL + PRM mean"]), y, "LR", boot_idx(y))["p"]
    assert round(roc_auc_score(y, p), 3) == 0.923
    steps = {"(f')": run_fixed(sols, lambda s: s["F"], outer_folds(sols, 0))}
    for k in SETTINGS:
        steps[f"(f') + probe [{SETTING_NAMES[k]}]"] = run_probe(sols, HiddenProbe(load_hidden(f"{P}/step_hidden_states.npz", k)), 0)[1]
    rows = []
    for rule, pr in steps.items():
        ps = [{"id": r["id"], "split": r["split"], "label": r["label"], "score": float(q), "steps": {rule: pr.get(r["id"])}}
              for r, q in zip(recs, p)]
        grp = [(sp, [s for s in ps if s["split"] == sp]) for sp in SPLITS]
        t_g = gsm8k_threshold(ps, rule)
        t_s = {sp: best_threshold(ss, rule) for sp, ss in grp}
        for mode, thr in (("GSM8K-chosen threshold", {sp: t_g for sp in SPLITS}), ("per-split threshold (upper bound)", t_s)):
            f1s = []
            for g, ss in grp + [("pooled", ps)]:
                fl = [s["score"] > thr[s["split"]] for s in ss]
                ae, ac, f1 = metrics(ss, fl, [s["steps"][rule] for s in ss])
                if g != "pooled":
                    f1s.append(f1)
                for m, v in (("f1", f1), ("acc_erroneous", ae), ("acc_correct", ac)):
                    rows.append({"control": "protocol", "method": rule, "setting": mode, "group": g, "metric": m,
                                 "value": round(v, 1), "low": "", "high": "", "interval_type": "", "n": len(ss)})
            rows.append({"control": "protocol", "method": rule, "setting": mode, "group": "mean of 4 splits", "metric": "f1",
                         "value": round(float(np.mean(f1s)), 1), "low": "", "high": "", "interval_type": "", "n": len(ps)})
    ref = next(r for r in csv.DictReader(open("results_prmft/final_protocol.csv", encoding="utf-8")) if r["kind"] == "protocol"
               and r["error_score"] == "ALL + PRM mean" and r["step_rule"] == "(f') (b) + PRM + LP"
               and r["threshold_mode"] == "GSM8K-chosen threshold" and r["group"] == "mean of 4 splits")
    mine = next(r for r in rows if r["method"] == "(f')" and r["setting"] == "GSM8K-chosen threshold" and r["group"] == "mean of 4 splits")
    assert float(ref["f1"]) == mine["value"], (ref["f1"], mine["value"])
    log("(f') row reproduces results/final_protocol.csv (mean F1 51.4)")
    for mode in ("GSM8K-chosen threshold", "per-split threshold (upper bound)"):
        log(f"\n## {mode}: F1 (acc erroneous / acc correct), error score ALL + PRM mean\n")
        log("| step rule | " + " | ".join(SPLITS) + " | pooled | mean F1 |")
        log("|---|" + "---|" * (len(SPLITS) + 2))
        for rule in steps:
            rr = {(r["group"], r["metric"]): r["value"] for r in rows if r["method"] == rule and r["setting"] == mode}
            log(f"| {rule} | " + " | ".join(f"{rr[(g, 'f1')]:.1f} ({rr[(g, 'acc_erroneous')]:.1f} / {rr[(g, 'acc_correct')]:.1f})"
                                           for g in SPLITS + ["pooled"]) + f" | {rr[('mean of 4 splits', 'f1')]:.1f} |")
    deltas = []
    for mode in ("GSM8K-chosen threshold", "per-split threshold (upper bound)"):
        base = next(r["value"] for r in rows if r["method"] == "(f')" and r["setting"] == mode and r["group"] == "mean of 4 splits")
        for rule in steps:
            if rule == "(f')":
                continue
            v = next(r["value"] for r in rows if r["method"] == rule and r["setting"] == mode and r["group"] == "mean of 4 splits")
            deltas.append({"control": "protocol", "method": rule, "vs": "(f')", "setting": mode, "group": "mean of 4 splits",
                           "metric": "f1", "delta_mean": round(v - base, 1), "delta_min": "", "delta_max": "",
                           "seeds_ci_above_0": "", "seeds_ci_below_0": "", "ci_low": "", "ci_high": ""})
    write("protocol", rows, deltas, lines)


def build_summary():
    """results/final_summary_probe.csv: every value read from the probe result files by an exact selector."""
    from final_summary import COLS, lookup
    sources = [(f"results/probe_{c}.csv", ["control", "method", "setting", "group", "metric"], "value", "low", "high")
               for c in ("lexical", "generator", "random", "nested", "protocol")]
    sources += [(f"results/probe_{c}_delta.csv", ["control", "method", "vs", "setting", "group", "metric"], "delta_mean", "delta_min", "delta_max")
                for c in ("lexical", "generator", "random", "nested")]
    sources += [("results/probe.csv", ["section", "method", "setting", "group", "metric"], "mean", "min", "max"),
                ("results/probe_delta.csv", ["section", "method", "setting", "group", "metric"], "delta_mean", "delta_min", "delta_max")]
    import re
    slug = lambda s: re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")
    rows, seen = [], set()
    for path, keys, vc, lc, hc in sources:
        if not os.path.exists(path):
            continue
        for r in csv.DictReader(open(path, encoding="utf-8")):
            sel = {k: r[k] for k in keys}
            spec = {"source_file": path, "selector": sel, "value_column": vc,
                    "ci_low_column": lc if r.get(lc) else "", "ci_high_column": hc if r.get(hc) else ""}
            v, lo, hi = lookup(spec)
            key = "probe." + os.path.basename(path)[:-4].replace("probe_", "").replace("probe", "main") + "." + ".".join(slug(r[k]) or "na" for k in keys)
            assert key not in seen, key
            seen.add(key)
            itype = r.get("interval_type") or ("seed range" if lc in ("delta_min", "min") else "")
            rows.append({"key": key, "description": " | ".join(f"{k}={r[k]}" for k in keys), "value": v, "ci_low": lo, "ci_high": hi,
                         "interval_type": itype if (lo or hi) else "", "source_file": path, "selector": json.dumps(sel),
                         "value_column": vc, "ci_low_column": spec["ci_low_column"], "ci_high_column": spec["ci_high_column"]})
    master = {r["key"] for r in csv.DictReader(open("results/final_summary.csv", encoding="utf-8"))}
    assert not master & seen
    with open("results/final_summary_probe.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} numbers -> results/final_summary_probe.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("control", choices=["lexical", "generator", "random", "nested", "protocol", "summary"])
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    {"lexical": control_lexical, "generator": control_generator, "random": control_random, "nested": control_nested,
     "protocol": control_protocol, "summary": build_summary}[a.control]()
