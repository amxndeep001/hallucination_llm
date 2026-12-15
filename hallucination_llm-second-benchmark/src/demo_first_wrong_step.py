"""Demo: explain the predicted first wrong step of one solution, using only held-out predictions.

  error score   the ALL (Stage 4 + 7) logistic-regression out-of-fold probability (pooled model over the 1,300
                sampled problems, 5-fold x 10 repeats, seed 0; as in processbench_protocol.py, AUROC 0.897)
  step          variant (b) of step_localisation_learned.py (position + Stage 3 + SymPy + step type + claims, fixed
                StandardScaler + LogisticRegression(C=1)), first-error rule, from the fold model for which this
                solution was HELD OUT (same folds as cv_predict, seed 0, checked to give identical predictions).
                A correct solution is never in the localiser's training data (it trains on erroneous solutions
                only); for those, the model fitted on all erroneous solutions is used.
The ground truth (ProcessBench first wrong step) is printed LAST, after every prediction.

Usage:
  python src/demo_first_wrong_step.py ID [ID ...]          # print the demo for these solution ids
  python src/demo_first_wrong_step.py --select             # choose 6 cases by the rule below and save them
        [--out results/demo_cases.txt] [--ids-out results/demo_case_ids.csv]
"""
import argparse, csv, json, os, textwrap
os.environ.setdefault("PYTHONWARNINGS", "ignore")   # also silences the parallel CV workers
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import step_localisation_learned as sl
from processbench_protocol import build as build_scores
from stage3_align import align

P = "data/processed"
VARIANT = "(b) position + Stage 3 + SymPy + type"
FEATS = sl.VARIANTS[VARIANT]
N_SAMPLES = 5
PLAIN = {"rel_pos": "position in the solution", "n_steps": "number of steps", "s3_support_min": "Stage 3 support",
         "s3_has_signal": "has key numbers", "s3_delta_prev": "change in support from the previous step",
         "sympy_fail": "SymPy failure", "sympy_pass": "SymPy pass", "type_computational": "step type computational",
         "type_knowledge": "step type knowledge claim", "n_claims": "number of claims"}
SELECTION_RULE = (
    "SELECTION RULE (fixed before looking at any case): among the erroneous sampled solutions with at least 3 steps, "
    "classify each by the held-out prediction of the learned localiser: exact hit (predicted = true first wrong step), "
    "within-one miss (off by exactly one step), clear miss (off by two or more). Length = characters of problem + "
    "solution. For each outcome, in the order exact, within-one, clear miss: pick 1 = the shortest case; pick 2 = the "
    "shortest case from a split not used by any earlier pick (if every split is used: from a split other than pick 1's). "
    "Ties -> lowest id.")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def fit(sols, idx):
    X = np.array([[row[f] for f in FEATS] for i in idx for row in sols[i]["rows"][:sols[i]["label"] + 1]])
    y = np.array([int(k == sols[i]["label"]) for i in idx for k in range(sols[i]["label"] + 1)])
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X, y)


def heldout_models(err_sols):
    """id -> the fold model for which that erroneous solution was held out (the folds of sl.cv_predict)."""
    strata = np.array([s["split"] for s in err_sols])
    folds = StratifiedKFold(n_splits=sl.N_FOLDS, shuffle=True, random_state=sl.SEED).split(np.zeros(len(err_sols)), strata)
    out = {}
    for tr, te in folds:
        clf = fit(err_sols, tr)
        for i in te:
            out[err_sols[i]["id"]] = clf
    return out


class Demo:
    def __init__(self):
        scored, _ = build_scores()
        self.score = {s["id"]: s["score"] for s in scored}
        self.err_sols, _ = sl.load()
        self.models = heldout_models(self.err_sols)
        self.full_model = fit(self.err_sols, range(len(self.err_sols)))
        ref = sl.cv_predict(self.err_sols, FEATS)
        for s in self.err_sols:                                 # the demo's held-out predictions == cv_predict
            assert self.predict_rows(s["id"], s["rows"])[0] == ref[s["id"]]["first"], s["id"]
        self.split_of = {}
        self.pb, self.s4, self.samples, self.s3, self.raw = {}, {}, {}, {}, {}
        for sp in sl.SPLITS:
            for name, store in (("pb", self.pb), ("s4", self.s4), ("samples", self.samples), ("s3", self.s3)):
                for r in read_jsonl(f"{P}/{name}_{sp}.jsonl"):
                    if name == "s3":
                        self.split_of[r["id"]] = sp
                    store[r["id"]] = r
        self.rows = {s["id"]: s["rows"] for s in self.err_sols}

    def model_for(self, sid):
        return self.models.get(sid, self.full_model)

    def predict_rows(self, sid, rows):
        clf = self.model_for(sid)
        X = np.array([[r[f] for f in FEATS] for r in rows])
        h = clf.predict_proba(X)[:, 1]
        q = sl.first_error_probs(h)
        return int(np.argmax(q)), h, q, clf, X

    def rows_for(self, sid):
        if sid in self.rows:
            return self.rows[sid]
        from step_localisation_with_b import b_step_scores                   # correct solution: same features
        from collections import defaultdict
        n_claims = defaultdict(int)
        for c in read_jsonl(f"{P}/rag_full_claims.jsonl"):
            if c["id"] == sid:
                n_claims[c["step"]] += 1
        return sl.step_features(self.s3[sid]["steps"], self.s4[sid]["sympy"]["steps"], self.pb[sid]["steps"],
                                n_claims, b_step_scores()[sid])

    def render(self, sid):
        """Everything up to and including the prediction. Never reads the label."""
        pb, s4 = self.pb[sid], self.s4[sid]
        rows = self.rows_for(sid)
        k, h, q, clf, X = self.predict_rows(sid, rows)
        steps_s3, _ = align(pb, self.samples[sid]["samples"])                  # per key-number shares, recomputed
        stored = self.s3[sid]["steps"]
        assert [s["support_min"] for s in steps_s3] == [s["support_min"] for s in stored], sid
        problem_numbers_note = "problem numbers and trivial constants are not key numbers"
        out = [f"=== {sid}  ({self.split_of[sid]}, {len(pb['steps'])} steps)", "", "PROBLEM", wrap(pb["problem"]), "",
               "SOLUTION (steps numbered from 0)"]
        for st in pb["steps"]:
            mark = ">>> " if st["idx"] == k else "    "
            out.append(wrap(f"[{st['idx']}] {st['text']}", first=mark, rest="        "))
        out += ["", f"SOLUTION-LEVEL ERROR SCORE: {100 * self.score[sid]:.1f}%  (ALL classifier, held-out)", "",
                f"PREDICTED FIRST WRONG STEP: step {k}  (model probability that the first error is at this step: "
                f"{100 * q[k]:.1f}%; probability that step {k} is wrong given the steps before it are fine: {100 * h[k]:.1f}%)",
                "", f"PER STEP  (Stage 3 support = share of the {N_SAMPLES} sampled solutions containing each key number; "
                f"{problem_numbers_note})"]
        for st, a3 in zip(pb["steps"], steps_s3):
            shares = self._shares(pb, sid, a3)
            sup = "no key number" if not shares else ", ".join(f"{n} in {c}/{N_SAMPLES}" for n, c in shares)
            ss = s4["sympy"]["steps"][st["idx"]]
            sym = {"none": "no equation checked", "pass": "all equations hold", "fail": "an equation does not hold"}[ss["sympy_status"]]
            mark = ">>>" if st["idx"] == k else "   "
            out.append(f"{mark} [{st['idx']}] type {st['type']:15s} | Stage 3: {sup:30s} | SymPy: {sym}")
        out += ["", f"WHY STEP {k}: " + self.reason(sid, k, steps_s3, rows, clf, X)]
        return "\n".join(out)

    def _shares(self, pb, sid, a3):
        """[(key number, number of samples containing it)] for one step, as Stage 3 counts them."""
        from stage3_align import extract_numbers, key_numbers
        prob = extract_numbers(pb["problem"])
        keys, _, _ = key_numbers(pb["steps"][a3["idx"]], prob)
        sample_nums = [extract_numbers(s["text"]) for s in self.samples[sid]["samples"]]
        return [(lab, sum(bool(cand & sn) for sn in sample_nums)) for lab, cand in keys]

    def reason(self, sid, k, steps_s3, rows, clf, X):
        parts = []
        shares = self._shares(self.pb[sid], sid, steps_s3[k])
        if shares:
            n, c = min(shares, key=lambda t: t[1])
            parts.append(f"none of the {N_SAMPLES} sampled solutions contains the number {n}" if c == 0 else
                         f"only {c} of the {N_SAMPLES} sampled solutions contain{'s' if c == 1 else ''} the number {n}" if c < N_SAMPLES
                         else f"all {N_SAMPLES} sampled solutions contain its key numbers")
        else:
            parts.append("Stage 3 has no key number to check here")
        ss = self.s4[sid]["sympy"]["steps"][k]
        if ss["sympy_status"] == "fail":
            bad = next(e for e in ss["equations"] if e["status"] == "fail")
            parts.append(f"SymPy: the equation {bad['equation']} does not hold ({bad['reason']})")
        elif ss["sympy_status"] == "pass":
            parts.append("SymPy: its equations hold")
        prev = [i for i in range(k) if steps_s3[i]["support_min"] is not None]
        if all(steps_s3[i]["support_min"] > 0.2 for i in prev) and shares and min(c for _, c in shares) <= 1:
            parts.append("it is the first step whose numbers the samples do not reproduce")
        scaler, lr = clf[0], clf[-1]
        contrib = (X[k] - scaler.mean_) / scaler.scale_ * lr.coef_[0]
        top = sorted(zip(FEATS, contrib), key=lambda t: -abs(t[1]))[:3]
        parts.append("what moved the model most (log-odds against an average step, + = towards 'first wrong step'): "
                     + ", ".join(f"{PLAIN[f]} {v:+.2f}" for f, v in top))
        return "; ".join(parts) + "."

    def ground_truth(self, sid, predicted):
        lab = self.s3[sid]["label"]
        if lab == -1:
            return "GROUND TRUTH (ProcessBench): no error in this solution."
        d = abs(predicted - lab)
        verdict = "exact" if d == 0 else "within one step" if d == 1 else "miss"
        return f"GROUND TRUTH (ProcessBench): first wrong step = step {lab}.  Verdict: {verdict}."

    def show(self, sid):
        body = self.render(sid)
        k = self.predict_rows(sid, self.rows_for(sid))[0]
        return body + "\n\n" + self.ground_truth(sid, k) + "\n"


def wrap(text, first="", rest="", width=110):
    lines = []
    for i, para in enumerate(str(text).split("\n")):
        lines += textwrap.wrap(para, width, initial_indent=first if i == 0 else rest, subsequent_indent=rest) or [rest]
    return "\n".join(lines)


def select(demo):
    cands = {"exact hit": [], "within-one miss": [], "clear miss": []}
    for s in demo.err_sols:
        if len(s["rows"]) < 3:
            continue
        k = demo.predict_rows(s["id"], s["rows"])[0]
        d = abs(k - s["label"])
        outcome = "exact hit" if d == 0 else "within-one miss" if d == 1 else "clear miss"
        pb = demo.pb[s["id"]]
        length = len(pb["problem"]) + sum(len(st["text"]) for st in pb["steps"])
        cands[outcome].append((length, s["id"], s["split"], len(s["rows"]), k, s["label"]))
    picks, used = [], set()
    for outcome, cs in cands.items():
        cs.sort()
        p1 = cs[0]
        rest = [c for c in cs if c[2] not in used | {p1[2]}] or [c for c in cs if c[2] != p1[2]]
        p2 = rest[0]
        for p in (p1, p2):
            picks.append((outcome, *p))
            used.add(p[2])
    return picks, {o: len(c) for o, c in cands.items()}


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--out", default="results/demo_cases.txt")
    ap.add_argument("--ids-out", default="results/demo_case_ids.csv")
    a = ap.parse_args()
    demo = Demo()
    if not a.select:
        for sid in a.ids:
            print(demo.show(sid))
        raise SystemExit
    picks, counts = select(demo)
    splits = {p[3] for p in picks}
    assert len(splits) >= 3, f"selection covers only {splits}"
    header = [SELECTION_RULE, "candidates (erroneous, >= 3 steps): " + ", ".join(f"{o} {n}" for o, n in counts.items()),
              f"selected: {len(picks)} cases over {len(splits)} splits ({', '.join(sorted(splits))})", ""]
    text = "\n".join(header)
    for outcome, length, sid, sp, n, k, lab in picks:
        text += f"\n{'#' * 110}\n# {outcome.upper()} — {sid}\n{'#' * 110}\n" + demo.show(sid)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)
    with open(a.ids_out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["outcome", "id", "split", "n_steps", "chars", "predicted_step", "true_first_wrong_step"])
        for outcome, length, sid, sp, n, k, lab in picks:
            w.writerow([outcome, sid, sp, n, length, k, lab])
    print(text)
    print(f"-> {a.out}\n-> {a.ids_out}")
