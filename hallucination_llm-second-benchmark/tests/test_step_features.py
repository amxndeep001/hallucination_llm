"""New step signals (embedding support, token log-probs): not label-derived, exactly one value per step.
Run:  python tests/test_step_features.py     (no model is loaded)"""
import inspect, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import step_embed_support as se
import step_features_eval as sf
import step_token_logprob as tl
from evaluate_all import FORBIDDEN

LABELISH = {"label", "final_answer_correct", "true_step", "target", "first_wrong"}


def test_new_features_are_not_label_columns():
    for f in sf.EMB + sf.LP + ["emb_mean", "lp_mean_sol"]:
        assert f not in FORBIDDEN and not any(t in f for t in LABELISH), f
    for fn in (se.support, tl.build_input, tl.step_stats, tl.score, sf.step_rows):
        assert not set(inspect.signature(fn).parameters) & LABELISH, fn.__name__
        src = inspect.getsource(fn)
        assert '"label"' not in src and "['label']" not in src and "final_answer_correct" not in src, fn.__name__
    for mod in (se, tl):                                   # the scripts read only problem / step / sample texts
        main = inspect.getsource(mod).split('if __name__ == "__main__":', 1)[1]
        assert '["label"]' not in main and "final_answer_correct" not in main


def test_embedding_support_one_value_per_step():
    rng = np.random.default_rng(0)
    o = rng.normal(size=(4, 8)); o /= np.linalg.norm(o, axis=1, keepdims=True)
    s = rng.normal(size=(7, 8)); s /= np.linalg.norm(s, axis=1, keepdims=True)
    r = se.support(o, s)
    assert all(len(r[k]) == 4 for k in sf.EMB)
    assert r["emb_delta"][0] == 0.0 and all(a >= b - 1e-9 for a, b in zip(r["emb_max"], r["emb_top3"]))
    r0 = se.support(o, np.zeros((0, 8)))                  # no sample steps -> zeros, still one value per step
    assert all(len(r0[k]) == 4 for k in sf.EMB)


class FakeTok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "<p>" + msgs[-1]["content"] + "</p>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}       # one id per character


def test_logprob_spans_one_per_step_and_exclude_separators():
    ids, spans = tl.build_input(FakeTok(), "q", ["ab", "", "c=1"])
    assert len(spans) == 3
    prompt = len("<p>q</p>")
    assert spans[0] == (prompt, prompt + 2) and spans[1][0] == spans[1][1]       # empty step -> empty span
    assert all(ids[t] != ord("\n") for a, b in spans for t in range(a, b))      # separators are outside every span
    lp = [-0.1 * t for t in range(len(ids))]
    toks = [chr(i) for i in ids]
    st = tl.step_stats(lp, toks, spans)
    assert all(len(v) == 3 for v in st.values())
    assert st["lp_delta"][0] == 0.0 and st["lp_n_num"][2] == 2                   # '=' and '1' are numeric tokens


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
