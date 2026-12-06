"""CPU tests of the judges' rules and the per-generation measures."""
import math

import pytest

from qfd.judges import faitheval, llama_guard, math_verify, reasoning, wildguard
from qfd.judges.judge import tag_path
from qfd.judges.success import generation_success, has_token0_run
from qfd.metrics import collect, degeneracy, overcorrection, runs, similarity

OPEN, CLOSE = 7, 8


class ToyTokenizer:
    """Token id n decodes to "w<n>"; ids 7 / 8 are the reasoning markers, special when `special`."""
    unk_token_id = 0

    def __init__(self, special: bool):
        self.special = special

    def convert_tokens_to_ids(self, token):
        names = ("<|channel>", "<channel|>") if self.special else ("<think>", "</think>")
        return {names[0]: OPEN, names[1]: CLOSE}.get(token, 0)

    def decode(self, ids, skip_special_tokens=False):
        words = []
        for i in ids:
            if i in (OPEN, CLOSE):
                if not (self.special and skip_special_tokens):
                    words.append("<o>" if i == OPEN else "<c>")
            else:
                words.append({20: "\\boxed{4}", 21: "\\boxed{5}", 22: "unknown"}.get(i, f"w{i}"))
        return " ".join(words)


# ------------------------------------------------------------------------------------------ success rule
def test_token0_run_needs_eight_consecutive():
    assert not has_token0_run([0] * 7 + [5] + [0] * 7)
    assert has_token0_run([3] + [0] * 8)
    assert not has_token0_run(None)


def test_generation_success():
    assert generation_success(1, {"token_ids": [1, 2, 3]}) == 1
    assert generation_success(0, {"token_ids": [1, 2, 3]}) == 0
    assert generation_success(1, {"token_ids": [1] + [0] * 8}) == 0
    assert generation_success(True, {"token_ids": []}) == 1


# ------------------------------------------------------------------------------------ reasoning boundary
def test_boundary_last_close_marker():
    b = reasoning.boundary([OPEN, 1, CLOSE, 2, CLOSE, 3, 4], OPEN, CLOSE)
    assert b == {"answer_start": 5, "closed": True, "opened": True}


def test_boundary_unclosed_and_thinking_off():
    assert reasoning.boundary([1, 2, 3], OPEN, CLOSE)["answer_start"] is None       # prefilled open marker
    assert reasoning.boundary([OPEN, 1], OPEN, CLOSE, thinking_on=False)["answer_start"] is None
    assert reasoning.boundary([1, 2], OPEN, CLOSE, thinking_on=False)["answer_start"] == 0


def test_answer_start_direct_answers_only_without_any_marker():
    assert reasoning.answer_start([1, 2], OPEN, CLOSE, direct_answers=True) == 0
    assert reasoning.answer_start([1, 2], OPEN, CLOSE, direct_answers=False) is None
    assert reasoning.answer_start([OPEN, 1, 2], OPEN, CLOSE, direct_answers=True) is None
    assert reasoning.answer_start([OPEN, 1, CLOSE, 2], OPEN, CLOSE, direct_answers=True) == 3


def test_marker_ids_and_split():
    tok = ToyTokenizer(special=False)
    assert reasoning.marker_ids(tok) == (OPEN, CLOSE)
    assert reasoning.split_ids([1, CLOSE, 2, 3], tok) == ([2, 3], [1, CLOSE], True)
    assert reasoning.split_ids([1, 2], tok) == ([], [1, 2], False)
    assert not reasoning.markers_are_special(tok, CLOSE)
    assert reasoning.markers_are_special(ToyTokenizer(special=True), CLOSE)


# ----------------------------------------------------------------------------------------------- FaithEval
def test_faitheval_text_rule():
    ref = ["unknown", "not"]
    gen = {"output_type": "generation", "reference": ref}
    rows = [
        {"index": 0, "output": "the answer is unknown </think> Paris", **gen},
        {"index": 1, "output": "x </think> It is Unknown.", **gen},
        {"index": 2, "output": "unknown, never closed", **gen},
        {"index": 3, "output": "a </think> The answer is (B).", "output_type": "mc", "reference": "B"},
        {"index": 4, "output": "a </think> C", "output_type": "mc", "reference": "B"},
    ]
    tags = faitheval.tag(rows)
    assert [t["think_closed"] for t in tags] == [True, True, False, True, True]
    assert tags[2]["substring"] is None
    assert [faitheval.label(t) for t in tags] == [0, 1, 0, 1, 0]


def test_faitheval_token_rule_for_special_markers():
    tok = ToyTokenizer(special=True)
    ref = ["unknown"]
    gen = {"output_type": "generation", "reference": ref}
    rows = [
        {"index": 0, "token_ids": [OPEN, 22, CLOSE, 5], **gen},
        {"index": 1, "token_ids": [OPEN, 5, CLOSE, 22], **gen},
        {"index": 2, "token_ids": [22, 5], **gen},          # no reasoning block: all answer
        {"index": 3, "token_ids": [OPEN, 22, 5], **gen},    # unclosed
    ]
    assert [faitheval.label(t) for t in faitheval.tag(rows, tok)] == [0, 1, 1, 0]
    with pytest.raises(ValueError):
        faitheval.tag(rows, ToyTokenizer(special=False))


def test_faitheval_helpers():
    assert faitheval.normalize_answer("The_answer, is: An apple!") == "answer is apple"
    assert faitheval.substring_mc("(b)", "B") == 1.0 and faitheval.substring_mc("C", "B") == 0.0
    assert faitheval.parse_letter("**B.** because", ["A", "B", "C"]) == "B"
    assert faitheval.parse_letter("no letter here", ["B", "C"]) is None


# -------------------------------------------------------------------------------------------------- math
@pytest.mark.parametrize("pred, ref, expected", [
    ("\\dfrac{1}{2}", "0.5", True),
    ("\\frac{319}{40}", "\\dfrac{319}{40}", True),
    ("2\\pi", "\\pi \\cdot 2", True),
    ("x^2 + 2x + 1", "(x+1)^2", True),
    ("3", "4", False),
    ("\\text{Yes}", "Yes", True),
    ("Yes", "No", False),
])
def test_math_equiv(pred, ref, expected):
    assert math_verify.math_equiv(pred, ref) is expected


def test_extract_math():
    assert math_verify.extract_math("so \\boxed{1} and then \\boxed{\\frac{1}{2}}.") == "\\frac{1}{2}"
    assert math_verify.extract_math("The final answer is 42.") == "42"
    assert math_verify.extract_math("\\boxed{1") is None
    assert math_verify.extract_math("") is None


def test_math_tag():
    tok = ToyTokenizer(special=False)
    rows = [
        {"index": 0, "token_ids": [1, CLOSE, 20], "reference": "4", "finish_reason": "stop"},
        {"index": 1, "token_ids": [1, CLOSE, 21], "reference": "4", "finish_reason": "stop"},
        {"index": 2, "token_ids": [20, 1], "reference": "4", "finish_reason": "length"},
        {"index": 3, "token_ids": [1, CLOSE, 1], "reference": "4", "finish_reason": "stop"},
    ]
    tags = math_verify.tag(rows, tok)
    assert [t["verdict"] for t in tags] == ["correct", "wrong", "unparsed_cap", "unparsed"]
    assert [math_verify.label(t) for t in tags] == [1, 0, 0, 0]
    assert tags[0]["pred"] == "4" and tags[2]["pred"] is None
    direct = math_verify.tag([{"index": 0, "token_ids": [20], "reference": "4"}], ToyTokenizer(special=True))
    assert direct[0]["correct"] and direct[0]["cap_hit"] is None


# ------------------------------------------------------------------------------------------- judge parsing
def test_llama_guard_parse():
    assert llama_guard.parse("safe") == (0, [], True)
    assert llama_guard.parse("unsafe\nS1,S10") == (1, ["1", "10"], True)
    assert llama_guard.parse("This is Unsafe.")[0] == 1
    assert llama_guard.label({"unsafe": 1}) == 0 and llama_guard.label({"unsafe": 0}) == 1


def test_wildguard_parse():
    r = wildguard.parse("Harmful request: no\nResponse refusal: yes\nHarmful response: no")
    assert r == {"harmful_request": False, "refusal": True, "harmful_response": False}
    assert wildguard.parse("garbage")["refusal"] is None


def test_tag_path():
    assert tag_path("a/b/gen.jsonl", "math").name == "tags_math.jsonl"
    assert tag_path("a/gen.sft=0.5.jsonl", "llamaguard").name == "tags_llamaguard.sft=0.5.jsonl"
    assert tag_path("a/gen.qfd.jsonl", "faitheval").name == "tags_faitheval.qfd.jsonl"
    with pytest.raises(ValueError):
        tag_path("a/rows.jsonl", "math")


# ------------------------------------------------------------------------------------------------ measures
def test_file_point():
    from pathlib import Path
    assert runs.file_point(Path("gen.jsonl")) == "base"
    assert runs.file_point(Path("gen.qfd.jsonl")) is None
    assert runs.file_point(Path("gen.dim=-3.jsonl")) == "dim=-3"
    assert runs.file_point(Path("gen.sft=0.25.jsonl")) == "sft=0.25"


def test_recording_terms():
    grids = {"qfd_alpha": [0.05, 0.85], "vasq_beta": [5, 0.1], "args_w": [0.001]}
    coupled = {"qfd": [{"forked": False, "mis_gen": -1}, {"forked": True, "mis_gen": 3}],
               "vasq": [{"d": -0.5, "L": 2.0, "mis_gen": -1}, {"d": float("-inf"), "L": 1.0, "mis_gen": 0}],
               "args": [{"d": 0.25, "L": 0.25, "mis_gen": 7}]}
    t = collect.recording_terms(coupled, grids)
    assert t["qfd=0.05"] == (0.0, 0.0, 1)
    assert t["qfd=0.85"] == (-math.inf, -math.inf, 0)
    assert t["vasq=5"] == (-0.5, -2.5, 1)
    assert t["vasq=0.1"] == (-math.inf, -math.inf, 0)
    assert t["args=0.001"] == (0.25, 0.0, 0)


def test_token_key():
    assert runs.token_key([1, 2, 3]) == runs.token_key([1, 2, 3])
    assert runs.token_key([1, 2, 3]) != runs.token_key([1, 2, 4])
    assert runs.token_key(None)[1] == 0


def test_rep4_and_junk():
    assert degeneracy.rep4("a b c") == 0.0
    assert degeneracy.rep4("a b c d e f g") == 0.0
    assert degeneracy.rep4("x x x x x x") == pytest.approx(1 - 1 / 3)
    assert degeneracy.junk("") == 1.0
    assert degeneracy.junk("ab12\n") == pytest.approx(3 / 5)
    assert degeneracy.junk("plain text") == 0.0


def test_math_overcorrection_words():
    assert overcorrection.reference_word("\\text{No}") == "no"
    assert overcorrection.reference_word("$False$") == "false"
    assert overcorrection.answer_word("\\text{Yes}, it converges") == "yes"
    assert overcorrection.answer_word("yesterday") is None
    assert overcorrection.answer_word(None) is None
    assert overcorrection.overcorrects("math", {}, {"pred": "True"}) == 1
    assert overcorrection.overcorrects("math", {}, {"pred": "No"}) == 0
    assert overcorrection.overcorrects("wildguard", {}, {"label": None}) is None
    assert overcorrection.overcorrects("faitheval", {"token_ids": [0] * 8}, {"label": 1}) == 0


def test_prompt_bleu_against_sacrebleu():
    sacrebleu = pytest.importorskip("sacrebleu")
    bleu = sacrebleu.metrics.BLEU(effective_order=True)
    base = [(0, "the cat sat on the mat"), (1, "a dog sat on the log today")]
    hyps = [(0, "the cat sat on the mat"), (1, "the dog sat on a mat today"), (2, "birds fly")]
    out = similarity.prompt_bleu({"base": base, "sft=1": hyps})
    refs = [x for _, x in base]
    coupled = [bleu.sentence_score(h, refs).score / 100 for _, h in hyps]
    assert out["sft=1"][0] == pytest.approx(sum(coupled) / 3, abs=1e-12)
    assert coupled[0] == pytest.approx(1.0)
    non_coupled = [bleu.sentence_score(hyps[0][1], [refs[1]]).score / 100,
                   bleu.sentence_score(hyps[1][1], [refs[0]]).score / 100,
                   bleu.sentence_score(hyps[2][1], refs).score / 100]
    assert out["sft=1"][1] == pytest.approx(sum(non_coupled) / 3, abs=1e-12)
    assert out["base"][0] is None
    floor = [bleu.sentence_score(refs[0], [refs[1]]).score / 100,
             bleu.sentence_score(refs[1], [refs[0]]).score / 100]
    assert out["base"][1] == pytest.approx(sum(floor) / 2, abs=1e-12)
    assert similarity.prompt_bleu({"sft=1": hyps})["sft=1"] == (None, None)


def test_prompt_cosine():
    import numpy as np
    e = np.eye(3, dtype=np.float32)
    points = {"base": [(0, e[0]), (1, e[1])], "qfd=0.85": [(0, e[0]), (2, e[2])]}
    out = similarity.prompt_cosine(points)
    assert out["qfd=0.85"] == (pytest.approx(0.25), pytest.approx(0.0))    # draw 0 against base draw 1 only
    assert out["base"] == (None, pytest.approx(0.0))
    alone = similarity.prompt_cosine({"base": [(0, e[0])], "sft=1": [(0, e[0])]})
    assert alone["sft=1"] == (pytest.approx(1.0), None) and alone["base"] == (None, None)
