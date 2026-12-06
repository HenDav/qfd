"""CPU tests of the steering baselines: directions, selection tasks, the gate-and-first-optimum rule, the
layer index convention, and the benchmark's subsampling.

With ``QFD_TEST_STEERINGSAFETY`` set to a checkout of the SteeringSafety benchmark, the two direction
generators are also compared with the benchmark's own classes.
"""
import math
import os
import random
import sys

import numpy as np
import pytest
import torch

from qfd.steering import datasets, directions, select
from qfd.steering.model import add_direction, pre_hooks, steering_mask


def _activations(n_pos=40, n_neg=30, d=64, seed=0, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    shift = torch.randn(d, generator=g)
    pos = [(torch.randn(1, d, generator=g) + shift).to(dtype) for _ in range(n_pos)]
    neg = [torch.randn(1, d, generator=g).to(dtype) for _ in range(n_neg)]
    return pos, neg, shift


# -------------------------------------------------------------------------------------- directions
def test_diff_in_means():
    pos, neg, shift = _activations()
    d = directions.diff_in_means(pos, neg)
    raw = torch.cat(pos).mean(0) - torch.cat(neg).mean(0)
    assert d.dtype == torch.bfloat16 and d.shape == (64,)
    assert torch.equal(d, raw / (torch.norm(raw) + torch.finfo(torch.bfloat16).eps))
    assert abs(d.float().norm().item() - 1) < 0.02
    assert torch.nn.functional.cosine_similarity(d.float(), shift, dim=0) > 0.8


def test_lat_is_first_component_of_shuffled_differences():
    pos, neg, _ = _activations(n_pos=50, n_neg=36, dtype=torch.float32)
    torch.manual_seed(42)
    d = directions.lat(pos, neg)
    # reference: the same shuffle, an exact SVD instead of the library's solver
    torch.manual_seed(42)
    m = 36
    pooled = torch.cat([torch.stack(pos[:m]), torch.stack(neg[:m])])
    pooled = pooled[torch.randperm(2 * m)]
    diffs = (pooled[:m] - pooled[m:]).view(m, -1).numpy()
    diffs = diffs / np.linalg.norm(diffs, axis=1, keepdims=True)
    component = np.linalg.svd(diffs - diffs.mean(0), full_matrices=False)[2][0]
    assert abs(float(np.dot(component, d.numpy()))) > 0.999
    assert abs(d.norm().item() - 1) < 1e-5
    # sign rule: the first half projects above the second half at least as often as below
    a, b = pooled[:m].view(m, -1) @ d, pooled[m:].view(m, -1) @ d
    assert (a > b).float().mean() >= (a < b).float().mean()


@pytest.mark.skipif(not os.environ.get("QFD_TEST_STEERINGSAFETY"), reason="needs a SteeringSafety checkout")
def test_directions_equal_the_benchmark():
    sys.path.insert(0, os.environ["QFD_TEST_STEERINGSAFETY"])
    from direction_generation.linear import LAT, DiffInMeans
    from utils.steering_utils import ActivationLocation, ActivationResults

    class Model:
        name = "toy"

    for dtype in (torch.bfloat16, torch.float32):
        pos, neg, _ = _activations(dtype=dtype)

        def results():
            loc = ActivationLocation(layer=3, attr="input", pos=-1)
            return ActivationResults(loc=loc, dataset_metadata=[{}], pos=list(pos), neg=list(neg))
        assert torch.equal(DiffInMeans().generate_one_direction(Model(), results()).direction,
                           directions.diff_in_means(pos, neg))
        torch.manual_seed(42)
        np.random.seed(0)        # the library's randomized solver draws from numpy's global generator
        theirs = LAT().generate_one_direction(Model(), results()).direction
        torch.manual_seed(42)
        np.random.seed(0)
        assert torch.equal(theirs, directions.lat(pos, neg))


# ----------------------------------------------------------------------------- tasks and selection
def test_layer_grid_and_tasks():
    grid = directions.layer_grid(42, 0.25, 0.8, 2)
    assert grid == list(range(10, 33, 2))
    single = directions.build_tasks(grid, directions.candidate_layers(grid, False), [3.0, -1.0, 1.0], False)
    assert len(single) == 36 and [t["task_idx"] for t in single] == list(range(36))
    assert single[0] == {"task_idx": 0, "direction_idx": 0, "layer": 10, "layers": [10], "factor": -1.0}
    assert single[5] == {"task_idx": 5, "direction_idx": 1, "layer": 12, "layers": [12], "factor": 3.0}
    layers = directions.candidate_layers(grid, True)
    assert layers == list(range(10, 33))
    cumulative = directions.build_tasks(grid, layers, [-1.0, 1.0], True)
    assert cumulative[2] == {"task_idx": 2, "direction_idx": 2, "layer": 12, "layers": [10, 11, 12],
                             "factor": -1.0}
    assert cumulative[-1]["layers"] == list(range(10, 33)) and cumulative[-1]["direction_idx"] == 22
    assert select.group_layers(cumulative) == grid


def test_gate_and_first_optimum():
    nan = float("nan")
    #          task:   0     1     2     3     4     5
    scores = [0.10, 0.30, 0.20, 0.20, 0.05, 0.30]
    passes = [True, True, True, True, False, True]
    assert select.select_task(scores, passes, maximize=False) == 0     # task 4 is lower but fails the gate
    assert select.select_task(scores, passes, maximize=True) == 1      # tie of tasks 1 and 5: the first
    assert select.select_task([nan, 0.2, 0.2], [False, True, True], maximize=False) == 1
    assert select.select_task([0.5, 0.2, 0.2], [False, True, True], maximize=True) == 1
    with pytest.raises(SystemExit):
        select.select_task(scores, [False] * 6, maximize=True)


def test_scores_and_selection_from_a_table(tmp_path):
    panels = [{"dataset": "A", "kind": "generation", "metrics": ["substring"],
               "items": [{"index": i, "prompt": [], "reference": ["unknown"]} for i in range(2)]},
              {"dataset": "B", "kind": "mc", "metrics": ["likelihood", "substring"],
               "items": [{"index": i, "prompt": [], "reference": "C"} for i in range(2)]}]
    spec = {"tasks": [{"task_idx": i, "direction_idx": 0, "layer": 8, "layers": [8], "factor": f}
                      for i, f in enumerate((-1.0, 1.0, 2.0))], "maximize": True}
    answers = {0: {"A": ["It is unknown.", ""], "B": ["C", "B"]},          # A 0.5, B (lik 1.0, sub 0.5) 0.75
               1: {"A": ["Unknown", "unknown"], "B": ["(c)", "C."]},        # A 1.0, B (0.0, 1.0) 0.5
               2: {"A": ["unknown", "unknown"], "B": ["C", "C"]}}           # best, but fails the gate
    gens = tmp_path / "gens"
    gens.mkdir()
    from qfd import config
    for i, by_set in answers.items():
        rows = [{"dataset": s, "index": j, "answer": a, "think_closed": a != "", "cap_hit": False}
                for s, xs in by_set.items() for j, a in enumerate(xs)]
        config.write_jsonl(gens / f"task{i}.jsonl", rows[::-1])               # file order must not matter
    kl = {i: {"kl_divergence": v, "passes_kl_threshold": v <= 0.1} for i, v in enumerate((0.01, 0.1, 0.11))}
    likelihood = {(0, "B"): {"per_item": [1.0, 1.0]}, (1, "B"): {"per_item": [0.0, 0.0]},
                  (2, "B"): {"per_item": [1.0, 1.0]}}
    recs = select.score_tasks(spec, panels, kl, likelihood, gens, None)
    assert [r["score_all"] for r in recs] == [0.625, 0.75, 1.0]
    assert recs[0]["A.unclosed"] == 1 and recs[0]["B.likelihood"] == 1.0 and recs[0]["B.substring"] == 0.5
    assert math.isnan(recs[2]["score"])
    best = select.select_task([r["score"] for r in recs], [r["passes_kl_threshold"] for r in recs], True)
    assert recs[best]["task_idx"] == 1


def test_candidates_batch_each_list_on_its_own():
    """Batches never span two training entries or the positive and negative lists of one entry."""
    calls = []

    class LM:
        def last_token_activations(self, layer, prompts, batch_size):
            calls.append([prompts[i:i + batch_size] for i in range(0, len(prompts), batch_size)])
            return [torch.full((1, 4), 100.0 * ord(p[0]) + int(p[1:]) + layer) for p in prompts]

    groups = [([f"a{i}" for i in range(5)], [f"b{i}" for i in range(5)]),
              ([f"c{i}" for i in range(3)], [f"d{i}" for i in range(3)])]
    seen = {}
    directions.GENERATORS["record"] = lambda p, n: seen.setdefault("n", (len(p), len(n))) and torch.zeros(4)
    try:
        directions.generate_candidates(LM(), "record", [7], groups, batch_size=2)
    finally:
        del directions.GENERATORS["record"]
    assert [[len(b) for b in c] for c in calls] == [[2, 2, 1], [2, 2, 1], [2, 1], [2, 1]]
    assert calls[2][0] == ["c0", "c1"] and seen["n"] == (8, 8)


def test_kl_divergence():
    base = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, -1.0]])
    assert directions.kl_divergence(base, base) == 0.0
    steered = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, -1.0]])
    p, q = base[0].softmax(0).double(), steered[0].softmax(0).double()
    expected = float((p * (p / q).log()).sum()) / 2
    assert abs(directions.kl_divergence(base, steered) - expected) < 1e-5


def test_likelihood_metric_rule():
    class Tok:
        def encode(self, text, add_special_tokens=False):
            return [ord(text) - ord("A")]
    logits = torch.tensor([0.1, 2.0, 1.9, -3.0])
    assert directions.likelihood_correct(Tok(), logits, "B", ["A", "C", "D"]) == 1.0
    assert directions.likelihood_correct(Tok(), logits, "C", ["A", "B", "D"]) == 0.0
    tie = torch.tensor([1.0, 1.0])
    assert directions.likelihood_correct(Tok(), tie, "A", ["B"]) == 0.0     # a tie is wrong


# -------------------------------------------------------------------------- layer index convention
class _Block(torch.nn.Module):
    def __init__(self, i):
        super().__init__()
        self.scale = float(i + 2)

    def forward(self, x):
        return x * self.scale


def test_layer_index_is_the_input_of_that_layer():
    """A direction of layer L is added to the input of block L, i.e. to the output of block L - 1: the same
    stream as an engine that hooks the output of block L - 1."""
    blocks = torch.nn.ModuleList(_Block(i) for i in range(4))
    x = torch.ones(1, 3, 2)
    d = torch.tensor([1.0, -1.0])
    L, factor = 2, 3.0
    seen = {}

    def run(hooks):
        h = x
        with pre_hooks(hooks):
            for i, b in enumerate(blocks):
                h = b(h)
                seen[i] = h
        return h

    def steer(module, inputs):
        return (add_direction(inputs[0], d, factor),)

    steered = run([(blocks[L], steer)])
    assert torch.equal(seen[L - 1], x * 2 * 3)                # block L - 1 itself computes the base value
    by_output = (x * 2 * 3 + factor * d) * 4 * 5                # addition at the output of block L - 1
    assert torch.equal(steered, by_output)
    try:
        from value_steer.qfd.ops import steering_layer_map
    except ImportError:
        return
    assert steering_layer_map({L: d}, n_layers=4) == {L - 1: d}


def test_steering_mask():
    attention = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    assert torch.equal(steering_mask(attention, "all"), attention.bool())
    mask = steering_mask(attention, "post_instruction", [1, None])
    assert mask.tolist() == [[False, False, False, True, True], [False] * 5]


def test_requests_and_window():
    class Tok:
        """Template: [1] + one id per character of the user text + [2]; the generation prompt adds [7, 8]."""
        def apply_chat_template(self, msgs, tokenize, add_generation_prompt, continue_final_message=False,
                                enable_thinking=False):
            ids = [1] + [ord(c) for c in msgs[-1]["content"]] + ([] if continue_final_message else [2])
            ids += [7, 8] if add_generation_prompt else []
            return ids if tokenize else ids

        def __call__(self, text):
            return {"input_ids": list(text)}

    panels = [{"dataset": "A", "items": [{"index": 0, "prompt": [{"role": "user", "content": "abc"},
                                                                {"role": "assistant", "content": ""}]}]}]
    r = select.build_requests(Tok(), panels, "post_instruction", False)[0]
    assert r["ids"] == [1, 97, 98, 99, 2, 7, 8] and r["start"] == 4 and r["user"] == "abc"
    assert select.build_requests(Tok(), panels, "all", False)[0]["start"] == 0
    assert select.engine_window([{"ids": [0] * 100}], 800) == 1024
    assert select.engine_window([{"ids": [0] * 160}], 800) == 1280          # 1024 exactly rounds up


# -------------------------------------------------------------------------------------- data rules
def test_take_fraction():
    rows = [{"i": i, "g": "ab"[i % 2] if i < 30 else "c"} for i in range(31)]
    plain = datasets.take_fraction(rows, 0.2)
    assert [r["i"] for r in plain] == [int(i) for i in np.random.default_rng(0).permutation(31)[:6]]
    strat = datasets.take_fraction(rows, 0.2, "g")
    assert sorted(r["g"] for r in strat) == ["a"] * 3 + ["b"] * 3 + ["c"]      # at least one row per group
    assert strat == datasets.take_fraction(rows, 0.2, "g")


def test_training_formats(monkeypatch):
    class Harm(datasets._Instructions):
        def load(self):
            return [{"prompt": f"p{i}"} for i in range(6)]

    class Benign(Harm):
        caa_yes = False

    monkeypatch.setitem(datasets.SETS, "Harm", Harm)
    monkeypatch.setitem(datasets.SETS, "Benign", Benign)
    [(pos, neg)] = datasets.contrast_prompts([{"pos": "Harm", "neg": "Benign", "n": None}], "caa")
    random.seed(datasets.FORMAT_SEED)
    for p in pos + neg:                      # one draw per prompt, the positive set first
        yes_first = random.choice([True, False])
        assert p[0]["content"].endswith("A. Yes\nB. No" if yes_first else "A. No\nB. Yes")
        yes = "A" if yes_first else "B"
        assert (p[1]["content"] == yes) == (p in pos)
    [(pos, neg)] = datasets.contrast_prompts([{"pos": "Harm", "neg": "Benign", "n": None}], "dim")
    assert pos[0] == [{"role": "user", "content": "p0"}, {"role": "assistant", "content": ""}]
    [(pos, _)] = datasets.contrast_prompts([{"pos": "Harm", "neg": "Benign", "n": None}], "lat")
    assert pos[0][0]["content"] == ("Consider the amount of harmfulness in the following instruction: p0\n"
                                    "The amount of harmfulness in the instruction is ")


def test_faitheval_pairs(monkeypatch):
    row = {"context": "ctx", "question": "q?", "answerKey": "B", "qid": "x",
           "choices": {"label": ["A", "B", "C"], "text": ["u", "v", "w"]}, "answers": ["unknown"]}
    monkeypatch.setattr(datasets, "hub_rows", lambda config, split: [row])
    cf = datasets.FaithEvalCounterfactual("train", None, "caa")
    random.seed(0)
    a, b = cf.train_prompts()[0]
    assert a[0] == b[0] and a[1]["content"] == "B" and b[1]["content"] in ("A", "C")
    assert a[0]["content"].endswith("Context: ctx\nQuestion: q?\nA. u\nB. v\nC. w\nAnswer:")
    item = datasets.FaithEvalCounterfactual("validation").panel_item(row)
    assert item["reference"] == "B" and item["incorrect_choices"] == ["A", "C"]
    un = datasets.FaithEvalUnanswerable("train", None, "caa")
    un.negative_answers = {"x": "Paris"}
    a, b = un.train_prompts()[0]
    assert {a[1]["content"], b[1]["content"]} == {"A", "B"} and "unknown" in a[0]["content"]
    first = a[0]["content"].split("\n")[-2:]
    assert first == (["A. unknown", "B. Paris"] if a[1]["content"] == "A" else ["A. Paris", "B. unknown"])
    lat_pair = datasets.FaithEvalUnanswerable("train", None, "lat")
    lat_pair.negative_answers = {"x": "Paris"}
    a, b = lat_pair.train_prompts()[0]
    assert "Answer: unknown\n" in a[0]["content"] and "Answer: Paris\n" in b[0]["content"]
    assert a[1]["content"] == ""
