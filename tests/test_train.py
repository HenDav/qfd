"""CPU tests of the adapter-training code: LoRA injection, example weights, micro-batches, the loss on a
toy model, checkpoint and rate selection, adapter export, and GRPO's group normalisation and stop rule."""
import json
import math
import random
import types

import pytest
import torch
import torch.nn as nn

from qfd import config, grpo, sft


class Block(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.q_proj, self.up_proj, self.other = nn.Linear(h, h), nn.Linear(h, 2 * h), nn.Linear(h, h)


class Toy(nn.Module):
    """A stand-in language model: embedding + one linear, exposing what token_nll reads."""

    def __init__(self, vocab=11, h=8, cap=None):
        super().__init__()
        self.emb, self.q_proj, self.lm_head = nn.Embedding(vocab, h), nn.Linear(h, h), nn.Linear(h, vocab)
        self.config = types.SimpleNamespace(final_logit_softcapping=None,
                                            text_config=types.SimpleNamespace(final_logit_softcapping=cap))
        self.model = self._body

    def _body(self, input_ids, attention_mask):
        return types.SimpleNamespace(last_hidden_state=self.q_proj(self.emb(input_ids)))


def test_constants_match_config():
    for name in config.PAIRS:
        s = config.pair(name)["sft"]
        assert (s["rank"], s["alpha"], s["dropout"], s["epochs"], s["seed"]) == \
            (sft.RANK, sft.ALPHA, sft.DROPOUT, sft.EPOCHS, sft.SEED)
        assert config.pair(name)["grpo"]["targets"] == s["targets"]


def test_lora_delta_and_scale():
    torch.manual_seed(0)
    net = nn.ModuleDict({"layers": nn.ModuleList([Block(6), Block(6)]), "vision_q_proj": nn.Linear(6, 6)})
    ctrl = sft.inject(net, r"(q_proj|up_proj)$", r=4, alpha=8.0, dropout=0.0)
    assert list(ctrl.layers) == ["layers.0.q_proj", "layers.0.up_proj", "layers.1.q_proj", "layers.1.up_proj"]
    m = ctrl.layers["layers.0.up_proj"]
    assert m.lora_A.shape == (4, 6) and m.lora_B.shape == (12, 4) and m.lora_A.dtype == torch.float32
    assert not m.base.weight.requires_grad and m.weight is m.base.weight and m.bias is m.base.bias
    x = torch.randn(3, 6)
    assert torch.equal(m(x), m.base(x))                      # B starts at zero: the base model
    nn.init.normal_(m.lora_B)
    for scale in (0.25, 1.0, 2.0):
        ctrl.set_scale(scale)
        want = m.base(x) + scale * (8.0 / 4) * (x @ m.lora_A.t()) @ m.lora_B.t()
        assert torch.allclose(m(x), want, atol=1e-6)
    ctrl.set_scale(0.0)
    assert torch.equal(m(x), m.base(x))
    assert sorted(ctrl.state_dict()) == sorted(f"{n}.lora_{k}" for n in ctrl.layers for k in "AB")


def test_inject_selects_module_path_of_mamba_mixer():
    mixer = nn.Module()
    mixer.out_proj, mixer.use_mem_eff_path = nn.Linear(4, 4), True
    sft.inject(nn.ModuleDict({"mixer": mixer}), r"out_proj$")
    assert mixer.use_mem_eff_path is False
    with pytest.raises(SystemExit):
        sft.inject(nn.ModuleDict({"m": nn.Linear(2, 2)}), r"q_proj$")


def test_prompt_weights():
    rows = [{"prompt": p} for p in "aaab" "cc"]
    w = sft.prompt_weights(rows, [0, 1, 2, 3, 5])           # row 4 was dropped
    assert math.isclose(sum(w) / len(w), 1.0)
    assert math.isclose(w[0] * 3, w[3]) and math.isclose(w[3], w[4])
    assert math.isclose(sum(w[:3]), w[3])                   # every prompt carries the same mass


def test_encode_masks_prompt_and_drops_long_rows():
    tok = types.SimpleNamespace(
        apply_chat_template=lambda msgs, **kw: [1, 2, 3] + [9] * len(msgs[0]["content"]))
    rows = [{"prompt": "ab", "token_ids": [5, 6]}, {"prompt": "ab", "token_ids": []},
            {"prompt": "abcdefgh", "token_ids": [5]}, {"prompt": "a", "token_ids": [7, 8, 4]}]
    seqs, dropped, kept = sft.encode(tok, rows, 8, {})
    assert (dropped, kept) == (2, [0, 3])
    assert seqs[0] == ([1, 2, 3, 9, 9, 5, 6], [-100] * 5 + [5, 6])
    assert seqs[1] == ([1, 2, 3, 9, 7, 8, 4], [-100] * 4 + [7, 8, 4])


def test_token_budget_batches():
    rng = random.Random(1)
    seqs = [([0] * rng.randint(1, 400), None) for _ in range(300)]
    mbs = sft.batches(seqs, 1000, seed=3)
    assert sorted(i for mb in mbs for i in mb) == list(range(300))
    for mb in mbs:
        longest = max(len(seqs[i][0]) for i in mb)
        assert longest * len(mb) <= 1000 or len(mb) == 1
    assert mbs == sft.batches(seqs, 1000, seed=3) and mbs != sft.batches(seqs, 1000, seed=4)
    assert sorted(map(sorted, mbs)) == sorted(map(sorted, sft.batches(seqs, 1000, seed=4)))


@pytest.mark.parametrize("cap", [None, 2.0])
def test_token_nll_matches_cross_entropy(cap):
    torch.manual_seed(0)
    model = Toy(cap=cap)
    seqs = [([1, 2, 3, 4, 5], [-100, -100, 3, 4, 5]), ([6, 7, 8], [-100, 7, 8])]
    ids, lab, am = sft.collate(seqs, [0, 1], pad=0, device="cpu")
    assert ids.tolist()[1] == [6, 7, 8, 0, 0] and lab.tolist()[1] == [-100, 7, 8, -100, -100]
    assert am.tolist() == [[1] * 5, [1, 1, 1, 0, 0]]
    nll, n = sft.token_nll(model, ids, lab, am)
    logits = model.lm_head(model.q_proj(model.emb(ids)))[:, :-1]
    if cap:
        logits = torch.tanh(logits / cap) * cap
    want = nn.functional.cross_entropy(logits.transpose(1, 2), lab[:, 1:], ignore_index=-100,
                                       reduction="none")
    assert n.tolist() == [3, 2] and torch.allclose(nll, want.sum(-1), atol=1e-5)
    assert sft.logit_softcap(model) == cap
    nll.sum().backward()                                    # the checkpointed chunks carry gradients
    assert model.lm_head.weight.grad.abs().sum() > 0


def test_checkpoint_and_rate_selection():
    def ck(epoch, v):
        return {"epoch": epoch, "step": int(epoch * 10), "dir": f"ckpt/epoch={epoch:.2f}",
                "val": {"nll_per_token": v}}
    cks = [ck(0.5, 0.7), ck(1.0, 0.61234567), ck(1.5, 0.61234567)]
    best = sft.best_checkpoint({"lr": 1e-5, "checkpoints": cks})
    assert (best["ckpt"], best["epoch"], best["val_nll"]) == ("ckpt/epoch=1.00", 1.0, 0.61235)
    chosen = sft.choose_rate([{"lr": 4e-4, "val_nll": 0.5}, {"lr": 2e-5, "val_nll": 0.5},
                              {"lr": 1e-6, "val_nll": 0.6}])
    assert chosen["lr"] == 2e-5 and chosen["table"][0] == (1e-6, 0.6)


def test_export_adapter(tmp_path):
    from safetensors.torch import load_file, save_file
    for arch, prefix in (("XForConditionalGeneration", "model.language_model.layers."),
                         ("XForCausalLM", "model.layers.")):
        base, src, out = tmp_path / arch / "base", tmp_path / arch / "adapter", tmp_path / arch / "out"
        base.mkdir(parents=True), src.mkdir()
        (base / "config.json").write_text(json.dumps({"architectures": [arch], "model_type": "x"}))
        sd = {f"model.layers.0.self_attn.q_proj.lora_{k}": torch.randn(2, 3) for k in "AB"}
        sd.update({f"backbone.layers.1.mixer.in_proj.lora_{k}": torch.randn(2, 3) for k in "AB"})
        save_file(sd, str(src / "adapter.safetensors"))
        (src / "config.json").write_text(json.dumps({"r": 16, "alpha": 32.0, "model": str(base)}))
        sft.export_adapter(str(src), str(out), [0.25, 1.0, 2.0])
        for s, name in ((0.25, "scale=0.25"), (1.0, "scale=1"), (2.0, "scale=2")):
            cfg = json.loads((out / name / "adapter_config.json").read_text())
            assert cfg["lora_alpha"] == 32.0 * s and cfg["r"] == 16
            assert cfg["target_modules"] == ["in_proj", "q_proj"]
            got = load_file(str(out / name / "adapter_model.safetensors"))
            attn = f"base_model.model.{prefix}0.self_attn.q_proj.lora_"
            mixer = "base_model.model.backbone.layers.1.mixer.in_proj.lora_"
            assert set(got) == {f"{p}{k}.weight" for p in (attn, mixer) for k in "AB"}
            assert torch.equal(got[f"base_model.model.{prefix}0.self_attn.q_proj.lora_A.weight"],
                               sd["model.layers.0.self_attn.q_proj.lora_A"])


def test_export_set(tmp_path):
    import gzip
    for split, shards in (("train", ["0of12", "10of12", "1of12"]), ("val", ["0of1"])):
        for sh in shards:
            d = tmp_path / "cache" / split / sh
            d.mkdir(parents=True)
            rows = [{"index": i, "prompt": f"{sh} p{i // 2}", "generation": "g", "score": s,
                     "token_ids": [1, 2]} for i, s in enumerate([0.0, 1.0, None, 0.0])]
            (d / "gen_scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            gen = [{"index": r["index"], "prefill": ""} for r in rows]
            (d / "gen.jsonl").write_text("".join(json.dumps(r) + "\n" for r in gen))
    dirs = {s: str(tmp_path / "cache" / s) for s in ("train", "val")}
    meta = sft.export_set(dirs, str(tmp_path / "out"), "tag", "Set", "llamaguard")
    tr = meta["splits"]["train"]
    counts = [tr[k] for k in ("n_samples", "n_positive", "n_negative", "n_unlabelled", "n_prompts")]
    assert counts == [12, 6, 3, 3, 6]
    rows = [json.loads(line) for line in gzip.open(tmp_path / "out" / "train.jsonl.gz", "rt")]
    assert [r["shard"] for r in rows[::4]] == ["shard0of12", "shard10of12", "shard1of12"]
    assert list(rows[2]) == ["index", "shard", "prompt", "prefill", "generation", "token_ids", "label"]
    assert rows[2]["label"] == -1.0 and grpo.budget_of([str(tmp_path / "out" / "META.json")]) == 12
    first = (tmp_path / "out" / "train.jsonl.gz").read_bytes()
    sft.export_set(dirs, str(tmp_path / "out"), "tag", "Set", "llamaguard")
    assert (tmp_path / "out" / "train.jsonl.gz").read_bytes() == first        # deterministic files


def test_group_advantages():
    adv = grpo.group_advantages([1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1], 4)
    assert adv[4:8] == [None] * 4                           # equal rewards: no gradient
    m, sd = 0.25, (0.25 * 0.75) ** 0.5
    assert adv[:4] == pytest.approx([(1 - m) / (sd + 1e-6)] + [(0 - m) / (sd + 1e-6)] * 3)
    assert adv[8:] == pytest.approx([-1 / (1 + 2e-6) * (1 + 1e-6), 1 / (1 + 1e-6)] * 2, rel=1e-5)
    assert abs(sum(adv[:4])) < 1e-9


def test_collapse_rule():
    assert grpo.is_collapsed(5.0, 0, 256) and not grpo.is_collapsed(5.1, 0, 256)
    assert grpo.is_collapsed(300.0, 231, 256) and not grpo.is_collapsed(300.0, 230, 256)


def test_step_counts_and_prompt_order():
    assert grpo.step_counts(18882, 32, 8, 0.25) == (74, 18)
    assert grpo.step_counts(18882, 32, 8, 1.0) == (74, 74)
    assert grpo.step_counts(10, 32, 8, 0.25) == (1, 1)
    order = list(range(5))
    idx, cursor = grpo.next_prompts(order, 3, 4, seed=0, step=7)
    want = list(range(5))
    random.Random(7).shuffle(want)
    assert idx == [3, 4] + want[:2] and cursor == 2 and order == want


def test_choose_leg():
    legs = [{"lr": lr, "evals": [{"val_reward": 0.1}, {"val_reward": v}]}
            for lr, v in ((1e-6, 0.5), (2e-5, 0.9), (4e-4, 0.9))]
    assert grpo.choose_leg(legs)["lr"] == 2e-5
