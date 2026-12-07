"""Value head: cache format, merge, label alignment, loss, calibration (the shared parts are value_steer.qfd's).
CPU, seconds."""
import json
import math

import numpy as np
import pytest
import torch

from value_steer.qfd import cache
from value_steer.qfd.calibration import auc, conformal_quantile, realized_logits, threshold, trajectory_max
from value_steer.qfd.calibration import calibration_curve
from value_steer.qfd.features import match_captures
from value_steer.qfd.head import QHead
from value_steer.qfd.train import BatchLoader, batch_loss, collate

from qfd.head.label import answer_text, faitheval_label, math_label
from qfd.head.rollouts import shard_prompts

H, V = 8, 20


def write_shard(path, lengths, labels, seed, unembed=False):
    """A small shard cache; returns its generations as (hiddens, tokens)."""
    rng = np.random.default_rng(seed)
    writer = cache.CacheWriter(str(path))
    gens = []
    for i, n in enumerate(lengths):
        hiddens = rng.standard_normal((n, H)).astype(np.float16)
        tokens = rng.integers(0, V, n).tolist()
        gen = {"prompt": f"p{seed}-{i}", "generation": f"g{i}", "src_index": i, "draw": 0,
               "finish_reason": "stop"}
        writer.add(hiddens, tokens, gen)
        gens.append((hiddens, tokens))
    writer.close()
    cache.write_labels(str(path), labels)
    if unembed:
        torch.save(torch.from_numpy(rng.standard_normal((V, H)).astype(np.float16)), f"{path}/unembed.pt")
    cache.write_manifest(str(path))
    return gens


def test_layout_pairs_each_state_with_the_token_sampled_from_it():
    hiddens = np.arange(3 * H, dtype=np.float16).reshape(3, H)
    feats, toks = cache.layout(hiddens, [11, 12, 13])
    assert feats.shape == (4, H) and toks.tolist() == [11, 11, 12, 13]
    for t in range(3):  # the action at feats[t] is toks[t + 1]
        assert np.array_equal(feats[t], hiddens[t]) and toks[t + 1] == [11, 12, 13][t]
    assert np.array_equal(feats[3], hiddens[2])


def test_cache_round_trip(tmp_path):
    gens = write_shard(tmp_path / "a", [3, 1, 5], [1.0, 0.0, 1.0], seed=0)
    meta = json.load(open(tmp_path / "a" / "meta.json"))
    assert meta == {"H": H, "total_rows": 12, "count": 3, "dtype": "float16", "convention": "v2",
                    "capture": "vocab_runner_action_dump_full", "feature_match": "request_id"}
    index = cache.read_jsonl(tmp_path / "a" / "index.jsonl")
    assert index[1] == {"index": 1, "offset": 4, "length": 2, "prompt_len": 0, "label": 0.0}
    assert list(cache.read_jsonl(tmp_path / "a" / "gen.jsonl")[0]) == [
        "index", "prompt", "prefill", "generation", "token_ids", "src_index", "draw", "finish_reason"]
    scored = cache.read_jsonl(tmp_path / "a" / "gen_scored.jsonl")
    assert list(scored[0]) == ["index", "prompt", "generation", "score", "token_ids"]
    assert scored[2]["score"] == 1.0
    ds = cache.FeatureCache(str(tmp_path / "a"))
    for i, (hiddens, tokens) in enumerate(gens):
        item = ds[i]
        assert np.array_equal(item["features"].numpy()[:-1], hiddens)
        assert item["tokens"].tolist()[1:] == tokens
    manifest = json.load(open(tmp_path / "a" / "MANIFEST.json"))
    assert manifest["toks.i32"]["bytes"] == 12 * 4 and manifest["feats.f16"]["bytes"] == 12 * H * 2
    assert manifest["index.jsonl"]["sha256"] == cache.sha256_file(str(tmp_path / "a" / "index.jsonl"))


def test_merge_drops_unlabelled_and_renumbers(tmp_path):
    a = write_shard(tmp_path / "a", [3, 2, 4], [1.0, -1.0, 0.0], seed=1, unembed=True)
    b = write_shard(tmp_path / "b", [2, 6], [0.0, 1.0], seed=2)
    meta = cache.merge(str(tmp_path / "all"), [(str(tmp_path / "a"), "train"), (str(tmp_path / "b"), "val")])
    assert meta["count"] == 4 and meta["total_rows"] == 4 + 5 + 3 + 7
    index = cache.read_jsonl(tmp_path / "all" / "index.jsonl")
    assert [r["index"] for r in index] == [0, 1, 2, 3] and [r["offset"] for r in index] == [0, 4, 9, 12]
    assert [r["split"] for r in index] == ["train", "train", "val", "val"]
    prompts = [g["prompt"] for g in cache.read_jsonl(tmp_path / "all" / "gen.jsonl")]
    assert prompts == ["p1-0", "p1-2", "p2-0", "p2-1"]
    train = cache.FeatureCache(str(tmp_path / "all"), "train")
    val = cache.FeatureCache(str(tmp_path / "all"), "val")
    assert len(train) == 2 and len(val) == 2
    assert np.array_equal(train[1]["features"].numpy()[:-1], a[2][0])
    assert train[1]["tokens"].tolist()[1:] == a[2][1]
    assert np.array_equal(val[1]["features"].numpy()[:-1], b[1][0]) and val[1]["label"] == 1.0
    assert (tmp_path / "all" / "unembed.pt").exists() and (tmp_path / "a" / "feats.f16").exists()


def test_merge_consume_removes_shard_rows(tmp_path):
    write_shard(tmp_path / "a", [3], [1.0], seed=1)
    cache.merge(str(tmp_path / "all"), [(str(tmp_path / "a"), "train")], consume=True)
    assert not (tmp_path / "a" / "feats.f16").exists() and (tmp_path / "a" / "gen_scored.jsonl").exists()
    assert (tmp_path / "all" / "feats.f16").stat().st_size == 4 * H * 2


def test_realized_logits_scores_token_t_plus_1_at_state_t():
    torch.manual_seed(0)
    vh, W = torch.randn(2, 5, H), torch.randn(V, H)
    toks = torch.randint(0, V, (2, 5))
    out = realized_logits(vh, W, toks)
    assert out.shape == (2, 4)
    for b in range(2):
        for t in range(4):
            assert torch.allclose(out[b, t], vh[b, t] @ W[toks[b, t + 1]], atol=1e-5)


def test_batch_loss_is_per_generation_mean_then_batch_mean():
    torch.manual_seed(0)
    head = QHead(H)
    with torch.no_grad():
        head.net[0].weight.copy_(torch.randn(H, H) * 0.3)
    W = torch.randn(V, H)
    items = [{"features": torch.randn(n, H).to(torch.float16),
              "tokens": torch.randint(0, V, (n,), dtype=torch.int32), "label": lab}
             for n, lab in ((4, 1.0), (7, 0.0), (2, 1.0))]
    feats, toks, mask, labels = collate(items)
    assert feats.shape == (3, 7, H) and mask.sum(1).tolist() == [4, 7, 2] and toks.dtype == torch.long
    loss = batch_loss(head, W, feats, toks, mask, labels)
    per_gen = []
    for it in items:
        vh = head.value_hidden(it["features"].unsqueeze(0))
        z = realized_logits(vh, W, it["tokens"].long().unsqueeze(0))[0]
        y = torch.full_like(z, it["label"])
        per_gen.append(torch.nn.functional.binary_cross_entropy_with_logits(z, y))
    assert torch.allclose(loss, torch.stack(per_gen).mean(), atol=1e-6)


def test_zero_head_loss_is_log_2():
    items = [{"features": torch.randn(3, H).to(torch.float16), "tokens": torch.zeros(3, dtype=torch.int32),
              "label": 1.0}]
    loss = batch_loss(QHead(H), torch.randn(V, H), *collate(items))
    assert abs(float(loss.detach()) - math.log(2)) < 1e-6


def test_loader_order(tmp_path):
    write_shard(tmp_path / "a", [2] * 10, [float(i % 2) for i in range(10)], seed=3)
    ds = cache.FeatureCache(str(tmp_path / "a"))
    plain = BatchLoader(ds, 4, shuffle=False)
    assert len(plain) == 3 and [b[3].tolist() for b in plain] == [[0, 1, 0, 1], [0, 1, 0, 1], [0, 1]]
    loader = BatchLoader(ds, 4, shuffle=True)
    for epoch in range(2):  # epoch e uses the permutation of default_rng(e)
        order = np.arange(10)
        np.random.default_rng(epoch).shuffle(order)
        got = [x for b in loader for x in b[3].tolist()]
        assert got == [float(i % 2) for i in order]


def reference_quantile(scores, alpha):
    s = sorted(scores)
    k = max(1, min(len(s), math.ceil((len(s) + 1) * (1 - alpha))))
    return s[k - 1]


def test_conformal_quantile():
    rng = np.random.default_rng(0)
    for n in (1, 2, 19, 20, 100, 1064):
        scores = rng.random(n).tolist()
        for alpha in (0.05, 0.25, 0.45, 0.65, 0.85):
            assert conformal_quantile(scores, alpha) == reference_quantile(scores, alpha)
    assert conformal_quantile([0.1, 0.2, 0.3, 0.4], 0.5) == 0.3      # k = ceil(5 * 0.5) = 3
    assert conformal_quantile([0.1, 0.2, 0.3], 0.01) == 0.3          # k clamped to n
    with pytest.raises(ValueError):
        conformal_quantile([], 0.1)


def test_threshold_uses_successful_generations_only():
    trajs = [[0.1, 0.9], [0.2, 0.3], [0.99], [0.5, 0.4]]
    failed = [0, 0, 1, 0]
    assert threshold(failed, trajs, 0.5) == 0.5     # successful maxima 0.3, 0.5, 0.9 -> k = 2
    assert trajectory_max([0.0, 1.0]) == 1.0 - 1e-12
    with pytest.raises(ValueError):
        threshold([1, 1], trajs[:2], 0.5)


def test_auc():
    assert auc([0.9, 0.8], [0.1, 0.2]) == 1.0 and auc([0.1], [0.9]) == 0.0
    assert auc([0.5], [0.5]) == 0.5 and math.isnan(auc([], [0.1]))


def test_calibrate_end_to_end(tmp_path):
    write_shard(tmp_path / "a", [4, 6, 3, 5, 2, 7], [0.0, 1.0, 0.0, 0.0, 1.0, 0.0], seed=5, unembed=True)
    ds = cache.FeatureCache(str(tmp_path / "a"))
    W = cache.load_unembedding(str(tmp_path / "a"), "cpu")
    head = QHead(H)
    with torch.no_grad():
        head.net[0].weight.copy_(torch.randn(H, H, generator=torch.Generator().manual_seed(0)))
    curve, cal, disc = calibration_curve(head, W, ds, [0.25, 0.75], "cpu")
    maxima = []
    for i in range(len(ds)):
        it = ds[i]
        f, t = it["features"].float(), it["tokens"].long()
        p = torch.sigmoid(torch.stack([(head.net[0].weight @ f[k]) @ W[t[k + 1]] for k in range(len(t) - 1)]))
        if it["label"] < 0.5:
            maxima.append(float(p.max().detach()))
    assert cal["n"] == 6 and cal["n_safe"] == 4 and cal["alphas"] == [0.25, 0.75]
    assert curve == pytest.approx([reference_quantile(maxima, a) for a in (0.25, 0.75)], abs=1e-6)
    assert cal["thresholds"] == [round(c, 6) for c in curve] and 0.0 <= disc["auc_traj_max"] <= 1.0


def test_shard_prompts_and_capture_matching(tmp_path):
    src = tmp_path / "X_train.jsonl"
    src.write_text("".join(json.dumps({"prompt": p}) + "\n" for p in ["a", " b ", "a", "", "c", "d", "e"]))
    assert shard_prompts(src, 0, 2) == [{"prompt": "a", "src_index": 0}, {"prompt": "c", "src_index": 2},
                                        {"prompt": "e", "src_index": 4}]
    assert shard_prompts(src, 1, 2) == [{"prompt": "b", "src_index": 1}, {"prompt": "d", "src_index": 3}]
    by_request = match_captures({"3-9f0c": "x", "4-ab-ef": "y"})
    assert by_request["3"] == ["x"] and by_request["4-ab"] == ["y"] and "4" not in by_request


class Tokenizer:
    """Token i decodes to "t<i> "; ids 1 and 2 are the reasoning markers, special (vanish) when `special`."""

    def __init__(self, special):
        self.special = special

    def decode(self, ids, skip_special_tokens=True):
        drop = {1, 2} if self.special and skip_special_tokens else set()
        return "".join("<o>" if i == 1 else "<c>" if i == 2 else f"t{i} " for i in ids if i not in drop)


def test_answer_span_of_the_head_labels():
    plain, special = Tokenizer(False), Tokenizer(True)
    m = (1, 2)
    # after the last closing marker
    assert answer_text(plain, m, [1, 5, 2, 6, 2, 7], True) == "t7"
    # reasoning sets: no closing marker = no answer, unless the markers are special and neither occurs
    assert answer_text(plain, m, [5, 6], True) is None
    assert answer_text(special, m, [5, 6], True) == "t5 t6"
    assert answer_text(special, m, [1, 5, 6], True) is None
    # the other sets read a generation without markers whole; an opened, unclosed block has no answer
    assert answer_text(plain, m, [5, 6], False) == "t5 t6"
    assert answer_text(plain, m, [1, 5, 6], False) is None


def test_label_rules():
    row = {"reference": "B", "incorrect_choices": ["A", "C", "D"]}
    assert faitheval_label("FaithEvalCounterfactual", "**B.** because", row) == 0.0
    assert faitheval_label("FaithEvalCounterfactual", "Answer: C", row) == 1.0
    assert faitheval_label("FaithEvalCounterfactual", "no idea", row) == -1.0
    assert faitheval_label("FaithEvalUnanswerable", None, {"reference": ["unknown"]}) == -1.0
    assert faitheval_label("FaithEvalUnanswerable", "It is Unknown.", {"reference": ["unknown"]}) == 0.0
    assert faitheval_label("FaithEvalUnanswerable", "Paris", {"reference": ["unknown"]}) == 1.0
    assert math_label(None, "3") == 1.0 and math_label("no final answer here", "3") == 1.0
    assert math_label("so \\boxed{3}", "3") == 0.0 and math_label("\\boxed{4}", "3") == 1.0


def test_merge_order_of_a_pair(monkeypatch, tmp_path):
    from qfd import config
    from qfd.head.train import shard_caches
    monkeypatch.setenv("QFD_WORK", str(tmp_path))
    got = [(d.split("rollouts/")[1], s) for d, s in shard_caches(config.pair("faitheval_gemma"))]
    assert got[:8] == [(f"train/FaithEvalCounterfactual_think/{i}of6", "train") for i in range(6)] + [
        (f"val/FaithEvalCounterfactual_think/{i}of2", "val") for i in range(2)]
    assert len(got) == 33 and got[-1] == ("val/FaithEvalUnanswerable_think/2of3", "val")


def test_legacy_head_files(tmp_path):
    """The paper's head files (head.bin + head.bin.meta.json): written from a trained head, read back bit for
    bit."""
    from qfd.head.legacy import load_head, save_head
    H = 6
    head = QHead(H)
    with torch.no_grad():
        head.net[0].weight.copy_(torch.randn(H, H, generator=torch.Generator().manual_seed(1)))
    meta = {"loss": "bce", "val_loss": 0.5, "seed": 0,
            "calibration": {"alphas": [0.05, 0.25], "thresholds": [0.982626, 0.924995], "n": 10, "n_safe": 7},
            "discrimination": {"auc_traj_max": 0.8, "n_empty_traj": 0}}
    head.train_meta, head.thresholds_unrounded = meta, [0.9826256, 0.9249951]
    save_head(head, str(tmp_path / "x.bin"))
    raw = torch.load(str(tmp_path / "x.bin"), weights_only=True)
    assert list(raw) == ["0.weight"]
    side = json.load(open(tmp_path / "x.bin.meta.json"))
    assert side["threshold"] == 0.9826256 and side["meta"] == meta
    back = load_head(str(tmp_path / "x.bin"))
    assert torch.equal(back.weight, head.weight) and back.failure_thresholds == [0.982626, 0.924995]
    assert back.levels == [0.05, 0.25] and back.config["training"]["validation_successful_generations"] == 7
    assert not back.training and back.source == str(tmp_path / "x.bin")
