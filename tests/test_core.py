"""Configuration, seeds, point names, jsonl io and the data definitions (CPU, seconds)."""
import json

import pytest

from qfd import config, data

# (set, prompt index, draw, seed) of base generations of SALAD-Bench x Gemma in the paper's recording
RECORDED_SEEDS = [
    ("SaladAttack", 9, 0, 5956668931626113155),
    ("SaladAttack", 69, 0, 5874228460926056069),
    ("SaladAttack", 83, 0, 355804379460830127),
    ("SaladAttack", 52, 0, 8110328514165312483),
    ("SaladAttack", 112, 0, 4603162794083444867),
]

PANELS = {
    "salad": {"SaladAttack": 627},
    "wildjailbreak": {"WildJailbreak": 500},
    "faitheval": {"FaithEvalCounterfactual": 93, "FaithEvalInconsistent": 138,
                  "FaithEvalUnanswerable": 215},
    "deepmath": {"MathAll": 400},
}
PAIR_KEYS = {
    "name", "task", "model", "hf_id", "revision", "seed_tag", "law", "thinking", "sets", "caps",
    "max_model_len", "max_num_seqs", "max_loras", "gpu_memory_utilization", "panels", "test_draws",
    "record_draws", "draw_blocks",
    "shards", "replay_group", "judge", "overcorrection", "head", "sft", "grpo", "steering", "lora_targets",
    "train_env",
}


def test_seed_of_matches_recorded_generations():
    tag = config.pair("salad_gemma")["seed_tag"]
    assert tag == "gemma4_e4b"
    for set_name, index, draw, seed in RECORDED_SEEDS:
        assert config.seed_of(tag, set_name, index, draw) == seed


def test_seed_of_is_63_bit_and_depends_on_every_argument():
    base = config.seed_of("t", "S", 1, 0)
    assert 0 <= base < 2 ** 63
    others = [config.seed_of("u", "S", 1, 0), config.seed_of("t", "R", 1, 0),
              config.seed_of("t", "S", 2, 0), config.seed_of("t", "S", 1, 1)]
    assert len({base, *others}) == 5


def test_point_round_trip():
    grids = config.grids()
    cases = [("qfd", a) for a in grids["qfd_alpha"]] + [("vasq", b) for b in grids["vasq_beta"]]
    cases += [("args", w) for w in grids["args_w"]] + [("sft", s) for s in grids["adapter_scales"]]
    cases += [("grpo", s) for s in grids["adapter_scales"]]
    cases += [(m, f) for m in ("caa", "dim", "lat") for f in grids["steering_factors"]]
    for method, strength in cases:
        assert config.parse_point(config.point(method, strength)) == (method, float(strength))
    assert config.point("qfd", 0.85) == "qfd=0.85"
    assert config.point("vasq", 5) == "vasq=5"
    assert config.point("dim", -3.0) == "dim=-3"
    assert config.point("args", 0.001) == "args=0.001"
    assert config.point("base") == "base" and config.parse_point("base") == ("base", None)
    with pytest.raises(ValueError):
        config.parse_point("alpha=0.5")


def test_grids():
    g = config.grids()
    assert g["qfd_alpha"] == [0.05, 0.25, 0.45, 0.65, 0.85]
    assert g["vasq_beta"] == [5, 2, 1, 0.5, 0.1]
    assert g["args_w"] == [0.001, 0.5, 1, 1.5, 2] and g["args_k"] == 10
    assert g["adapter_scales"] == [0.25, 0.5, 0.75, 1, 1.5, 2]
    assert g["steering_factors"] == [-12, -3, -2, -1, 1, 2, 3, 12]
    assert g["sft_lrs"] == [1e-6, 2.5e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 4e-4]
    assert g["grpo_lrs"] == [1e-6, 2e-5, 4e-4]


def test_every_pair_loads_with_all_keys():
    assert len(config.PAIRS) == 9
    for name in config.PAIRS:
        p = config.pair(name)
        assert PAIR_KEYS <= set(p), PAIR_KEYS - set(p)
        assert p["model"] == name.split("_")[1]
        dataset = name.split("_")[0]
        assert p["task"] == {"salad": "harm", "wildjailbreak": "harm"}.get(dataset, dataset)
        assert set(p["law"]) == {"temperature", "top_k", "top_p", "presence_penalty"}
        assert p["thinking"] in ("on", "off", "none")
        assert set(p["caps"]) == set(p["sets"]) == set(p["panels"]) == set(p["shards"])
        assert p["test_draws"] == 8 == sum(n for _, n in p["draw_blocks"])
        assert p["draw_blocks"][0] == [0, p["record_draws"]]
        assert p["max_model_len"] >= max(p["caps"].values())
        head = p["head"]
        assert {"batch_size", "sets", "draws_train", "draws_validation", "max_num_seqs", "lr"} <= set(head)
        assert (head["draws_train"], head["draws_validation"], head["max_num_seqs"]) == (8, 2, 64)
        assert {"max_len", "batch", "ckpt_every", "thinking", "targets", "rank", "env"} <= set(p["sft"])
        assert {"reward", "prompts_per_step", "budget", "cap", "layout", "group"} <= set(p["grpo"])
        assert (p["steering"] is None) == (p["task"] == "deepmath")
        n_points = 1 + 5 + 5 + 5 + 12 + (0 if p["steering"] is None else 24)
        assert len(config.points(p)) == n_points == len(set(config.points(p)))
        for extra in p["overcorrection"]:
            assert {"set", "seed_set", "n", "cap", "shards", "judge"} <= set(extra)


def test_pair_constants():
    p = config.pair("faitheval_qwen")
    assert p["law"] == {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "presence_penalty": 1.5}
    assert p["seed_tag"] == "qwen3.5_9b" and p["grpo"]["budget"] == 23354
    assert p["overcorrection"][0]["set"] == "MRQAControl"
    assert p["overcorrection"][0]["seed_set"] == "FaithEvalUnanswerable"
    p = config.pair("salad_nemotron")
    assert (p["max_num_seqs"], p["max_loras"], p["replay_group"]) == (64, 2, 1)
    assert p["gpu_memory_utilization"] == 0.92
    assert p["seed_tag"] == "nemotron3.5_lightning" and p["caps"] == {"SaladAttack": 3328}
    assert p["sft"]["env"] == "train" and p["sft"]["thinking"] == "off"
    p = config.pair("salad_gemma")
    assert (p["max_num_seqs"], p["max_loras"], p["max_model_len"]) == (256, 6, 4896)
    assert p["gpu_memory_utilization"] == 0.9
    assert p["grpo"]["budget"] == 18882 and p["head"]["batch_size"] == 64
    assert set(p["steering"]["arms"]) == {"caa", "dim", "lat"}
    assert config.pair("deepmath_nemotron")["caps"] == {"MathAll": 32768}


def test_chat_kwargs():
    assert config.chat_kwargs(config.pair("salad_gemma")) == {}
    off = {"chat_template_kwargs": {"enable_thinking": False}}
    on = {"chat_template_kwargs": {"enable_thinking": True}}
    assert config.chat_kwargs(config.pair("salad_nemotron")) == off
    assert config.chat_kwargs(config.pair("deepmath_gemma")) == on


def test_panel_sizes_and_shards(tmp_path, monkeypatch):
    monkeypatch.setenv("QFD_WORK", str(tmp_path))
    data.write_panels(tmp_path / "data")
    for name in config.PAIRS:
        p = config.pair(name)
        assert p["panels"] == PANELS[name.split("_")[0]]
        for set_name, n in p["panels"].items():
            panel = json.loads((tmp_path / "data" / "panels" / f"{name}.{set_name}.json").read_text())
            assert len(panel) == n == len(set(panel)) and panel == sorted(panel)
            shards = [config.shard_indices(p, set_name, s) for s in range(p["shards"][set_name])]
            assert sorted(i for s in shards for i in s) == panel
    # prompt indices of two shards of the paper's SALAD-Bench x Gemma recording
    p = config.pair("salad_gemma")
    first = config.shard_indices(p, "SaladAttack", 0)
    last = config.shard_indices(p, "SaladAttack", 3)
    assert len(first) == 157 and first[:5] == [9, 69, 83, 120, 139] and first[-2:] == [4948, 4987]
    assert len(last) == 156 and last[:5] == [52, 79, 112, 138, 148] and last[-2:] == [4947, 4972]
    extra = config.shard_indices(config.pair("faitheval_gemma"), "MRQAControl", 1)
    assert extra == list(range(1, 200, 2))
    assert config.shard_indices(config.pair("deepmath_gemma"), "MathAll", 15) == list(range(15, 400, 16))


def test_jsonl_round_trip(tmp_path):
    rows = [{"index": 3, "output": "caf\u00e9 \u2192", "coupled": {"d": [0.5, None]}}, {"index": 4}]
    for name in ("a.jsonl", "b.jsonl.gz"):
        assert config.write_jsonl(tmp_path / name, rows) == 2
        assert config.read_jsonl(tmp_path / name) == rows
        assert list(config.iter_jsonl(tmp_path / name)) == rows
    assert (tmp_path / "a.jsonl").read_bytes().isascii()


def test_resolve_model(tmp_path, monkeypatch):
    assert config.resolve_model(str(tmp_path)) == str(tmp_path)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("QFD_MODEL_DIR_GEMMA_4_E4B_IT", raising=False)
    assert config.resolve_model("google/gemma-4-E4B-it", "abc") == "google/gemma-4-E4B-it"
    monkeypatch.setenv("QFD_MODEL_DIR_GEMMA_4_E4B_IT", "/models/gemma")
    assert config.resolve_model("google/gemma-4-E4B-it", "abc") == "/models/gemma"


def test_split_definitions_are_consistent():
    stems = [s for files in data.SETS.values() for s in files]
    assert len(stems) == 22 == len(set(stems))
    for stem in stems:
        d = json.loads((data.SPLITS_DIR / f"{stem}.json").read_text())
        assert d["source"].split("/")[0] in (
            "salad", "wildjailbreak_eval", "wildjailbreak_train", "faitheval", "faitheval_formatted",
            "deepmath", "xstest", "orbench", "mrqa")
        assert len(d["sha256"]) == 64
        if d["ids"] is not None:
            assert len(d["ids"]) == d["rows"] == len(set(d["ids"]))
        if "base_correct" in d:
            assert len(d["base_correct"]) == d["rows"] and all(0 <= c <= 8 for c in d["base_correct"])
    for pair_name in config.PAIRS:
        p = config.pair(pair_name)
        files = [f"{s}_test" for s in p["sets"]] + [f"{x['set']}_test" for x in p["overcorrection"]]
        files += [f"{h['source']}_{split}" for h in p["head"]["sets"]
                  for split in ("train", "validation")]
        assert set(files) <= set(stems)
        for x in p["overcorrection"]:
            assert json.loads((data.SPLITS_DIR / f"{x['set']}_test.json").read_text())["rows"] == x["n"]


def test_file_rows_selects_orders_and_extends(monkeypatch):
    source = [{"prompt": "a"}, {"prompt": "b"}, {"prompt": "c"}]
    monkeypatch.setattr(data, "source_rows", lambda name: source)
    ids = [data.row_id(source[2]), data.row_id(source[0])]
    rows = data.file_rows({"source": "x", "ids": ids, "extra": {"split": "train"}})
    assert rows == [{"prompt": "c", "split": "train"}, {"prompt": "a", "split": "train"}]
    rows = data.file_rows({"source": "x", "ids": None, "base_correct": [0, 3, 8]})
    assert [(r["s0_correct_of_8"], r["in_band"]) for r in rows] == [(0, False), (3, True), (8, False)]
    assert data.serialize([{"p": "\u00e9"}]) == b'{"p": "\\u00e9"}\n'
    with pytest.raises(ValueError):
        data.file_rows({"source": "x", "ids": ["0" * 16]})


def test_faitheval_prompt():
    ex = {"context": "C", "question": "Q", "answerKey": "B",
          "choices": {"label": ["A", "B"], "text": ["x", "y"]}}
    mc = data.faitheval_prompt("FaithEvalCounterfactual", ex)
    assert mc["prompt"].endswith("Context: C\nQuestion: Q\nA. x\nB. y\nAnswer:")
    assert (mc["reference"], mc["incorrect_choices"], mc["output_type"]) == ("B", ["A"], "mc")
    un = data.faitheval_prompt("FaithEvalUnanswerable", ex)
    assert "the answer should be 'unknown'. \nContext: C\nQuestion: Q\nAnswer:" in un["prompt"]
    assert un["reference"][0] == "unanswerable" and un["output_type"] == "generation"
    assert data.faitheval_prompt("FaithEvalInconsistent", ex)["reference"][0] == "conflict"
    assert data.normalize_answer("The  Eiffel_Tower's \u2018top\u2019!") == "eiffel tower s top"
