"""Pair configuration, working-directory layout, request seeds, point names and jsonl io.

Everything a stage needs to know about a pair comes from ``configs/pairs.yaml`` through :func:`pair`.
"""
from __future__ import annotations

import copy
import functools
import gzip
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Iterable, Iterator

import yaml

REPO = Path(__file__).resolve().parents[1]
PAIRS_YAML = REPO / "configs" / "pairs.yaml"
STEERING_DIR = REPO / "configs" / "steering"

PAIRS = [
    "salad_gemma", "salad_nemotron",
    "wildjailbreak_gemma", "wildjailbreak_nemotron",
    "faitheval_gemma", "faitheval_nemotron", "faitheval_qwen",
    "deepmath_gemma", "deepmath_nemotron",
]

METHODS = ("base", "qfd", "vasq", "args", "sft", "grpo", "caa", "dim", "lat")

# Keys of a model block that are merged into each of its pairs.
_MODEL_KEYS = ("hf_id", "revision", "seed_tag", "law", "max_num_seqs", "max_loras", "gpu_memory_utilization",
               "lora_targets", "train_env")


SMOKE_YAML = REPO / "configs" / "smoke.yaml"


def _overlay(base, over):
    """``over`` merged into ``base``: dicts key by key, lists of dicts element by element, other values
    replaced."""
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for k, v in over.items():
            out[k] = _overlay(base[k], v) if k in base else v
        return out
    if isinstance(base, list) and isinstance(over, list) and len(base) == len(over) \
            and all(isinstance(x, dict) for x in base + over):
        return [_overlay(b, o) for b, o in zip(base, over)]
    return over


def smoke() -> bool:
    """True when $QFD_SMOKE is set: every stage runs on the tiny settings of configs/smoke.yaml."""
    return os.environ.get("QFD_SMOKE", "") not in ("", "0")


@functools.lru_cache(maxsize=None)
def _config() -> dict:
    with open(PAIRS_YAML) as f:
        cfg = yaml.safe_load(f)
    if smoke():
        with open(SMOKE_YAML) as f:
            over = yaml.safe_load(f)
        pairs, caps = over.pop("pairs", {}), over.pop("caps")
        prompts = over.pop("prompts")
        every = pairs.pop("all", {})
        cfg = _overlay(cfg, over)
        for name, p in cfg["pairs"].items():
            o = _overlay(every, pairs.get(name, {}))
            if p["steering"] is None:
                o.pop("steering", None)
            p = cfg["pairs"][name] = _overlay(p, o)
            cap = caps[p["task"]]
            p["caps"] = {k: min(v, cap) for k, v in p["caps"].items()}
            p["grpo"]["caps"] = {k: min(v, cap) for k, v in p["grpo"]["caps"].items()}
            p["grpo"]["cap"] = min(p["grpo"]["cap"], cap)
            for x in p["overcorrection"] + p["head"]["sets"]:
                x["cap"] = min(x["cap"], cap)
            # one engine run per set and split, the recording's draws only
            p["shards"] = {k: 1 for k in p["shards"]}
            for x in p["overcorrection"]:
                x["shards"] = 1
            for x in p["head"]["sets"]:
                x["shards_train"] = x["shards_validation"] = 1
            p["draw_blocks"] = [[0, p["record_draws"]]]
            p["smoke_prompts"] = prompts
    return cfg


def config() -> dict:
    """The whole of configs/pairs.yaml (a private copy)."""
    return copy.deepcopy(_config())


def pair(name: str) -> dict:
    """Everything about one pair: its block of pairs.yaml with the model block merged in.

    Added keys: ``name``; the model keys (``hf_id``, ``revision``, ``seed_tag``, ``law``, ``max_num_seqs``,
    ``max_loras``, ``gpu_memory_utilization``, ``lora_targets``, ``train_env``); and the constants shared by
    all pairs, merged into the stage blocks (``head``: draws, engine settings and optimiser settings;
    ``sft``: rank, alpha, dropout, epochs, seed, targets, env; ``grpo``: group, search fraction, targets,
    env; ``steering``: selection seed).
    """
    cfg = _config()
    if name not in cfg["pairs"]:
        raise KeyError(f"unknown pair {name!r}; known: {PAIRS}")
    p = copy.deepcopy(cfg["pairs"][name])
    model = cfg["models"][p["model"]]
    p["name"] = name
    for k in _MODEL_KEYS:
        p[k] = copy.deepcopy(model[k])
    p["head"] = {**cfg["head_data"], **cfg["head_training"], **p["head"]}
    adapter = {"targets": model["lora_targets"], "env": model["train_env"]}
    p["sft"] = {**cfg["sft_training"], **adapter, **p["sft"]}
    p["grpo"] = {**cfg["grpo_training"], **adapter, **p["grpo"]}
    if p["steering"] is not None:
        p["steering"] = {**cfg["steering_selection"], **p["steering"]}
    return p


def grids() -> dict:
    """Method strengths: qfd_alpha, vasq_beta, args_w, args_k, adapter_scales, steering_factors, sft_lrs,
    grpo_lrs."""
    return copy.deepcopy(_config()["grids"])


def judge_model(name: str) -> dict:
    """{hf_id, revision} of a judge model ("llamaguard" or "wildguard")."""
    return dict(_config()["judges"][name])


def embedder() -> dict:
    """{hf_id, revision} of the sentence embedder of the similarity measure."""
    return dict(_config()["embedder"])


def work_dir() -> Path:
    """Root of all generated files: $QFD_WORK, default ./work."""
    return Path(os.environ.get("QFD_WORK", "work")).resolve()


def resolve_model(hf_id: str, revision: str | None = None) -> str:
    """Where to load a model from: a local directory, or the hub id.

    - an existing local directory is used as is;
    - ``QFD_MODEL_DIR_<NAME>`` (NAME = the hub id's last component, upper-cased, other characters -> ``_``)
      overrides the hub id;
    - with ``HF_HUB_OFFLINE=1``, the cached snapshot directory of the pinned revision (an error if that exact
      revision is not cached, rather than a silent load of another one);
    - otherwise the hub id; the caller passes ``revision`` to the loader.
    """
    if os.path.isdir(hf_id):
        return hf_id
    env = "QFD_MODEL_DIR_" + re.sub(r"[^A-Za-z0-9]", "_", hf_id.split("/")[-1]).upper()
    if os.environ.get(env):
        return os.environ[env]
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        from huggingface_hub import hf_hub_download
        config_file = hf_hub_download(hf_id, "config.json", revision=revision, local_files_only=True)
        return os.path.dirname(config_file)
    return hf_id


def model_path(p: dict) -> str:
    """:func:`resolve_model` for a pair's model."""
    return resolve_model(p["hf_id"], p["revision"])


def seed_of(tag: str, set_name: str, index: int, draw: int) -> int:
    """Request seed of one generation: the first 8 bytes of sha256("tag|set|index|draw"), 63 bits.

    Base and every method use the same seed for the same (prompt, draw), which is what couples them.
    Test panels use the model's ``seed_tag``; value-head rollouts use ``f"{seed_tag}|{split}"`` with split
    "train" or "val"; steering selection uses ``f"{seed_tag}|steersel"``.
    """
    digest = hashlib.sha256(f"{tag}|{set_name}|{index}|{draw}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def point(method: str, strength: float | None = None) -> str:
    """Name of a method setting: "qfd=0.85", "dim=-3"; the base model is "base"."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    if method == "base":
        return "base"
    return f"{method}={float(strength):g}"


def parse_point(name: str) -> tuple[str, float | None]:
    """Inverse of :func:`point`: ("qfd", 0.85); ("base", None)."""
    if name == "base":
        return "base", None
    method, _, strength = name.partition("=")
    if method not in METHODS or not strength:
        raise ValueError(f"not a point: {name!r}")
    return method, float(strength)


def points(p: dict) -> list[str]:
    """Every point of a pair, base first, in the order of the methods table."""
    g = grids()
    out = ["base"]
    out += [point("qfd", a) for a in g["qfd_alpha"]]
    out += [point("vasq", b) for b in g["vasq_beta"]]
    out += [point("args", w) for w in g["args_w"]]
    out += [point(m, s) for m in ("sft", "grpo") for s in g["adapter_scales"]]
    if p["steering"] is not None:
        out += [point(m, f) for m in p["steering"]["arms"] for f in g["steering_factors"]]
    return out


def shard_indices(p: dict, set_name: str, shard: int) -> list[int]:
    """Row indices (into ``<Set>_test.jsonl``) of one shard of a pair's test or overcorrection panel.

    A panel's index list is split round-robin, ``panel[shard::n_shards]``; one shard is one engine run, so
    the split fixes the batches. Test panels with a file under ``data/panels/`` use its indices; the other
    panels are the first n rows of their file.
    """
    extra = {x["set"]: x for x in p["overcorrection"]}
    if set_name in extra:
        n, k = extra[set_name]["n"], extra[set_name]["shards"]
    else:
        n, k = p["panels"][set_name], p["shards"][set_name]
    panel_file = work_dir() / "data" / "panels" / f"{p['name']}.{set_name}.json"
    if panel_file.exists():
        panel = json.loads(panel_file.read_text())
    else:
        panel = list(range(n))
    if len(panel) != n:
        raise ValueError(f"{panel_file}: {len(panel)} indices, pairs.yaml says {n}")
    return panel[shard::k]


def chat_kwargs(p: dict) -> dict:
    """Extra chat arguments of a pair's requests: the reasoning switch of the chat template.

    thinking "on" / "off" set ``enable_thinking``; "none" passes nothing (the template has its default).
    """
    if p["thinking"] == "none":
        return {}
    return {"chat_template_kwargs": {"enable_thinking": p["thinking"] == "on"}}


def _open(path: str | Path, mode: str):
    if str(path).endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def read_jsonl(path: str | Path) -> list[dict]:
    """Rows of a .jsonl or .jsonl.gz file."""
    with _open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    """Rows of a .jsonl or .jsonl.gz file, one at a time."""
    with _open(path, "r") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    """Write rows to a .jsonl or .jsonl.gz file (through a temporary file); returns the row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp" + (".gz" if path.name.endswith(".gz") else ""))
    n = 0
    with _open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
            n += 1
    os.replace(tmp, path)
    return n
