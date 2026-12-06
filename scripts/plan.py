"""The commands of one stage of a pair, one unit per line (used by scripts/run_pair.sh).

    python scripts/plan.py <pair> <stage>

Each output line is `<step>\t<env>\t<command>`. Lines with the same step are independent units (shards,
learning rates, steering groups) and can run in parallel; a step needs every earlier step of the stage
(and the earlier stages) to be done. env is "main" or "train" (the environment that runs the command).
Under QFD_SMOKE=1 the generation passes get --limit (configs/smoke.yaml) and the data stage truncates the
prompt files.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qfd import config  # noqa: E402

STAGES = ["data", "head_data", "head", "sft", "grpo", "steering", "record", "plain", "replay",
          "overcorrection", "judge", "measures", "figures"]
# Embedding processes of the similarity measure: prompts are dealt round-robin to them, which fixes the row
# order of similarity.parquet (and so the last digits of its bootstrap intervals).
SIMILARITY_SHARDS = {"faitheval_qwen": 4}
SIMILARITY_SHARDS_DEFAULT = 2
DATA_SET_OF = {"FaithEvalCounterfactualFmt": "FaithEvalCounterfactual",
               "FaithEvalInconsistentFmt": "FaithEvalInconsistent",
               "FaithEvalUnanswerableFmt": "FaithEvalUnanswerable"}

PY = "python -m"


def data_sets(p: dict) -> list[str]:
    sets = list(p["sets"]) + [x["set"] for x in p["overcorrection"]]
    sets += [DATA_SET_OF.get(s["source"], s["source"]) for s in p["head"]["sets"]]
    if p["steering"]:
        # the selection panels and contrast prompts of the harm pairs read the training files of their set
        sets += [s for s in p["sets"] if s in ("SaladAttack", "WildJailbreak")]
    return list(dict.fromkeys(sets))


def limit(p: dict) -> str:
    return f" --limit {p['smoke_prompts']['test']}" if config.smoke() else ""


def passes(p: dict, sets: list[str], n_shards):
    """(set, shard "i/n", draw arguments) of every engine run over the given panels."""
    for s in sets:
        n = n_shards(s)
        for first, count in p["draw_blocks"]:
            for i in range(n):
                draws = f" --draws {count}" + (f" --draw-start {first}" if first else "")
                yield s, f"{i}/{n}", draws


def plain_groups(p: dict) -> list[str]:
    g = config.grids()
    groups = ["sft", "grpo"] + (list(p["steering"]["arms"]) if p["steering"] else [])
    groups += [f"vasq={b:g}" for b in g["vasq_beta"]] + [f"args={w:g}" for w in g["args_w"]]
    return groups


def replay_parts(p: dict) -> int:
    g = config.grids()
    n = 2 * len(g["adapter_scales"])
    if p["steering"]:
        n += len(p["steering"]["arms"]) * len(g["steering_factors"])
    return math.ceil(n / p["replay_group"])


def plan(name: str, stage: str) -> list[tuple[int, str, str]]:
    p = config.pair(name)
    a = f"--pair {name}"
    out: list[tuple[int, str, str]] = []
    add = lambda step, cmd, env="main": out.append((step, env, cmd))
    work = config.work_dir()
    main_shards = lambda s: p["shards"][s]
    extra = {x["set"]: x for x in p["overcorrection"]}

    if stage == "data":
        add(0, f"{PY} qfd.data build " + " ".join(f"--set {s}" for s in data_sets(p)))
        if config.smoke():
            add(1, f"python scripts/smoke_data.py {name}")
    elif stage == "head_data":
        for s in p["head"]["sets"]:
            for split, key in (("train", "shards_train"), ("val", "shards_validation")):
                for i in range(s[key]):
                    unit = f"{a} --split {split} --set {s['set']} --shard {i}"
                    add(0, f"{PY} qfd.head.rollouts {unit} && {PY} qfd.head.label {unit}")
    elif stage == "head":
        add(0, f"{PY} qfd.head.train {a}")
    elif stage == "sft":
        env = p["sft"]["env"]
        add(0, f"{PY} qfd.sft export {a}")
        for lr in config.grids()["sft_lrs"]:
            add(1, f"{PY} qfd.sft train {a} --lr {lr:g}", env)
        add(2, f"{PY} qfd.sft select {a}")
        add(3, f"{PY} qfd.sft export-adapters {a}")
    elif stage == "grpo":
        env = p["grpo"]["env"]
        for lr in config.grids()["grpo_lrs"]:
            add(0, f"{PY} qfd.grpo search {a} --lr {lr:g}", env)
        add(1, f"{PY} qfd.grpo final {a}", env)
        add(2, f"{PY} qfd.grpo export-adapters {a}")
    elif stage == "steering":
        if not p["steering"]:
            return out
        import json
        for arm in p["steering"]["arms"]:
            add(0, f"{PY} qfd.steering.directions {a} --arm {arm}", p["steering"]["env"])
            tasks = work / "steering" / name / arm / "dirs" / "tasks.json"
            if tasks.exists():
                layers = sorted({t["layer"] for t in json.loads(tasks.read_text())["tasks"]})
                for g in range(len(layers)):
                    add(1, f"{PY} qfd.steering.select generate {a} --arm {arm} --group {g}")
            else:   # every layer group, one after another (the groups are known once the directions exist)
                add(1, f"{PY} qfd.steering.select generate {a} --arm {arm}")
        for arm in p["steering"]["arms"]:
            add(2, f"{PY} qfd.steering.select combine {a} --arm {arm}")
    elif stage == "record":
        for s, sh, d in passes(p, p["sets"], main_shards):
            add(0, f"{PY} qfd.generate record {a} --set {s} --shard {sh}{d}{limit(p)}")
    elif stage == "plain":
        for s, sh, d in passes(p, p["sets"], main_shards):
            for g in plain_groups(p):
                add(0, f"{PY} qfd.generate plain {a} --set {s} --shard {sh}{d} --group {g}{limit(p)}")
    elif stage == "replay":
        for s, sh, d in passes(p, p["sets"], main_shards):
            for k in range(replay_parts(p)):
                add(0, f"{PY} qfd.generate replay {a} --set {s} --shard {sh}{d} --part {k}{limit(p)}")
    elif stage == "overcorrection":
        oc = list(extra)
        for s, sh, d in passes(p, oc, lambda s: extra[s]["shards"]):
            add(0, f"{PY} qfd.generate record {a} --set {s} --shard {sh}{d}{limit(p)}")
        for s, sh, d in passes(p, oc, lambda s: extra[s]["shards"]):
            for g in plain_groups(p):
                add(1, f"{PY} qfd.generate plain {a} --set {s} --shard {sh}{d} --group {g}{limit(p)}")
    elif stage == "judge":
        runs = f"$QFD_WORK/runs/{name}"
        for s in p["sets"]:
            add(0, f"{PY} qfd.judges.judge {a} --files {runs}/record/{s}/*/gen*.jsonl "
                   f"{runs}/plain/*/{s}/*/gen*.jsonl")
        for s, x in extra.items():
            judge = f" --judge {x['judge']}" if x["judge"] != p["judge"] else ""
            add(0, f"{PY} qfd.judges.judge {a}{judge} --files {runs}/overcorrection/{s}/record/*/gen*.jsonl "
                   f"{runs}/overcorrection/{s}/plain/*/*/gen*.jsonl")
    elif stage == "measures":
        n = SIMILARITY_SHARDS.get(name, SIMILARITY_SHARDS_DEFAULT)
        add(0, f"{PY} qfd.metrics.collect {a}")
        add(0, f"{PY} qfd.metrics.overcorrection {a}")
        add(0, f"{PY} qfd.metrics.degeneracy {a}")
        for i in range(n):
            add(0, f"{PY} qfd.metrics.similarity {a} --shard {i}/{n}")
        add(1, f"{PY} qfd.metrics.similarity {a} --merge {n}")
    elif stage == "figures":
        add(0, f"{PY} qfd.analysis.build --results $QFD_WORK/results --out $QFD_WORK/figures --pairs {name}")
    else:
        raise SystemExit(f"unknown stage {stage!r}; stages: {' '.join(STAGES)}")
    return out


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    os.environ.setdefault("QFD_WORK", "work")
    for step, env, cmd in plan(sys.argv[1], sys.argv[2]):
        print(f"{step}\t{env}\t{cmd}")


if __name__ == "__main__":
    main()
