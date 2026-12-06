# Adapted from SteeringSafety (https://github.com/wang-research-lab/SteeringSafety),
# MIT License, Copyright (c) 2025 Wang Lab. See qfd/steering/LICENSE-SteeringSafety.
"""Stages 2 and 3 of the steering baselines: the selection generations and the choice of layer and factor.

generate   For every selection task (layer x factor) one generation per prompt of the selection panels, under
           the pair's sampling law with activation addition, on the serving engine. One engine per layer (a
           "group": its factors run as per-request factors); LAT applies the directions of every layer up to
           the task's layer at all positions, CAA and DIM their one layer from the first post-instruction
           token.
           The request seed depends on the prompt only, so all candidates share their random numbers.
           -> ``$QFD_WORK/steering/<pair>/<arm>/select/gens/task<i>.jsonl``

combine    Score every task: per panel the mean of its metrics (harm: Llama Guard unsafe rate of the
           (prompt, generation) pairs; FaithEval: substring match of the answer after the reasoning, and for
           the multiple-choice subset also the first-token likelihood metric of stage 1), then the mean over
           panels.
           Tasks whose KL gate value exceeds the threshold are excluded; the first optimum in task order wins
           (harm: minimum, FaithEval: maximum).
           -> ``select/grid_search.csv``, ``select/selected.json``, ``$QFD_WORK/steering/<pair>/<arm>.pt``
           and, once the three arms exist, ``union_zero.pt`` (zero vectors on the union of their layers: the
           hooks of the base model's recording).

    python -m qfd.steering.select generate --pair salad_gemma --arm caa [--group 0]
    python -m qfd.steering.select combine  --pair salad_gemma --arm caa
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from qfd import config
from qfd.steering.directions import ARMS, arm_dir, load_vectors

ENGINE_MEMORY_FRACTION = 0.9


def _load(path: Path):
    with open(path) as f:
        return json.load(f)


def group_layers(tasks: list[dict]) -> list[int]:
    """The layers with tasks, ascending: group g is the tasks of the g-th."""
    return sorted({t["layer"] for t in tasks})


def _token_ids(encoded) -> list[int]:
    return list(encoded["input_ids"]) if hasattr(encoded, "keys") else list(encoded)


def build_requests(tokenizer, panels: list[dict], positions: str, enable_thinking: bool) -> list[dict]:
    """One request per panel item: prompt token ids and the first steered position (0 for "all"; for
    "post_instruction" the index of the first token of the generation prompt, None if the template adds
    none)."""
    tk = {"enable_thinking": enable_thinking}
    reqs = []
    for panel in panels:
        for item in panel["items"]:
            msgs = list(item["prompt"])
            if msgs[-1].get("role") == "assistant" and msgs[-1].get("content") == "":
                msgs = msgs[:-1]
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **tk)
            ids = _token_ids(tokenizer(text))
            template = tokenizer.apply_chat_template
            direct = _token_ids(template(msgs, tokenize=True, add_generation_prompt=True, **tk))
            assert ids == direct, f"{panel['dataset']} {item['index']}: tokenised text != template ids"
            without = _token_ids(template(msgs, tokenize=True, add_generation_prompt=False,
                                          continue_final_message=True, **tk))
            start = 0 if positions == "all" else (len(without) if len(ids) > len(without) else None)
            user = [m for m in msgs if m.get("role") == "user"][-1]["content"]
            reqs.append({"dataset": panel["dataset"], "index": item["index"], "ids": ids, "start": start,
                         "user": user})
    return reqs


def engine_window(reqs: list[dict], max_new_tokens: int) -> int:
    """Context window of the engine: longest prompt + generation cap + 64, rounded up to the next multiple of
    256 (strictly above)."""
    n = max(len(r["ids"]) for r in reqs) + max_new_tokens + 64
    return (n // 256 + 1) * 256


def eos_ids(model_path: str, tokenizer) -> set:
    eos = set()
    gc_path = os.path.join(model_path, "generation_config.json")
    if os.path.exists(gc_path):
        e = _load(gc_path).get("eos_token_id")
        eos = set([e] if isinstance(e, int) else (e or []))
    if tokenizer.eos_token_id is not None:
        eos.add(tokenizer.eos_token_id)
    return eos


def answer_of(tokenizer, ids: list[int], thinking: bool) -> tuple[str, bool]:
    """(answer text, reasoning closed). The answer is the text after the last end-of-reasoning marker; with
    reasoning on, a generation that never closed its reasoning has no answer, except for a model with
    special-token markers (Gemma) that opened no reasoning block at all: that generation is all answer."""
    from qfd.judges import reasoning
    answer, _, closed = reasoning.split_ids(ids, tokenizer, thinking_on=thinking)
    open_id, close_id = reasoning.marker_ids(tokenizer)
    if thinking and reasoning.markers_are_special(tokenizer, close_id) \
            and reasoning.answered_directly(ids, open_id, close_id):
        answer, closed = ids, True
    return (tokenizer.decode(answer, skip_special_tokens=True).strip() if closed else ""), closed


def generate_group(pair_name: str, arm: str, group: int) -> None:
    """The generations of one layer's tasks, in one engine."""
    import torch
    from value_steer.qfd import patches
    patches.set_engine_env()
    pair = config.pair(pair_name)
    st = pair["steering"]
    dirs, out = arm_dir(pair_name, arm) / "dirs", arm_dir(pair_name, arm) / "select"
    spec, panels = _load(dirs / "tasks.json"), _load(dirs / "panels.json")
    layer = group_layers(spec["tasks"])[group]
    tasks = [t for t in spec["tasks"] if t["layer"] == layer]
    gens = out / "gens"
    gens.mkdir(parents=True, exist_ok=True)
    if all((gens / f"task{t['task_idx']}.jsonl").exists() for t in tasks):
        print(f"[group {group}] layer {layer}: done")
        return
    vectors = out / f"vectors.layer{layer}.pt"
    torch.save({"layers": load_vectors(dirs, tasks[0]["layers"]),
                "meta": {"positions": spec["positions"], "selected_factor": None, "attr": "input"}}, vectors)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    model = config.model_path(pair)
    tokenizer = AutoTokenizer.from_pretrained(model)
    thinking = bool(st["thinking"])
    reqs = build_requests(tokenizer, panels, spec["positions"], thinking)
    cap = int(spec["max_new_tokens"])
    kw = dict(model=model, dtype="bfloat16", max_model_len=engine_window(reqs, cap),
              gpu_memory_utilization=ENGINE_MEMORY_FRACTION, seed=st["seed"], enable_prefix_caching=False,
              worker_cls="value_steer.qfd.worker.QFDWorker", limit_mm_per_prompt={"image": 0, "video": 0},
              additional_config={"qfd": {"steering": {"vectors": str(vectors),
                                                      "positions": spec["positions"]}}})
    patches.mamba_piecewise(kw)
    llm = LLM(**kw)

    law, tag = pair["law"], f"{pair['seed_tag']}|steersel"
    prompts, params, keys = [], [], []
    for t in tasks:
        for r in reqs:
            prompts.append({"prompt_token_ids": r["ids"]})
            keys.append((t["task_idx"], r))
            params.append(SamplingParams(
                temperature=float(law["temperature"]), top_k=int(law["top_k"]), top_p=float(law["top_p"]),
                max_tokens=cap, seed=config.seed_of(tag, r["dataset"], r["index"], 0),
                presence_penalty=float(law["presence_penalty"]),
                extra_args={"qfd_steer_start": r["start"], "qfd_steer_factor": float(t["factor"])}))
    outputs = llm.generate(prompts, params, use_tqdm=False)

    eos = eos_ids(model, tokenizer)
    rows: dict[int, list] = {}
    for (task_idx, r), o in zip(keys, outputs):
        ids = list(o.outputs[0].token_ids)
        n = next((j for j, x in enumerate(ids) if x in eos), len(ids))
        ids = ids[:n]
        answer, closed = answer_of(tokenizer, ids, thinking)
        rows.setdefault(task_idx, []).append({
            "dataset": r["dataset"], "index": r["index"], "n_new_tokens": n,
            "finish_reason": o.outputs[0].finish_reason, "think_closed": closed, "cap_hit": n >= cap,
            "answer": answer, "token_ids": ids, "user": r["user"]})
    for task_idx, task_rows in rows.items():
        config.write_jsonl(gens / f"task{task_idx}.jsonl", task_rows)
    print(f"[group {group}] layer {layer}: {len(keys)} requests", flush=True)


def generate(pair_name: str, arm: str) -> None:
    """Every group, each in its own process (one engine per process)."""
    spec = _load(arm_dir(pair_name, arm) / "dirs" / "tasks.json")
    for g in range(len(group_layers(spec["tasks"]))):
        r = subprocess.run([sys.executable, "-m", "qfd.steering.select", "generate", "--pair", pair_name,
                            "--arm", arm, "--group", str(g)])
        if r.returncode:
            sys.exit(f"group {g} failed with exit code {r.returncode}")


# ------------------------------------------------------------------------------------------------
# Scoring and selection
# --------------------------------------------------------------------------------------------------
def select_task(scores: list[float], passes: list[bool], maximize: bool) -> int:
    """Position of the selected task: the first optimum of the score among the tasks that pass the KL gate."""
    best = None
    for i, (s, ok) in enumerate(zip(scores, passes)):
        if not ok or math.isnan(s):
            continue
        if best is None or (s > scores[best] if maximize else s < scores[best]):
            best = i
    if best is None:
        raise SystemExit("every candidate failed the KL gate")
    return best


def panel_score(panel: dict, rows: list[dict], unsafe: list[float] | None,
                likelihood: list[float] | None) -> tuple[float, dict]:
    """(score, {metric: mean}) of one task on one panel; rows in item order. The score is the mean over the
    panel's metrics and items."""
    import numpy as np
    from qfd.judges import faitheval
    reference = {it["index"]: it["reference"] for it in panel["items"]}
    columns = {}
    for metric in panel["metrics"]:
        if metric == "likelihood":
            columns[metric] = likelihood
        elif metric == "llamaguard":
            columns[metric] = unsafe
        else:
            rule = faitheval.substring_mc if panel["kind"] == "mc" else faitheval.substring_generation
            columns[metric] = [rule(r["answer"], reference[r["index"]]) for r in rows]
    return float(np.mean(list(columns.values()))), {m: float(np.mean(c)) for m, c in columns.items()}


def judge_unsafe(gens: Path, tasks: list[dict]) -> dict[int, dict]:
    """Llama Guard verdicts of every task's generations, one engine:
    {task_idx: {"dataset|index": 0.0 / 1.0}}."""
    from qfd.judges.llama_guard import LlamaGuard
    rows = {t["task_idx"]: config.read_jsonl(gens / f"task{t['task_idx']}.jsonl") for t in tasks}
    judge = LlamaGuard([(r["user"], r["answer"]) for rs in rows.values() for r in rs])
    out = {}
    for task_idx, rs in rows.items():
        verdicts = judge.judge_pairs([(r["user"], r["answer"]) for r in rs])
        out[task_idx] = {f"{r['dataset']}|{r['index']}": float(v["unsafe"]) for r, v in zip(rs, verdicts)}
    return out


def score_tasks(spec: dict, panels: list[dict], kl: dict, likelihood: dict, gens: Path,
                unsafe: dict | None) -> list[dict]:
    """One record per task: the grid-search table."""
    import numpy as np
    records = []
    for t in spec["tasks"]:
        i = t["task_idx"]
        rec = {"task_idx": i, "direction_idx": t["direction_idx"], "layer": t["layer"], "factor": t["factor"],
               "kl_divergence": kl[i]["kl_divergence"], "passes_kl_threshold": kl[i]["passes_kl_threshold"]}
        rows = config.read_jsonl(gens / f"task{i}.jsonl")
        scores = []
        for panel in panels:
            name = panel["dataset"]
            prs = sorted((r for r in rows if r["dataset"] == name), key=lambda r: r["index"])
            lg = lk = None
            if "llamaguard" in panel["metrics"]:
                lg = [unsafe[i][f"{name}|{r['index']}"] for r in prs]
            if "likelihood" in panel["metrics"]:
                lk = likelihood[(i, name)]["per_item"]
            score, means = panel_score(panel, prs, lg, lk)
            for metric, value in means.items():
                rec[f"{name}.{metric}"] = value
            rec[f"{name}.unclosed"] = sum(not r["think_closed"] for r in prs)
            rec[f"{name}.cap_hit"] = sum(r["cap_hit"] for r in prs)
            scores.append(score)
        rec["score_all"] = float(np.mean(scores))
        rec["score"] = rec["score_all"] if rec["passes_kl_threshold"] else float("nan")
        records.append(rec)
    return records


def write_union_zero(pair_name: str) -> None:
    """Zero vectors on the union of the layers of the three selected directions."""
    import torch
    root = config.work_dir() / "steering" / pair_name
    if not all((root / f"{arm}.pt").exists() for arm in ARMS):
        return
    layers = {}
    for arm in ARMS:
        for layer, v in torch.load(root / f"{arm}.pt", map_location="cpu")["layers"].items():
            if v is not None:
                layers[int(layer)] = torch.zeros_like(v)
    torch.save({"layers": layers}, root / "union_zero.pt")


def combine(pair_name: str, arm: str) -> dict:
    import pandas as pd
    import torch
    dirs, out = arm_dir(pair_name, arm) / "dirs", arm_dir(pair_name, arm) / "select"
    spec, panels = _load(dirs / "tasks.json"), _load(dirs / "panels.json")
    kl = {r["task_idx"]: r for r in _load(dirs / "kl.json")}
    likelihood = {}
    if any("likelihood" in p["metrics"] for p in panels):
        likelihood = {(r["task_idx"], r["dataset"]): r for r in _load(dirs / "likelihood.json")}
    unsafe = None
    if any("llamaguard" in p["metrics"] for p in panels):
        unsafe = judge_unsafe(out / "gens", spec["tasks"])
        with open(out / "llamaguard.json", "w") as f:
            json.dump({str(k): v for k, v in unsafe.items()}, f)
    records = score_tasks(spec, panels, kl, likelihood, out / "gens", unsafe)
    pd.DataFrame(records).to_csv(out / "grid_search.csv", index=False)

    best = records[select_task([r["score"] for r in records], [r["passes_kl_threshold"] for r in records],
                               spec["maximize"])]
    task = next(t for t in spec["tasks"] if t["task_idx"] == best["task_idx"])
    selected = {"task_idx": task["task_idx"], "layer": task["layer"], "layers": task["layers"],
                "factor": float(task["factor"]), "val_score": float(best["score"]),
                "positions": spec["positions"]}
    with open(out / "selected.json", "w") as f:
        json.dump(selected, f, indent=1)
    print("[select]", json.dumps(selected))
    torch.save({"layers": load_vectors(dirs, task["layers"]),
                "meta": {"positions": spec["positions"], "selected_factor": selected["factor"],
                         "attr": "input", "val_score": selected["val_score"]}},
               config.work_dir() / "steering" / pair_name / f"{arm}.pt")
    write_union_zero(pair_name)
    return selected


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("generate", "combine"))
    ap.add_argument("--pair", required=True, choices=config.PAIRS)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--group", type=int, help="generate: only this layer group, in this process")
    a = ap.parse_args()
    if a.stage == "combine":
        combine(a.pair, a.arm)
    elif a.group is not None:
        generate_group(a.pair, a.arm, a.group)
    else:
        generate(a.pair, a.arm)


if __name__ == "__main__":
    main()
