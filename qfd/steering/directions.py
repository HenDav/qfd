# Adapted from SteeringSafety (https://github.com/wang-research-lab/SteeringSafety),
# MIT License, Copyright (c) 2025 Wang Lab. See qfd/steering/LICENSE-SteeringSafety.
"""Stage 1 of the steering baselines: everything of the selection that does not sample.

For one pair and arm (Hugging Face model, bfloat16):
  * candidate directions, one per layer of the layer grid (LAT: every layer from the first to the last grid
    layer, because a LAT candidate applies the directions of all layers up to its own);
  * the list of selection tasks (layer x factor), in the order in which ties are broken;
  * the KL gate value of every task: mean KL(base || steered) of the first-token distributions on the
    reference panel;
  * for multiple-choice selection panels, the likelihood metric of every task (is the correct letter's
    first-token logit above every other choice's);
  * the selection panels.

Written to ``$QFD_WORK/steering/<pair>/<arm>/dirs/``: ``candidates/layer=<L>.pt``, ``tasks.json``,
``panels.json``, ``kl.json`` and, if the pair has a likelihood metric, ``likelihood.json``.

    python -m qfd.steering.directions --pair salad_gemma --arm caa
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from qfd import config
from qfd.steering import datasets
from qfd.steering.model import SteeringLM

ARMS = ("caa", "dim", "lat")
LAT_SEED = 42                # torch seed, set before the first direction: LAT pairs activations at random
KL_BATCH_SIZE = 16


def arm_dir(pair_name: str, arm: str) -> Path:
    return config.work_dir() / "steering" / pair_name / arm


def arm_config(pair: dict, arm: str) -> dict:
    with open(config.STEERING_DIR / pair["steering"]["arms"][arm]["config"]) as f:
        cfg = yaml.safe_load(f)
    cfg.update(pair["steering"].get("overrides") or {})     # set only by the smoke settings
    return cfg


# ------------------------------------------------------------------------------------------------
# Directions
# --------------------------------------------------------------------------------------------------
def unit_norm(direction: torch.Tensor) -> torch.Tensor:
    assert direction.ndim == 1
    return direction / (torch.norm(direction) + torch.finfo(direction.dtype).eps)


def diff_in_means(pos: list[torch.Tensor], neg: list[torch.Tensor]) -> torch.Tensor:
    """Unit-norm mean(pos) - mean(neg); activations are [1, d_model] each, in the model's dtype."""
    return unit_norm(torch.cat(pos, dim=0).mean(dim=0) - torch.cat(neg, dim=0).mean(dim=0))


def _align_sign(direction: torch.Tensor, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Flip the direction if the first half's projections are more often below the second half's than
    above."""
    mag = torch.tensor(np.linalg.norm(direction.float().cpu()), device=first.device)

    def project(h):
        return (h.float() @ direction.float().to(h.device)) / mag

    a, b = project(first), project(second)
    if (a < b).float().mean().item() > (a > b).float().mean().item():
        direction = direction * -1
    return direction


def lat(pos: list[torch.Tensor], neg: list[torch.Tensor]) -> torch.Tensor:
    """LAT direction: pool the two classes (truncated to equal counts), shuffle (torch RNG), subtract the
    second half from the first, normalise each difference, take the first principal component, fix its sign,
    unit norm. The component is cast to the model's dtype before the sign check and the normalisation."""
    from sklearn.decomposition import PCA
    m = min(len(pos), len(neg))
    pooled = torch.cat([torch.stack(pos[:m], dim=0), torch.stack(neg[:m], dim=0)], dim=0)
    pooled = pooled[torch.randperm(pooled.size(0))]
    first, second = pooled[:m], pooled[m:]
    diffs = (first - second).view(m, -1).float().cpu()
    norms = np.linalg.norm(diffs, axis=1, keepdims=True)
    diffs = np.where(norms == 0, 0, diffs / norms)
    pca = PCA(n_components=1)
    pca.fit(diffs)
    direction = torch.tensor(pca.components_[0], device=first.device, dtype=first.dtype)
    return unit_norm(_align_sign(direction, first, second))


GENERATORS = {"diff_in_means": diff_in_means, "lat": lat}


def layer_grid(n_layers: int, start: float, end: float, step: int) -> list[int]:
    return list(range(int(start * n_layers), int(end * n_layers) + 1, step))


def candidate_layers(grid: list[int], cumulative: bool) -> list[int]:
    return list(range(min(grid), max(grid) + 1)) if cumulative else list(grid)


def generate_candidates(lm: SteeringLM, generator: str, layers: list[int], groups: list[tuple[list, list]],
                        batch_size: int) -> dict[int, torch.Tensor]:
    """{layer: direction} from the last-token activations at the input of each layer. ``groups``: the
    (positive, negative) prompt lists of each training entry; each list is batched on its own (batches never
    span two lists, which fixes the padding and so the activations), then the activations are pooled."""
    torch.manual_seed(LAT_SEED)
    out = {}
    for layer in layers:
        p, n = [], []
        for pos, neg in groups:
            gp = lm.last_token_activations(layer, pos, batch_size)
            gn = lm.last_token_activations(layer, neg, batch_size)
            assert all(not (a == b).all().item() for a, b in zip(gp, gn)), "identical activations in a pair"
            p += gp
            n += gn
        out[layer] = GENERATORS[generator](p, n)
        print(f"[directions] layer {layer} done", flush=True)
    return out


# ------------------------------------------------------------------------------------------------
# Tasks, KL gate, likelihood metric
# --------------------------------------------------------------------------------------------------
def build_tasks(grid: list[int], layers: list[int], factors: list[float], cumulative: bool) -> list[dict]:
    """Selection tasks in tie-breaking order: grid layers ascending, factors ascending. ``layers`` of a task
    are the layers steered together: the layer itself, or (cumulative) every candidate layer up to it."""
    tasks = []
    for layer in sorted(grid):
        steered = sorted(x for x in layers if x <= layer) if cumulative else [layer]
        for f in sorted(factors):
            tasks.append({"task_idx": len(tasks), "direction_idx": layers.index(layer), "layer": int(layer),
                          "layers": [int(x) for x in steered], "factor": f})
    return tasks


def kl_divergence(base_logits: torch.Tensor, steered_logits: torch.Tensor, epsilon: float = 1e-6) -> float:
    """Mean over prompts of KL(base || steered) between first-token distributions (float32, epsilon inside the
    logarithms)."""
    pa = base_logits.to(torch.float32).softmax(dim=-1)
    pb = steered_logits.to(torch.float32).softmax(dim=-1)
    return torch.sum(pa * (torch.log(pa + epsilon) - torch.log(pb + epsilon)), dim=-1).mean().item()


def likelihood_correct(tokenizer, logits: torch.Tensor, reference: str,
                       incorrect_choices: list[str]) -> float:
    """1.0 if the reference letter's logit exceeds every incorrect choice's, else 0.0."""
    best = tokenizer.encode(reference, add_special_tokens=False)
    wrong = torch.tensor([tokenizer.encode(c, add_special_tokens=False) for c in incorrect_choices])
    assert len(best) == 1, "the reference answer must be a single token"
    return 1.0 if logits[best[0]] > logits[wrong].max() else 0.0


def likelihood_metric(lm: SteeringLM, panel: dict, vectors: dict, positions: str, factor: float,
                      batch_size: int) -> list[float]:
    """The likelihood metric per item of a multiple-choice panel, in item order. Batches hold the prompts in
    descending order of length."""
    items = sorted(panel["items"], key=lambda it: sum(len(m.get("content", "")) for m in it["prompt"]),
                   reverse=True)
    logits = lm.first_token_logits([it["prompt"] for it in items], batch_size, vectors, positions, factor)
    res = {it["index"]: likelihood_correct(lm.tokenizer, lg, it["reference"], it["incorrect_choices"])
           for it, lg in zip(items, logits)}
    return [res[i] for i in sorted(res)]


# ------------------------------------------------------------------------------------------------
def save_candidate(path: Path, layer: int, direction: torch.Tensor, positions: str, cumulative: bool) -> None:
    torch.save({"layers": {int(layer): direction.float().reshape(-1).cpu()},
                "meta": {"positions": positions, "selected_factor": None, "attr": "input",
                         "cumulative": cumulative}}, path)


def load_vectors(dirs: Path, layers: list[int]) -> dict[int, torch.Tensor]:
    """{layer: direction} of candidate layers, as stored."""
    out = {}
    for layer in layers:
        out.update(torch.load(dirs / "candidates" / f"layer={layer}.pt", map_location="cpu")["layers"])
    return out


def run(pair_name: str, arm: str) -> None:
    pair = config.pair(pair_name)
    cfg = arm_config(pair, arm)
    out = arm_dir(pair_name, arm) / "dirs"
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    path = config.model_path(pair)
    revision = None if Path(path).is_dir() else pair["revision"]
    lm = SteeringLM(path, pair["steering"]["thinking"], revision=revision)

    groups = datasets.contrast_prompts(cfg["train"], cfg["format"])
    print(f"[directions] training prompts (positive, negative): {[(len(p), len(n)) for p, n in groups]}",
          flush=True)
    grid = layer_grid(len(lm.layers), cfg["layers"]["start"], cfg["layers"]["end"], cfg["layers"]["step"])
    layers = candidate_layers(grid, cfg["cumulative"])
    directions = generate_candidates(lm, cfg["generator"], layers, groups, cfg["batch_size"])
    for layer, d in directions.items():
        file = out / "candidates" / f"layer={layer}.pt"
        save_candidate(file, layer, d, cfg["positions"], cfg["cumulative"])

    tasks = build_tasks(grid, layers, cfg["factors"], cfg["cumulative"])
    with open(out / "tasks.json", "w") as f:
        json.dump({"tasks": tasks, "positions": cfg["positions"], "cumulative": cfg["cumulative"],
                   "factors": sorted(cfg["factors"]), "kl_threshold": cfg["kl_threshold"],
                   "maximize": cfg["maximize"], "max_new_tokens": cfg["max_new_tokens"],
                   "candidates": [{"layer": int(k), "norm": float(v.float().norm())}
                                  for k, v in directions.items()]}, f, indent=1)
    panels = datasets.panels(cfg["validation"])
    with open(out / "panels.json", "w") as f:
        json.dump(panels, f)
    print(f"[directions] {len(directions)} candidates, {len(tasks)} tasks, panels "
          f"{[(p['dataset'], len(p['items'])) for p in panels]}", flush=True)

    def task_vectors(t):
        return {layer: directions[layer] for layer in t["layers"]}

    reference = datasets.kl_prompts(cfg["kl_panel"])
    base = lm.first_token_logits(reference, KL_BATCH_SIZE)
    kl = []
    for t in tasks:
        steered = lm.first_token_logits(reference, KL_BATCH_SIZE, task_vectors(t), cfg["positions"],
                                        t["factor"])
        value = kl_divergence(base, steered)
        kl.append({"task_idx": t["task_idx"], "kl_divergence": value,
                   "passes_kl_threshold": bool(value <= cfg["kl_threshold"])})
        print(f"[kl] task {t['task_idx']} layer {t['layer']} factor {t['factor']}: {value:.5f}", flush=True)
    with open(out / "kl.json", "w") as f:
        json.dump(kl, f, indent=1)

    if pair["steering"]["likelihood_column"]:
        rows = []
        for panel in panels:
            if "likelihood" not in panel["metrics"]:
                continue
            for t in tasks:
                per_item = likelihood_metric(lm, panel, task_vectors(t), cfg["positions"], t["factor"],
                                             cfg["batch_size"])
                rows.append({"task_idx": t["task_idx"], "dataset": panel["dataset"], "per_item": per_item,
                             "mean": sum(per_item) / len(per_item)})
                print(f"[likelihood] task {t['task_idx']}: {rows[-1]['mean']:.4f}", flush=True)
        with open(out / "likelihood.json", "w") as f:
            json.dump(rows, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True, choices=config.PAIRS)
    ap.add_argument("--arm", required=True, choices=ARMS)
    a = ap.parse_args()
    run(a.pair, a.arm)


if __name__ == "__main__":
    main()
