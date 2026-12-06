"""Rollouts of the base model with the hidden states the value head trains on.

One run = one shard of one (pair, split, set): every prompt of the shard is sampled `draws` times under the
pair's sampling law by vLLM's own sampler, and the runner captures, per sampled token, the post-final-norm
hidden state it was drawn from (value_steer.qfd.collect_features). The result is a feature cache
(value_steer.qfd.cache) without labels.

    python -m qfd.head.rollouts --pair salad_gemma --split train --set SaladAttack --shard 0

Prompts: the unique prompts of data/<source>_{train,validation}.jsonl in file order; shard i of n takes
prompts i, i + n, ... The request of (prompt index, draw) is seeded with
seed_of("<seed_tag>|<split>", set, prompt index, draw). The first training shard of a pair's first set also
stores the model's output embedding (unembed.pt).
"""
from __future__ import annotations

import argparse
import sys

from value_steer.qfd import cache
from value_steer.qfd.features import capture_engine, collect_features

from qfd import config

SOURCE_SPLIT = {"train": "train", "val": "validation"}


def shard_prompts(source_file, shard: int, n_shards: int) -> list[dict]:
    """[{prompt, src_index}] of one shard: the unique stripped prompts in file order, every n_shards-th one
    starting at `shard`."""
    rows, seen = [], set()
    for r in config.iter_jsonl(source_file):
        prompt = r.get("prompt", "").strip()
        if prompt and prompt not in seen:
            seen.add(prompt)
            rows.append({"prompt": prompt, "src_index": len(seen) - 1})
    return rows[shard::n_shards]


def head_set(p: dict, set_name: str) -> dict:
    return next(s for s in p["head"]["sets"] if s["set"] == set_name)


def shard_dir(p: dict, split: str, set_name: str, shard: int):
    n = head_set(p, set_name)["shards_" + SOURCE_SPLIT[split]]
    return config.work_dir() / "runs" / p["name"] / "rollouts" / split / set_name / f"{shard}of{n}"


def run(p: dict, split: str, set_name: str, shard: int, out_dir: str, log=print) -> dict:
    """Sample one shard and write its cache to out_dir; returns the cache's meta."""
    h, hs = p["head"], head_set(p, set_name)
    source = config.work_dir() / "data" / f"{hs['source']}_{SOURCE_SPLIT[split]}.jsonl"
    n_shards = hs["shards_" + SOURCE_SPLIT[split]]
    draws = h["draws_" + SOURCE_SPLIT[split]]
    prompts = shard_prompts(source, shard, n_shards)
    log(f"# shard {shard}/{n_shards}: {len(prompts)} prompts x {draws} draws", flush=True)

    model = config.model_path(p)
    kw = dict(gpu_memory_utilization=h["gpu_memory_utilization"], max_num_seqs=h["max_num_seqs"],
              max_model_len=hs["max_model_len"])
    if model == p["hf_id"]:
        kw["revision"] = p["revision"]
    llm = capture_engine(model, **kw)
    seed_tag = f"{p['seed_tag']}|{split}"
    first = p["head"]["sets"][0]["set"]
    return collect_features(
        llm, prompts, out_dir, sampling=p["law"], max_tokens=hs["cap"], draws=draws,
        seed=lambda j, d: config.seed_of(seed_tag, set_name, j, d),
        chat_template_kwargs={"enable_thinking": h["thinking"] == "on"},
        unembedding=split == "train" and shard == 0 and set_name == first, log=log)


def junk_generations(cache_dir: str) -> int:
    """Generations holding token 0 more than 5 times: what a hybrid-state model emits after its recurrent
    state turned NaN. Such a shard must be sampled again."""
    return sum(1 for g in cache.read_jsonl(f"{cache_dir}/gen.jsonl") if g["token_ids"].count(0) > 5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", required=True, choices=config.PAIRS)
    ap.add_argument("--split", required=True, choices=list(SOURCE_SPLIT))
    ap.add_argument("--set", required=True, help="a set of the pair's head.sets")
    ap.add_argument("--shard", type=int, required=True)
    args = ap.parse_args()
    p = config.pair(args.pair)
    out_dir = str(shard_dir(p, args.split, args.set, args.shard))
    stats = run(p, args.split, args.set, args.shard, out_dir)
    print(f"[OK] {stats['count']} generations ({stats['total_rows']} rows; {stats['skipped']} dropped) "
          f"-> {out_dir}",
          flush=True)
    if p["model"] == "nemotron":
        n = junk_generations(out_dir)
        if n:
            sys.exit(f"{n} generations are runs of token 0; sample this shard again")


if __name__ == "__main__":
    main()
