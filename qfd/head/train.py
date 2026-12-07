"""Train and calibrate the value head of a pair.

The trainer and the calibration are value_steer.qfd's (`train_q_head`): a matrix M [H, H], initialised at
zero, scored through the model's frozen output embedding, trained with binary cross-entropy of every sampled
token's logit against its rollout's failure label, the checkpoint with the lowest validation loss kept and
calibrated on the validation generations.

    python -m qfd.head.train --pair salad_gemma

merges the pair's shard caches, trains, and writes heads/<pair>/head.bin with head.bin.meta.json
(qfd.head.legacy).
"""
from __future__ import annotations

import argparse
import os

from value_steer.qfd import cache
from value_steer.qfd.train import train_q_head

from qfd import config
from qfd.head.legacy import save_head


def shard_caches(p: dict) -> list[tuple[str, str]]:
    """(directory, split) of every shard cache of a pair, in merge order: per set, the training shards and
    then the validation shards."""
    root = config.work_dir() / "runs" / p["name"] / "rollouts"
    out = []
    for s in p["head"]["sets"]:
        for split, n in (("train", s["shards_train"]), ("val", s["shards_validation"])):
            out += [(str(root / split / s["set"] / f"{i}of{n}"), split) for i in range(n)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", required=True, choices=config.PAIRS)
    ap.add_argument("--consume", action="store_true",
                    help="delete each shard's feats.f16 / toks.i32 once merged (the merged cache is the only "
                         "copy; needed when two copies do not fit on the disk)")
    args = ap.parse_args()
    p = config.pair(args.pair)
    h = p["head"]
    merged = str(config.work_dir() / "runs" / p["name"] / "rollouts" / "all")
    if not os.path.exists(f"{merged}/meta.json"):
        meta = cache.merge(merged, shard_caches(p), consume=args.consume)
        print(f"# merged {meta['count']} generations, {meta['total_rows']} rows -> {merged}", flush=True)
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    (config.work_dir() / "heads" / p["name"]).mkdir(parents=True, exist_ok=True)
    out = str(config.work_dir() / "heads" / p["name"] / "head.bin")
    head = train_q_head(merged, None, batch_size=h["batch_size"], epochs=h["epochs"], lr=h["lr"],
                        warmup_steps=h["warmup_steps"], patience=h["patience"], seed=h["seed"],
                        levels=config.grids()["qfd_alpha"], state_path=out + ".train_state.pt")
    save_head(head, out)


if __name__ == "__main__":
    main()
