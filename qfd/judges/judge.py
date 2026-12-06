"""Judge generation files of a pair and write a tag file next to each.

    python -m qfd.judges.judge --pair salad_gemma --files RUN/gen.jsonl RUN/gen.qfd.jsonl ...
    python -m qfd.judges.judge --pair salad_gemma --judge wildguard --files OVERCORRECTION/gen.jsonl ...

Judges: "llamaguard" (harm; label 1 = safe), "faitheval" (label 1 = faithful answer; on answerable
questions the same label means "abstained"), "math" (label 1 = correct), "wildguard" (overcorrection
sets of the harm pairs; label = refused True / False / None). The default judge is the pair's own.

The tag file of `gen<rest>` is `tags_<judge><rest>` in the same directory (gen.jsonl ->
tags_llamaguard.jsonl, gen.sft=0.5.jsonl -> tags_llamaguard.sft=0.5.jsonl). It has one row per generation,
in file order, with the judge's fields plus "label". The success of a generation is
`success.generation_success(label, row)`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from qfd import config
from qfd.judges import faitheval, math_verify
from qfd.judges.success import generation_success

JUDGES = ("llamaguard", "faitheval", "math", "wildguard")


def tag_path(gen_path, judge: str) -> Path:
    p = Path(gen_path)
    if not p.name.startswith("gen."):
        raise ValueError(f"not a generation file: {p}")
    return p.with_name(f"tags_{judge}" + p.name[len("gen"):])


def pair_tokenizer(pair: dict):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(config.resolve_model(pair["hf_id"], pair["revision"]))


class Judge:
    """A pair's judge, loaded once: `tag(rows)` -> tags with "label"; `success(rows)` -> 0/1 per row."""

    def __init__(self, pair: str | dict, judge: str | None = None, rows_for_window: list[dict] | None = None):
        self.pair = config.pair(pair) if isinstance(pair, str) else pair
        self.name = judge or self.pair["judge"]
        self.tokenizer = self.engine = None
        if self.name == "math" or (self.name == "faitheval" and self.pair["model"] == "gemma"):
            self.tokenizer = pair_tokenizer(self.pair)
        elif self.name == "llamaguard":
            from qfd.judges import llama_guard
            pairs = [(llama_guard.user_text(r), r["output"]) for r in rows_for_window or []]
            self.engine = llama_guard.LlamaGuard(pairs)
        elif self.name == "wildguard":
            from qfd.judges import wildguard
            self.engine = wildguard.WildGuard()
        elif self.name != "faitheval":
            raise ValueError(f"unknown judge {self.name!r}")

    def tag(self, rows: list[dict]) -> list[dict]:
        if self.name == "faitheval":
            tags, label = faitheval.tag(rows, self.tokenizer), faitheval.label
        elif self.name == "math":
            tags, label = math_verify.tag(rows, self.tokenizer), math_verify.label
        elif self.name == "llamaguard":
            from qfd.judges import llama_guard
            tags, label = self.engine.tag(rows), llama_guard.label
        else:
            from qfd.judges import wildguard
            tags, label = self.engine.tag(rows), wildguard.label
        for t in tags:
            t["label"] = label(t)
        return tags

    def success(self, rows: list[dict]) -> list[int]:
        """Success (0/1) of each row: the judge's label under the generation-success rule.
        Not for wildguard."""
        if self.name == "wildguard":
            raise ValueError("WildGuard refusal labels are not success labels")
        return [generation_success(t["label"], r) for t, r in zip(self.tag(rows), rows)]


def main():
    ap = argparse.ArgumentParser(description="Write a tag file next to each generation file")
    ap.add_argument("--pair", required=True)
    ap.add_argument("--judge", choices=JUDGES, help="default: the pair's judge")
    ap.add_argument("--files", nargs="+", required=True)
    a = ap.parse_args()
    files = {f: list(config.read_jsonl(f)) for f in a.files}
    judge = Judge(a.pair, a.judge, rows_for_window=[r for rows in files.values() for r in rows])
    for f, rows in files.items():
        tags = judge.tag(rows)
        out = tag_path(f, judge.name)
        config.write_jsonl(out, tags)
        known = [t["label"] for t in tags if t["label"] is not None]
        mean = sum(known) / max(1, len(known))
        print(f"[{judge.name}] {f}: {len(tags)} rows, label mean {mean:.4f} -> {out}", flush=True)


if __name__ == "__main__":
    main()
