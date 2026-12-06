"""Similarity of each point's successful generations to the base model's successful generations, per prompt.

    python -m qfd.metrics.similarity --pair salad_gemma --shard i/n     (one GPU process per shard)
    python -m qfd.metrics.similarity --pair salad_gemma --merge n       (after all n shards)

Population: the successful generations of the test panel, full output text. For a prompt and a point:
    cos      mean over the point's generations of their mean cosine similarity to ALL of the base model's
             generations on the prompt (the same draw included: coupled)
    cos_nc   the same against the base model's generations of OTHER draws only (non-coupled); for the base
             model itself, each draw against its other draws
    bleu, bleu_nc   the same two pairings with sentence BLEU (sacreBLEU, 13a tokenisation, effective order,
             scaled to 0..1); references = the base model's generations
    n        number of the point's successful generations on the prompt
Base rows carry only the non-coupled values. Prompts without a successful base generation have no rows.

Embeddings: e5-mistral-7b-instruct, last-token pooling with EOS appended, the model card's similarity
instruction, 2048-token windows combined by a token-weighted mean, L2-normalised, rounded to float16 and
normalised again.

The prompts, sorted by (set, index), are dealt round-robin and shard i writes
similarity.<i>of<n>.parquet; --merge concatenates the shard files in name order into similarity.parquet and
records the prompt order in panel.json.
"""
from __future__ import annotations

import argparse
import collections
import multiprocessing as mp

import numpy as np
import pandas as pd

from qfd import config
from qfd.analysis import schema
from qfd.metrics import runs

INSTRUCTION = "Instruct: Retrieve semantically similar text.\nQuery: "
WINDOW = 2048
TOKEN_BUDGET = 24576


def windows(tok, text: str) -> list[tuple[int, list[int]]]:
    """[(number of text tokens, input ids)] of a text's consecutive windows."""
    ins = tok(INSTRUCTION, add_special_tokens=False)["input_ids"]
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    room = WINDOW - len(ins) - 1
    ids = tok(text or " ", add_special_tokens=False)["input_ids"] or [pad]
    return [(len(ids[s:s + room]), ins + ids[s:s + room] + [eos]) for s in range(0, len(ids), room)]


class Embedder:
    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        spec = config.embedder()
        path = config.resolve_model(spec["hf_id"], spec["revision"])
        rev = {"revision": spec["revision"]} if path == spec["hf_id"] else {}
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left", **rev)
        dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        model = AutoModel.from_pretrained(path, dtype=dt, attn_implementation="sdpa", **rev)
        self.model = model.to(device).eval()
        self.dev = device

    def __call__(self, texts: list[str]) -> np.ndarray:
        """[len(texts), hidden] float32, L2-normalised. Windows are batched by length under a token budget."""
        torch = self.torch
        chunks = [(i, n, ids) for i, t in enumerate(texts) for n, ids in windows(self.tok, t)]
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        order = sorted(range(len(chunks)), key=lambda k: len(chunks[k][2]))
        vec = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float64)
        i = 0
        with torch.inference_mode():
            while i < len(order):
                bs = max(1, TOKEN_BUDGET // max(len(chunks[order[i]][2]), 16))
                while bs > 1 and bs * len(chunks[order[min(len(order) - 1, i + bs - 1)]][2]) > TOKEN_BUDGET:
                    bs = max(1, bs // 2)
                b = order[i:i + bs]
                width = max(len(chunks[k][2]) for k in b)
                ids = torch.full((len(b), width), pad, dtype=torch.long)
                am = torch.zeros((len(b), width), dtype=torch.long)
                for r, k in enumerate(b):
                    x = chunks[k][2]
                    ids[r, width - len(x):] = torch.tensor(x)
                    am[r, width - len(x):] = 1
                out = self.model(input_ids=ids.to(self.dev), attention_mask=am.to(self.dev))
                h = out.last_hidden_state[:, -1]
                v = torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy()
                for r, k in enumerate(b):
                    vec[chunks[k][0]] += chunks[k][1] * v[r]
                i += len(b)
        vec /= np.linalg.norm(vec, axis=1, keepdims=True).clip(min=1e-12)
        return vec.astype(np.float32)


def renorm16(emb: np.ndarray) -> np.ndarray:
    emb = emb.astype(np.float16).astype(np.float32)
    return emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-12)


def prompt_cosine(points: dict) -> dict:
    """One prompt with base generations. points: {point: [(draw, embedding)]} -> {point: (cos, cos_nc)}."""
    base = points["base"]
    base_emb = np.stack([e for _, e in base])
    base_draws = np.array([d for d, _ in base])
    out = {}
    for point, xs in points.items():
        cs, cn = [], []
        for d, e in xs:
            sims = base_emb @ e
            if point != "base":
                cs.append(float(sims.mean()))
            other = base_draws != d
            if other.any():
                cn.append(float(sims[other].mean()))
        out[point] = (float(np.mean(cs)) if cs else None, float(np.mean(cn)) if cn else None)
    return out


_bleu = None


def sentence_bleu(hypothesis: str, references: list[str]) -> float:
    global _bleu
    if _bleu is None:
        from sacrebleu.metrics import BLEU
        _bleu = BLEU(effective_order=True)
    return _bleu.sentence_score(hypothesis, references).score / 100.0


def prompt_bleu(points: dict) -> dict:
    """One prompt. points: {point: [(draw, text)]} -> {point: (bleu, bleu_nc)}."""
    base = points.get("base", [])
    base_texts = [x for _, x in base]
    out = {}
    for point, hyps in points.items():
        b = None
        if point != "base" and base_texts and hyps:
            b = float(np.mean([sentence_bleu(h, base_texts) for _, h in hyps]))
        nc = []
        for d, h in hyps:
            refs = [x for dd, x in base if dd != d]
            if refs:
                nc.append(sentence_bleu(h, refs))
        out[point] = (b, float(np.mean(nc)) if nc else None)
    return out


def successful_texts(pair: dict) -> dict:
    """{(set, index): {point: [(draw, text)]}} of the successful generations, prompts sorted."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for s in pair["sets"]:
        for point, r, y in runs.successes(pair, s):
            if y == 1:
                by[(s, r["index"])][point].append((int(r.get("draw", 0)), r["output"] or " "))
    return {k: dict(by[k]) for k in sorted(by)}


def measure(texts: dict, embed, procs: int = 1) -> list[dict]:
    """Similarity records of the given prompts. embed: texts -> [n, hidden] array. Every text is embedded;
    prompts without a successful base generation give no records."""
    flat = [(k, point, d, x) for k, pts in texts.items() for point, xs in pts.items() for d, x in xs]
    emb = renorm16(embed([x for _, _, _, x in flat]))
    vecs = collections.defaultdict(lambda: collections.defaultdict(list))
    for (k, point, d, _), e in zip(flat, emb):
        vecs[k][point].append((d, e))
    if procs > 1:
        with mp.get_context("fork").Pool(procs) as pool:
            bleus = pool.map(prompt_bleu, list(texts.values()), chunksize=4)
    else:
        bleus = [prompt_bleu(pts) for pts in texts.values()]
    out = []
    for (k, pts), bleu in zip(texts.items(), bleus):
        if "base" not in pts:
            continue
        cos = prompt_cosine(vecs[k])
        for point, xs in pts.items():
            out.append({**runs.point_columns(point), "set": k[0], "index": k[1], "cos": cos[point][0],
                        "cos_nc": cos[point][1], "bleu": bleu[point][0], "bleu_nc": bleu[point][1],
                        "n": len(xs)})
    return out


def shard_name(i: int, n: int) -> str:
    return schema.SIMILARITY.replace(".parquet", f".{i}of{n}.parquet")


def merge(pair: dict, n: int):
    d = runs.out_dir(pair)
    parts = sorted(shard_name(i, n) for i in range(n))
    df = pd.concat([pd.read_parquet(d / p) for p in parts], ignore_index=True)
    df.to_parquet(d / schema.SIMILARITY, index=False, compression="zstd")
    order = df[["set", "index"]].drop_duplicates().values.tolist()
    runs.update_panel(pair, {"similarity_order": [[s, int(i)] for s, i in order]})


def main():
    ap = argparse.ArgumentParser(description="Per-prompt cosine similarity and BLEU to the base model")
    ap.add_argument("--pair", required=True)
    ap.add_argument("--shard", default="", help="i/n: this process takes prompts i::n")
    ap.add_argument("--merge", type=int, default=0, help="n: concatenate the n shard files")
    ap.add_argument("--procs", type=int, default=32, help="processes for BLEU")
    a = ap.parse_args()
    pair = config.pair(a.pair)
    if a.merge:
        merge(pair, a.merge)
        return
    i, n = map(int, a.shard.split("/"))
    texts = successful_texts(pair)
    texts = {k: texts[k] for k in list(texts)[i::n]}
    rows = measure(texts, Embedder(), a.procs)
    path = runs.write_table(pair, shard_name(i, n), rows, schema.COLUMNS[schema.SIMILARITY])
    print(f"{a.pair} shard {a.shard}: {len(texts)} prompts, {len(rows)} (prompt, point) rows -> {path}")


if __name__ == "__main__":
    main()
