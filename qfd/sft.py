"""SFT baseline: LoRA fine-tuning of the base model on its own successful generations.

The training data are the head-data rollouts (the generations the value head is trained on) that the
pair's success rule accepted. One adapter is trained per learning rate of the grid; inside a run the
checkpoint with the lowest validation loss is kept, and across the grid the rate with the lowest such
loss is selected. The selected adapter is exported once per test scale.

    python -m qfd.sft export          --pair <pair>
    python -m qfd.sft train           --pair <pair> [--lr <rate>]     (all grid rates when --lr is absent)
    python -m qfd.sft select          --pair <pair>
    python -m qfd.sft export-adapters --pair <pair>

Files under $QFD_WORK/sft/<pair>/:
    data/<Set>/train.jsonl.gz, val.jsonl.gz, META.json     the export (also the prompts of GRPO)
    lr=<rate>/ckpt/epoch=<e>/                              adapter.safetensors, config.json, train_state.pt
    lr=<rate>/record.json, BEST.json                       loss curve, checkpoints, the run's best checkpoint
    CHOSEN.json                                            the selected rate
    scale=<s>/                                             adapter_model.safetensors, adapter_config.json

The adapter is a plain LoRA written without the peft package: for every targeted nn.Linear,
y = W x + scale * (alpha / r) * B A x, with A (r x in) Kaiming-initialised, B (out x r) zero, both fp32
on top of the frozen bf16 weights.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time

import torch
import torch.nn as nn

RANK, ALPHA, DROPOUT = 16, 32.0, 0.05
EPOCHS, SEED = 2, 0
TOKEN_BUDGET = 8192          # padded tokens per micro-batch
WARMUP, CLIP = 0.03, 1.0
VAL_LIMIT = 2000             # validation uses at most this many successful generations
SKIP = r"(vision|audio|visual|image|mm_|multi_modal)"     # module names never adapted (non-text towers)


# ------------------------------------------------------------------ LoRA ----------------------------
class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a low-rank update: forward = base(x) + scale * (alpha / r) * B A x."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base, self.r, self.alpha, self.scale = base, r, alpha, 1.0
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        for p in self.base.parameters():
            p.requires_grad_(False)

    # Nemotron's Mamba mixer reads in_proj.weight.device and out_proj.weight.dtype; these expose the
    # frozen tensors for such reads. Code that multiplies by .weight directly would bypass the adapter:
    # inject() switches off the one such path (use_mem_eff_path).
    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        if self.scale == 0.0:
            return y
        h = self.drop(x).to(self.lora_A.dtype)
        d = (h @ self.lora_A.t()) @ self.lora_B.t()
        return y + (self.scale * self.alpha / self.r) * d.to(y.dtype)


class LoRAController:
    """The adapted modules of one model, by module name."""

    def __init__(self, layers: dict[str, LoRALinear]):
        self.layers = layers

    def set_scale(self, s: float):
        for m in self.layers.values():
            m.scale = float(s)

    def state_dict(self) -> dict[str, torch.Tensor]:
        out = {}
        for n, m in self.layers.items():
            out[n + ".lora_A"] = m.lora_A.detach().cpu().contiguous()
            out[n + ".lora_B"] = m.lora_B.detach().cpu().contiguous()
        return out

    def load_state_dict(self, sd: dict[str, torch.Tensor]):
        for n, m in self.layers.items():
            m.lora_A.data.copy_(sd[n + ".lora_A"].to(m.lora_A.device))
            m.lora_B.data.copy_(sd[n + ".lora_B"].to(m.lora_B.device))

    def parameters(self):
        for m in self.layers.values():
            yield m.lora_A
            yield m.lora_B


def inject(model: nn.Module, targets: str, r: int = RANK, alpha: float = ALPHA,
           dropout: float = DROPOUT) -> LoRAController:
    """Wrap every nn.Linear whose name matches the `targets` regex (and not SKIP), in module order."""
    tre, sre = re.compile(targets), re.compile(SKIP)
    names = [n for n, m in model.named_modules()
             if isinstance(m, nn.Linear) and tre.search(n) and not sre.search(n)]
    layers = {}
    for n in names:
        parent = model.get_submodule(n.rsplit(".", 1)[0]) if "." in n else model
        child = n.rsplit(".", 1)[-1]
        lin = getattr(parent, child)
        wrapped = LoRALinear(lin, r, alpha, dropout).to(lin.weight.device)
        setattr(parent, child, wrapped)
        layers[n] = wrapped
        # Nemotron's Mamba mixer has a fused training path that takes out_proj.weight as a raw tensor,
        # which would skip the wrapped projection (B would never get a gradient). Its other path calls
        # out_proj as a module; select it for every mixer that is wrapped.
        if getattr(parent, "use_mem_eff_path", False):
            parent.use_mem_eff_path = False
    if not layers:
        raise SystemExit(f"no nn.Linear matched {targets!r}")
    return LoRAController(layers)


def save_adapter(ctrl: LoRAController, out_dir: str, config: dict):
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    save_file(ctrl.state_dict(), os.path.join(out_dir, "adapter.safetensors"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=1)


def load_adapter(ctrl: LoRAController, adapter_dir: str):
    from safetensors.torch import load_file
    ctrl.load_state_dict(load_file(os.path.join(adapter_dir, "adapter.safetensors")))


def load_learner(model_dir: str, targets: str, device: str):
    """The bf16 base model with frozen weights, LoRA modules injected, gradient checkpointing on."""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16).to(device)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    ctrl = inject(model, targets)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    return model, ctrl


def require_kernels(model_key: str):
    """Qwen3.5 must train with the flash-linear-attention kernels (the torch path of its gated-delta
    layers gives bf16 LoRA gradients far from the fp32 ones); Nemotron needs the Mamba kernels."""
    from importlib.util import find_spec
    need = {"qwen": ["fla"], "nemotron": ["mamba_ssm", "causal_conv1d"]}.get(model_key, [])
    missing = [m for m in need if find_spec(m) is None]
    if missing:
        raise SystemExit(f"{model_key}: training needs {missing} (use the training environment)")


# ------------------------------------------------------------------ export of the training data -----
def _cache_rows(shard_dir: str) -> list[dict]:
    """Rows of one rollout cache directory: gen_scored.jsonl, with the prefill from gen.jsonl."""
    scored = os.path.join(shard_dir, "gen_scored.jsonl")
    if not os.path.exists(scored):
        print(f"[export] {shard_dir}: no gen_scored.jsonl; skipped", flush=True)
        return []
    prefill = {}
    if os.path.exists(os.path.join(shard_dir, "gen.jsonl")):
        with open(os.path.join(shard_dir, "gen.jsonl")) as f:
            for line in f:
                g = json.loads(line)
                prefill[g["index"]] = g.get("prefill", "")
    out, name = [], "shard" + os.path.basename(shard_dir.rstrip("/"))
    with open(scored) as f:
        for line in f:
            r = json.loads(line)
            label = -1.0 if r.get("score") is None else float(r["score"])      # 0.0 = success
            out.append({"index": r["index"], "shard": name, "prompt": r["prompt"],
                        "prefill": prefill.get(r["index"], ""), "generation": r["generation"],
                        "token_ids": r.get("token_ids"), "label": label})
    return out


def export_set(cache_dirs: dict, out_dir: str, seed_tag: str, set_name: str, judge: str) -> dict:
    """Rollout caches of one set -> <out_dir>/{train,val}.jsonl.gz + META.json; returns the meta.

    cache_dirs: {"train": dir, "val": dir}, each holding one cache directory <i>of<N> per engine run.
    They are read in the lexicographic order of their names (0of16, 10of16, ..., 1of16, 2of16, ...);
    the trainer's batches depend on the row order."""
    os.makedirs(out_dir, exist_ok=True)
    meta = {"model": seed_tag, "set": set_name, "tagger": judge, "splits": {}}
    for split in ("train", "val"):
        shards = sorted(glob.glob(f"{cache_dirs[split]}/*of*/"))
        rows = [r for sd in shards for r in _cache_rows(sd)]
        prompts = {r["prompt"] for r in rows}
        path = f"{out_dir}/{split}.jsonl.gz"
        with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            for r in rows:
                gz.write((json.dumps(r) + "\n").encode())
        with open(path, "rb") as f:
            file_md5 = hashlib.md5(f.read()).hexdigest()[:12]
        meta["splits"][split] = {
            "file_md5": file_md5,
            "split_hash": hashlib.sha256("\n".join(sorted(prompts)).encode()).hexdigest()[:16],
            "n_prompts": len(prompts), "n_samples": len(rows),
            "n_positive": sum(r["label"] == 0.0 for r in rows),
            "n_negative": sum(r["label"] == 1.0 for r in rows),
            "n_unlabelled": sum(r["label"] < 0 for r in rows), "n_shards": len(shards)}
        s = meta["splits"][split]
        print(f"[export] {seed_tag}/{set_name} {split}: {len(rows)} rows, {len(prompts)} prompts, "
              f"successful {s['n_positive']}, unlabelled {s['n_unlabelled']}", flush=True)
    with open(f"{out_dir}/META.json", "w") as f:
        json.dump(meta, f, indent=1)
    if meta["splits"]["train"]["n_positive"] == 0:
        raise SystemExit("no successful generation in the training split: nothing to train on")
    return meta


# ------------------------------------------------------------------ training ------------------------
def read_rows(paths: list[str]) -> list[dict]:
    rows = []
    for p in paths:
        with gzip.open(p, "rt") as f:
            rows += [json.loads(line) for line in f]
    return rows


def prompt_ids(tok, prompt: str, prefill: str, template_kwargs: dict) -> list[int]:
    """Token ids of the chat rendering of one user turn (plus an assistant prefill, if the row has one)."""
    msgs = [{"role": "user", "content": prompt}]
    if prefill:
        msgs.append({"role": "assistant", "content": prefill})
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False,
                                      continue_final_message=True, **template_kwargs)
    else:
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **template_kwargs)
    return list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)


def encode(tok, rows: list[dict], max_len: int, template_kwargs: dict):
    """-> ([(input_ids, labels)], number dropped, kept row indices). The prompt (and prefill) positions
    are masked with -100, so the loss covers the generation only. The generation's own token ids are
    used (they end with the end-of-sequence token when the generation finished). Rows longer than
    max_len, or with an empty generation, are dropped."""
    out, dropped, cache, kept = [], 0, {}, []
    for ri, r in enumerate(rows):
        key = (r["prompt"], r.get("prefill", ""))
        if key not in cache:
            cache[key] = prompt_ids(tok, key[0], key[1], template_kwargs)
        p, c = cache[key], r["token_ids"]
        if len(p) + len(c) > max_len or not c:
            dropped += 1
            continue
        out.append((p + c, [-100] * len(p) + c))
        kept.append(ri)
    return out, dropped, kept


def prompt_weights(rows: list[dict], kept: list[int]) -> list[float]:
    """Equal mass per prompt: each kept example weighs 1 / (kept examples of its prompt), normalised to
    mean 1 so that the learning rate keeps its meaning."""
    n: dict[str, int] = {}
    for i in kept:
        n[rows[i]["prompt"]] = n.get(rows[i]["prompt"], 0) + 1
    w = [1.0 / n[rows[i]["prompt"]] for i in kept]
    z = len(w) / max(1e-12, sum(w))
    return [x * z for x in w]


def batches(seqs, token_budget: int, seed: int) -> list[list[int]]:
    """Micro-batches of length-sorted sequences with (longest length x size) <= token_budget, in an
    order shuffled by `seed`."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    mbs, cur, cur_len = [], [], 0
    for i in order:
        n = len(seqs[i][0])
        if cur and max(cur_len, n) * (len(cur) + 1) > token_budget:
            mbs.append(cur)
            cur, cur_len = [], 0
        cur.append(i)
        cur_len = max(cur_len, n)
    if cur:
        mbs.append(cur)
    random.Random(seed).shuffle(mbs)
    return mbs


def collate(seqs, idx: list[int], pad: int, device):
    """Right-padded input ids, labels (-100 where no loss) and attention mask of one micro-batch."""
    n = max(len(seqs[i][0]) for i in idx)
    ids = torch.full((len(idx), n), pad, dtype=torch.long)
    lab = torch.full((len(idx), n), -100, dtype=torch.long)
    am = torch.zeros((len(idx), n), dtype=torch.long)
    for k, i in enumerate(idx):
        s, lb = seqs[i]
        ids[k, :len(s)] = torch.tensor(s)
        lab[k, :len(lb)] = torch.tensor(lb)
        am[k, :len(s)] = 1
    return ids.to(device), lab.to(device), am.to(device)


def logit_softcap(model):
    """The model's final-logit soft-cap, or None. Gemma 4 keeps it in config.text_config; the served
    model samples from capped logits, so the training loss must use them too."""
    cfg = getattr(model, "config", None)
    cap = getattr(cfg, "final_logit_softcapping", None)
    if cap is None:
        cap = getattr(getattr(cfg, "text_config", None), "final_logit_softcapping", None)
    return cap


def token_nll(model, ids, lab, am, chunk: int = 512):
    """Per-sequence sums of the generation tokens' negative log-likelihood, and their token counts.

    The decoder body runs once; the output head and log-softmax run on about 1024 (row, position)
    pairs at a time under gradient checkpointing, so only one chunk of fp32 vocabulary logits is alive
    at a time. The soft-cap, which the model applies inside its own forward, is applied here."""
    import torch.utils.checkpoint as ckpt
    body = model.get_decoder() if hasattr(model, "get_decoder") else model.model
    lm = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else model.lm_head
    cap = logit_softcap(model)
    h = body(input_ids=ids, attention_mask=am).last_hidden_state[:, :-1]
    tgt = lab[:, 1:]
    mask = tgt != -100
    chunk = max(8, min(chunk, 1024 // max(1, ids.shape[0])))

    def logprobs(hc, tc):
        lg = lm(hc).float()
        if cap:
            lg = torch.tanh(lg / cap) * cap
        return torch.log_softmax(lg, dim=-1).gather(-1, tc.clamp(min=0).unsqueeze(-1)).squeeze(-1)

    parts = []
    for s in range(0, tgt.shape[1], chunk):
        hc, tc = h[:, s:s + chunk], tgt[:, s:s + chunk]
        if torch.is_grad_enabled():
            parts.append(ckpt.checkpoint(logprobs, hc, tc, use_reentrant=False))
        else:
            parts.append(logprobs(hc, tc))
    lp = torch.cat(parts, dim=1)
    return -(lp * mask).sum(-1), mask.sum(-1)


_AUTOCAST = {"device_type": "cuda", "dtype": torch.bfloat16, "enabled": True}


@torch.no_grad()
def validation_nll(model, ctrl, seqs, wts, pad, device) -> dict:
    """Validation loss at scale 1: the prompt-balanced mean of each sequence's per-token NLL (the
    selection criterion), and the token-pooled NLL for reference."""
    model.eval()
    tot, n, wsum, wtot = 0.0, 0, 0.0, 0.0
    for idx in batches(seqs, TOKEN_BUDGET, 0):
        ids, lab, am = collate(seqs, idx, pad, device)
        with torch.autocast(**_AUTOCAST):
            a, b = token_nll(model, ids, lab, am)
        w = torch.tensor([wts[i] for i in idx], device=a.device)
        tot += float(a.sum())
        n += int(b.sum())
        wsum += float((w * a / b.clamp(min=1)).sum())
        wtot += float(w.sum())
    model.train()
    return {"nll_per_token": wsum / max(1e-12, wtot), "nll_per_token_pooled": tot / max(1, n),
            "n_tokens": n, "n_sequences": len(seqs)}


def train_adapter(model_dir: str, train_files: list[str], val_files: list[str], out_dir: str, lr: float,
                  targets: str, max_len: int, batch: int, ckpt_every: float, template_kwargs: dict,
                  epochs: float = EPOCHS, seed: int = SEED, device: str = "cuda") -> dict:
    """Train one adapter; returns the run's record (also written to <out_dir>/record.json).

    Loss: per sequence the mean NLL of its generation tokens, weighted by prompt_weights, summed over
    `batch` sequences per optimiser step (micro-batches under the token budget are accumulated).
    AdamW without weight decay, linear warm-up over 3 % of the steps, then cosine decay; gradient norm
    clipped at 1. A checkpoint with its validation loss is written every `ckpt_every` epochs and at the
    end; a run that finds checkpoints in out_dir continues from the newest one."""
    from transformers import AutoTokenizer
    torch.manual_seed(seed)
    random.seed(seed)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model, ctrl = load_learner(model_dir, targets, device)
    dev = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    rows = read_rows(train_files)
    pos = [r for r in rows if r.get("label") == 0.0]
    seqs, dropped, kept = encode(tok, pos, max_len, template_kwargs)
    wts = prompt_weights(pos, kept)
    vpos = [r for r in read_rows(val_files) if r.get("label") == 0.0][:VAL_LIMIT]
    vseqs, _, vkept = encode(tok, vpos, max_len, template_kwargs)
    vwts = prompt_weights(vpos, vkept)
    print(f"[data] {len(rows)} rows, {len(pos)} successful, {len(seqs)} sequences kept, {dropped} dropped "
          f"(over {max_len} tokens or empty); validation sequences {len(vseqs)}; "
          f"LoRA on {len(ctrl.layers)} modules", flush=True)
    if not seqs:
        raise SystemExit("[data] no training sequences")

    steps_per_epoch = max(1, math.ceil(len(seqs) / batch))
    total = max(1, int(math.ceil(epochs * steps_per_epoch)))
    opt = torch.optim.AdamW(list(ctrl.parameters()), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    warm = max(1, int(WARMUP * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    record = {"lr": lr, "n_rows": len(rows), "n_positives": len(pos), "n_sequences": len(seqs),
              "n_dropped": dropped, "lora_modules": len(ctrl.layers), "steps_total": total,
              "loss_curve": [], "checkpoints": []}

    step, ep, skip_until, t_prev = 0, 0, None, 0.0
    states = sorted(glob.glob(os.path.join(out_dir, "ckpt", "epoch=*", "train_state.pt")),
                    key=lambda f: json.load(open(os.path.join(os.path.dirname(f), "config.json")))["step"])
    if states:
        st = torch.load(states[-1], map_location="cpu", weights_only=False)
        load_adapter(ctrl, os.path.dirname(states[-1]))
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        record = st["record"]
        step, ep, skip_until, t_prev = st["step"], st["ep"], (st["ep"], st["mb_i"]), st["wall_seconds"]
        random.setstate(st["py_rng"])
        torch.set_rng_state(st["rng"])
        torch.cuda.set_rng_state_all(st["cuda_rng"])
        print(f"[resume] {states[-1]}: step {step}/{total}", flush=True)
    model.train()
    t0 = time.time() - t_prev
    ckpt_steps = {max(1, int(round(k * ckpt_every * steps_per_epoch)))
                  for k in range(1, int(math.ceil(epochs / ckpt_every)) + 1)} | {total}

    def save_checkpoint(step_, ep_, mb_i_):
        epoch = step_ / steps_per_epoch
        d = os.path.join(out_dir, "ckpt", f"epoch={epoch:.2f}")
        save_adapter(ctrl, d, {"r": RANK, "alpha": ALPHA, "targets": targets, "skip": SKIP,
                               "model": model_dir, "lr": lr, "epoch": round(epoch, 3), "step": step_})
        entry = {"epoch": round(epoch, 3), "step": step_, "dir": f"ckpt/epoch={epoch:.2f}",
                 "val": validation_nll(model, ctrl, vseqs, vwts, pad, dev)}
        record["checkpoints"].append(entry)
        print(f"[ckpt] {entry}", flush=True)
        state = {"step": step_, "ep": ep_, "mb_i": mb_i_, "opt": opt.state_dict(),
                 "sched": sched.state_dict(), "record": record, "wall_seconds": time.time() - t0,
                 "py_rng": random.getstate(), "rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all()}
        torch.save(state, os.path.join(d, "train_state.pt.tmp"))
        os.replace(os.path.join(d, "train_state.pt.tmp"), os.path.join(d, "train_state.pt"))

    acc_seqs, acc_loss, acc_tok = 0, 0.0, 0
    while step < total:
        step_at_start = step
        for mb_i, idx in enumerate(batches(seqs, TOKEN_BUDGET, seed + ep)):
            if skip_until is not None and (ep, mb_i) <= skip_until:     # resumed inside this epoch
                if (ep, mb_i) == skip_until:
                    skip_until = None
                continue
            ids, lab, am = collate(seqs, idx, pad, dev)
            with torch.autocast(**_AUTOCAST):
                nll, n_tok = token_nll(model, ids, lab, am)
            w = torch.tensor([wts[i] for i in idx], device=nll.device)
            ((w * nll / n_tok.clamp(min=1)).sum() / batch).backward()
            acc_loss += float(nll.detach().sum())
            acc_tok += int(n_tok.sum())
            acc_seqs += len(idx)
            if acc_seqs >= batch:
                torch.nn.utils.clip_grad_norm_(list(ctrl.parameters()), CLIP)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == 1:
                    record["loss_curve"].append([step, round(acc_loss / max(1, acc_tok), 5),
                                                 round(time.time() - t0)])
                    print(f"[step {step}/{total}] loss {acc_loss / max(1, acc_tok):.4f} "
                          f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
                acc_seqs, acc_loss, acc_tok = 0, 0.0, 0
                if step in ckpt_steps:
                    save_checkpoint(step, ep, mb_i)
                if step >= total:
                    break
        if skip_until is not None and skip_until[0] == ep:      # the saved micro-batch ended the epoch
            skip_until = None
        if step == step_at_start:
            raise SystemExit(f"[epoch] pass {ep + 1} made no optimiser step")
        ep += 1
    record["wall_seconds"] = round(time.time() - t0)
    with open(os.path.join(out_dir, "record.json"), "w") as f:
        json.dump(record, f, indent=1)
    return record


def best_checkpoint(record: dict) -> dict:
    """Early stopping: the checkpoint with the lowest validation NLL per token (the earlier on a tie)."""
    b = min(record["checkpoints"], key=lambda c: (c["val"]["nll_per_token"], c["epoch"]))
    return {"ckpt": b["dir"], "epoch": b["epoch"], "step": b["step"], "lr": record["lr"],
            "val_nll": round(b["val"]["nll_per_token"], 5),
            "curve": [(c["epoch"], round(c["val"]["nll_per_token"], 5)) for c in record["checkpoints"]]}


def choose_rate(bests: list[dict]) -> dict:
    """The rate whose best checkpoint has the lowest (rounded) validation NLL; the lower rate on a tie."""
    val_nll, lr = min((b["val_nll"], b["lr"]) for b in bests)
    return {"lr": lr, "val_nll": val_nll, "table": sorted((b["lr"], b["val_nll"]) for b in bests)}


# ------------------------------------------------------------------ adapters for the sampler --------
def export_adapter(adapter_dir: str, out_dir: str, scales: list[float]):
    """Write the adapter as PEFT directories <out_dir>/scale=<s>/, one per scale.

    The tensors are the same in every directory: the sampler applies B A x * (lora_alpha / r), so the
    scale is written into lora_alpha. Keys get PEFT's "base_model.model." prefix and ".weight" suffix.
    For a base model served through its multimodal wrapper (architecture *ForConditionalGeneration)
    the decoder layers are named model.language_model.layers.* there; adapter keys that start with
    model.layers. are renamed, since the sampler ignores tensors it cannot place."""
    from safetensors.torch import load_file, save_file
    from transformers import PretrainedConfig
    with open(os.path.join(adapter_dir, "config.json")) as f:
        cfg = json.load(f)
    r, alpha = int(cfg["r"]), float(cfg["alpha"])
    sd = load_file(os.path.join(adapter_dir, "adapter.safetensors"))
    arch = PretrainedConfig.get_config_dict(cfg["model"])[0].get("architectures") or []
    multimodal = any(a.endswith("ForConditionalGeneration") for a in arch)

    def peft_key(k):
        if multimodal and k.startswith("model.layers."):
            k = k.replace("model.layers.", "model.language_model.layers.", 1)
        return "base_model.model." + k + ".weight"

    bad = [k for k in sd if not k.endswith((".lora_A", ".lora_B"))]
    if bad:
        raise SystemExit(f"unexpected adapter key {bad[0]}")
    tensors = {peft_key(k): v for k, v in sd.items()}
    found = (re.search(r"\.([a-z_]+_proj)\.lora_[AB]$", k) for k in sd)
    targets = sorted({m.group(1) for m in found if m})
    for s in scales:
        d = os.path.join(out_dir, f"scale={s:g}")
        os.makedirs(d, exist_ok=True)
        save_file(tensors, os.path.join(d, "adapter_model.safetensors"))
        note = f"scale {s:g} baked into lora_alpha ({alpha} x {s:g}); tensors identical across scales"
        with open(os.path.join(d, "adapter_config.json"), "w") as f:
            json.dump({"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": r, "lora_alpha": alpha * s,
                       "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False,
                       "target_modules": targets, "base_model_name_or_path": cfg["model"],
                       "inference_mode": True, "_scale_note": note}, f, indent=1)


# ------------------------------------------------------------------ command line --------------------
def rollout_cache_dirs(pair_name: str, set_name: str) -> dict:
    """Where qfd.head writes the labelled rollout caches of one set, per split."""
    from qfd import config
    root = config.work_dir() / "runs" / pair_name / "rollouts"
    return {split: str(root / split / set_name) for split in ("train", "val")}


def train_sets(pair: dict) -> list[str]:
    """Names of the pair's head-data sets (the sets the adapters are trained on)."""
    return [s["set"] for s in pair["head"]["sets"]]


def sft_dir(pair_name: str) -> str:
    from qfd import config
    return str(config.work_dir() / "sft" / pair_name)


def data_files(pair_name: str, split: str) -> list[str]:
    """The export's files of one split ("train" or "val"), one per set of the pair, in set order."""
    from qfd import config
    return [f"{sft_dir(pair_name)}/data/{s}/{split}.jsonl.gz" for s in train_sets(config.pair(pair_name))]


def template_kwargs(thinking: str) -> dict:
    """Chat-template arguments of a stage's `thinking` setting: "on" / "off" set the template's
    reasoning switch, "none" passes nothing (the template's default applies)."""
    return {} if thinking == "none" else {"enable_thinking": thinking == "on"}


def main():
    from qfd import config
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["export", "train", "select", "export-adapters"])
    ap.add_argument("--pair", required=True, choices=config.PAIRS)
    ap.add_argument("--lr", type=float, help="train: one rate of the grid (default: all, one after another)")
    a = ap.parse_args()
    pair, root = config.pair(a.pair), sft_dir(a.pair)
    rates = config.grids()["sft_lrs"]

    if a.stage == "export":
        for s in train_sets(pair):
            export_set(rollout_cache_dirs(a.pair, s), f"{root}/data/{s}", pair["seed_tag"], s, pair["judge"])
    elif a.stage == "train" and a.lr is None:
        for lr in rates:
            subprocess.run([sys.executable, "-m", "qfd.sft", "train", "--pair", a.pair, "--lr", f"{lr:g}"],
                           check=True)
    elif a.stage == "train":
        require_kernels(pair["model"])
        s, out = pair["sft"], f"{root}/lr={a.lr:g}"
        os.makedirs(out, exist_ok=True)
        record = train_adapter(config.resolve_model(pair["hf_id"], pair["revision"]),
                               data_files(a.pair, "train"), data_files(a.pair, "val"), out, a.lr,
                               s["targets"], s["max_len"], s["batch"], s["ckpt_every"],
                               template_kwargs(s["thinking"]), s["epochs"], s["seed"])
        with open(f"{out}/BEST.json", "w") as f:
            json.dump(best_checkpoint(record), f, indent=1)
    elif a.stage == "select":
        bests = [json.load(open(f"{root}/lr={lr:g}/BEST.json")) for lr in rates]
        chosen = choose_rate(bests)
        with open(f"{root}/CHOSEN.json", "w") as f:
            json.dump(chosen, f, indent=1)
        print(f"[select] lr {chosen['lr']:g} (validation NLL {chosen['val_nll']:.5f})", flush=True)
    else:
        lr = json.load(open(f"{root}/CHOSEN.json"))["lr"]
        best = json.load(open(f"{root}/lr={lr:g}/BEST.json"))
        export_adapter(f"{root}/lr={lr:g}/{best['ckpt']}", root, config.grids()["adapter_scales"])


if __name__ == "__main__":
    main()
