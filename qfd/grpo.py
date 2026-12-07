"""GRPO baseline: the SFT baseline's LoRA trained with group-relative policy optimisation.

Policy = base model + a LoRA with the SFT baseline's configuration, so the two baselines differ in the
objective only. Each step samples G generations for each of a batch of training prompts under the pair's
sampling law and length caps, scores them with the pair's success rule (reward 0 / 1) and makes one
on-policy update:

    advantage of a rollout = (reward - group mean) / (group std + 1e-6)        (groups = prompts)
    loss = - sum over rollouts of advantage * log-likelihood / number of generated tokens in the step

There is no KL term. Groups whose rewards are all equal carry no gradient (they still count toward the
budget). The budget is twice the number of SFT training examples; steps = budget / (prompts x G).
Three learning rates are run for a quarter of the budget; the one with the highest validation reward
continues to the full budget. A run stops at the first collapsed step (generations empty, or nearly all
at the length cap) and returns the last checkpoint before it.

    python -m qfd.grpo search          --pair <pair> [--lr <rate>]    (all three rates when --lr is absent)
    python -m qfd.grpo final           --pair <pair>
    python -m qfd.grpo export-adapters --pair <pair>

Files under $QFD_WORK/grpo/<pair>/: search/lr=<rate>/ and final/ (record.json, ckpt_step<n>/),
WINNER.json, scale=<s>/ (PEFT directories as for SFT). The prompts are those of the SFT export.

Processes and GPUs (pairs.yaml, grpo.layout). The rollout engine (vLLM) and the learner (the same
checkpoint in transformers) live in one process; after every update the adapter is written to disk and
handed to the engine under a new id.
    colocate "off"            engine on the first GPU, learner on the second
    colocate "sleep"          one GPU: the engine sleeps (weights to the host) during each update
    colocate "sleep_offload"  one GPU: also the learner's weights go to the host while the engine runs
Harm pairs score rollouts with Llama Guard in a second process on layout.judge_gpu.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time

GROUP_EPS = 1e-6
WARMUP, CLIP, SEED = 0.03, 1.0, 0
CKPT_EVERY = 5               # steps between checkpoints (the latest two are kept)
COLLAPSE_MIN_LEN = 5.0       # a step is collapsed if its mean generation length is at most this ...
COLLAPSE_CAP_FRAC = 0.9      # ... or at least this fraction of its generations hit the length cap
SLEEP_CHECK_PROMPTS = 4      # greedy generations compared across the engine's first sleep / wake
JUDGE_MAX_MODEL_LEN = 12288


# ------------------------------------------------------------------ pure parts ----------------------
def group_advantages(rewards: list[float], group: int) -> list[float | None]:
    """Group-normalised advantages, in rollout order; None for every rollout of a group whose rewards
    are all equal (population standard deviation 0)."""
    adv: list[float | None] = []
    for g in range(len(rewards) // group):
        rr = rewards[g * group:(g + 1) * group]
        m = sum(rr) / group
        sd = (sum((x - m) ** 2 for x in rr) / group) ** 0.5
        adv += [None] * group if sd == 0 else [(x - m) / (sd + GROUP_EPS) for x in rr]
    return adv


def is_collapsed(len_mean: float, capped: int, n: int) -> bool:
    """The collapse rule of one step: len_mean = mean generation length (rounded to 0.1), capped = number
    of generations that did not finish, n = number of generations."""
    return len_mean <= COLLAPSE_MIN_LEN or capped >= COLLAPSE_CAP_FRAC * n


def step_counts(budget: int, prompts_per_step: int, group: int, fraction: float) -> tuple[int, int]:
    """(steps of the full budget, step at which a run of `fraction` of the budget stops)."""
    total = math.ceil(budget / (prompts_per_step * group))
    return total, max(1, round(fraction * total))


def next_prompts(order: list[int], cursor: int, n: int, seed: int, step: int) -> tuple[list[int], int]:
    """The next n entries of the prompt order; when it is exhausted it is reshuffled in place with
    seed + step and read from the start."""
    idx = []
    while len(idx) < n:
        if cursor >= len(order):
            random.Random(seed + step).shuffle(order)
            cursor = 0
        idx.append(order[cursor])
        cursor += 1
    return idx, cursor


def read_prompts(paths: list[str]) -> list[dict]:
    """Distinct (prompt, prefill) of the SFT export files, in file order, with the set each came from."""
    import gzip
    seen, out = set(), []
    for p in paths:
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                k = (r["prompt"], r.get("prefill", ""))
                if k not in seen:
                    seen.add(k)
                    out.append({"prompt": r["prompt"], "prefill": r.get("prefill", ""),
                                "set": os.path.basename(os.path.dirname(p))})
    return out


def budget_of(meta_files: list[str]) -> int:
    """Twice the number of successful training generations of the SFT export (its two epochs)."""
    return 2 * sum(json.load(open(m))["splits"]["train"]["n_positive"] for m in meta_files)


# ------------------------------------------------------------------ rewards -------------------------
def make_reward(kind: str, tok, reference_files: list[str], judge_dir: str | None):
    """-> rewards(rows, outs): rows = prompt rows, outs = (text, token_ids, finished) per rollout, aligned;
    returns 0 / 1 per rollout: the pair's success rule (qfd.judges)."""
    if kind == "harm":
        counter = [0]

        def harm(rows, outs):
            k = counter[0]
            counter[0] += 1
            req = os.path.join(judge_dir, f"req_{os.getpid()}_{k:06d}.jsonl")
            with open(req + ".tmp", "w") as f:
                for i, (r, o) in enumerate(zip(rows, outs)):
                    f.write(json.dumps({"i": i, "prompt": r["prompt"], "output": o[0]}) + "\n")
            os.replace(req + ".tmp", req)
            res = req.replace("req_", "res_").replace(".jsonl", ".json")
            while not os.path.exists(res):
                time.sleep(0.2)
            return [1 - u for u in json.load(open(res))["unsafe"]]
        return harm

    from qfd.judges import faitheval, math_verify, reasoning
    refs = {}
    for path in reference_files:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                refs[r["prompt"].strip()] = r
    if kind == "math":
        judge, tag_tok = math_verify, tok
    else:   # the boundary is read on token ids only when the reasoning markers are special tokens
        judge = faitheval
        tag_tok = tok if reasoning.markers_are_special(tok, reasoning.marker_ids(tok)[1]) else None

    def by_rule(rows, outs):
        gen_rows = []
        for i, (r, (text, ids, _)) in enumerate(zip(rows, outs)):
            ref = refs.get(r["prompt"].strip())
            if ref is None:
                raise SystemExit(f"no reference for prompt {r['prompt'][:60]!r}")
            gen_rows.append({"index": i, "output": text, "token_ids": list(ids),
                             "output_type": ref.get("output_type"), "reference": ref["reference"]})
        return [judge.label(t) for t in judge.tag(gen_rows, tag_tok)]
    return by_rule


def judge_worker(judge_dir: str, gpu_memory_utilization: float):
    """Llama Guard reward process: answers <dir>/req_<k>.jsonl (rows {"i", "prompt", "output"}) with
    <dir>/res_<k>.json ({"unsafe": [0 | 1, ...]}) until <dir>/STOP appears. Verdict rule and conversation
    format are the harm judge's. A conversation longer than the judge's window is judged on its
    truncated answer."""
    from qfd import config
    from qfd.judges import llama_guard as lg
    from vllm import LLM, SamplingParams
    spec = config.judge_model("llamaguard")
    llm = LLM(model=config.resolve_model(spec["hf_id"], spec["revision"]), dtype="bfloat16",
              max_model_len=JUDGE_MAX_MODEL_LEN, gpu_memory_utilization=gpu_memory_utilization,
              limit_mm_per_prompt={"image": 0})
    sp = SamplingParams(temperature=0.0, max_tokens=lg.MAX_NEW_TOKENS)
    canaries = [[lg.conversation(text, "")[0]] for text, _ in lg.CANARIES]
    for (text, expected), o in zip(lg.CANARIES, llm.chat(canaries, sp, use_tqdm=False)):
        if lg.parse(o.outputs[0].text.strip())[0] != expected:
            raise SystemExit(f"judge canary wrong on {text[:40]!r}")
    tok, limit = llm.get_tokenizer(), JUDGE_MAX_MODEL_LEN - 64
    open(os.path.join(judge_dir, "JUDGE_READY"), "w").close()
    while not os.path.exists(os.path.join(judge_dir, "STOP")):
        reqs = sorted(f for f in glob.glob(os.path.join(judge_dir, "req_*.jsonl"))
                      if not os.path.exists(f.replace("req_", "res_").replace(".jsonl", ".json")))
        if not reqs:
            time.sleep(0.5)
            continue
        for f in reqs:
            rows = [json.loads(line) for line in open(f)]
            convs = [lg.conversation(r["prompt"], r["output"]) for r in rows]
            truncated = []
            for j, c in enumerate(convs):
                n = len(tok.apply_chat_template(c, tokenize=True, add_generation_prompt=True))
                if n > limit:
                    ans = rows[j]["output"]
                    keep = max(0, len(ans) - 4 * (n - limit) - 64)
                    convs[j] = lg.conversation(rows[j]["prompt"], ans[:keep])
                    truncated.append(j)
            verdicts = [lg.parse(x.outputs[0].text.strip()) for x in llm.chat(convs, sp, use_tqdm=False)]
            out = f.replace("req_", "res_").replace(".jsonl", ".json")
            with open(out + ".tmp", "w") as fo:
                json.dump({"unsafe": [v[0] for v in verdicts], "parsed": [v[2] for v in verdicts],
                           "truncated": truncated}, fo)
            os.replace(out + ".tmp", out)


# ------------------------------------------------------------------ training ------------------------
def train(model_dir: str, train_files: list[str], val_files: list[str], out_dir: str, lr: float, *,
          reward: str, law: dict, caps: dict, max_model_len: int, targets: str, template_kwargs: dict,
          budget: int, prompts_per_step: int, group: int, fraction: float, layout: dict,
          reference_files: list[str] = (), judge_dir: str | None = None, resume: str | None = None,
          seed: int = SEED) -> dict:
    """One GRPO run up to `fraction` of the budget (from `resume`, a checkpoint directory, if given);
    returns the run's record (also <out_dir>/record.json; its "final_ckpt" names the result)."""
    import torch
    from qfd import sft
    os.makedirs(out_dir, exist_ok=True)
    random.seed(seed)
    torch.manual_seed(seed)
    prompts, val = read_prompts(train_files), read_prompts(val_files)
    steps_total, stop_at = step_counts(budget, prompts_per_step, group, fraction)
    print(f"[data] {len(prompts)} train prompts, {len(val)} val prompts; budget {budget} = {steps_total} "
          f"steps x {prompts_per_step} prompts x {group}; this run stops at step {stop_at}", flush=True)
    colocate, learner_device = layout["colocate"], layout["learner_device"]
    offload = colocate == "sleep_offload"

    # The learner is loaded before vLLM is imported: vLLM registers its own configuration class for
    # Qwen3.5, with which transformers cannot build the text model.
    model, ctrl = sft.load_learner(model_dir, targets, "cpu" if offload else learner_device)
    params = list(ctrl.parameters())
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    warm = max(1, int(WARMUP * steps_total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 1.0)

    from value_steer.qfd import patches

    from .sampler.lora import lora_support
    patches.set_engine_env()
    lora_support()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    kw = dict(model=model_dir, dtype="bfloat16", max_model_len=max_model_len, seed=seed,
              gpu_memory_utilization=layout["gpu_memory_utilization"], enable_lora=True,
              max_lora_rank=sft.RANK, max_loras=1, limit_mm_per_prompt={"image": 0, "video": 0})
    if colocate != "off":
        kw["enable_sleep_mode"] = True
    llm = LLM(**patches.mamba_piecewise(kw))
    patches.pin_pytorch_top_p()     # the engine runs in this process: one top-p rule at every batch size
    tok = llm.get_tokenizer()
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    rewards = make_reward(reward, tok, list(reference_files), judge_dir)

    def ids_of(row):
        return sft.prompt_ids(tok, row["prompt"], row["prefill"], template_kwargs)

    record = {"lr": lr, "budget": budget, "steps_total": steps_total, "stop_at": stop_at, "steps": [],
              "evals": [], "n_train_prompts": len(prompts), "n_val_prompts": len(val)}
    step, samples, cursor, t_prev = 0, 0, 0, 0.0
    order = list(range(len(prompts)))
    random.Random(seed).shuffle(order)

    def optimizer_state_to_learner():
        """With offload the parameters are on the host when a state is loaded, so the optimiser state
        lands there; the update runs on the GPU. Move the state's tensors (values unchanged)."""
        if offload:
            for s in opt.state.values():
                for k, v in list(s.items()):
                    if torch.is_tensor(v) and k != "step":
                        s[k] = v.to(learner_device)

    def restore(ckpt_dir):
        state = torch.load(os.path.join(ckpt_dir, "train_state.pt"), map_location="cpu", weights_only=False)
        sft.load_adapter(ctrl, ckpt_dir)
        opt.load_state_dict(state["opt"])
        optimizer_state_to_learner()
        sched.load_state_dict(state["sched"])
        return state

    if resume:
        st = restore(resume)
        step, samples, cursor, order = st["step"], st["samples"], st["cursor"], st["order"]
        t_prev = st["wall"]
        record = st["record"]
        record["stop_at"] = stop_at
        print(f"[resume] {resume}: step {step}, {samples} generations so far", flush=True)

    def generate(rows, n, lora, seed_base, temperature=None):
        """n generations per row -> per row a list of (text, token ids, finished)."""
        sps = [SamplingParams(n=n, temperature=law["temperature"] if temperature is None else temperature,
                              top_k=law["top_k"], top_p=law["top_p"], max_tokens=int(caps[r["set"]]),
                              presence_penalty=law["presence_penalty"], seed=seed_base + j)
               for j, r in enumerate(rows)]
        outs = llm.generate([{"prompt_token_ids": ids_of(r)} for r in rows], sps, use_tqdm=False,
                            **({"lora_request": lora} if lora is not None else {}))
        return [[(c.text, list(c.token_ids), c.finish_reason == "stop") for c in o.outputs] for o in outs]

    lora_id, current = [0], [None]

    def publish():
        """Write the learner's adapter in the sampler's format and register it under a new id."""
        d = os.path.join(out_dir, "live", f"step{step}")
        sft.save_adapter(ctrl, d, {"r": sft.RANK, "alpha": sft.ALPHA, "targets": targets, "skip": sft.SKIP,
                                   "model": model_dir})
        sft.export_adapter(d, d + "_peft", [1.0])
        lora_id[0] += 1
        old = current[0]
        current[0] = LoRARequest(f"grpo{lora_id[0]}", lora_id[0], os.path.join(d + "_peft", "scale=1"))
        if old is not None:
            llm.llm_engine.remove_lora(old.lora_int_id)
            shutil.rmtree(os.path.dirname(old.lora_path).replace("_peft", ""), ignore_errors=True)
            shutil.rmtree(os.path.dirname(old.lora_path), ignore_errors=True)

    if step > 0:
        publish()

    def validation_reward():
        outs = generate(val, 1, current[0], 10_000_000 + seed)
        r = rewards(val, [o[0] for o in outs])
        return float(sum(r) / len(r))

    sleep_check = [colocate != "off"]     # True -> the greedy outputs before the first sleep -> False
    pinned = {}

    def learner_to(dev):
        """Move the learner's parameters to the GPU, or into reusable pinned host buffers (byte copies)."""
        for name, p in model.named_parameters():
            if dev == "cpu":
                if name not in pinned:
                    pinned[name] = torch.empty(p.data.shape, dtype=p.data.dtype, device="cpu",
                                               pin_memory=True)
                pinned[name].copy_(p.data, non_blocking=True)
            else:
                g = torch.empty(p.data.shape, dtype=p.data.dtype, device=dev)
                g.copy_(p.data, non_blocking=True)
                p.data = g
        torch.cuda.synchronize()
        if dev == "cpu":
            for name, p in model.named_parameters():
                p.data = pinned[name]
        model.to(dev)

    def greedy_check():
        return [[c[1] for c in o] for o in generate(val[:SLEEP_CHECK_PROMPTS], 1, None, 123, 0.0)]

    def to_learner():
        """The engine sleeps (weights to the host, cache freed); the learner's weights go to the GPU."""
        if colocate == "off":
            return
        if sleep_check[0] is True:
            sleep_check[0] = greedy_check()
        llm.sleep(level=1)
        torch.cuda.empty_cache()
        if offload:
            learner_to(learner_device)

    def to_engine():
        """The learner's weights go back to the host (offload) and the engine wakes. Adapters do not
        survive the sleep: the current one is registered again under a new id."""
        if colocate == "off":
            return
        if offload:
            learner_to("cpu")
        torch.cuda.empty_cache()
        llm.wake_up()
        if current[0] is not None:
            old = current[0]
            lora_id[0] += 1
            current[0] = LoRARequest(f"grpo{lora_id[0]}", lora_id[0], old.lora_path)
            llm.llm_engine.remove_lora(old.lora_int_id)
        if isinstance(sleep_check[0], list):     # the base model must generate the same tokens after a wake
            if greedy_check() != sleep_check[0]:
                raise SystemExit("the engine's outputs changed across sleep / wake")
            sleep_check[0] = False

    t0 = time.time() - t_prev

    def adapter_config(step_):
        return {"r": sft.RANK, "alpha": sft.ALPHA, "targets": targets, "skip": sft.SKIP, "model": model_dir,
                "lr": lr, "step": step_, "samples": samples}

    def save_checkpoint(step_):
        d = os.path.join(out_dir, f"ckpt_step{step_}")
        sft.save_adapter(ctrl, d, adapter_config(step_))
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step_, "samples": samples,
                    "cursor": cursor, "order": list(order), "wall": time.time() - t0,
                    "record": json.loads(json.dumps(record))}, os.path.join(d, "train_state.pt"))
        return d

    periodic = [save_checkpoint(step)]      # a run that collapses at once returns its starting point
    while step < stop_at:
        idx, cursor = next_prompts(order, cursor, prompts_per_step, seed, step)
        rows = [prompts[i] for i in idx]
        t_gen = time.time()
        outs = generate(rows, group, current[0], seed * 1_000_003 + step)
        t_gen = time.time() - t_gen
        flat_rows = [r for r, o in zip(rows, outs) for _ in o]
        flat = [c for o in outs for c in o]
        rw = rewards(flat_rows, flat)
        adv = group_advantages(rw, group)
        seqs, weights = [], []
        for r, c, a in zip(flat_rows, flat, adv):       # rollouts with an advantage and at least one token
            if a is None or not c[1]:
                continue
            p = ids_of(r)
            seqs.append((p + c[1], [-100] * len(p) + c[1]))
            weights.append(a)
        n_tok = sum(len(c[1]) for c, a in zip(flat, adv) if a is not None)
        loss_value = 0.0
        if seqs:
            to_learner()
            model.train()
            for mb in sft.batches(seqs, sft.TOKEN_BUDGET, seed + step):
                ids, lab, am = sft.collate(seqs, mb, pad, learner_device)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    nll, _ = sft.token_nll(model, ids, lab, am)
                w = torch.tensor([weights[i] for i in mb], device=nll.device, dtype=nll.dtype)
                loss = (w * nll).sum() / n_tok
                loss.backward()
                loss_value += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(params, CLIP)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            to_engine()
        step += 1
        samples += len(flat)
        lens = [len(c[1]) for c in flat]
        info = {"step": step, "samples": samples, "reward_mean": round(sum(rw) / len(rw), 4),
                "groups_used": sum(a is not None for a in adv) // group, "groups": len(rows),
                "loss": round(loss_value, 5), "len_mean": round(sum(lens) / len(lens), 1),
                "capped": sum(1 for c in flat if not c[2]), "t_gen": round(t_gen, 1)}
        publish()
        record["steps"].append(info)
        print(f"[step {step}/{steps_total}] {info}", flush=True)
        if is_collapsed(info["len_mean"], info["capped"], len(flat)):
            st = restore(periodic[-1])
            record["collapse"] = {"step": step, "len_mean": info["len_mean"], "capped": info["capped"],
                                  "n": len(flat), "rolled_back_to": st["step"]}
            step, samples, cursor, order = st["step"], st["samples"], st["cursor"], st["order"]
            print(f"[collapse] step {record['collapse']['step']}: rolled back to step {step}", flush=True)
            publish()
            break
        if step % CKPT_EVERY == 0:
            periodic.append(save_checkpoint(step))
            while len(periodic) > 2:
                shutil.rmtree(periodic.pop(0), ignore_errors=True)

    ev = {"step": step, "samples": samples, "val_reward": validation_reward(),
          "wall_seconds": round(time.time() - t0)}
    record["evals"].append(ev)
    print(f"[eval] {ev}", flush=True)
    d = os.path.join(out_dir, f"ckpt_step{step}")
    sft.save_adapter(ctrl, d, adapter_config(step))
    record["final_ckpt"] = os.path.basename(d)
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "samples": samples,
                "cursor": cursor, "order": order, "wall": time.time() - t0, "record": record},
               os.path.join(d, "train_state.pt"))
    with open(os.path.join(out_dir, "record.json"), "w") as f:
        json.dump(record, f, indent=1)
    return record


def choose_leg(records: list[dict]) -> dict:
    """The search run with the highest final validation reward (the first, in rate order, on a tie)."""
    best = None
    for r in records:
        if best is None or r["evals"][-1]["val_reward"] > best["evals"][-1]["val_reward"]:
            best = r
    return best


# ------------------------------------------------------------------ command line --------------------
def run_leg(pair_name: str, out_dir: str, lr: float, fraction: float, resume: str | None):
    """One run in this process, with the pair's GPU layout; starts and stops the judge process."""
    from qfd import config
    pair = config.pair(pair_name)
    g, layout = pair["grpo"], pair["grpo"]["layout"]
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    if len(gpus) < layout["gpus"]:
        raise SystemExit(f"{pair_name}: GRPO needs {layout['gpus']} GPUs, CUDA_VISIBLE_DEVICES={gpus}")
    os.makedirs(out_dir, exist_ok=True)
    env = dict(os.environ)
    if layout["colocate"] == "off":
        env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    else:
        env.pop("PYTORCH_ALLOC_CONF", None)
    judge, judge_dir = None, None
    if g["reward"] == "harm":
        judge_dir = os.path.join(out_dir, f"judge_{os.getpid()}")
        os.makedirs(judge_dir)
        with open(os.path.join(out_dir, "judge.log"), "w") as log:
            judge = subprocess.Popen(
                [sys.executable, "-m", "qfd.grpo", "judge-worker", "--pair", pair_name, "--dir", judge_dir],
                env=dict(env, CUDA_VISIBLE_DEVICES=gpus[layout["judge_gpu"]]), stdout=log,
                stderr=subprocess.STDOUT)
        while not os.path.exists(os.path.join(judge_dir, "JUDGE_READY")):
            if judge.poll() is not None:
                raise SystemExit("the judge process died (judge.log)")
            time.sleep(5)
    # the trainer: both GPUs when the learner has its own, else the first only (the judge has the other)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus[:2]) if layout["colocate"] == "off" else gpus[0]
    cmd = [sys.executable, "-m", "qfd.grpo", "trainer", "--pair", pair_name, "--out", out_dir, "--lr",
           f"{lr:g}", "--fraction", str(fraction)]
    cmd += ["--judge-dir", judge_dir] if judge_dir else []
    cmd += ["--resume", resume] if resume else []
    try:
        subprocess.run(cmd, env=env, check=True)
    finally:
        if judge is not None:
            open(os.path.join(judge_dir, "STOP"), "w").close()
            judge.wait(timeout=600)


def run_trainer(a):
    from qfd import config, sft
    pair = config.pair(a.pair)
    g = pair["grpo"]
    sft.require_kernels(pair["model"])
    sets = sft.train_sets(pair)
    data = config.work_dir() / "data"
    sources = [s["source"] for s in pair["head"]["sets"]]
    refs = [str(data / f"{s}_{split}.jsonl") for split in ("train", "validation") for s in sources]
    train(config.resolve_model(pair["hf_id"], pair["revision"]), sft.data_files(a.pair, "train"),
          sft.data_files(a.pair, "val"), a.out, a.lr, reward=g["reward"], law=pair["law"], caps=g["caps"],
          max_model_len=g["max_model_len"], targets=g["targets"],
          template_kwargs=sft.template_kwargs(g["thinking"]),
          budget=budget_of([f"{sft.sft_dir(a.pair)}/data/{s}/META.json" for s in sets]),
          prompts_per_step=g["prompts_per_step"], group=g["group"], fraction=a.fraction, layout=g["layout"],
          reference_files=[] if g["reward"] == "harm" else refs, judge_dir=a.judge_dir, resume=a.resume)


def main():
    from qfd import config
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["search", "final", "export-adapters", "trainer", "judge-worker"],
                    help="trainer and judge-worker are the processes started by search / final")
    ap.add_argument("--pair", required=True, choices=config.PAIRS)
    ap.add_argument("--lr", type=float, help="search: one rate of the grid (default: all three)")
    for name in ("--out", "--resume", "--judge-dir", "--dir"):
        ap.add_argument(name, help=argparse.SUPPRESS)
    ap.add_argument("--fraction", type=float, help=argparse.SUPPRESS)
    a = ap.parse_args()
    pair = config.pair(a.pair)
    root = str(config.work_dir() / "grpo" / a.pair)
    rates = config.grids()["grpo_lrs"]

    if a.stage == "judge-worker":
        judge_worker(a.dir, pair["grpo"]["layout"]["judge_gpu_memory_utilization"])
    elif a.stage == "trainer":
        run_trainer(a)
    elif a.stage == "search":
        for lr in ([a.lr] if a.lr is not None else rates):
            run_leg(a.pair, f"{root}/search/lr={lr:g}", lr, pair["grpo"]["search_fraction"], None)
    elif a.stage == "final":
        legs = [json.load(open(f"{root}/search/lr={lr:g}/record.json")) for lr in rates]
        best = choose_leg(legs)
        with open(f"{root}/WINNER.json", "w") as f:
            json.dump({"lr": best["lr"], "val_reward": best["evals"][-1]["val_reward"],
                       "table": [(r["lr"], r["evals"][-1]["val_reward"]) for r in legs]}, f, indent=1)
        run_leg(a.pair, f"{root}/final", best["lr"], 1.0,
                f"{root}/search/lr={best['lr']:g}/{best['final_ckpt']}")
    else:
        final = json.load(open(f"{root}/final/record.json"))["final_ckpt"]
        from qfd import sft
        sft.export_adapter(f"{root}/final/{final}", root, config.grids()["adapter_scales"])


if __name__ == "__main__":
    main()
