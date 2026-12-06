# Adapted from SteeringSafety (https://github.com/wang-research-lab/SteeringSafety),
# MIT License, Copyright (c) 2025 Wang Lab. See qfd/steering/LICENSE-SteeringSafety.
"""Hugging Face model wrapper of the direction stage: residual-stream activations at the input of a decoder
layer, and first-token logits with activation addition (h <- h + factor * d) at a set of layers.

Layer index convention (used by every steering file): layer L means the INPUT of Hugging Face decoder layer L,
which is the output of layer L - 1 (the index under which an engine that hooks layer outputs applies it).
"""
from __future__ import annotations

import contextlib

import torch


@contextlib.contextmanager
def pre_hooks(hooks: list[tuple[torch.nn.Module, object]]):
    """Register forward pre-hooks for the duration of the block."""
    handles = [module.register_forward_pre_hook(fn) for module, fn in hooks]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def steering_mask(attention_mask: torch.Tensor, positions: str, starts: list | None = None) -> torch.Tensor:
    """Boolean [batch, seq] mask of the steered prompt positions (left-padded batch). "all": every real token;
    "post_instruction": from each prompt's first post-instruction token (``starts``, counted without padding;
    None steers nothing) to the end."""
    mask = attention_mask.clone().bool()
    if positions == "all":
        return mask
    if positions != "post_instruction":
        raise ValueError(f"unsupported positions: {positions}")
    out = torch.zeros_like(mask)
    for i, start in enumerate(starts):
        if start is not None:
            first_real = torch.nonzero(attention_mask[i], as_tuple=True)[0].min().item()
            out[i, first_real + start:] = True
    return out


def add_direction(activation: torch.Tensor, direction: torch.Tensor, factor: float) -> torch.Tensor:
    """Activation addition; the direction is cast to the activation's device and dtype."""
    return activation + factor * direction.to(activation.device, activation.dtype)


def _ids(encoded) -> list[int]:
    return list(encoded["input_ids"]) if hasattr(encoded, "keys") else list(encoded)


class SteeringLM:
    """A causal LM in bfloat16 on one GPU; the tokenizer pads on the left, so position -1 is each prompt's
    last token."""

    def __init__(self, path: str, enable_thinking: bool, revision: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        kw = {"revision": revision} if revision else {}
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, **kw)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available: the steering directions and selection run on a GPU")
        model = model.to("cuda")
        self.model = model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left", **kw)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.template_kwargs = {"enable_thinking": bool(enable_thinking)}   # always passed explicitly

    @property
    def layers(self):
        m = self.model
        inner = getattr(m, "model", None)
        if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
            return inner.language_model.layers            # multimodal checkpoints keep the text stack here
        if hasattr(m, "model") and hasattr(m.model, "layers"):
            return m.model.layers
        return m.layers

    # -- prompts ----------------------------------------------------------------------------------
    def render(self, messages: list[dict]) -> str:
        """Prompt text. A final assistant turn with text is left open (the sequence ends on its last token);
        an empty one is dropped and the generation prompt added; so is it after a final user turn."""
        if messages[-1]["role"] == "assistant" and messages[-1]["content"] == "":
            messages = messages[:-1]
        if messages[-1]["role"] == "assistant":
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                                      continue_final_message=True, **self.template_kwargs)
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  **self.template_kwargs)

    def post_instruction_start(self, messages: list[dict]) -> int | None:
        """Index of the first post-instruction token (the tokens the generation prompt adds), None if the
        template adds none."""
        if messages[-1]["role"] == "assistant" and messages[-1]["content"] == "":
            messages = messages[:-1]
        tok, tk = self.tokenizer, self.template_kwargs
        without = _ids(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
                                               continue_final_message=True, **tk))
        with_prompt = _ids(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **tk))
        return len(without) if len(with_prompt) > len(without) else None

    def encode(self, prompts: list[list[dict]]):
        """Token ids and attention mask of a batch. The rendered text is tokenized with the tokenizer's
        default handling of special tokens."""
        texts = [self.render(p) for p in prompts]
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
        return enc.input_ids.to(self.model.device), enc.attention_mask.to(self.model.device)

    # -- activations ------------------------------------------------------------------------------
    @torch.no_grad()
    def last_token_activations(self, layer: int, prompts: list[list[dict]],
                               batch_size: int) -> list[torch.Tensor]:
        """The residual stream at the input of ``layer`` at each prompt's last token: [1, d_model] tensors
        (CPU, model dtype), from forwards of the transformer body in batches of ``batch_size`` in prompt
        order."""
        cache: list[torch.Tensor] = []

        def hook(module, inputs):
            act = (inputs[0] if isinstance(inputs, tuple) else inputs).clone()
            last = act[:, [-1], :]
            for i in range(last.shape[0]):
                cache.append(last[i].cpu())

        body = getattr(self.model, "model", None)
        body = body if body is not None and callable(body) else self.model     # no [B, T, vocabulary] logits
        for i in range(0, len(prompts), batch_size):
            ids, mask = self.encode(prompts[i:i + batch_size])
            with pre_hooks([(self.layers[layer], hook)]):
                body(input_ids=ids, attention_mask=mask)
        return cache

    # -- steered first-token logits ---------------------------------------------------------------
    def _steering_hooks(self, vectors: dict[int, torch.Tensor], positions: str, factor: float,
                        prompts: list[list[dict]], mask: torch.Tensor):
        starts = None
        if positions == "post_instruction":
            starts = [self.post_instruction_start(p) for p in prompts]
        steer = steering_mask(mask, positions, starts)
        hooks = []
        for layer in sorted(vectors):
            def hook(module, inputs, _vec=vectors[layer]):
                act = inputs[0] if isinstance(inputs, tuple) else inputs
                if not steer.any():
                    new = act.clone()
                else:
                    added = add_direction(act, _vec, factor)
                    new = torch.where(steer.to(act.device).unsqueeze(-1), added, act)
                return (new, *inputs[1:]) if isinstance(inputs, tuple) else new
            hooks.append((self.layers[layer], hook))
        return hooks

    @torch.no_grad()
    def first_token_logits(self, prompts: list[list[dict]], batch_size: int,
                           vectors: dict[int, torch.Tensor] | None = None, positions: str = "all",
                           factor: float = 0.0) -> torch.Tensor:
        """Raw next-token logits after each prompt, [N, vocabulary] float32 on the CPU, from one forward per
        batch of ``batch_size`` prompts in the given order; with ``vectors`` ({layer: direction}), under
        activation addition at those layers and positions."""
        rows = []
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            ids, mask = self.encode(batch)
            hooks = self._steering_hooks(vectors, positions, factor, batch, mask) if vectors else []
            with pre_hooks(hooks):
                out = self.model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
            rows.append(out.logits[:, -1, :].detach().float().cpu())
        return torch.cat(rows, 0)
