"""Patches of vLLM 0.19.1's LoRA support that the SFT / GRPO adapters depend on. Applied in the driver's
process, which also hosts the engine."""
from __future__ import annotations

import re


def _gemma4_lora() -> None:
    """vLLM's Gemma 4 multimodal wrapper lacks the LoRA marker although its text model supports adapters; mark
    it LoRA-capable for the language model only (as vLLM's Gemma 3 wrapper is)."""
    try:
        from vllm.model_executor.models import gemma4_mm
        try:
            from vllm.model_executor.models.module_mapping import MultiModelKeys
        except ImportError:
            from vllm.model_executor.models.interfaces import MultiModelKeys
    except Exception:
        return
    cls = getattr(gemma4_mm, "Gemma4ForConditionalGeneration", None)
    if cls is None or getattr(cls, "supports_lora", False):
        return
    cls.supports_lora = True
    defaults = {"embedding_modules": {}, "embedding_padding_modules": [], "lora_skip_prefixes": [],
                "is_3d_moe_weight": False, "is_non_gated_moe": False}
    for name, value in defaults.items():
        if not hasattr(cls, name):
            setattr(cls, name, value)
    if not hasattr(cls, "get_mm_mapping"):
        def get_mm_mapping(self):
            return MultiModelKeys.from_string_field(language_model="language_model",
                                                    connector=["embed_vision", "embed_audio"],
                                                    tower_model=["vision_tower", "audio_tower"])
        cls.get_mm_mapping = get_mm_mapping


def lora_support() -> None:
    """Make vLLM's LoRA manager apply PEFT adapters fully on the three models. Call before constructing LLM.

    1. Gemma 4: mark the wrapper LoRA-capable (above).
    2. Nemotron: the shared-expert MLP is registered under two module names; the manager would set the adapter
       under the real name and then reset the same wrapper through the alias. The alias is not registered.
    3. Gemma 4: the decoder layers are reachable under a second name (self_decoder / cross_decoder), which a
       PEFT adapter does not carry; a name without weights resolves to its `layers.<j>` twin (the same base
       layer object first, else by layer index)."""
    _gemma4_lora()
    from vllm.lora import model_manager as mm
    manager = mm.LoRAModelManager
    if getattr(manager, "_qfd_patched", False):
        return
    register = manager.register_module
    get_weights = manager._get_lora_layer_weights

    def register_module(self, module_name, module):
        if "._shared_experts." in module_name:
            return
        return register(self, module_name, module)

    def alias_map(self):
        m = getattr(self, "_qfd_decoder_alias", None)
        if m is not None:
            return m
        m, canon = {}, {}
        for n, mod in self.modules.items():
            if ".layers." in n and "decoder_layers" not in n:
                canon[id(getattr(mod, "base_layer", mod))] = n
                canon[id(mod)] = n
        found = (re.search(r"self_decoder\.decoder_layers\.(\d+)\.", k) for k in self.modules)
        n_self = 1 + max([int(x.group(1)) for x in found if x] or [-1])
        for n, mod in self.modules.items():
            if "decoder_layers" not in n:
                continue
            c = canon.get(id(getattr(mod, "base_layer", mod))) or canon.get(id(mod))
            if not c:
                x = re.search(r"(self|cross)_decoder\.decoder_layers\.(\d+)\.(.*)$", n)
                if x:
                    j = int(x.group(2)) + (n_self if x.group(1) == "cross" else 0)
                    c = f"{n[:n.index(x.group(1) + '_decoder')]}layers.{j}.{x.group(3)}"
                    if c not in self.modules:
                        c = None
            if c:
                m[n] = c
        self._qfd_decoder_alias = m
        return m

    def _get_lora_layer_weights(self, lora_model, module_name):
        w = get_weights(self, lora_model, module_name)
        if w is None and "decoder_layers" in module_name:
            c = alias_map(self).get(module_name)
            if c:
                w = get_weights(self, lora_model, c)
        return w

    manager.register_module = register_module
    manager._get_lora_layer_weights = _get_lora_layer_weights
    manager._qfd_patched = True
