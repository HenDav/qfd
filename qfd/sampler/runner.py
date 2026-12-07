"""The model runner of the paper's runs: value_steer.qfd's coupled sampler plus the baselines' machinery.

Over QFDModelRunner (value_steer.qfd.runner) it adds, in the base model's own pass:
  mode        "vasq": logits + T * sigmoid(-z) / beta (softmax of logits / T + V / beta at temperature T);
              "args": 0 on argmax of softmax(logits / T) + w * sigmoid(-z) over the top-K tokens (greedy)
  vasq_beta, args_w, args_k           the method's own run
  vasq_betas, args_ws                 trunk: the grids accumulated along the base tokens (stats.reweight_stats)
  replay      [{"lora": adapter dir} | {"factor": f, "vectors": file, "positions": ...}]: every step runs one
              extra forward per setting on that setting's own copy of the KV / recurrent-state caches, so each
              method's law is computed on the base prefix in the base model's own step (stats.replay_step)
  steering    {"vectors": file, "positions": "post_instruction" | "all"}: hooks on the file's layers; the
              factor comes with each request (extra_args qfd_steer_start: first steered position, None = from
              the end of the prompt; qfd_steer_factor). Without `law`: vLLM's own sampler, for the generations
              that select the steering directions.
  head        also a `.bin` file of the paper's runs (qfd.head.legacy)
"""
from __future__ import annotations

import os

import torch
from value_steer.qfd.runner import NEG_INF, QFDModelRunner, _logit
from value_steer.qfd.ops import candidate_count, candidate_warp
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import get_forward_context

from ..head.legacy import load_head
from .stats import PaperState, replay_step, reweight_stats
from .steering import add_steering, fill_steering_coef, steering_layer_map

BIG = torch.iinfo(torch.long).max


def _load_vectors(path: str, n_layers: int) -> dict:
    blob = torch.load(path, map_location="cpu")
    vecs = blob["layers"] if isinstance(blob, dict) and "layers" in blob else blob
    return {li: torch.as_tensor(v).reshape(-1) for li, v in steering_layer_map(vecs, n_layers).items()}


class PaperRunner(QFDModelRunner):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        cfg = (vllm_config.additional_config or {})["qfd"]
        self.replay = []
        self.steering = None
        self._base_pass = False
        self._rp_need_start = False
        super().__init__(vllm_config, device)
        st = cfg.get("steering")
        if st:
            if st["positions"] not in ("post_instruction", "all"):
                raise ValueError("steering.positions must be post_instruction or all")
            if os.environ.get("VLLM_DISABLE_COMPILE_CACHE", "0") in ("0", "", "false"):
                raise ValueError("steering hooks need VLLM_DISABLE_COMPILE_CACHE=1")
            n_layers = int(self.model_config.hf_text_config.num_hidden_layers)
            self.steering = {"positions": st["positions"], "layers": _load_vectors(st["vectors"], n_layers)}
            self._steer_coef = torch.zeros(self.max_num_tokens, dtype=torch.float32, device=device)
            self._steer_start = self._make_buffer(self.max_num_reqs, dtype=torch.int64)
            self._steer_factor = self._make_buffer(self.max_num_reqs, dtype=torch.float32)
            self._steer_req_cache: dict = {}
            self._steer_n = 0

    def _init_sampler(self, cfg, vllm_config, device) -> None:
        super()._init_sampler(cfg, vllm_config, device)
        self.mode = str(cfg.get("mode", "trunk"))
        if self.mode not in ("trunk", "vasq", "args"):
            raise ValueError(f"mode {self.mode!r}: one of trunk, vasq, args")
        self.vasq_beta = float(cfg.get("vasq_beta", 0.0))
        self.args_w = float(cfg.get("args_w", 0.0))
        self.args_k = int(cfg.get("args_k", 10))
        if self.mode == "args":
            self.top_k, self.top_p = self.args_k, 1.0     # ARGS's candidates are the top-K tokens, no nucleus
        self.vasq_betas = [float(b) for b in cfg.get("vasq_betas") or []]
        self.args_ws = [float(w) for w in cfg.get("args_ws") or []]
        self.replay = [dict(x) for x in cfg.get("replay") or []]
        self._base_pass = bool(self.thresholds or self.vasq_betas or self.args_ws or self.replay)
        if self._base_pass and self.mode != "trunk":
            raise ValueError("thresholds / vasq_betas / args_ws / replay need mode trunk")
        # vLLM's LoRA kernels split the reduction and combine the parts with atomic adds unless this flag
        # selects its batch-invariant configuration; without it an adapter's output is not reproducible
        import vllm.lora.ops.triton_ops.utils as lora_utils
        lora_utils.is_batch_invariant = True
        # replay state
        self._rp_kv = None               # per setting: {layer name: cache copy}
        self._rp_hidden = None           # this step's hidden states of the settings
        self._rp_base_hidden = None
        self._rp_lora = []
        self._rp_vectors = []
        self._rp_need_start = any(x.get("positions") == "post_instruction" for x in self.replay)
        for x in self.replay:
            if (x.get("lora") is None) == (x.get("factor") is None):
                raise ValueError(f"replay setting {x}: exactly one of lora, factor")
            if x.get("factor") is not None and x.get("positions") not in ("post_instruction", "all"):
                raise ValueError(f"replay setting {x}: positions must be post_instruction or all")

    def _load_head(self, path):
        return load_head(path)

    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        if self.steering:
            self._install_steering()
        if self.coupled and self.replay:
            self._prepare_replay()

    # ---------------------------------------------------------------- the sampler step
    def _make_state(self):
        return PaperState(self.device, [_logit(c) for c in self.thresholds], vasq_betas=self.vasq_betas,
                          args_ws=self.args_ws, args_k=self.args_k, n_replay=len(self.replay))

    def _coupled_step(self, c, s, g, slots, valid, gen, keys, V):
        col = super()._coupled_step(c, s, g, slots, valid, gen, keys, V)
        if self.mode != "trunk":
            return col
        if self.cs.B or self.cs.W:
            reweight_stats(self.cs, slots, valid, gen, c.idx, c.keep, c.z_all, c.raw, c.T, s, col, c.pi_full, g)
        if self.replay:
            hs, self._rp_hidden = self._rp_hidden, None
            h0, self._rp_base_hidden = self._rp_base_hidden, None
            if hs is None or len(hs) != len(self.replay):
                raise RuntimeError("replay: this step carries no hidden states of the settings")
            replay_step(self.cs, slots, valid, gen, c.idx, col, self._law_of(h0),
                        [self._law_of(h) for h in hs], V=V, keys=keys)
        return col

    # ---------------------------------------------------------------- logits
    def _base_hidden(self, hidden_states):
        H = self.model_config.get_hidden_size()
        if self.replay and hidden_states.shape[-1] == H * (1 + len(self.replay)):
            # replay: base | setting 1 | ...; the settings' rows wait for the sampler step
            self._rp_hidden = [hidden_states[..., H * (j + 1):H * (j + 2)].contiguous()
                               for j in range(len(self.replay))]
            hidden_states = hidden_states[..., :H].contiguous()
            self._rp_base_hidden = hidden_states
        return hidden_states

    def _step_logits(self, c, logits, asc, vals, lf):
        c.pi_full = None
        if self.mode == "trunk" and self.cs is not None and self.cs.W:
            c.pi_full = self._pi_full(asc, vals, lf, logits, c.T)
        ninf = torch.full_like(c.raw, NEG_INF)
        if self.mode == "vasq":
            tilt = torch.sigmoid(-c.z) / self.vasq_beta
            return torch.where(c.keep, c.raw + (tilt * self.temperature).to(c.raw.dtype), ninf)
        if self.mode == "args":
            score = self._pi_full(asc, vals, lf, logits, c.T) + self.args_w * torch.sigmoid(-c.z)
            score = score.masked_fill(~c.keep, NEG_INF)
            smax = score.max(dim=1, keepdim=True).values
            first = torch.where(c.keep & (score == smax), c.idx, torch.full_like(c.idx, BIG))
            first = first.min(dim=1, keepdim=True).values
            return torch.where(c.idx == first, torch.zeros_like(c.raw), ninf)
        return super()._step_logits(c, logits, asc, vals, lf)

    @staticmethod
    def _pi_full(asc, vals, lf, logits, T):
        """softmax(logits / T) over the whole vocabulary, read at the candidates."""
        top = vals[:, :1]
        full = lf if lf is not None else logits.float()
        return torch.exp(asc - top) / torch.exp(full / T - top).sum(dim=-1, keepdim=True)

    # ---------------------------------------------------------------- activation addition
    def _decoder_layers(self):
        n = int(self.model_config.hf_text_config.num_hidden_layers)
        hits = [m for name, m in self.model.named_modules()
                if isinstance(m, torch.nn.ModuleList) and name.split(".")[-1] == "layers" and len(m) == n]
        if len(hits) != 1:
            raise ValueError(f"expected one decoder-layer list of length {n}, found {len(hits)}")
        return hits[0]

    def _install_steering(self) -> None:
        """Shadow each hooked decoder layer's forward with `output + coef * d` on the residual stream. d is a
        registered buffer (fixed address, so a captured graph reads it); coef is the runner's persistent
        buffer, refilled before every forward."""
        layers = self._decoder_layers()
        coef = self._steer_coef
        for li, v in sorted(self.steering["layers"].items()):
            layer = layers[li]
            layer.register_buffer("steer_dir", v.to(device=coef.device, dtype=self.model_config.dtype),
                                  persistent=False)
            layer.register_buffer("steer_coef", coef, persistent=False)      # the runner's own storage
            orig = layer.forward

            def forward(*a, _orig=orig, _layer=layer, **kw):
                out = _orig(*a, **kw)
                if isinstance(out, torch.Tensor):
                    return add_steering(out, _layer.steer_coef, _layer.steer_dir)
                if out[1] is not None:      # (hidden, residual): the stream is their sum; shift the residual
                    return out[0], add_steering(out[1], _layer.steer_coef, _layer.steer_dir)
                return add_steering(out[0], _layer.steer_coef, _layer.steer_dir), None   # (stream, None)

            layer.forward = forward

    def _steer_request(self, rid):
        """(first steered position, factor) of a request."""
        r = self._steer_req_cache.get(rid)
        if r is None:
            ea = self._extra_args(rid)
            if self.steering["positions"] == "all" and not self._rp_need_start:
                start = 0
            else:
                start = ea["qfd_steer_start"]
                if start is None:    # no post-instruction position in the prompt: steer the generated tokens
                    start = int(self.requests[rid].num_prompt_tokens)
            r = (int(start), float(ea.get("qfd_steer_factor", 0.0)))
            if self._base_pass and r[1] != 0.0:
                raise ValueError(f"request {rid}: the base pass must be unsteered (factor {r[1]})")
            if len(self._steer_req_cache) > 65536:
                self._steer_req_cache.clear()
            self._steer_req_cache[rid] = r
        return r

    def _preprocess(self, scheduler_output, num_input_tokens, intermediate_tensors=None):
        out = super()._preprocess(scheduler_output, num_input_tokens, intermediate_tensors)
        if self.steering:
            n = self._steer_n = int(scheduler_output.total_num_scheduled_tokens)
            n_req = int(self.input_batch.num_reqs)
            for i, rid in enumerate(self.input_batch.req_ids[:n_req]):
                self._steer_start.np[i], self._steer_factor.np[i] = self._steer_request(rid)
            self._steer_start.copy_to_gpu(n_req)
            self._steer_factor.copy_to_gpu(n_req)
            fill_steering_coef(self._steer_coef, self.positions, self.req_indices.gpu,
                               self._steer_start.gpu[:n_req], self._steer_factor.gpu[:n_req], n)
        return out

    # ---------------------------------------------------------------- replay
    def _prepare_replay(self) -> None:
        from vllm.lora.request import LoRARequest
        if "FULL" in str(getattr(self.compilation_config, "cudagraph_mode", "")).upper():
            raise ValueError("replay needs piecewise CUDA graphs: a full graph would replay the base pass's "
                             "cache addresses in the settings' forwards")
        hooked = set(self.steering["layers"]) if self.steering else set()
        n_layers = int(self.model_config.hf_text_config.num_hidden_layers)
        for x in self.replay:
            vec = None
            if x.get("factor") is not None:
                vec = {li: v.to(self.device, self.model_config.dtype)
                       for li, v in _load_vectors(x["vectors"], n_layers).items()}
                if not set(vec) <= hooked:
                    raise ValueError(f"replay setting {x}: layers {sorted(set(vec) - hooked)} are not hooked "
                                     "(the base pass must carry hooks on the union of the settings' layers)")
            self._rp_vectors.append(vec)
        for i, x in enumerate(self.replay):
            request = None
            if x.get("lora") is not None:
                request = LoRARequest(f"rp{i}", 7001 + i, x["lora"])
                if not self.add_lora(request):
                    raise ValueError(f"replay: the LoRA manager refused {x['lora']}")
            self._rp_lora.append(request)

    def initialize_kv_cache(self, kv_cache_config, *args, **kwargs):
        out = super().initialize_kv_cache(kv_cache_config, *args, **kwargs)
        if self.replay:
            self._rp_kv = [self._clone_caches() for _ in self.replay]
        return out

    def _clone_caches(self) -> dict:
        """A zeroed copy of every KV / recurrent-state storage, each layer's view rebuilt on its storage's
        copy (one copy per underlying storage, so layers that share a block pool share it in the copy too)."""
        storages = {}

        def clone(t):
            if isinstance(t, torch.Tensor):
                st = t.untyped_storage()
                key = st.data_ptr()
                if key not in storages:
                    storages[key] = torch.zeros(st.nbytes(), dtype=torch.uint8, device=t.device)
                return storages[key].view(t.dtype).as_strided(t.size(), t.stride(), t.storage_offset())
            return type(t)(clone(u) for u in t)

        copies = {}
        for name, layer in self.compilation_config.static_forward_context.items():
            kv = getattr(layer, "kv_cache", None)
            if kv is None or (isinstance(kv, (list, tuple)) and len(kv) == 0):
                continue
            copies[name] = clone(kv)
        return copies

    def _swap_caches(self, j) -> None:
        ctx = self.compilation_config.static_forward_context
        kv = self._rp_kv[j]
        for name in kv:
            layer = ctx[name]
            layer.kv_cache, kv[name] = kv[name], layer.kv_cache

    def _model_forward(self, input_ids=None, positions=None, intermediate_tensors=None, inputs_embeds=None,
                       **model_kwargs):
        out = super()._model_forward(input_ids=input_ids, positions=positions,
                                     intermediate_tensors=intermediate_tensors, inputs_embeds=inputs_embeds,
                                     **model_kwargs)
        if not self.replay or self._rp_kv is None:
            return out
        # the base pass's output lives in graph-owned memory that the next run of the graph overwrites
        out = out.clone()
        N = int((input_ids if input_ids is not None else inputs_embeds).shape[0])
        R = int(self.input_batch.num_reqs)
        hs = []
        coef_base = self._steer_coef.clone() if self.steering else None
        # vLLM's LoRA mapping for the base rows of this step, restored as it was after the settings
        lora = getattr(self, "lora_manager", None)
        manager = lora._adapter_manager if lora is not None else None
        base_map = manager._last_mapping if manager is not None else None
        for j, x in enumerate(self.replay):
            self._swap_caches(j)
            base_descriptor = None
            try:
                try:
                    fc = get_forward_context()
                    if getattr(fc, "all_moe_layers", None) is not None:
                        # vLLM indexes MoE layers by a per-step counter: restart it
                        fc.moe_layer_index = 0
                except AssertionError:
                    fc = None
                request = self._rp_lora[j]
                if request is not None:
                    self._set_active_loras((request.lora_int_id,) * R, (request.lora_int_id,) * N, {request})
                    # CUDA graphs are captured per (has_lora, number of active adapters) and the LoRA kernels
                    # size their grid from that count at capture: the setting must run in the graph vLLM's own
                    # dispatcher picks for one active adapter, not in the base step's graph
                    bd = getattr(fc, "batch_descriptor", None)
                    mode = getattr(fc, "cudagraph_runtime_mode", None)
                    if (bd is not None and mode is not None and mode != CUDAGraphMode.NONE
                            and not (bd.has_lora and bd.num_active_loras >= 1)):
                        mode1, bd1 = self.cudagraph_dispatcher.dispatch(
                            num_tokens=bd.num_tokens, uniform_decode=bd.uniform, has_lora=True,
                            num_active_loras=1, valid_modes={mode})
                        if mode1 != mode or bd1.num_tokens != bd.num_tokens:
                            raise RuntimeError(f"replay: no {mode} graph with LoRA for {bd}")
                        base_descriptor, fc.batch_descriptor = bd, bd1
                if x.get("factor") is not None:
                    # this setting's directions into the hooks' buffers (same addresses, so captured graphs
                    # read them); the base forward runs at coefficient 0, so the directions never touch the
                    # base rows
                    vec = self._rp_vectors[j]
                    layers = self._decoder_layers()
                    for li in self.steering["layers"]:
                        buf = layers[li].steer_dir
                        buf.copy_(vec[li]) if li in vec else buf.zero_()
                    factor = torch.full((R,), float(x["factor"]), dtype=torch.float32, device=self.device)
                    start = self._steer_start.gpu[:R]
                    if x["positions"] != "post_instruction":
                        start = torch.zeros_like(start)
                    fill_steering_coef(self._steer_coef, self.positions, self.req_indices.gpu, start, factor,
                                       self._steer_n)
                hs.append(super()._model_forward(
                    input_ids=input_ids, positions=positions, intermediate_tensors=intermediate_tensors,
                    inputs_embeds=inputs_embeds, **model_kwargs).clone())
            finally:
                if base_descriptor is not None:
                    get_forward_context().batch_descriptor = base_descriptor
                if self._rp_lora[j] is not None:
                    if base_map is not None:
                        manager.set_adapter_mapping(base_map)
                    else:
                        self._set_active_loras((0,) * R, (0,) * N, set())
                if coef_base is not None:
                    self._steer_coef.copy_(coef_base)
                self._swap_caches(j)
        return torch.cat([out] + hs, dim=-1)

    def _law_of(self, h):
        """The sampling law on one set of hidden rows, by exactly the steps the trunk samples the base
        model from (output embedding -> penalties -> top-M candidates -> warp -> log-softmax of logits / T on
        the support). Returns (ids [R, M], log-probabilities [R, M], redo [R], final logits [R, M]). The base
        rows through this function reproduce the trunk's own law bit for bit."""
        lg = self._lm_head(h)
        if self.penalties:
            lg = self._penalized(lg)
        R, V = lg.shape
        T = max(self.temperature, 1e-5)
        k, p = self.top_k, self.top_p
        raw, idx0 = torch.topk(lg, candidate_count(V, k), dim=1, sorted=True)
        lse = torch.logsumexp(lg.float() / T, dim=-1, keepdim=True) if (k <= 0 and p < 1.0) else None
        _, idx, keep, redo = candidate_warp(raw.float() / T, idx0, k, p, V, lse)
        raw_c = lg.gather(1, idx)
        final = torch.where(keep, raw_c.float() / T, torch.full_like(raw_c, NEG_INF, dtype=torch.float32))
        return idx, torch.log_softmax(final, dim=1), redo, final
