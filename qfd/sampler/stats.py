"""The paper's baseline statistics in value_steer.qfd's coupled sampler: VAS-Q and ARGS
along the base tokens of the base model's pass, and the replay of a recorded pass with one extra forward per
baseline setting (a LoRA adapter, or activation addition at a factor), each law computed on the base prefix in
the base model's own step, giving the exact log-ratio sums along the base tokens.

`PaperState` is value_steer.qfd's CoupledState with these fields; its records carry them in the order the
paper's recordings have them (replay_base_mis_gen, vasq, replay, args, then qfd)."""
from __future__ import annotations

import torch
from value_steer.qfd.coupled import CoupledState, argmax_min_id, coupled_pick, first_mismatch

NEG_INF = float("-inf")


class PaperState(CoupledState):
    """vasq_betas, args_ws: the grids whose statistics the trunk accumulates (args_k: ARGS's K). n_replay:
    number of replay settings. *_mis: first generated-token index at which the token the coupled sampler would
    pick from a method's law (the base step's own noise) differs from the base token; -1 = never. rp_base_mis
    is the same for the base law rebuilt by the replay and must stay -1."""

    def __init__(self, device, thresholds_logit, vasq_betas=(), args_ws=(), args_k=10, n_replay=0):
        self.vasq_beta = torch.tensor(list(vasq_betas), dtype=torch.float32, device=device)
        self.B = int(self.vasq_beta.numel())
        self.args_w = torch.tensor(list(args_ws), dtype=torch.float32, device=device)
        self.W = int(self.args_w.numel())
        self.args_k = int(args_k)
        self.S = int(n_replay)
        # must stay 0: replay rows whose base token fell outside the rebuilt base support
        self.rp_bad = torch.zeros((), dtype=torch.long, device=device)
        B, W, S = max(self.B, 1), max(self.W, 1), max(self.S, 1)
        super().__init__(device, thresholds_logit, extra_fields=[
            ("vq_d", B, 0.0), ("vq_L", B, 0.0), ("ar_d", W, 0.0), ("ar_L", W, 0.0),
            ("rp_d", S, 0.0), ("rp_L", S, 0.0), ("rp_z", S, 0.0), ("rp_redo", S, 0.0),
            ("rp_ls", S, 0.0), ("rp_lsmax", S, NEG_INF),
            ("vq_mis", B, -1.0), ("ar_mis", W, -1.0), ("rp_mis", S, -1.0), ("rp_base_mis", None, -1.0)])

    def record_extra(self, col, r):
        if self.S:
            r["replay_base_mis_gen"] = int(col["rp_base_mis"][0])
        if self.B:
            r["vasq"] = [{"d": col["vq_d"][b], "L": col["vq_L"][b], "mis_gen": int(col["vq_mis"][b])}
                         for b in range(self.B)]
        if self.S:
            r["replay"] = [{"d": col["rp_d"][j], "L": col["rp_L"][j], "zeros": int(col["rp_z"][j]),
                            "redo_steps": int(col["rp_redo"][j]), "log_survival": col["rp_ls"][j],
                            "max_step_log_survival": col["rp_lsmax"][j], "mis_gen": int(col["rp_mis"][j])}
                           for j in range(self.S)]
        if self.W:
            r["args"] = [{"d": col["ar_d"][w], "L": col["ar_L"][w], "mis_gen": int(col["ar_mis"][w])}
                         for w in range(self.W)]

    def check(self):
        super().check()
        bad = int(self.rp_bad)
        self.rp_bad.zero_()
        if bad:
            raise RuntimeError(f"replay: {bad} rows had the base token outside the rebuilt base support")


def reweight_stats(st, slots, valid, gen, idx, keep, z_all, raw, T, s_final, y_col, pi_full, g):
    """VAS-Q (beta) and ARGS (w) along the base token y (column y_col, from `coupled.trunk_step` on the same
    step): d_t = log mu(y) - log pi(y) and L_t = max(0, max over the support of log mu - log pi), each law built
    exactly as its own run builds it (VAS-Q: raw + T V / beta in the logits' dtype, then / T; ARGS: top-K of
    the untruncated pi_T, argmax of pi_T + w V, ties to the smallest id). V = sigmoid(-z) at the candidates (z
    not masked). log pi is rebuilt from s_final exactly as trunk_step builds it."""
    logpi = torch.log_softmax(torch.where(keep, raw.float() / T, torch.full_like(s_final, NEG_INF)), dim=1)
    V = torch.sigmoid(-z_all)
    lpy = logpi.gather(1, y_col[:, None])                                           # [R, 1]
    v = valid.unsqueeze(1)
    if st.B:
        tilt = (V.unsqueeze(2) / st.vasq_beta.view(1, 1, -1) * T).to(raw.dtype)     # [R, M, B]
        s_vq = torch.where(keep.unsqueeze(2), (raw.unsqueeze(2) + tilt).float() / T, NEG_INF)
        lmu = torch.log_softmax(s_vq, dim=1)
        d = lmu.gather(1, y_col.view(-1, 1, 1).expand(-1, 1, st.B)).squeeze(1) - lpy
        ratio = torch.where(keep.unsqueeze(2), lmu - logpi.unsqueeze(2), NEG_INF)
        L = ratio.max(dim=1).values.clamp(min=0.0)
        st.vq_d[slots] = st.vq_d[slots] + torch.where(v, d.double(), torch.zeros_like(d, dtype=torch.float64))
        st.vq_L[slots] = st.vq_L[slots] + torch.where(v, L.double(), torch.zeros_like(L, dtype=torch.float64))
        # VAS-Q's coupled pick on its own final logits under the base step's noise
        miss = torch.stack([argmax_min_id(s_vq[:, :, b] + g, idx) != y_col for b in range(st.B)], dim=1)
        first_mismatch(st.vq_mis, slots, valid, gen, miss)
    if st.W:
        K = min(st.args_k, raw.shape[1])
        kth = torch.topk(raw, K, dim=1).values[:, -1:]
        # ties kept, as vLLM's top-k
        topk = raw >= kth
        big = torch.iinfo(torch.long).max
        score = torch.where(topk.unsqueeze(2),
                            pi_full.unsqueeze(2) + st.args_w.view(1, 1, -1) * V.unsqueeze(2), NEG_INF)
        smax = score.max(dim=1, keepdim=True).values
        ids = idx.unsqueeze(2).expand_as(score)
        first = torch.where((score == smax) & topk.unsqueeze(2), ids, torch.full_like(ids, big))
        first = first.min(dim=1, keepdim=True).values
        # [R, W] column of ARGS's token
        pick = (ids == first).to(torch.int8).argmax(dim=1)
        hit = pick == y_col.unsqueeze(1)
        d = torch.where(hit, -lpy.expand_as(hit.float()).to(torch.float64),
                        torch.full(hit.shape, NEG_INF, dtype=torch.float64, device=hit.device))
        # -inf outside pi's support
        lp_pick = logpi.gather(1, pick).double()
        L = torch.where(torch.isfinite(lp_pick), (-lp_pick).clamp(min=0.0),
                        torch.full_like(lp_pick, float("inf")))
        st.ar_d[slots] = st.ar_d[slots] + torch.where(v, d, torch.zeros_like(d))
        st.ar_L[slots] = st.ar_L[slots] + torch.where(v, L, torch.zeros_like(L))
        first_mismatch(st.ar_mis, slots, valid, gen, ~hit)                           # ARGS is greedy


def replay_step(st: CoupledState, slots, valid, gen, idx, y_col, pi, mus, V, keys):
    """One replay step. The base row is bit-identical to its recorded pass, and each setting ran its own
    forward on the same prefix in the same step. `pi` and every element of `mus` are tuples
    (candidate ids [R, M], log-probabilities [R, M] with -inf off the support, redo [R], final logits [R, M])
    from one function, the candidate path the trunk samples the base model from.

    Per setting it accumulates d = log mu(y) - log pi(y) (-inf at a genuine zero, counted in `zeros`),
    L = max(0, max over pi's support A of log mu - log pi), and the step's log survival
    log mu(A) + d(y) - max_A d (with mu(A) <= 1; -inf where mu(A) = 0 or mu(y) = 0)."""
    pidx, plogp = pi[0], pi[1]
    # [R, 1] the base token id
    y_tok = idx.gather(1, y_col[:, None])
    hit = pidx == y_tok
    lpy = torch.where(hit, plogp, torch.full_like(plogp, NEG_INF)).max(dim=1).values.double()
    st.rp_bad += (valid & torch.isinf(lpy)).sum()
    supp = torch.isfinite(plogp)
    # the base law rebuilt here must give the base token through the same pick at every step
    first_mismatch(st.rp_base_mis, slots, valid, gen, coupled_pick(pi[3], pidx, keys) != y_tok.squeeze(1))
    for j, (midx, mlogp, mredo, mfinal) in enumerate(mus):
        miss = coupled_pick(mfinal, midx, keys) != y_tok.squeeze(1)
        first_mismatch(st.rp_mis[:, j], slots, valid, gen, miss)
        full = torch.full((midx.shape[0], V), NEG_INF, dtype=mlogp.dtype, device=mlogp.device)
        full.scatter_(1, midx, mlogp)
        lmy = full.gather(1, y_tok).squeeze(1).double()
        zero = torch.isinf(lmy)
        d = lmy - lpy
        gm = torch.where(supp, full.gather(1, pidx), torch.full_like(plogp, NEG_INF))      # log mu on A
        dA = torch.where(supp, gm - plogp, torch.full_like(plogp, NEG_INF))
        L = dA.max(dim=1).values.clamp(min=0.0).double()
        logm = torch.logsumexp(gm, dim=1).clamp(max=0.0).double()
        ls = d - dA.max(dim=1).values.double() + logm
        ls = torch.where(torch.isfinite(ls), ls, torch.full_like(ls, NEG_INF))
        st.rp_ls[slots, j] = st.rp_ls[slots, j] + torch.where(valid, ls, torch.zeros_like(ls))
        lsmax = st.rp_lsmax[slots, j]
        st.rp_lsmax[slots, j] = torch.where(valid, torch.maximum(lsmax, ls), lsmax)
        st.rp_d[slots, j] = st.rp_d[slots, j] + torch.where(valid, d, torch.zeros_like(d))
        st.rp_L[slots, j] = st.rp_L[slots, j] + torch.where(valid, L, torch.zeros_like(L))
        st.rp_z[slots, j] = st.rp_z[slots, j] + (valid & zero).double()
        st.rp_redo[slots, j] = st.rp_redo[slots, j] + (valid & mredo).double()
