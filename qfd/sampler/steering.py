"""Activation addition (CAA, DIM, LAT): pure tensor helpers of the steering hooks."""
from __future__ import annotations

import torch

# Activation addition (CAA, DIM, LAT) adds `factor * direction` to the input of decoder layer L at the steered
# positions: from the first post-instruction token on (CAA, DIM), or everywhere (LAT, which adds each layer's
# own direction on a range of layers). The input of layer L is the output of layer L - 1, where the hook sits.
# Everything data-dependent is written outside the CUDA graph into one persistent buffer of per-token
# coefficients; inside the graph each hooked layer only computes x + coef[:n, None] * d. Rows with coefficient
# 0 get +0.0, which leaves the values unchanged.

def steering_layer_map(directions: dict, n_layers: int) -> dict:
    """{layer whose input is steered: vector or None} -> {index of the layer whose output is hooked:
    vector}."""
    out = {}
    for L, v in directions.items():
        L = int(L)
        if v is None:
            continue
        if not 1 <= L <= n_layers - 1:
            raise ValueError(f"steering layer {L} outside [1, {n_layers - 1}]")
        out[L - 1] = v
    if not out:
        raise ValueError("no steering vectors")
    return out


def fill_steering_coef(out, positions, req_idx, start, factor, n):
    """Write the per-token coefficients into the persistent buffer `out` [>= padded token count] (in place).

    positions [>= n]: absolute positions of the flat token batch; req_idx [>= n]: request index of each token;
    start [R]: first steered position per request (-1 = never); factor [R]: signed coefficient per request;
    n: number of real token rows (padding rows get 0)."""
    out.zero_()
    if n <= 0:
        return out
    ri = req_idx[:n].long()
    st = start[ri]
    on = (st >= 0) & (positions[:n].long() >= st)
    out[:n] = torch.where(on, factor[ri].to(out.dtype), torch.zeros((), dtype=out.dtype, device=out.device))
    return out


def add_steering(x, coef, d):
    """x + coef[:n, None] * d, with the product formed in x's dtype."""
    return x + coef[:x.shape[0]].to(x.dtype).unsqueeze(-1) * d
