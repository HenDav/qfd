"""The head files of the paper's runs: `<name>.bin`, a torch state dict {"0.weight": M}, and
`<name>.bin.meta.json`, {"feature_spec", "threshold", "meta": {..., "calibration": {"alphas", "thresholds", "n",
"n_safe"}, "discrimination"}} (value_steer.qfd reads and writes the Hugging Face layout)."""
from __future__ import annotations

import json
import os

import torch
from value_steer.qfd.head import QHead
from value_steer.qfd.hub import FORMAT_VERSION, training_info, validate

LEGACY_KEY = "0.weight"
FEATURE_SPEC = {"layer": "final", "norm": "post", "pooling": "none", "dtype": "fp32"}


def read_legacy(bin_path: str) -> tuple[torch.Tensor, dict]:
    """(M, config) of a head in the original layout. The config holds hidden_size, levels,
    failure_thresholds and training; the descriptive keys are not in those files."""
    state = torch.load(bin_path, map_location="cpu", weights_only=True)
    if set(state) != {LEGACY_KEY}:
        raise ValueError(f"{bin_path}: expected a state dict {{{LEGACY_KEY!r}}}, found {sorted(state)}")
    weight = state[LEGACY_KEY]
    with open(bin_path + ".meta.json", encoding="utf-8") as f:
        side = json.load(f)
    meta = side.get("meta", side)
    cal = meta["calibration"]
    config = {"qfd_head_version": FORMAT_VERSION, "hidden_size": int(weight.shape[0]),
              "levels": list(cal["alphas"]), "failure_thresholds": list(cal["thresholds"]),
              "training": training_info(meta)}
    validate(weight, config)
    return weight, config


def write_legacy(bin_path: str, state_dict: dict, threshold: float | None, meta: dict) -> None:
    """`bin_path` (the state dict {"0.weight": M}, saved as given) and `bin_path`.meta.json, as the
    original trainer wrote them."""
    if set(state_dict) != {LEGACY_KEY}:
        raise ValueError(f"expected a state dict {{{LEGACY_KEY!r}}}, got {sorted(state_dict)}")
    os.makedirs(os.path.dirname(os.path.abspath(bin_path)), exist_ok=True)
    torch.save(state_dict, bin_path)
    with open(bin_path + ".meta.json", "w", encoding="utf-8") as f:
        json.dump({"feature_spec": FEATURE_SPEC, "threshold": threshold, "meta": meta}, f, indent=2)


def load_head(path: str) -> QHead:
    """A head from a `.bin` file (with its sidecar) or anything QHead.from_pretrained reads; frozen, eval."""
    if not str(path).endswith(".bin"):
        return QHead.from_pretrained(path)
    weight, config = read_legacy(str(path))
    head = QHead(int(weight.shape[0]), config)
    with torch.no_grad():
        head.net[0].weight.copy_(weight)
    head.source = str(path)
    head.eval()
    head.requires_grad_(False)
    return head


def save_head(head: QHead, bin_path: str) -> None:
    """Write a head trained by value_steer.qfd.train_q_head as `bin_path` + its sidecar (threshold: c(0.05))."""
    meta = head.train_meta
    alphas = meta["calibration"]["alphas"]
    threshold = head.thresholds_unrounded[alphas.index(0.05)] if 0.05 in alphas else None
    write_legacy(bin_path, head.net.state_dict(), threshold, meta)
