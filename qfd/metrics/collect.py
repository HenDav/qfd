"""Per-generation records of a pair's test panel: success, length, identity with the base model's
generation, and the retention terms of every point on the base model's successful generations.

    python -m qfd.metrics.collect --pair salad_gemma        (after qfd.judges.judge has tagged every file)

Writes, under $QFD_WORK/results/<pair>/:

generations.parquet   one row per generation of every point (base included):
    success            0/1 judge label under the generation-success rule
    n_tokens           generated tokens
    same_as_base       the sampled tokens equal the base model's generation of the same prompt and draw
                       (null on base rows)
retention.parquet     one row per successful base generation y and point (base excluded):
    d                  log mu(y) - log pi(y): the point's law mu against the base law pi (-inf: mu(y) = 0)
    log_survival       sum over steps of the log probability that the step is not vetoed (-inf allowed)
    retained_inbatch   1 if the point, run inside the base model's batch with the same noise, picks the
                       base model's token at every step (first mismatch index mis_gen == -1), else 0;
                       null when the replayed row is not the recorded generation
panel.json            the test panel in panel order, QFD thresholds c(alpha), row counts

Where the terms come from:
    QFD            the fork flag of the recording: forked -> d = log_survival = -inf, retained 0;
                   not forked -> 0, 0, 1
    VAS-Q, ARGS    sums accumulated along the base model's tokens in the recording: d, and
                   log_survival = d - L (-inf when d is not finite); mis_gen from the same record
    SFT, GRPO, CAA, DIM, LAT
                   the replay record of the setting: d, log_survival, mis_gen. A replayed row counts for
                   retained_inbatch only if its tokens equal the recording's and its run reported no
                   checksum mismatch.
The recording carries mis_gen for QFD / VAS-Q / ARGS and one replay pass carries it for the other
methods, so no separate in-batch run is needed.
"""
from __future__ import annotations

import argparse
import json

from qfd import config
from qfd.analysis import schema
from qfd.metrics import runs

NINF = float("-inf")


def collect_generations(pair: dict) -> tuple[list[dict], dict]:
    """(generation records, base): base maps (set, index, draw) -> {"success", "key", "coupled"}."""
    base, slim = {}, []
    for s in pair["sets"]:
        for point, r, y in runs.successes(pair, s):
            k = (s, r["index"], r.get("draw", 0))
            tk = runs.token_key(r["token_ids"])
            slim.append((point, k, y, r["n_tokens"], tk))
            if point == "base":
                base[k] = {"success": y, "key": tk, "coupled": r["coupled"]}
    if not base:
        raise ValueError(f"{pair['name']}: no base generations")
    gens = []
    for point, k, y, n_tokens, tk in slim:
        same = tk == base[k]["key"] if point != "base" and k in base else None
        gens.append({**runs.point_columns(point), "set": k[0], "index": k[1], "draw": k[2], "success": y,
                     "n_tokens": n_tokens, "same_as_base": same})
    return gens, base


def recording_terms(coupled: dict, grids: dict) -> dict:
    """{point: (d, log_survival, retained_inbatch)} of QFD, VAS-Q and ARGS from one base row's record."""
    out = {}
    for j, a in enumerate(grids["qfd_alpha"]):
        forked = coupled["qfd"][j]["forked"]
        out[config.point("qfd", a)] = (NINF, NINF, 0) if forked else (0.0, 0.0, 1)
    for method, grid in (("vasq", grids["vasq_beta"]), ("args", grids["args_w"])):
        for j, v in enumerate(grid):
            x = coupled[method][j]
            ls = (x["d"] - x["L"]) if runs.is_finite(x["d"]) else NINF
            out[config.point(method, v)] = (x["d"], ls, int(x["mis_gen"] == -1))
    return out


def replay_terms(pair: dict, base: dict) -> dict:
    """{point: {(set, index, draw): (d, log_survival, retained_inbatch or None)}} from every replay run."""
    terms = {}
    for s in pair["sets"]:
        for path in sorted((runs.runs_dir(pair) / "replay" / s).rglob("gen.jsonl")):
            meta = json.loads((path.parent / "meta.json").read_text())
            names = [x["name"] for x in meta["settings"]]
            clean = not meta.get("checksum_mismatches")
            for r in config.iter_jsonl(path):
                k = (s, r["index"], r.get("draw", 0))
                valid = clean and k in base and runs.token_key(r["token_ids"]) == base[k]["key"]
                for j, name in enumerate(names):
                    x = r["coupled"]["replay"][j]
                    kept = int(x["mis_gen"] == -1) if valid else None
                    terms.setdefault(name, {})[k] = (x["d"], x["log_survival"], kept)
    return terms


def collect_retention(pair: dict, base: dict) -> list[dict]:
    grids = config.grids()
    replayed = replay_terms(pair, base)
    out = []
    for k, b in base.items():
        if b["success"] != 1:
            continue
        terms = recording_terms(b["coupled"], grids)
        terms.update({name: t[k] for name, t in replayed.items() if k in t})
        for point, (d, ls, kept) in terms.items():
            out.append({**runs.point_columns(point), "set": k[0], "index": k[1], "draw": k[2], "d": d,
                        "log_survival": ls, "retained_inbatch": kept})
    return out


def thresholds(pair: dict) -> dict:
    """{alpha: c(alpha)} from the value head's calibration."""
    meta = json.loads((config.work_dir() / "heads" / pair["name"] / "head.bin.meta.json").read_text())
    cal = meta.get("meta", meta)["calibration"]
    return {f"{float(a):g}": float(c) for a, c in zip(cal["alphas"], cal["thresholds"])}


def main():
    ap = argparse.ArgumentParser(description="Per-generation records of a pair's test panel")
    ap.add_argument("--pair", required=True)
    a = ap.parse_args()
    pair = config.pair(a.pair)
    gens, base = collect_generations(pair)
    retention = collect_retention(pair, base)
    runs.write_table(pair, schema.GENERATIONS, gens)
    runs.write_table(pair, schema.RETENTION, retention)
    counts = {"generations": len(gens), "base_generations": len(base),
              "base_successes": sum(b["success"] for b in base.values()), "retention_rows": len(retention)}
    prompts = [[s, i] for s in pair["sets"] for i in runs.panel_indices(pair, s)]
    path = runs.update_panel(pair, {"pair": pair["name"], "sets": pair["sets"], "prompts": prompts,
                                    "inbatch_final": True, "partial_replays": False,
                                    "thresholds": thresholds(pair), "counts": counts})
    print(f"{a.pair}: {counts} -> {path.parent}")


if __name__ == "__main__":
    main()
