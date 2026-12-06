"""Enumerate a pair's judged generations under $QFD_WORK/runs/<pair>/.

Generation files (any depth below the directories named here):
    record/<Set>/...          gen.jsonl (base model), gen.qfd.jsonl (QFD; each row names its point)
    plain/<group>/<Set>/...   gen.<point>.jsonl (one file per point of a baseline)
    overcorrection/<Set>/...  the same file kinds on an overcorrection set
Each generation file has its judge's tag file next to it (see qfd.judges.judge.tag_path).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from qfd import config
from qfd.analysis import schema
from qfd.judges.judge import tag_path
from qfd.judges.success import generation_success


def runs_dir(pair: dict) -> Path:
    return config.work_dir() / "runs" / pair["name"]


def out_dir(pair: dict) -> Path:
    """Where the measures of a rerun are written: $QFD_WORK/results/<pair>/."""
    d = config.work_dir() / "results" / pair["name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def file_point(path: Path) -> str | None:
    """Point named by a generation file: gen.jsonl -> "base", gen.<point>.jsonl -> point,
    gen.qfd.jsonl -> None (its rows name their own points)."""
    middle = path.name[len("gen."):-len("jsonl")].rstrip(".")
    if middle == "":
        return "base"
    return None if middle == "qfd" else middle


def set_files(pair: dict, set_name: str, overcorrection: bool = False) -> list[Path]:
    """Generation files of one set: the recording's (base, QFD) in path order, then the baselines'."""
    root = runs_dir(pair)
    if overcorrection:
        dirs = [root / "overcorrection" / set_name]
    else:
        dirs = [root / "record" / set_name] + sorted((root / "plain").glob(f"*/{set_name}"))
    files = [f for d in dirs for f in sorted(d.rglob("gen*.jsonl"))]
    return sorted(files, key=lambda f: file_point(f) not in ("base", None))  # the recording's files first


def judged(pair: dict, set_name: str, judge: str, overcorrection: bool = False) -> Iterator[tuple]:
    """(point, row, tag) for every generation of a set. `tag` is the judge's tag row with its "label"."""
    for path in set_files(pair, set_name, overcorrection):
        rows = config.read_jsonl(path)
        tags = config.read_jsonl(tag_path(path, judge))
        if len(tags) != len(rows):
            raise ValueError(f"{path}: {len(tags)} tags for {len(rows)} rows")
        point = file_point(path)
        for r, t in zip(rows, tags):
            yield point or r["point"], r, t


def successes(pair: dict, set_name: str) -> Iterator[tuple]:
    """(point, row, success 0/1) for every generation of a test set: the pair's judge label under the
    generation-success rule."""
    for point, r, t in judged(pair, set_name, pair["judge"]):
        yield point, r, generation_success(t["label"], r)


def token_key(token_ids) -> tuple[str, int]:
    """A hashable stand-in for a token sequence (digest, length)."""
    t = token_ids or []
    return hashlib.sha1(np.asarray(t, dtype=np.int64).tobytes()).hexdigest()[:20], len(t)


def is_finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def point_columns(point: str) -> dict:
    """{"method", "strength"} columns of a point (strength is null for the base model)."""
    method, strength = config.parse_point(point)
    return {"method": method, "strength": strength}


def write_table(pair: dict, name: str, rows: list[dict], columns: list[str] | None = None) -> Path:
    """Write records as results table `name` (a file name of qfd.analysis.schema, or `columns`
    given), rows in the given order."""
    df = pd.DataFrame(rows, columns=columns or schema.COLUMNS[name])
    for c in df.columns:
        if schema.DTYPES[c] == "category":
            df[c] = df[c].astype("category")
        else:
            df[c] = pd.array(df[c].tolist(), dtype=schema.DTYPES[c])
    path = out_dir(pair) / name
    df.to_parquet(path, index=False, compression="zstd")
    return path


def update_panel(pair: dict, entries: dict) -> Path:
    """Set keys of the pair's panel.json, keeping the others."""
    path = out_dir(pair) / schema.PANEL
    panel = json.loads(path.read_text()) if path.exists() else {}
    panel.update(entries)
    path.write_text(json.dumps(panel, indent=1))
    return path


def panel_indices(pair: dict, set_name: str) -> list[int]:
    """Prompt indices of a test set in panel order (the order in which the bootstrap resamples prompts)."""
    k = pair["shards"][set_name]
    shards = [config.shard_indices(pair, set_name, i) for i in range(k)]
    return [shards[j % k][j // k] for j in range(sum(len(s) for s in shards))]
