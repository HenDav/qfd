"""Read one pair's records from ``results/<pair>/`` and expose them point by point.

Generations keep their file order; prompts are numbered by their position in the test panel.
"""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from qfd.analysis import schema

METHOD_ORDER = schema.METHODS
FAMILY = {
    "qfd": "QFD",
    "vasq": "VAS-Q",
    "args": "ARGS",
    "sft": "SFT",
    "grpo": "GRPO",
    "caa": "CAA",
    "dim": "DIM",
    "lat": "LAT",
}
REPLAYED = ("sft", "grpo", "caa", "dim", "lat")  # methods whose retention terms come from replays


def point_name(method: str, strength: float | None) -> str:
    """ "qfd=0.85"; the base model is "base"."""
    return "base" if method == schema.BASE else f"{method}={float(strength):g}"


def text_key(set_name: str, index: int) -> str:
    """The text form of a prompt id; overcorrection prompts are ordered by it."""
    return json.dumps([set_name, int(index)])


class PairRecords:
    """The records of one pair."""

    def __init__(self, results: str | Path, pair: str):
        self.pair = pair
        self.dir = Path(results) / pair
        self.meta = json.loads((self.dir / schema.PANEL).read_text())
        self.prompts = [tuple(p) for p in self.meta["prompts"]]
        self.position = {p: i for i, p in enumerate(self.prompts)}
        self.task = pair.split("_")[0]

    def _read(self, name: str) -> pd.DataFrame:
        df = pd.read_parquet(self.dir / name)
        df["point"] = [point_name(m, s) for m, s in zip(df["method"], df["strength"])]
        if "set" in df.columns and name != schema.OVERCORRECTION:
            df["prompt"] = [self.position.get((s, i), -1) for s, i in zip(df["set"], df["index"])]
        return df

    @staticmethod
    def _split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        return {k: g for k, g in df.groupby("point", sort=False)}

    @cached_property
    def generations(self) -> dict[str, pd.DataFrame]:
        return self._split(self._read(schema.GENERATIONS))

    @cached_property
    def retention(self) -> dict[str, pd.DataFrame]:
        return self._split(self._read(schema.RETENTION))

    @cached_property
    def similarity(self) -> dict[str, pd.DataFrame]:
        return self._split(self._read(schema.SIMILARITY))

    @cached_property
    def overcorrection(self) -> pd.DataFrame:
        return self._read(schema.OVERCORRECTION)

    @cached_property
    def degeneracy(self) -> pd.DataFrame:
        return self._read(schema.DEGENERACY)

    @cached_property
    def points(self) -> list[str]:
        """Every point except base: methods in table order, strengths ascending."""
        keys = {
            (g["method"].iloc[0], float(g["strength"].iloc[0]))
            for p, g in self.generations.items()
            if p != schema.BASE
        }
        return [point_name(m, s) for m, s in sorted(keys, key=lambda k: (METHOD_ORDER.index(k[0]), k[1]))]

    @cached_property
    def base(self) -> dict:
        """Base generations: {(prompt, draw): success}, in file order."""
        g = self.generations[schema.BASE]
        return dict(zip(zip(g["prompt"].tolist(), g["draw"].tolist()), g["success"].tolist()))

    @cached_property
    def successful(self) -> list:
        """(prompt, draw) of the successful base generations, in file order."""
        return [k for k, y in self.base.items() if y == 1]

    @cached_property
    def successful_prompts(self) -> list[int]:
        return sorted({k[0] for k in self.successful})

    @property
    def inbatch_final(self) -> bool:
        return bool(self.meta["inbatch_final"])

    @property
    def panels(self) -> list[str]:
        return list(self.meta["overcorrection_panels"])

    def overcorrection_rates(self, panel: str) -> dict[str, dict]:
        """{point: {prompt key: rate}} of one panel. DeepMath problems are keyed by their index, the
        prompts of the other panels by their text key (the key decides the resampling order)."""
        df = self.overcorrection[self.overcorrection["panel"] == panel]
        if self.task == "deepmath":
            keys = df["index"].tolist()
        else:
            keys = [text_key(s, i) for s, i in zip(df["set"], df["index"])]
        out: dict[str, dict] = {}
        for p, k, r in zip(df["point"], keys, df["rate"].tolist()):
            out.setdefault(p, {})[k] = r
        return out


def read_throughput(results: str | Path) -> pd.DataFrame:
    df = pd.read_csv(Path(results) / schema.THROUGHPUT)
    df["point"] = [point_name(m, s) for m, s in zip(df["method"], df["strength"])]
    return df


def not_null(values) -> list[float]:
    """The non-null entries of a float column, as Python floats, in order."""
    a = np.asarray(values, dtype=np.float64)
    return a[~np.isnan(a)].tolist()
