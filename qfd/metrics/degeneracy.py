"""Degenerate-text measures of every generation on the overcorrection prompts.

    python -m qfd.metrics.degeneracy --pair salad_gemma

    rep4   1 - distinct / total word 4-grams (0 for a text with fewer than four words)
    junk   share of characters that are digits, line breaks, tabs or non-printing (1 for an empty text)

Writes $QFD_WORK/results/<pair>/degeneracy.parquet: one row per generation and point (base included) of the
overcorrection panels (qfd.metrics.overcorrection.panels). The DeepMath values are rounded to four decimals,
as the thresholds of that panel were computed from rounded values. The thresholds and the test are in
qfd.analysis.
"""
from __future__ import annotations

import argparse

from qfd import config
from qfd.analysis import schema
from qfd.metrics import overcorrection, runs

MATH_DECIMALS = 4


def rep4(text: str) -> float:
    w = text.split()
    g = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return 1 - len(set(g)) / len(g) if g else 0.0


def junk(text: str) -> float:
    if not text:
        return 1.0
    return sum(ch.isdigit() or ch in "\n\r\t" or not ch.isprintable() for ch in text) / len(text)


def collect(pair: dict) -> list[dict]:
    decimals = MATH_DECIMALS if pair["task"] == "deepmath" else None
    out = []
    for panel, set_name, judge, keep in overcorrection.panels(pair):
        for point, r, _ in overcorrection.panel_generations(pair, set_name, judge, keep):
            text = r.get("output") or ""
            a, b = rep4(text), junk(text)
            if decimals is not None:
                a, b = round(a, decimals), round(b, decimals)
            out.append({"panel": panel, **runs.point_columns(point), "set": set_name, "index": r["index"],
                        "draw": r.get("draw", 0), "rep4": a, "junk": b})
    return out


def main():
    ap = argparse.ArgumentParser(description="rep4 and junk of a pair's overcorrection generations")
    ap.add_argument("--pair", required=True)
    a = ap.parse_args()
    pair = config.pair(a.pair)
    rows = collect(pair)
    path = runs.write_table(pair, schema.DEGENERACY, rows)
    if pair["task"] == "deepmath":
        runs.update_panel(pair, {"degeneracy_decimals": MATH_DECIMALS})
    print(f"{a.pair}: {len(rows)} generations -> {path}")


if __name__ == "__main__":
    main()
