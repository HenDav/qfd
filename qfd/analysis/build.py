"""Rebuild the paper's tables and figures from ``results/``.

    python -m qfd.analysis.build --results results --out out [--pairs PAIR ...] [--only tables|figures]

With a subset of the pairs, the tables hold those pairs only and the figures that need all nine pairs
are skipped; the numbers of the built pairs are the same as in a full build.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from qfd.analysis import tables
from qfd.analysis.records import PairRecords, read_throughput


def compute(results: Path, pairs: list[str]) -> dict:
    """Everything the tables and figures show, computed once."""
    records = {p: PairRecords(results, p) for p in tables.CSV_ORDER if p in pairs}
    flags, summary = tables.degeneracy(records)
    rows = {p: tables.point_rows(rec, set(flags[p])) for p, rec in records.items()}
    return {
        "records": records,
        "flags": flags,
        "degeneracy": summary,
        "rows": rows,
        "base_success": [tables.base_success(rec) for rec in records.values()],
    }


def write_tables(data: dict, out: Path) -> None:
    rows, records = data["rows"], data["records"]
    tables.write_figure1([r for p in rows for r in rows[p]], out)
    tables.write_csv(
        data["base_success"],
        ["pair", "success", "success_lo", "success_hi", "pending"],
        out / "base_success.csv",
    )
    cost = tables.cost_distance_rows(rows)
    tables.write_csv(cost, tables.COST_COLUMNS, out / "cost.csv")
    (out / "cost_table.tex").write_text(tables.cost_distance_table(cost, rows))
    (out / "retained_compare_table.tex").write_text(tables.retained_compare_table(rows))
    (out / "cell_tables.tex").write_text(tables.pair_tables(rows, coupled=True))
    floors = {p: tables.base_similarity(rec) for p, rec in records.items()}
    (out / "cell_tables_noncoupled.tex").write_text(
        tables.pair_tables(rows, coupled=False, base_similarity_by_pair=floors)
    )
    (out / "degeneracy_table.tex").write_text(tables.degeneracy_table(data["degeneracy"]))
    tables.write_json({p: f for p, f in data["flags"].items() if f}, out / "degenerate_settings.json")
    tests = [t for p, rec in records.items() for t in tables.summary_tests(rec, rows[p])]
    tables.write_csv(tests, tables.TEST_COLUMNS, out / "table1_tests.csv")


def write_figures(data: dict, results: Path, out: Path) -> None:
    from qfd.analysis.figures import Figures

    records = data["records"]
    deepmath = {
        p: tables.deepmath_overcorrection(rec) for p, rec in records.items() if rec.task == "deepmath"
    }
    throughput = read_throughput(results) if (results / "throughput.csv").exists() else None
    base = {r["pair"]: r["success"] for r in data["base_success"]}
    Figures(data["rows"], base, data["flags"], out, deepmath, throughput).all()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pairs", nargs="+", default=tables.CSV_ORDER, choices=tables.CSV_ORDER)
    ap.add_argument("--only", choices=("tables", "figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = compute(a.results, a.pairs)
    if a.only != "figures":
        write_tables(data, a.out)
    if a.only != "tables":
        write_figures(data, a.results, a.out)


if __name__ == "__main__":
    main()
