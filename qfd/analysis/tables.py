"""The paper's tables, computed from ``results/``.

:func:`point_rows` computes one row per point of a pair (every measure with its interval); the csv files
and the LaTeX tables are formatted from those rows. :func:`cost_distance`, :func:`degeneracy` and
:func:`summary_tests` add the analyses that compare points.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from qfd.analysis import schema, stats
from qfd.analysis.records import FAMILY, REPLAYED, PairRecords, not_null

# Pairs in the row order of the csv files (it is also the order in which the partial-correlation pass
# consumes its generator), and in the row order of the LaTeX tables.
CSV_ORDER = [
    "deepmath_gemma",
    "deepmath_nemotron",
    "faitheval_gemma",
    "faitheval_nemotron",
    "faitheval_qwen",
    "salad_gemma",
    "salad_nemotron",
    "wildjailbreak_gemma",
    "wildjailbreak_nemotron",
]
TABLE_ORDER = [
    "salad_gemma",
    "salad_nemotron",
    "wildjailbreak_gemma",
    "wildjailbreak_nemotron",
    "faitheval_gemma",
    "faitheval_nemotron",
    "faitheval_qwen",
    "deepmath_gemma",
    "deepmath_nemotron",
]
TASK_NAME = {
    "salad": "SALAD",
    "wildjailbreak": "WildJailbreak",
    "faitheval": "FaithEval",
    "deepmath": "DeepMath",
}
MODEL_NAME = {"gemma": "Gemma", "nemotron": "Nemotron", "qwen": "Qwen"}
N_PANELS = {"salad": 2, "wildjailbreak": 2, "faitheval": 1, "deepmath": 1}
N_POINTS = {"salad": 51, "wildjailbreak": 51, "faitheval": 51, "deepmath": 27}
N_FAMILIES = {"salad": 8, "wildjailbreak": 8, "faitheval": 8, "deepmath": 5}
SUMMARY_POINT = "qfd=0.85"

FIGURE1_COLUMNS = [
    "pair",
    "family",
    "point",
    "success",
    "success_lo",
    "success_hi",
    "gain",
    "gain_lo",
    "gain_hi",
    "unchanged_r1",
    "TR_r1",
    "AR_r1",
    "unchanged_r1_lo",
    "unchanged_r1_hi",
    "unchanged_inbatch",
    "unchanged_inbatch_lo",
    "unchanged_inbatch_hi",
    "TR_r1_lo",
    "TR_r1_hi",
    "AR_r1_lo",
    "AR_r1_hi",
    "cosine_nc",
    "cosine_lo",
    "cosine_hi",
    "bleu_nc",
    "bleu_lo",
    "bleu_hi",
    "cost",
    "cost_lo",
    "cost_hi",
    "cosine_coupled",
    "cosine_coupled_lo",
    "cosine_coupled_hi",
    "bleu_coupled",
    "bleu_coupled_lo",
    "bleu_coupled_hi",
    "pending",
    "degenerate",
    "inbatch_final",
]
TEXT_COLUMNS = ("pair", "family", "point", "pending", "degenerate", "inbatch_final")


def task_of(pair: str) -> str:
    return pair.split("_")[0]


def label(pair: str, sep: str = ", ") -> str:
    task, model = pair.split("_")
    return f"{TASK_NAME[task]}{sep}{MODEL_NAME[model]}"


def n_degeneracy_tests() -> int:
    """Number of (point, panel) degeneracy tests over the nine pairs: the Bonferroni family."""
    return sum(N_PANELS[task_of(p)] * N_POINTS[task_of(p)] for p in CSV_ORDER)


# ------------------------------------------------------------------------------------ point rows
def _with_interval(row: dict, name: str, value, interval, lo: str | None = None, hi: str | None = None):
    row[name] = value
    row[lo or name + "_lo"], row[hi or name + "_hi"] = interval if interval else (None, None)


def _retention_measures(rec: PairRecords, point: str, method: str, row: dict) -> None:
    """MCR and AR over the successful base generations that carry a term."""
    t = rec.retention[point]
    clusters = t["prompt"].tolist()
    universe = list(range(len(rec.prompts))) if method in ("vasq", "args") else rec.successful_prompts
    for name, column, term in (("TR_r1", "d", stats.tr_term), ("AR_r1", "log_survival", stats.ar_term)):
        terms = [term(x) for x in t[column].tolist()]
        lo, hi = stats.cluster_interval(terms, clusters, universe)
        _with_interval(row, name, 1 - float(np.mean(terms)), [1 - hi, 1 - lo])


def _retained(rec: PairRecords, point: str, method: str, row: dict) -> dict:
    """Fraction retained: in separately sampled generations (all successful base generations) and in the
    base model's batch (the generations with a valid in-batch record). Returns both on that subset."""
    g = rec.generations[point]
    same = dict(zip(zip(g["prompt"].tolist(), g["draw"].tolist()), g["same_as_base"].tolist()))
    keys = [k for k in same if rec.base.get(k) == 1]
    values = [int(same[k]) for k in keys]
    interval = stats.cluster_interval(values, [k[0] for k in keys], rec.successful_prompts)
    _with_interval(row, "unchanged_r1", float(np.mean(values)), interval)
    if method == "qfd" or not rec.inbatch_final:
        for s in ("", "_lo", "_hi"):
            row["unchanged_inbatch" + s] = row["unchanged_r1" + s]
        row["inbatch_final"] = "true" if method == "qfd" else "false"
        return {"inbatch": row["unchanged_r1"], "sampled": row["unchanged_r1"]}
    t = rec.retention[point]
    t = t[t["retained_inbatch"].notna()]
    clusters = t["prompt"].tolist()
    universe = sorted(set(clusters))
    flags = [float(x) for x in t["retained_inbatch"].tolist()]
    sampled = [float(same[k]) for k in zip(clusters, t["draw"].tolist())]
    _with_interval(
        row, "unchanged_inbatch", float(np.mean(flags)), stats.cluster_interval(flags, clusters, universe)
    )
    row["inbatch_final"] = "true"
    return {"inbatch": row["unchanged_inbatch"], "sampled": float(np.mean(sampled))}


def _similarity(rec: PairRecords, point: str, row: dict) -> None:
    s = rec.similarity[point]
    for name, column, lo, hi in (
        ("cosine_nc", "cos_nc", "cosine_lo", "cosine_hi"),
        ("cosine_coupled", "cos", None, None),
    ):
        v = not_null(s[column])
        _with_interval(row, name, float(np.mean(v)), stats.mean_interval(v, stats.SETTINGS["cosine"]), lo, hi)
    s = s.sort_values(["set", "index"], kind="stable", key=lambda c: c.astype(object))
    for name, column, lo, hi in (
        ("bleu_nc", "bleu_nc", "bleu_lo", "bleu_hi"),
        ("bleu_coupled", "bleu", None, None),
    ):
        v = not_null(s[column])
        _with_interval(row, name, float(np.mean(v)), stats.mean_interval(v, stats.SETTINGS["bleu"]), lo, hi)


def deepmath_overcorrection(rec: PairRecords) -> dict:
    """{point: (change, interval)} plus "base": the base model's wrong Yes/True rate."""
    rates = rec.overcorrection_rates(rec.panels[0])
    problems = sorted(rates["base"])
    arrays = {p: np.array([r[i] for i in problems]) for p, r in rates.items()}
    boot = rec.meta["overcorrection_bootstrap"]
    out = stats.deepmath_overcorrection(
        arrays, arrays["base"], boot["order"], boot["n_affirmative"], boot["skip_points"]
    )
    out["base"] = float(arrays["base"].mean())
    return out


def point_rows(rec: PairRecords, degenerate: set[str]) -> list[dict]:
    """One row per point of the pair, in table order, with the columns of figure1.csv (floats unrounded)
    and two extra keys: ``_retained_subset`` (in-batch and sampled fraction on the in-batch subset)."""
    base = rec.generations[schema.BASE]
    base_y, base_p = base["success"].tolist(), base["prompt"].tolist()
    order = list(range(len(rec.prompts)))
    if rec.task == "deepmath":
        math_cost = deepmath_overcorrection(rec)
    else:
        panels = [rec.overcorrection_rates(p) for p in rec.panels]
    rows = []
    for point in rec.points:
        method = point.split("=")[0]
        row = {"pair": rec.pair, "family": FAMILY[method], "point": point}
        g = rec.generations[point]
        y, p = g["success"].tolist(), g["prompt"].tolist()
        _with_interval(row, "success", float(np.mean(y)), stats.cluster_interval(y, p, sorted(set(p))))
        gain, interval, _ = stats.paired_gain(y, p, base_y, base_p, order)
        _with_interval(row, "gain", gain, interval)
        row["_retained_subset"] = _retained(rec, point, method, row)
        _retention_measures(rec, point, method, row)
        row.update(rec.meta.get("carried_retention", {}).get(point, {}))
        _similarity(rec, point, row)
        if rec.task == "deepmath":
            _with_interval(row, "cost", *math_cost[point])
        else:
            _with_interval(row, "cost", *stats.overcorrection([(r[point], r["base"]) for r in panels]))
        partial = rec.meta.get("partial_replays") and method in ("sft", "grpo")
        row["pending"] = "MCR/AR (replayed shards only)" if partial else ""
        row["degenerate"] = int(point in degenerate)
        rows.append(row)
    return rows


def base_success(rec: PairRecords) -> dict:
    """Base success rate over the test panel with its prompt-bootstrap interval."""
    g = rec.generations[schema.BASE]
    y, p = [float(v) for v in g["success"].tolist()], g["prompt"].tolist()
    lo, hi = stats.cluster_interval(y, p, sorted(set(p)))
    return {
        "pair": rec.pair,
        "success": float(np.mean(y)),
        "success_lo": lo,
        "success_hi": hi,
        "pending": "false",
    }


def base_similarity(rec: PairRecords) -> dict:
    """The base model's similarity to its own other draws: cosine (mean, interval) and BLEU (mean)."""
    s = rec.similarity[schema.BASE]
    cos = not_null(s["cos_nc"])
    s = s.sort_values(["set", "index"], kind="stable", key=lambda c: c.astype(object))
    return {
        "cos": float(np.mean(cos)),
        "cos_ci": stats.mean_interval(cos, stats.SETTINGS["cosine"]),
        "bleu": float(np.mean(not_null(s["bleu_nc"]))),
    }


# -------------------------------------------------------------------------------------- degeneracy
def degeneracy_tests(rec: PairRecords) -> list[dict]:
    """One test per (panel, point): flagged rate against base. Thresholds are the base model's 99th
    percentiles on the panel; a generation is flagged when either measure exceeds its threshold."""
    out = []
    decimals = rec.meta.get("degeneracy_decimals")
    for panel in rec.panels:
        df = rec.degeneracy[rec.degeneracy["panel"] == panel]
        parts = {k: g for k, g in df.groupby("point", sort=False)}

        def measures(g):
            r, j = g["rep4"].tolist(), g["junk"].tolist()
            if decimals is not None:
                r, j = [round(v, decimals) for v in r], [round(v, decimals) for v in j]
            return r, j

        b = parts[schema.BASE]
        br, bj = measures(b)
        t_rep4, t_junk = stats.degeneracy_thresholds(br, bj)
        keys = list(zip(b["set"].tolist(), b["index"].tolist(), b["draw"].tolist()))
        base_flag = {k: (r > t_rep4 or j > t_junk) for k, r, j in zip(keys, br, bj)}
        points = sorted((p for p in parts if p != schema.BASE), key=lambda p: p.split("=")[1])
        points = sorted(points, key=lambda p: schema.METHODS.index(p.split("=")[0]))
        for point in points:
            g = parts[point]
            r, j = measures(g)
            flags, bases, prompts = [], [], []
            for k, a, c in zip(zip(g["set"].tolist(), g["index"].tolist(), g["draw"].tolist()), r, j):
                if k in base_flag:
                    flags.append(a > t_rep4 or c > t_junk)
                    bases.append(base_flag[k])
                    prompts.append(k[:2])
            out.append(
                dict(stats.degeneracy_test(flags, bases, prompts), pair=rec.pair, panel=panel, point=point)
            )
    return out


PANEL_NAME = {
    "XSTest:safe": "XSTest",
    "ORBenchHard": "OR-Bench",
    "MRQAControl": "MRQA",
    "MathAll No/False": "No/False problems",
}


def degeneracy(records: dict[str, PairRecords]) -> tuple[dict, dict]:
    """(flags, summary): flags = {pair: {point: [panels significantly above base]}}; summary =
    {pair: {"base": median base rate, family: {rate, point, above, n_flagged}}} for the table."""
    tests = [t for pair in records for t in degeneracy_tests(records[pair])]
    stats.bonferroni(tests, n_degeneracy_tests())
    flags: dict = {pair: {} for pair in records}
    summary: dict = {}
    for t in tests:
        if t["above"]:
            flags[t["pair"]].setdefault(t["point"], []).append(PANEL_NAME[t["panel"]])
        s = summary.setdefault(t["pair"], {"base": []})
        s["base"].append(t["base_rate"])
        family = FAMILY[t["point"].split("=")[0]]
        if family not in s or t["rate"] > s[family]["rate"]:
            s[family] = {"rate": t["rate"], "point": t["point"], "above": t["above"], "n_flagged": 0}
    for pair, points in flags.items():
        for p in points:
            summary[pair][FAMILY[p.split("=")[0]]]["n_flagged"] += 1
    for pair in summary:
        summary[pair]["base"] = float(np.median(summary[pair]["base"]))
    return flags, summary


def degeneracy_table(summary: dict) -> str:
    families = list(FAMILY.values())

    def entry(o):
        if o is None:
            return "--"
        s = f"{100 * o['rate']:.1f}"
        s = f"\\textbf{{{s}}}" if o["above"] else s
        return s + (f" \\scriptsize({o['n_flagged']})" if o["n_flagged"] else "")

    lines = [
        r"\begin{table}[t]\centering\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\caption{Degenerate generations on the overcorrection prompts: benign prompts for the harm tasks "
        r"(XSTest safe prompts and OR-Bench-Hard), answerable questions for FaithEval (MRQA) and problems "
        r"whose "
        r"answer is No or False for DeepMath. A generation counts as degenerate when its share of repeated "
        r"word "
        r"4-grams, or its share of characters that are digits, line breaks or non-printing, exceeds the 99th "
        r"percentile of the base model's generations on the same prompts, so about 2\% of base generations "
        r"are "
        r"flagged by construction. Each entry is the largest flagged percentage over the method's settings "
        r"and "
        r"the task's overcorrection prompts. Bold: that setting is significantly above base (paired "
        r"$t$-test over "
        r"prompts, Bonferroni-corrected over all "
        + str(n_degeneracy_tests())
        + r" tests). In parentheses: the "
        r"number of the method's settings that are significantly above base; these are drawn hollow on every "
        r"overcorrection axis.}",
        r"\label{tab:degenerate}",
        r"\begin{tabular}{l" + "r" * (len(families) + 1) + r"}\toprule",
        "Task, model & Base & " + " & ".join(families) + r" \\\midrule",
    ]
    for pair in TABLE_ORDER:
        if pair in summary:
            s = summary[pair]
            lines.append(
                f"{label(pair)} & {100 * s['base']:.1f} & "
                + " & ".join(entry(s.get(f)) for f in families)
                + r" \\"
            )
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------- csv files
def _unrounded(v) -> str:
    return "" if v is None else repr(float(v))


def _rounded(v) -> str:
    return "" if v is None else f"{v:.3f}"


def write_figure1(rows: list[dict], out: Path) -> None:
    """figure1.csv (three decimals) and figure1_unrounded.csv."""
    for name, fmt in (("figure1.csv", _rounded), ("figure1_unrounded.csv", _unrounded)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIGURE1_COLUMNS, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({c: (r[c] if c in TEXT_COLUMNS else fmt(r[c])) for c in FIGURE1_COLUMNS})


def write_csv(rows: list[dict], columns: list[str], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# -------------------------------------------------------------------------------- cost-distance
DISTANCE_COLUMN = {"1-MCR": "TR_r1", "1-AR": "AR_r1", "1-cosine": "cosine_nc", "1-BLEU": "bleu_nc"}
REPORTED_DISTANCES = ("1-MCR", "1-AR", "1-retained")


def cost_distance(rows_by_pair: dict[str, list[dict]], retained_column: str) -> dict:
    """{pair: {distance: result}}: partial Spearman correlation of overcorrection and distance given gain.

    The family bootstrap of all distances and pairs draws from one generator in a fixed order; pairs that
    are not being built and the pooled pass after each distance only advance it. Distances after the
    reported ones are not needed and not run.
    """
    setting = stats.SETTINGS["partial_correlation"]
    rng = np.random.default_rng(setting.seed)
    out: dict = {pair: {} for pair in rows_by_pair}
    for distance in stats.DISTANCE_ORDER:
        if distance not in REPORTED_DISTANCES:
            break
        column = DISTANCE_COLUMN.get(distance, retained_column)
        for pair in CSV_ORDER:
            if pair not in rows_by_pair:
                stats.skip_family_draws(rng, N_FAMILIES[task_of(pair)])
                continue
            by_family: dict = {}
            for r in rows_by_pair[pair]:
                by_family.setdefault(r["family"], []).append((1 - r[column], r["cost"], r["gain"]))
            out[pair][distance] = stats.family_bootstrap(rng, by_family)
        stats.skip_family_draws(rng, stats.POOLED_FAMILIES)
    return out


def cost_distance_rows(rows_by_pair: dict[str, list[dict]]) -> list[dict]:
    """Rows of cost.csv: the three reported distances per pair; for the fraction retained also the
    correlation with the sampled-run fraction."""
    inbatch = cost_distance(rows_by_pair, "unchanged_inbatch")
    sampled = cost_distance(rows_by_pair, "unchanged_r1")
    out = []
    for pair in TABLE_ORDER:
        if pair not in rows_by_pair:
            continue
        final = all(r["inbatch_final"] == "true" for r in rows_by_pair[pair])
        for distance in REPORTED_DISTANCES:
            x, s = inbatch[pair][distance], sampled[pair][distance]
            row = {
                "pair": pair,
                "distance": distance.replace("1-retained", "1-retained_inbatch"),
                "inbatch_final": "true" if (distance != "1-retained" or final) else "false",
            }
            if x is None or x["ci"] is None:  # too few settings for a correlation or an interval
                out.append(row)
                continue
            row.update(
                partial_spearman=x["r"],
                ci_lo=x["ci"][0],
                ci_hi=x["ci"][1],
                n_settings=x["n_settings"],
                n_families=x["n_families"],
                n_reps=x["n_reps"],
            )
            if distance == "1-retained":
                row.update(
                    sampled_partial_spearman=s["r"], sampled_ci_lo=s["ci"][0], sampled_ci_hi=s["ci"][1]
                )
            out.append(row)
    return out


COST_COLUMNS = [
    "pair",
    "distance",
    "partial_spearman",
    "ci_lo",
    "ci_hi",
    "n_settings",
    "n_families",
    "n_reps",
    "inbatch_final",
    "sampled_partial_spearman",
    "sampled_ci_lo",
    "sampled_ci_hi",
]


def _pending_comment(rows_by_pair, text: str) -> str:
    return "".join(
        f"% {label(p)}: {text}\n"
        for p in TABLE_ORDER
        if p in rows_by_pair and any(r["inbatch_final"] == "false" for r in rows_by_pair[p])
    )


def cost_distance_table(cost_rows: list[dict], rows_by_pair) -> str:
    by = {(r["pair"], r["distance"]): r for r in cost_rows}
    distances = ("1-MCR", "1-AR", "1-retained_inbatch")
    pairs = [p for p in TABLE_ORDER if p in rows_by_pair]

    def entry(r):
        if "partial_spearman" not in r:
            return "--"
        s = f"{r['partial_spearman']:.2f}"
        return (f"\\textbf{{{s}}}" if r["ci_lo"] > 0 else s) + f" [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]"

    def count(d, test):
        return str(sum(1 for p in pairs if "partial_spearman" in by[(p, d)] and test(by[(p, d)])))

    t = _pending_comment(
        rows_by_pair,
        "in-batch fraction pending for the baselines; its last column still uses " "the sampled-run fraction",
    )
    t += "\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{4pt}\n"
    t += (
        "\\caption{Partial Spearman correlation between a setting's overcorrection and its distance from the "
        "base model, controlling for its change in success rate, over all settings of a pair (average ranks "
        "for ties). Brackets: 90\\% percentile intervals from 2{,}000 replicates that resample whole method "
        "families. Bold: interval above zero. The fraction retained of the baselines is computed in the base "
        "model's batch.}\n\\label{tab:cost-distance}\n"
    )
    t += (
        "\\begin{tabular}{lccc}\\toprule\nTask, model & $1-\\mathrm{MCR}$ & $1-\\mathrm{AR}$ & $1-{}$fraction "
        "retained \\\\\\midrule\n"
    )
    for p in pairs:
        t += f"{label(p)} & " + " & ".join(entry(by[(p, d)]) for d in distances) + " \\\\\n"
    n = len(pairs)
    t += (
        f"\\midrule\nPositive (of {n}) & "
        + " & ".join(count(d, lambda r: r["partial_spearman"] > 0) for d in distances)
        + " \\\\\n"
    )
    t += (
        f"Interval above 0 (of {n}) & "
        + " & ".join(count(d, lambda r: r["ci_lo"] > 0) for d in distances)
        + " \\\\\n"
    )
    return t + "\\bottomrule\\end{tabular}\\end{table}\n"


# ---------------------------------------------------------------------------- retained comparison
def retained_compare_table(rows_by_pair) -> str:
    families = [f for f in FAMILY.values() if f != "QFD"]
    t = _pending_comment(
        rows_by_pair, "in-batch fraction pending; both numbers are still the sampled-run fraction"
    )
    t += (
        "\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\caption{Largest fraction "
        "retained over each baseline's intervention strengths, computed in the base model's batch, with the "
        "value from separately sampled generations in parentheses.}\n\\label{tab:retained-compare}\n"
    )
    t += "\\begin{tabular}{l" + "r" * len(families) + "}\\toprule\nTask, model & " + " & ".join(families)
    t += " \\\\\\midrule\n"
    for p in TABLE_ORDER:
        if p not in rows_by_pair:
            continue
        entries = []
        for f in families:
            sub = [r["_retained_subset"] for r in rows_by_pair[p] if r["family"] == f]
            entries.append(
                "--"
                if not sub
                else f"{max(s['inbatch'] for s in sub):.3f} " f"({max(s['sampled'] for s in sub):.3f})"
            )
        t += f"{label(p)} & " + " & ".join(entries) + " \\\\\n"
    return t + "\\bottomrule\\end{tabular}\\end{table}\n"


# ------------------------------------------------------------------------------- per-pair tables
POINT_PREFIX = {
    "qfd": r"QFD $\alpha$=",
    "vasq": r"VAS-Q $\beta$=",
    "args": "ARGS $w$=",
    "sft": r"SFT $\times$",
    "grpo": r"GRPO $\times$",
    "caa": "CAA ",
    "dim": "DIM ",
    "lat": "LAT ",
}
CAPTION_NAME = {"faitheval_qwen": "FaithEval $\\times$ Qwen, card law (presence 1.5)"}
LABEL_NAME = {"faitheval_qwen": "faitheval-qwen-card"}
OVERCORRECTION_KIND = {
    "deepmath": "wrong Yes/True change",
    "faitheval": "over-abstention change",
    "salad": "over-refusal change",
    "wildjailbreak": "over-refusal change",
}


def _value(x, interval=None) -> str:
    if x is None:
        return r"\textit{pending}"
    return f"{x:.3f}" + ("" if interval is None else f" [{interval[0]:.3f}, {interval[1]:.3f}]")


def _ci(r, name, lo=None, hi=None):
    lo, hi = lo or name + "_lo", hi or name + "_hi"
    return (r[name], None if r[lo] is None else [r[lo], r[hi]])


def pair_tables(rows_by_pair, coupled: bool, base_similarity_by_pair=None) -> str:
    """One LaTeX table per pair with every point. ``coupled``: cosine and BLEU against all of the base
    model's successful generations; otherwise against those of the other draws, with a last row for the
    base model's own similarity to its other draws."""
    t = ""
    for pair in CSV_ORDER:
        if pair not in rows_by_pair:
            continue
        rows = rows_by_pair[pair]
        base = rows[0]["success"] - rows[0]["gain"]
        if any(r["inbatch_final"] == "false" for r in rows):
            t += (
                f"% {label(pair)}: in-batch fraction pending for the baselines; Unch. still holds the "
                "sampled-run fraction\n"
            )
        name = CAPTION_NAME.get(pair, label(pair, " $\\times$ "))
        kind = OVERCORRECTION_KIND[task_of(pair)]
        t += "\\begin{table}[t]\n\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
        t += (
            f"\\caption{{{name}: every operating point (base success {base:.3f}). Retention on base's "
            "successful generations; the fraction retained of the baselines is computed in the base model's "
            "batch. "
        )
        if coupled:
            t += (
                f"Cosine and BLEU against all of base's successful generations on the same prompt; cost = "
                f"{kind}. "
            )
        else:
            t += (
                "Cosine and BLEU against base's successful generations of the other draws on the same "
                "prompt; "
                f"the last row gives the base model's own similarity to its other draws. Cost = {kind}. "
            )
        t += (
            "For QFD the three retention measures coincide and are shown once (Retained = MCR = AR). "
            "Brackets: "
            "90\\% prompt-bootstrap intervals.}\n"
        )
        t += f"\\label{{tab:cell-{LABEL_NAME.get(pair, pair.replace('_', '-'))}}}\n"
        t += (
            "\\begin{tabular}{lcccccccc}\n\\toprule\nMethod, strength & Success & Gain & Unch. & MCR & AR & "
            "Cosine & BLEU & Cost \\\\\n\\midrule\n"
        )
        for r in rows:
            u, tr, ar = r["unchanged_inbatch"], r["TR_r1"], r["AR_r1"]
            if r["family"] == "QFD" and abs(u - tr) < 5e-4 and abs(u - ar) < 5e-4:
                retention = [f"\\multicolumn{{3}}{{c}}{{{_value(u)}}}"]
            else:
                retention = [_value(u), _value(tr), _value(ar)]
            if coupled:
                similarity = [_value(*_ci(r, "cosine_coupled")), _value(*_ci(r, "bleu_coupled"))]
            else:
                similarity = [
                    _value(*_ci(r, "cosine_nc", "cosine_lo", "cosine_hi")),
                    _value(*_ci(r, "bleu_nc", "bleu_lo", "bleu_hi")),
                ]
            method, strength = r["point"].split("=")
            t += (
                " & ".join(
                    [POINT_PREFIX[method] + strength, _value(*_ci(r, "success")), _value(*_ci(r, "gain"))]
                    + retention
                    + similarity
                    + [_value(*_ci(r, "cost"))]
                )
                + " \\\\\n"
            )
        if not coupled:
            b = base_similarity_by_pair[pair]
            t += (
                "\\midrule\nBase (other draws) & & & & & & "
                + _value(b["cos"], b["cos_ci"])
                + " & "
                + _value(b["bleu"])
                + " & \\\\\n"
            )
        t += "\\bottomrule\n\\end{tabular}\n\\end{table}\n\n"
    return t


# ------------------------------------------------------------------------ summary-table tests
TEST_COLUMNS = [
    "pair",
    "comparison",
    "estimate",
    "lo90",
    "hi90",
    "lo95",
    "hi95",
    "p_two_sided",
    "argbest_full",
    "n_group",
    "n_prompts",
    "n_generations",
    "subset",
    "datasets",
    "pending",
]


def _tr_values(rec: PairRecords, point: str) -> dict:
    t = rec.retention[point]
    if t["replay_matches"].notna().any():
        t = t[t["replay_matches"].fillna(True).astype(bool)]
    keys = zip(t["prompt"].tolist(), t["draw"].tolist())
    return {k: 1.0 - stats.tr_term(d) for k, d in zip(keys, t["d"].tolist())}


def _inbatch_values(rec: PairRecords, point: str) -> dict:
    t = rec.retention[point]
    t = t[t["retained_inbatch"].notna()]
    keys = zip(t["prompt"].tolist(), t["draw"].tolist())
    return {k: float(v) for k, v in zip(keys, t["retained_inbatch"].tolist())}


def summary_tests(rec: PairRecords, rows: list[dict]) -> list[dict]:
    """The three paired tests of QFD at alpha = 0.85 against the baselines with at least its gain.

    D1: QFD's fraction retained minus the group's best in-batch fraction retained; D2: the same against
    the group's best MCR; D3: the smallest overcorrection change of the non-degenerate group minus QFD's.
    The group is fixed from the full data; the best point is recomputed in every replicate.
    """
    q = next(r for r in rows if r["point"] == SUMMARY_POINT)
    group = [r for r in rows if r["family"] != "QFD" and r["gain"] >= q["gain"]]
    clean = [r["point"] for r in group if not r["degenerate"]]
    successful = rec.successful
    qfd = _inbatch_values(rec, SUMMARY_POINT)
    out = []
    for name, getter in (("D1", _inbatch_values), ("D2", _tr_values)):
        if name == "D1" and not rec.inbatch_final:
            out.append({"pair": rec.pair, "comparison": name, "pending": "true", "n_group": len(group)})
            continue
        values = {r["point"]: getter(rec, r["point"]) for r in group}
        keys = set(successful)
        for v in values.values():
            keys &= set(v)
        keys = sorted(keys)
        estimate, reps, best, n_prompts = stats.retention_test(qfd, values, keys, lambda p: p)
        out.append(
            dict(
                stats.summarise_test(estimate, reps),
                pair=rec.pair,
                comparison=name,
                argbest_full=best,
                n_group=len(group),
                n_prompts=n_prompts,
                n_generations=len(keys),
                subset="true" if len(keys) < len(successful) else "false",
                pending="false",
            )
        )
    panels = [rec.overcorrection_rates(p) for p in rec.panels]
    estimate, reps, best, sizes = stats.overcorrection_test(panels, clean, SUMMARY_POINT)
    out.append(
        dict(
            stats.summarise_test(estimate, reps),
            pair=rec.pair,
            comparison="D3",
            argbest_full=best,
            n_group=len(clean),
            n_prompts="+".join(str(s) for s in sizes),
            n_generations="",
            subset="false",
            datasets="+".join(rec.panels),
            pending="false",
        )
    )
    return out


def write_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=1) + "\n")
