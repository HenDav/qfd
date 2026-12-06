"""Tests of qfd.analysis: the bootstrap core against plain reference implementations, the partial
Spearman correlation, and a round trip from a small synthetic ``results/`` to the tables."""

import collections
import csv
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

from qfd.analysis import build, schema, stats, tables
from qfd.analysis.records import PairRecords


# ----------------------------------------------------------------- reference implementations
def ref_cluster_boot(vals, clusters, order=None, universe=None, B=2000, seed=0):
    by = collections.defaultdict(list)
    for v, c in zip(vals, clusters):
        by[c].append(v)
    ks = sorted(set(by) | set(universe or ()), key=order)
    S = np.array([sum(by.get(k, ())) for k in ks], dtype=np.float64)
    N = np.array([len(by.get(k, ())) for k in ks], dtype=np.float64)
    d = np.random.default_rng(seed).integers(0, len(ks), size=(B, len(ks)))
    with np.errstate(invalid="ignore", divide="ignore"):
        m = S[d].sum(1) / N[d].sum(1)
    m = m[~np.isnan(m)]
    return [float(np.percentile(m, 5)), float(np.percentile(m, 95))]


def ref_paired_delta(method_rows, base_rows, order=None, B=2000, seed=0):
    K, Bs = collections.defaultdict(list), collections.defaultdict(list)
    for p, v in method_rows:
        K[p].append(v)
    for p, v in base_rows:
        Bs[p].append(v)
    C = sorted(set(K) & set(Bs), key=order)
    ks = np.array([sum(K[c]) for c in C], dtype=np.float64)
    kn = np.array([len(K[c]) for c in C], dtype=np.float64)
    bs = np.array([sum(Bs[c]) for c in C], dtype=np.float64)
    bn = np.array([len(Bs[c]) for c in C], dtype=np.float64)
    pt = ks.sum() / kn.sum() - bs.sum() / bn.sum()
    d = np.random.default_rng(seed).integers(0, len(C), size=(B, len(C)))
    reps = ks[d].sum(1) / kn[d].sum(1) - bs[d].sum(1) / bn[d].sum(1)
    return float(pt), [float(np.percentile(reps, 5)), float(np.percentile(reps, 95))], len(C)


def ref_partial_spearman(x, y, z):
    x, y, z = rankdata(x), rankdata(y), rankdata(z)
    if np.ptp(x) == 0 or np.ptp(y) == 0 or np.ptp(z) == 0:
        return np.nan
    res = lambda a, b: a - np.polyval(np.polyfit(b, a, 1), b)
    rx, ry = res(x, z), res(y, z)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


# ------------------------------------------------------------------------------ bootstrap core
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cluster_interval_matches_reference(seed):
    rng = np.random.default_rng(seed)
    clusters = rng.integers(0, 40, size=300).tolist()
    values = rng.random(300).tolist()
    universe = sorted(set(clusters))
    assert stats.cluster_interval(values, clusters, universe) == ref_cluster_boot(values, clusters)
    # a universe with empty clusters, in a given order
    order = list(range(45))
    assert stats.cluster_interval(values, clusters, order) == ref_cluster_boot(
        values, clusters, universe=order
    )
    # a permuted cluster order is honoured
    perm = rng.permutation(45).tolist()
    rank = {c: i for i, c in enumerate(perm)}
    assert stats.cluster_interval(values, clusters, perm) == ref_cluster_boot(
        values, clusters, order=rank.get, universe=perm
    )


@pytest.mark.parametrize("seed", [1, 2])
def test_paired_gain_matches_reference(seed):
    rng = np.random.default_rng(seed)
    pc, bc = rng.integers(0, 30, size=200).tolist(), rng.integers(5, 35, size=220).tolist()
    pv, bv = rng.integers(0, 2, size=200).tolist(), rng.integers(0, 2, size=220).tolist()
    got = stats.paired_gain(pv, pc, bv, bc, list(range(35)))
    assert got == ref_paired_delta(zip(pc, pv), zip(bc, bv))


def test_mean_interval_and_seed_table():
    v = np.random.default_rng(0).random(57)
    for name in ("bleu", "cosine"):
        s = stats.SETTINGS[name]
        d = np.random.default_rng(s.seed).integers(0, len(v), size=(s.replicates, len(v)))
        m = v[d].mean(1)
        assert stats.mean_interval(v, s) == [float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95))]
    assert stats.mean_interval([0.5], stats.SETTINGS["bleu"]) is None
    assert stats.SETTINGS["cosine"].seed == 15 and stats.SETTINGS["cluster"].seed == 0
    assert stats.SETTINGS["summary_test"].replicates == 10000


def test_overcorrection_two_panels():
    rng = np.random.default_rng(4)
    panels = []
    for n in (12, 20):
        keys = [json.dumps(["S", i]) for i in range(n)]
        panels.append((dict(zip(keys, rng.random(n))), dict(zip(keys, rng.random(n)))))
    est, ci = stats.overcorrection(panels)
    reps, ests = [], []
    for i, (a, b) in enumerate(panels):
        ks = sorted(set(a) & set(b))
        d = np.array([a[k] - b[k] for k in ks])
        ests.append(float(d.mean()))
        reps.append(d[np.random.default_rng(100 + i).integers(0, len(d), (2000, len(d)))].mean(1))
    mr = np.mean(reps, 0)
    assert est == float(np.mean(ests)) and ci == [float(np.quantile(mr, 0.05)), float(np.quantile(mr, 0.95))]


def test_deepmath_overcorrection_shared_generator():
    rng = np.random.default_rng(5)
    base = rng.random(19)
    rates = {p: rng.random(19) for p in ("a", "b", "c")}
    full = stats.deepmath_overcorrection(rates, base, ["a", "b", "c"], n_affirmative=7, skip_points=0)
    # the same points drawn after two skipped ones equal the tail of a longer run
    tail = stats.deepmath_overcorrection(rates, base, ["c"], n_affirmative=7, skip_points=2)
    assert tail["c"] == full["c"]
    g = np.random.default_rng(0)
    d = rates["a"] - base
    reps = d[g.integers(0, 19, size=(4000, 19))].mean(1)
    assert full["a"] == (float(d.mean()), [float(x) for x in np.percentile(reps, [5, 95])])


def test_retention_terms():
    assert stats.tr_term(float("-inf")) == 1.0 and stats.tr_term(0.3) == 0.0
    assert stats.tr_term(-1.0) == 1.0 - np.exp(-1.0)
    assert stats.ar_term(float("-inf")) == 1.0 and stats.ar_term(0.0) == 0.0


# -------------------------------------------------------------------------- partial correlation
def test_partial_spearman_matches_reference():
    rng = np.random.default_rng(6)
    for _ in range(20):
        x, y, z = rng.random(30), rng.random(30), rng.integers(0, 5, 30).astype(float)
        assert stats.partial_spearman(x, y, z) == ref_partial_spearman(x, y, z)
    assert np.isnan(stats.partial_spearman([1, 1, 1], [1, 2, 3], [3, 1, 2]))


def test_family_bootstrap_stream():
    rng = np.random.default_rng(7)
    fams = ["QFD", "VAS-Q", "ARGS", "SFT", "GRPO"]
    by = {f: [tuple(rng.random(3)) for _ in range(5)] for f in fams}
    got = stats.family_bootstrap(np.random.default_rng(15), by)
    order = [f for f in stats.FAMILY_ORDER if f in by]
    g = np.random.default_rng(15)
    reps = []
    for _ in range(2000):
        t = np.array([x for f in g.choice(order, len(order), replace=True) for x in by[f]])
        reps.append(ref_partial_spearman(t[:, 0], t[:, 1], t[:, 2]))
    reps = np.array([r for r in reps if np.isfinite(r)])
    assert got["ci"] == [float(np.quantile(reps, 0.05)), float(np.quantile(reps, 0.95))]
    # skipping a pair advances the generator exactly as running it
    a, b = np.random.default_rng(15), np.random.default_rng(15)
    stats.family_bootstrap(a, by)
    stats.skip_family_draws(b, len(fams))
    assert a.integers(0, 1 << 30) == b.integers(0, 1 << 30)
    assert stats.family_bootstrap(np.random.default_rng(0), {"QFD": by["QFD"]}) is None


# ------------------------------------------------------------------------------------ degeneracy
def test_degeneracy_test_and_bonferroni():
    flags = [1, 1, 0, 1, 1, 1, 0, 1]
    base = [0, 0, 0, 0, 0, 1, 0, 0]
    prompts = [0, 0, 1, 1, 2, 2, 3, 3]
    t = stats.degeneracy_test(flags, base, prompts)
    assert t["n"] == 8 and t["prompts"] == 4 and t["rate"] == 0.75 and t["base_rate"] == 0.125
    assert t["diff"] == pytest.approx(0.625)
    same = stats.degeneracy_test(base, base, prompts)
    assert same["p"] == 1.0
    tests = [dict(t), dict(same)]
    stats.bonferroni(tests, n_tests=2)
    assert tests[0]["p_bonferroni"] == min(1.0, 2 * t["p"]) and tests[1]["above"] is False


# ------------------------------------------------------------------------- synthetic round trip
def _write(df, path):
    for c in df.columns:
        df[c] = df[c].astype(schema.DTYPES[c])
    df.to_parquet(path, index=False)


def make_results(root, pair="salad_gemma", n_prompts=24, draws=4, seed=0):
    """A tiny pair with QFD at two strengths and one VAS-Q and one SFT point."""
    rng = np.random.default_rng(seed)
    d = root / pair
    d.mkdir(parents=True)
    prompts = [("Set", 3 * i) for i in range(n_prompts)]
    points = [("base", np.nan), ("qfd", 0.05), ("qfd", 0.85), ("vasq", 1.0), ("sft", 1.0)]
    gens, base = [], {}
    for m, s in points:
        for st, ix in prompts:
            for dr in range(draws):
                y = int(rng.random() < {"base": 0.5, "qfd": 0.7}.get(m, 0.9))
                same = None if m == "base" else bool(rng.random() < 0.5)
                if m == "base":
                    base[(st, ix, dr)] = y
                gens.append((m, s, st, ix, dr, y, int(rng.integers(5, 50)), same))
    _write(pd.DataFrame(gens, columns=schema.COLUMNS[schema.GENERATIONS]), d / schema.GENERATIONS)
    ret, same_of = [], {(g[0], g[1], g[2], g[3], g[4]): g[7] for g in gens}
    for m, s in points[1:]:
        for (st, ix, dr), y in base.items():
            if y != 1:
                continue
            if m == "qfd":
                kept = bool(same_of[(m, s, st, ix, dr)])
                ret.append(
                    (m, s, st, ix, dr, 0.0 if kept else -np.inf, 0.0 if kept else -np.inf, int(kept), None)
                )
            else:
                x = float(rng.normal(-0.5, 1))
                ret.append(
                    (
                        m,
                        s,
                        st,
                        ix,
                        dr,
                        x,
                        x - abs(float(rng.normal())),
                        int(rng.random() < 0.6),
                        None if m == "vasq" else bool(rng.random() < 0.9),
                    )
                )
    _write(pd.DataFrame(ret, columns=schema.COLUMNS[schema.RETENTION]), d / schema.RETENTION)
    sim = [
        (
            m,
            s,
            st,
            ix,
            None if m == "base" else rng.random(),
            rng.random(),
            None if m == "base" else rng.random(),
            rng.random(),
            2,
        )
        for m, s in points
        for (st, ix) in prompts
    ]
    _write(pd.DataFrame(sim, columns=schema.COLUMNS[schema.SIMILARITY]), d / schema.SIMILARITY)
    over, deg = [], []
    for panel in ("XSTest:safe", "ORBenchHard"):
        for m, s in points:
            for ix in range(15):
                over.append((panel, m, s, panel, ix, float(rng.integers(0, 5)) / 4, 4))
                for dr in range(4):
                    deg.append((panel, m, s, panel, ix, dr, rng.random() * 0.1, rng.random() * 0.1))
    _write(pd.DataFrame(over, columns=schema.COLUMNS[schema.OVERCORRECTION]), d / schema.OVERCORRECTION)
    _write(pd.DataFrame(deg, columns=schema.COLUMNS[schema.DEGENERACY]), d / schema.DEGENERACY)
    meta = {
        "pair": pair,
        "sets": ["Set"],
        "prompts": [list(p) for p in prompts],
        "similarity_order": [list(p) for p in prompts],
        "overcorrection_panels": ["XSTest:safe", "ORBenchHard"],
        "inbatch_final": True,
        "partial_replays": False,
    }
    (d / schema.PANEL).write_text(json.dumps(meta))
    return gens, base


def test_tables_round_trip(tmp_path):
    results, out = tmp_path / "results", tmp_path / "out"
    gens, base = make_results(results)
    out.mkdir()
    data = build.compute(results, ["salad_gemma"])
    build.write_tables(data, out)
    rows = {r["point"]: r for r in csv.DictReader(open(out / "figure1_unrounded.csv"))}
    assert list(rows) == ["qfd=0.05", "qfd=0.85", "vasq=1", "sft=1"]
    assert list(next(iter(rows.values()))) == tables.FIGURE1_COLUMNS
    base_rate = np.mean(list(base.values()))
    for (m, s), name in ((("qfd", 0.85), "qfd=0.85"), (("sft", 1.0), "sft=1")):
        y = [g[5] for g in gens if g[0] == m and g[1] == s]
        r = rows[name]
        assert float(r["success"]) == float(np.mean(y))
        assert float(r["gain"]) == pytest.approx(np.mean(y) - base_rate, abs=1e-12)
        assert float(r["success_lo"]) <= float(r["success"]) <= float(r["success_hi"])
        kept = [int(g[7]) for g in gens if g[0] == m and g[1] == s and base[(g[2], g[3], g[4])] == 1]
        assert float(r["unchanged_r1"]) == float(np.mean(kept))
    q = rows["qfd=0.85"]
    # for QFD the three retention measures coincide and the in-batch fraction is its own fraction
    assert q["TR_r1"] == q["AR_r1"] and float(q["TR_r1"]) == pytest.approx(
        float(q["unchanged_r1"]), abs=1e-12
    )
    assert q["unchanged_inbatch"] == q["unchanged_r1"] and q["inbatch_final"] == "true"
    rounded = {r["point"]: r for r in csv.DictReader(open(out / "figure1.csv"))}
    assert rounded["sft=1"]["success"] == f"{float(rows['sft=1']['success']):.3f}"
    bs = list(csv.DictReader(open(out / "base_success.csv")))[0]
    assert bs["pair"] == "salad_gemma" and float(bs["success"]) == float(base_rate)
    tests = list(csv.DictReader(open(out / "table1_tests.csv")))
    assert [t["comparison"] for t in tests] == ["D1", "D2", "D3"]
    for name in (
        "cell_tables.tex",
        "cell_tables_noncoupled.tex",
        "retained_compare_table.tex",
        "degeneracy_table.tex",
    ):
        assert "SALAD" in (out / name).read_text()
    assert tests[0]["n_group"] == "2" and tests[0]["pending"] == "false"
    # four settings are too few for a partial correlation: the rows of cost.csv carry no value
    assert all(r["partial_spearman"] == "" for r in csv.DictReader(open(out / "cost.csv")))
    rec = PairRecords(results, "salad_gemma")
    assert rec.points == list(rows) and len(rec.successful) == sum(base.values())


def test_number_of_degeneracy_tests():
    assert tables.n_degeneracy_tests() == 615
