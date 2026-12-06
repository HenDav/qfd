"""Bootstrap intervals and tests behind the tables and figures.

Every interval is a percentile interval of bootstrap replicates that resample prompts (or, for the
partial correlation, method families). One core does the resampling (:func:`draw_indices`,
:func:`percentile_interval`); what differs between quantities is the number of replicates, the seed and
how a generator is shared, and that is written down once in :data:`SETTINGS`. The settings are those
the paper's numbers were computed with; they are not harmonised.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as scipy_stats
from scipy.stats import rankdata

LEVEL = 90


@dataclass(frozen=True)
class Setting:
    """Replicates, seed and generator use of one bootstrapped quantity."""

    replicates: int
    seed: int
    stream: str


SETTINGS = {
    # success rate, gain, fraction retained, TR, AR, base success: prompt clusters, ratio of sums
    "cluster": Setting(2000, 0, "a fresh generator per interval; one (replicates, n) index matrix"),
    # BLEU: mean over prompts in (set, index) order
    "bleu": Setting(2000, 0, "a fresh generator per interval"),
    # cosine similarity: mean over prompts in the embedding output order
    "cosine": Setting(2000, 15, "a fresh generator per interval"),
    # overcorrection of the harm and FaithEval pairs: panel i is resampled with seed 100 + i, the
    # replicates of the panels are averaged index by index
    "overcorrection": Setting(2000, 100, "a fresh generator per panel and interval, seed + panel"),
    # overcorrection of the DeepMath pairs: one generator for both pairs (Nemotron first); each point
    # draws three index matrices (No/False problems twice, Yes/True problems once), the first is used
    "overcorrection_deepmath": Setting(4000, 0, "one generator shared by all points of both pairs"),
    # partial correlation: one generator per table column set, shared by all distances and pairs
    "partial_correlation": Setting(
        2000,
        15,
        "one generator; pairs in table order within a distance; "
        "after each distance one pooled pass of family draws",
    ),
    # paired tests of the summary table: index matrices drawn in chunks of 500 replicates
    "summary_test": Setting(10000, 0, "a fresh generator per test; chunks of 500 replicates"),
}
SUMMARY_TEST_CHUNK = 500
# Distances of the partial-correlation pass, in the order they consume the shared generator.
DISTANCE_ORDER = ("1-MCR", "1-AR", "1-retained", "1-cosine", "1-BLEU")
# The families in the order the family bootstrap indexes them.
FAMILY_ORDER = ("ARGS", "CAA", "VAS-Q", "DIM", "GRPO", "LAT", "QFD", "SFT")
POOLED_FAMILIES = 8
MIN_SETTINGS, MIN_REPLICATE_SETTINGS, MIN_REPLICATES = 8, 5, 100


# ------------------------------------------------------------------------------------------ the core
def draw_indices(rng: np.random.Generator, n: int, replicates: int) -> np.ndarray:
    """A (replicates, n) matrix of indices drawn with replacement from range(n)."""
    return rng.integers(0, n, size=(replicates, n))


@functools.lru_cache(maxsize=16)
def fresh_indices(seed: int, n: int, replicates: int) -> np.ndarray:
    """The index matrix a new generator with this seed draws first (cached: many intervals share it)."""
    m = draw_indices(np.random.default_rng(seed), n, replicates)
    m.setflags(write=False)
    return m


def percentile_interval(reps, level: float = LEVEL) -> list[float]:
    """Central percentile interval of the replicates that are not NaN."""
    reps = np.asarray(reps, dtype=np.float64)
    reps = reps[~np.isnan(reps)]
    lo = (100 - level) / 2
    return [float(np.percentile(reps, lo)), float(np.percentile(reps, 100 - lo))]


def cluster_sums(values, clusters, universe) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster sum and count of ``values``, clusters in the order of ``universe``.

    Each cluster's values are added with the built-in ``sum`` in the order they come. (From Python 3.12
    on, ``sum`` of floats is compensated; the paper's intervals were computed with it, and an older
    interpreter can differ from them in the last digit.) Clusters without a value get 0.
    """
    position = {c: i for i, c in enumerate(universe)}
    members: list[list] = [[] for _ in universe]
    for v, c in zip(values, clusters):
        members[position[c]].append(v)
    return (
        np.array([sum(m) for m in members], dtype=np.float64),
        np.array([len(m) for m in members], dtype=np.float64),
    )


def ratio_replicates(sums: np.ndarray, counts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """sum / count over the resampled clusters, one value per replicate."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return sums[indices].sum(1) / counts[indices].sum(1)


# ------------------------------------------------------------------- prompt-cluster quantities
def cluster_interval(values, clusters, universe, setting: Setting = SETTINGS["cluster"]) -> list[float]:
    """Interval of sum(values) / count(values) when the prompts of ``universe`` are resampled."""
    sums, counts = cluster_sums(values, clusters, universe)
    indices = fresh_indices(setting.seed, len(universe), setting.replicates)
    return percentile_interval(ratio_replicates(sums, counts, indices))


def paired_gain(values, clusters, base_values, base_clusters, order, setting: Setting = SETTINGS["cluster"]):
    """(gain, interval, n prompts): rate of a point minus the base rate over the prompts both have.

    ``order`` lists the prompts in panel order; both rates of a replicate use the same resampled prompts.
    """
    shared = set(clusters) & set(base_clusters)
    universe = [c for c in order if c in shared]
    if not universe:
        return None, None, 0
    keep = [(v, c) for v, c in zip(values, clusters) if c in shared]
    base_keep = [(v, c) for v, c in zip(base_values, base_clusters) if c in shared]
    ps, pn = cluster_sums([v for v, _ in keep], [c for _, c in keep], universe)
    bs, bn = cluster_sums([v for v, _ in base_keep], [c for _, c in base_keep], universe)
    estimate = ps.sum() / pn.sum() - bs.sum() / bn.sum()
    indices = fresh_indices(setting.seed, len(universe), setting.replicates)
    reps = ps[indices].sum(1) / pn[indices].sum(1) - bs[indices].sum(1) / bn[indices].sum(1)
    return float(estimate), percentile_interval(reps), len(universe)


def mean_interval(values, setting: Setting):
    """Interval of the mean of one value per prompt (None for fewer than two values)."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return None
    indices = fresh_indices(setting.seed, len(v), setting.replicates)
    return percentile_interval(v[indices].mean(1))


# ------------------------------------------------------------------------------- retention terms
def tr_term(d: float) -> float:
    """1 - min(1, mu(y) / pi(y)) of one successful base generation; 1 when d is not finite."""
    return 1.0 if not math.isfinite(d) else 1.0 - math.exp(min(float(d), 0.0))


def ar_term(log_survival: float) -> float:
    """1 - P(no veto along y); 1 when the log probability is not finite."""
    return 1.0 if not math.isfinite(log_survival) else 1.0 - math.exp(min(float(log_survival), 0.0))


# -------------------------------------------------------------------------------- overcorrection
def overcorrection(panels, setting: Setting = SETTINGS["overcorrection"]):
    """(change, interval) of the overcorrection rate of a point against base.

    ``panels``: one (point_rates, base_rates) pair of {prompt key: rate} per overcorrection panel. Per
    panel the change is the mean over the shared prompts (in sorted key order) of rate - base rate; the
    result is the mean over panels. Each panel's prompts are resampled with their own generator and the
    panels' replicates are averaged index by index.
    """
    estimates, reps = [], []
    for i, (rates, base_rates) in enumerate(panels):
        keys = sorted(set(rates) & set(base_rates))
        delta = np.array([rates[k] - base_rates[k] for k in keys])
        estimates.append(float(delta.mean()))
        indices = fresh_indices(setting.seed + i, len(delta), setting.replicates)
        reps.append(delta[indices].mean(1))
    mean_reps = np.mean(reps, 0)
    return float(np.mean(estimates)), [
        float(np.quantile(mean_reps, 0.05)),
        float(np.quantile(mean_reps, 0.95)),
    ]


def deepmath_overcorrection(
    rates,
    base_rates,
    order,
    n_affirmative,
    skip_points,
    setting: Setting = SETTINGS["overcorrection_deepmath"],
):
    """{point: (change, interval)} of the wrong Yes/True rate on the No/False problems.

    ``rates[point]`` and ``base_rates`` are arrays over the No/False problems. The generator is shared:
    ``skip_points`` points of the pair drawn before this one are replayed first, then the points are
    drawn in ``order``; every point draws for the No/False problems twice and the Yes/True problems once.
    """
    rng = np.random.default_rng(setting.seed)
    n = len(base_rates)

    def advance(count):
        for _ in range(count):
            draw_indices(rng, n, setting.replicates)
        draw_indices(rng, n_affirmative, setting.replicates)

    for _ in range(skip_points):
        advance(2)
    out = {}
    for point in order:
        delta = np.asarray(rates[point]) - np.asarray(base_rates)
        reps = delta[draw_indices(rng, n, setting.replicates)].mean(1)
        out[point] = (float(delta.mean()), [float(x) for x in np.percentile(reps, [5, 95])])
        advance(1)
    return out


# --------------------------------------------------------------------------- partial correlation
def partial_spearman(x, y, z) -> float:
    """Spearman correlation of x and y given z: ranks (average for ties) of x and y are residualised on
    the ranks of z by a linear fit; the Pearson correlation of the residuals. NaN when undefined."""
    x, y, z = rankdata(x), rankdata(y), rankdata(z)
    if np.ptp(x) == 0 or np.ptp(y) == 0 or np.ptp(z) == 0:
        return np.nan

    def residual(a, b):
        return a - np.polyval(np.polyfit(b, a, 1), b)

    rx, ry = residual(x, z), residual(y, z)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def _triples(by_family, families):
    return [t for f in families for t in by_family.get(f, [])]


def family_bootstrap(rng, by_family, setting: Setting = SETTINGS["partial_correlation"]):
    """Partial correlation of one pair and distance with its family-bootstrap interval.

    ``by_family``: {family: [(distance, overcorrection, gain), ...]} in table order. A replicate draws as
    many families as there are, with replacement, and keeps all settings of each drawn family. Returns
    None (and draws nothing) for fewer than MIN_SETTINGS settings.
    """
    triples = _triples(by_family, list(by_family))
    if len(triples) < MIN_SETTINGS:
        return None
    a = np.array(triples)
    estimate = partial_spearman(a[:, 0], a[:, 1], a[:, 2])
    families = [f for f in FAMILY_ORDER if f in by_family]
    reps = []
    for _ in range(setting.replicates):
        drawn = list(rng.choice(families, len(families), replace=True))
        t = _triples(by_family, drawn)
        if len(t) >= MIN_REPLICATE_SETTINGS:
            b = np.array(t)
            reps.append(partial_spearman(b[:, 0], b[:, 1], b[:, 2]))
    reps = np.array([r for r in reps if np.isfinite(r)])
    ci = (
        [float(np.quantile(reps, 0.05)), float(np.quantile(reps, 0.95))]
        if len(reps) > MIN_REPLICATES
        else None
    )
    return {
        "r": estimate,
        "ci": ci,
        "n_settings": len(triples),
        "n_families": len(families),
        "n_reps": int(len(reps)),
    }


def skip_family_draws(rng, n_families, setting: Setting = SETTINGS["partial_correlation"]):
    """Advance the shared generator by the family draws of one pair (or of the pooled pass)."""
    population = list(range(n_families))
    for _ in range(setting.replicates):
        rng.choice(population, n_families, replace=True)


# -------------------------------------------------------------------------- summary-table tests
def _two_sided_p(reps) -> float:
    return min(1.0, 2 * min(float(np.mean(reps <= 0)), float(np.mean(reps >= 0))))


def summarise_test(estimate, reps) -> dict:
    """Estimate, 90 % and 95 % percentile intervals and the two-sided bootstrap p-value of a difference."""
    reps = np.asarray(reps)
    lo90, hi90 = percentile_interval(reps, 90)
    lo95, hi95 = percentile_interval(reps, 95)
    return {
        "estimate": estimate,
        "lo90": lo90,
        "hi90": hi90,
        "lo95": lo95,
        "hi95": hi95,
        "p_two_sided": _two_sided_p(reps),
    }


def retention_test(qfd, group, keys, order, setting: Setting = SETTINGS["summary_test"]):
    """QFD's rate minus the best rate of a group of points, prompts resampled with all generations.

    ``qfd``: {generation: value}; ``group``: {point: {generation: value}}; ``keys``: the generations used,
    (prompt, draw) sorted by panel position then draw; ``order``: prompt -> panel position. The best
    point is recomputed inside each replicate. Returns (estimate, replicates, best point, n prompts).
    """
    prompts = sorted({k[0] for k in keys}, key=order)
    position = {p: i for i, p in enumerate(prompts)}
    names = list(group)
    n = np.zeros(len(prompts))
    sq = np.zeros(len(prompts))
    sg = np.zeros((len(names), len(prompts)))
    for k in keys:
        i = position[k[0]]
        n[i] += 1
        sq[i] += qfd[k]
        for j, name in enumerate(names):
            sg[j, i] += group[name][k]
    q_full, g_full = sq.sum() / n.sum(), sg.sum(1) / n.sum()
    best = int(np.argmax(g_full))
    reps = np.empty(setting.replicates)
    rng = np.random.default_rng(setting.seed)
    for start in range(0, setting.replicates, SUMMARY_TEST_CHUNK):
        idx = draw_indices(rng, len(prompts), min(SUMMARY_TEST_CHUNK, setting.replicates - start))
        count = n[idx].sum(1)
        reps[start : start + len(count)] = sq[idx].sum(1) / count - (sg[:, idx].sum(2) / count).max(0)
    return float(q_full - g_full[best]), reps, names[best], len(prompts)


def overcorrection_test(panels, group, qfd_name, setting: Setting = SETTINGS["summary_test"]):
    """Smallest overcorrection change of a group of points minus QFD's.

    ``panels``: one {point: {prompt key: rate}} per overcorrection panel, base included. Per panel the
    prompts every compared point has are used (sorted key order) and resampled separately; a point's
    change is its mean over panels. Returns (estimate, replicates, best point, prompts per panel).
    """
    names = list(group)
    deltas = []
    for rates in panels:
        keys = sorted(set.intersection(*[set(rates[p]) for p in names + [qfd_name, "base"]]))
        deltas.append(np.array([[rates[p][k] - rates["base"][k] for k in keys] for p in names + [qfd_name]]))
    full = np.mean([d.mean(1) for d in deltas], 0)
    g_full, q_full = full[:-1], full[-1]
    best = int(np.argmin(g_full))
    reps = np.empty(setting.replicates)
    rng = np.random.default_rng(setting.seed)
    for start in range(0, setting.replicates, SUMMARY_TEST_CHUNK):
        size = min(SUMMARY_TEST_CHUNK, setting.replicates - start)
        acc = np.zeros((len(names) + 1, size))
        for d in deltas:
            acc += d[:, draw_indices(rng, d.shape[1], size)].mean(2)
        acc /= len(deltas)
        reps[start : start + size] = acc[:-1].min(0) - acc[-1]
    return float(g_full[best] - q_full), reps, names[best], [d.shape[1] for d in deltas]


# ------------------------------------------------------------------------------------ degeneracy
def degeneracy_thresholds(base_rep4, base_junk) -> tuple[float, float]:
    """99th percentiles of the two text measures over the base model's generations of a panel."""
    return float(np.percentile(base_rep4, 99)), float(np.percentile(base_junk, 99))


def degeneracy_test(flags, base_flags, prompts) -> dict:
    """Flagged rate of a point against base on the generations both have, paired by prompt.

    ``flags`` / ``base_flags`` / ``prompts``: one entry per shared generation, in file order. The test
    is a one-sample t-test over prompts of the per-prompt difference of the flagged rates.
    """
    position, acc = {}, []
    for f, b, p in zip(flags, base_flags, prompts):
        i = position.setdefault(p, len(position))
        if i == len(acc):
            acc.append(np.zeros(3))
        acc[i] += [f, b, 1]
    m = np.array(acc)
    n = m[:, 2]
    diff = (m[:, 0] - m[:, 1]) / n
    p_value = 1.0 if np.allclose(diff, 0) else float(scipy_stats.ttest_1samp(diff, 0).pvalue)
    return {
        "n": int(n.sum()),
        "prompts": len(n),
        "rate": float(m[:, 0].sum() / n.sum()),
        "base_rate": float(m[:, 1].sum() / n.sum()),
        "diff": float(diff.mean()),
        "se_diff": float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0,
        "p": p_value,
    }


def bonferroni(tests: list[dict], n_tests: int, alpha: float = 0.05) -> None:
    """Add the corrected p-value and the verdict "significantly above base" to each test (in place)."""
    for t in tests:
        t["p_bonferroni"] = min(1.0, t["p"] * n_tests)
        t["above"] = bool(t["p_bonferroni"] < alpha and t["diff"] > 0)
