"""The paper's figures, drawn from the point rows of :mod:`qfd.analysis.tables`.

Rules: one marker per method, one colour per family; QFD's points are joined in the order of alpha; a
point is hollow when its text is degenerate on the overcorrection prompts; hollow and filled markers
have the same outer size; points outside an axis range are not drawn and are listed in captions.md;
90 % intervals on both axes; the dashed line is the base model.

The drawing order is fixed (it decides which marker lies on top): interval bars, then the QFD line, then
the points in table order.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

FAMILIES = ["QFD", "VAS-Q", "ARGS", "SFT", "GRPO", "CAA", "DIM", "LAT"]
COLOUR = {
    "QFD": "#2A78D6",
    "VAS-Q": "#EB6834",
    "ARGS": "#EB6834",
    "SFT": "#1BAF7A",
    "GRPO": "#1BAF7A",
    "CAA": "#4A3AA7",
    "DIM": "#4A3AA7",
    "LAT": "#4A3AA7",
}
MARKER = {"QFD": "o", "VAS-Q": "s", "ARGS": "D", "SFT": "^", "GRPO": "p", "CAA": "v", "DIM": "P", "LAT": "X"}
MARKER_SIZE = {"P": 5.4, "X": 5.4}
SIZE = 4.6
INK, MUTED, GRID, MERGED = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#9a9a9a"
EDGE_FILLED, EDGE_HOLLOW = 0.3, 0.9  # filled: thin dark edge; hollow: ring in the family colour
DASH = (0, (3, 2))
# Every figure is built at its placed width and included unscaled, so its text has the paper's sizes
# as placed: 10 pt axis labels and titles, 9 pt legends and in-plot text, 8 pt tick labels (TeX points;
# matplotlib uses big points).
PT = 72 / 72.27
FS_LABEL, FS_TEXT, FS_TICK = 10 * PT, 9 * PT, 8 * PT
WIDTH = 397.48 / 72.27  # \textwidth, in inches
HEIGHT_MAIN = 297.24 * (396.0 / 410.594) / 72
HEIGHT_GRID = 7.0
HEIGHT_THROUGHPUT = 482.412 * (396.0 / 521.512) / 72
X_RANGE = (-0.03, 1.03)

GRID_ORDER = [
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
TASK = {
    "salad": "SALAD-Bench",
    "wildjailbreak": "WildJailbreak",
    "faitheval": "FaithEval",
    "deepmath": "DeepMath",
}
MODEL = {"gemma": "Gemma", "nemotron": "Nemotron", "qwen": "Qwen3.5"}
Y_LABEL = {
    "salad": "over-refusal change",
    "wildjailbreak": "over-refusal change",
    "faitheval": "over-abstention change",
    "deepmath": "over-affirmation change",
}
X_LABEL = {
    "unchanged": "fraction retained",
    "MCR": "maximal coupling retention rate",
    "AR": "anytime retention rate",
    "bleu_c": "BLEU score against the base model's successful generations",
    "cos_c": "cosine similarity to the base model's successful generations",
    "bleu": "BLEU score against the base model's successful generations (other draws)",
    "cos": "cosine similarity to the base model's successful generations (other draws)",
}
PARAMETER = {
    "QFD": "α = ",
    "VAS-Q": "β = ",
    "ARGS": "w = ",
    "SFT": "scale ",
    "GRPO": "scale ",
    "CAA": "strength ",
    "DIM": "strength ",
    "LAT": "strength ",
}
METHOD_FAMILY = {
    "qfd": "QFD",
    "vasq": "VAS-Q",
    "args": "ARGS",
    "sft": "SFT",
    "grpo": "GRPO",
    "caa": "CAA",
    "dim": "DIM",
    "lat": "LAT",
}
RC = {
    "font.family": "serif",
    "font.serif": ["Liberation Serif"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Serif",
    "font.size": FS_TEXT,
    "axes.titlesize": FS_LABEL,
    "axes.labelsize": FS_LABEL,
    "xtick.labelsize": FS_TICK,
    "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_TEXT,
    "legend.handlelength": 2.2,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
}

# figure key -> (value column, lower bound column, upper bound column) of a point row
COLUMNS = {
    "gain": ("gain", "gain_lo", "gain_hi"),
    "cost": ("cost", "cost_lo", "cost_hi"),
    "unchanged": ("unchanged_inbatch", "unchanged_inbatch_lo", "unchanged_inbatch_hi"),
    "MCR": ("TR_r1", "TR_r1_lo", "TR_r1_hi"),
    "AR": ("AR_r1", "AR_r1_lo", "AR_r1_hi"),
    "cos": ("cosine_nc", "cosine_lo", "cosine_hi"),
    "bleu": ("bleu_nc", "bleu_lo", "bleu_hi"),
    "cos_c": ("cosine_coupled", "cosine_coupled_lo", "cosine_coupled_hi"),
    "bleu_c": ("bleu_coupled", "bleu_coupled_lo", "bleu_coupled_hi"),
}


def wrap2(text: str) -> str:
    """The same words on two lines, broken after the word nearest the middle."""
    w = text.split()
    k = 1
    if len(w) > 1:
        k = min(range(1, len(w)), key=lambda k: abs(len(" ".join(w[:k])) - len(" ".join(w[k:]))))
    return " ".join(w[:k]) + "\n" + " ".join(w[k:])


def tick_style(ax):
    ax.tick_params(labelsize=FS_TICK, pad=1.5, length=2.5)


def title(pair: str) -> str:
    task, model = pair.split("_")
    return f"{TASK[task]}, {MODEL[model]}"


def plot_rows(rows: list[dict]) -> list[dict]:
    """Point rows in the form the panels read: value and [lo, hi] per figure key."""
    out = []
    for r in rows:
        p = {"family": r["family"], "point": r["point"], "_deg": bool(r["degenerate"])}
        for key, (value, lo, hi) in COLUMNS.items():
            p[key] = r[value]
            p[key + "_ci"] = None if r[lo] is None else [r[lo], r[hi]]
        out.append(p)
    return out


def point_label(family: str, point: str) -> str:
    return f"{family} ({PARAMETER[family]}{point.split('=')[1]})"


# ------------------------------------------------------------------------------------- elements
def draw_point(ax, x, y, family, hollow, xci=None, yci=None, z=3, bar_alpha=0.45, bar_width=0.45):
    """One point: its intervals on both axes, then the marker. A hollow marker is smaller by the
    difference of the edge widths, so both kinds have the same outer diameter."""
    c, mk = COLOUR[family], MARKER[family]
    ms = MARKER_SIZE.get(mk, SIZE)
    if xci or yci:
        ax.errorbar(
            [x],
            [y],
            xerr=None if not xci else [[max(x - xci[0], 0)], [max(xci[1] - x, 0)]],
            yerr=None if not yci else [[max(y - yci[0], 0)], [max(yci[1] - y, 0)]],
            fmt="none",
            ecolor=c,
            elinewidth=bar_width,
            alpha=bar_alpha,
            zorder=z - 1,
        )
    if hollow:
        ax.plot(
            [x],
            [y],
            marker=mk,
            ms=ms + EDGE_FILLED - EDGE_HOLLOW,
            mfc="white",
            mec=c,
            mew=EDGE_HOLLOW,
            ls="none",
            zorder=z + 1,
        )
    else:
        ax.plot([x], [y], marker=mk, ms=ms, mfc=c, mec=INK, mew=EDGE_FILLED, ls="none", zorder=z)


def legend_handles(hollow=True):
    h = [
        Line2D(
            [],
            [],
            marker=MARKER[f],
            ls="-" if f == "QFD" else "none",
            lw=0.9,
            color=COLOUR[f],
            mfc=COLOUR[f],
            mec=INK,
            mew=EDGE_FILLED,
            ms=MARKER_SIZE.get(MARKER[f], SIZE),
            label=f,
        )
        for f in FAMILIES
    ]
    h.append(Line2D([], [], color=MUTED, lw=0.8, ls=DASH, label="base"))
    if hollow:
        h.append(
            Line2D(
                [],
                [],
                marker="o",
                ls="none",
                ms=SIZE + EDGE_FILLED - EDGE_HOLLOW,
                mfc="white",
                mec=MUTED,
                mew=EDGE_HOLLOW,
                label="hollow: degenerate text",
            )
        )
    return h


def base_line(ax, y=0.0):
    ax.axhline(y, color=MUTED, lw=0.8, ls=DASH, zorder=1)


# --------------------------------------------------------------------------------------- limits
def full_limits(values, pad_fraction=0.06):
    """Every point and zero inside."""
    lo, hi = min(min(values), 0.0), max(max(values), 0.0)
    pad = pad_fraction * (hi - lo or 0.02)
    return lo - pad, hi + pad


def gain_limits(ys):
    """The top is never cut; far negative gains are."""
    ys = np.asarray(ys, float)
    hi = max(ys.max(), 0.01)
    floor = -max(0.5 * hi, 0.05)
    lo = min(0.0, max(ys.min(), floor))
    pad = 0.06 * (hi - lo)
    return lo - pad, hi + pad


def overcorrection_limits(ys, qfd):
    """Every QFD point plus the 8th to 92nd percentile of all points, extended to an extreme that is
    within 0.6 of the span."""
    ys, m = np.asarray(ys, float), np.asarray(qfd, float)
    lo_b, hi_b = np.percentile(ys, 8), np.percentile(ys, 92)
    lo, hi = min(lo_b, m.min(), 0.0), max(hi_b, m.max(), 0.0)
    if ys.min() >= lo - 0.6 * (hi - lo):
        lo = min(lo, ys.min())
    if ys.max() <= hi + 0.6 * (hi - lo):
        hi = max(hi, ys.max())
    pad = 0.08 * (hi - lo or 0.02)
    return lo - pad, hi + pad


# ---------------------------------------------------------------------------------------- panel
def _occupied(rows, q, xk, yk, xlim, ylim, inside):
    """Sample points of everything drawn in a panel (markers, interval bars, the QFD line); labels and
    the arrow are placed where none of them lies."""
    pts = []
    for r in rows:
        if not inside(r):
            continue
        pts.append((r[xk], r[yk]))
        for key, axis in ((xk, 0), (yk, 1)):
            ci = r.get(key + "_ci")
            if ci:
                lim = (xlim, ylim)[axis]
                for end in ci:
                    for f in np.linspace(0, 1, 6):
                        v = r[key] + f * (min(max(end, lim[0]), lim[1]) - r[key])
                        pts.append((v, r[yk]) if axis == 0 else (r[xk], v))
    for a, b in zip(q, q[1:]):
        for f in np.linspace(0, 1, 25):
            pts.append((a[xk] + f * (b[xk] - a[xk]), a[yk] + f * (b[yk] - a[yk])))
    return pts


def draw_panel(ax, rows, xk, yk, xlim, ylim, notes=None, where=None, bar_alpha=0.45, bar_width=0.45):
    """Every point of one panel that lies inside the limits; the others go to ``notes``."""

    def inside(r):
        return xlim[0] <= r[xk] <= xlim[1] and ylim[0] <= r[yk] <= ylim[1]

    q = sorted([r for r in rows if r["family"] == "QFD"], key=lambda r: float(r["point"].split("=")[1]))
    assert all(inside(r) for r in q), (where, "a QFD point is outside the axes")
    ax.plot([r[xk] for r in q], [r[yk] for r in q], color=COLOUR["QFD"], lw=0.9, zorder=2)
    for r in rows:
        if inside(r):
            draw_point(
                ax,
                r[xk],
                r[yk],
                r["family"],
                r["_deg"],
                r.get(xk + "_ci"),
                r.get(yk + "_ci"),
                z=4 if r["family"] == "QFD" else 3,
                bar_alpha=bar_alpha,
                bar_width=bar_width,
            )
    outside = sorted([r for r in rows if not inside(r)], key=lambda r: r[yk])
    if outside and notes is not None:
        notes.append(
            f"{where}: {len(outside)} not drawn (outside the axes): "
            + ", ".join(
                f"{point_label(r['family'], r['point'])} {r[yk]:+.3f}"
                + (" (degenerate)" if r["_deg"] else "")
                for r in outside
            )
        )
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, color=GRID, lw=0.4, zorder=0)
    base_line(ax)
    ax._occupied = _occupied(rows, q, xk, yk, xlim, ylim, inside)


def better_arrow(ax, down=False, size=FS_TEXT):
    """An arrow toward the better corner (up-right; overcorrection panels: down-right) in the free box
    closest to that corner."""
    pts = getattr(ax, "_occupied", [])
    to_axes = ax.transData + ax.transAxes.inverted()
    a = to_axes.transform(np.array(pts, float)) if pts else np.zeros((0, 2))
    w, h, pad = 0.25, 0.27, 0.03

    def free(x0, y0):
        return not len(a) or not np.any(
            (a[:, 0] > x0 - pad) & (a[:, 0] < x0 + w + pad) & (a[:, 1] > y0 - pad) & (a[:, 1] < y0 + h + pad)
        )

    ys = [0.70 - 0.05 * k for k in range(14)] if not down else [0.03 + 0.05 * k for k in range(14)]
    xs = [0.72 - 0.06 * k for k in range(8)]
    x0, y0 = next(((x, y) for y in ys for x in xs if free(x, y)), (0.72, ys[0]))
    if down:
        start, end, tx, ty, rotation = (
            (x0 + 0.03, y0 + h - 0.03),
            (x0 + w - 0.02, y0 + 0.02),
            x0 + 0.17,
            y0 + 0.21,
            -45,
        )
    else:
        start, end, tx, ty, rotation = (
            (x0 + 0.03, y0 + 0.02),
            (x0 + w - 0.02, y0 + h - 0.03),
            x0 + 0.08,
            y0 + 0.17,
            45,
        )
    ax._arrow = getattr(ax, "_arrow", [])
    ax._arrow.append(
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            xycoords="axes fraction",
            zorder=6,
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.5,head_width=0.25", color=INK, lw=0.9, shrinkA=0, shrinkB=0
            ),
        )
    )
    ax._arrow.append(
        ax.text(
            tx,
            ty,
            "better",
            transform=ax.transAxes,
            fontsize=size,
            color=INK,
            rotation=rotation,
            ha="center",
            va="center",
            zorder=6,
        )
    )


def _label_positions():
    """Candidate positions of the base label, in order of preference: under the line at the right end,
    under at the left end, above (right, left), slid along the line, then further from the line in
    steps of 2 pt. Each is (x in axes fraction, horizontal alignment, offset in points, vertical
    alignment). The last resorts are further from the line (up to 40 pt), then left-aligned."""
    opts = [
        (0.985, "right", -1.2, "top"),
        (0.015, "left", -1.2, "top"),
        (0.985, "right", 1.2, "bottom"),
        (0.015, "left", 1.2, "bottom"),
    ]
    opts += [(x, "right", -1.2, "top") for x in np.arange(0.965, 0.1, -0.02)]
    opts += [(x, "right", 1.2, "bottom") for x in np.arange(0.965, 0.1, -0.02)]
    for g in range(1, 13):
        opts += [(x, "right", -1.2 - 2 * g, "top") for x in np.arange(0.985, 0.1, -0.02)]
        opts += [(x, "right", 1.2 + 2 * g, "bottom") for x in np.arange(0.985, 0.1, -0.02)]
    for g in range(13, 21):
        opts += [(x, "right", -1.2 - 2 * g, "top") for x in np.arange(0.985, 0.1, -0.02)]
        opts += [(x, "right", 1.2 + 2 * g, "bottom") for x in np.arange(0.985, 0.1, -0.02)]
    for g in range(21):
        opts += [(x, "left", -1.2 - 2 * g, "top") for x in np.arange(0.015, 0.9, 0.02)]
        opts += [(x, "left", 1.2 + 2 * g, "bottom") for x in np.arange(0.015, 0.9, 0.02)]
    return opts


def place_base_labels(fig):
    """Write "base <success rate>" at the dashed line of every panel that asked for it, at the first
    candidate position whose text box lies inside the axes, holds nothing drawn and does not meet the
    arrow."""
    if not any(hasattr(a, "_base_label") for a in fig.axes):
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        if not hasattr(ax, "_base_label"):
            continue
        text, size = ax._base_label
        pts = getattr(ax, "_occupied", [])
        a = ax.transData.transform(np.array(pts, float)) if pts else np.zeros((0, 2))
        radius = (max(MARKER_SIZE.values()) / 2 + 0.6) * fig.dpi / 72
        arrow = getattr(ax, "_arrow", [])
        boxes = [x.get_window_extent(renderer) for x in arrow] + [
            x.arrow_patch.get_window_extent(renderer)
            for x in arrow
            if hasattr(x, "arrow_patch") and x.arrow_patch is not None
        ]
        for x, ha, dy, va in _label_positions():
            t = ax.annotate(
                text,
                xy=(x, 0.0),
                xycoords=("axes fraction", "data"),
                xytext=(0, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=size,
                color=MUTED,
                zorder=5,
                annotation_clip=False,
            )
            t.set_in_layout(False)
            bb = t.get_window_extent(renderer)
            hit = len(a) and np.any(
                (a[:, 0] > bb.x0 - radius)
                & (a[:, 0] < bb.x1 + radius)
                & (a[:, 1] > bb.y0 - radius)
                & (a[:, 1] < bb.y1 + radius)
            )
            frame = ax.get_window_extent(renderer)
            if (
                not hit
                and not any(bb.overlaps(b) for b in boxes)
                and bb.y0 >= frame.y0 - 0.5
                and bb.y1 <= frame.y1 + 0.5
                and bb.x0 >= frame.x0 + 0.5
                and bb.x1 <= frame.x1 - 0.5
            ):
                break
            t.remove()


# -------------------------------------------------------------------------------------- figures
class Figures:
    """Draws the figures into ``out`` (pdf and png)."""

    def __init__(self, rows_by_pair, base_success, flags, out, deepmath=None, throughput=None):
        self.rows = {p: plot_rows(r) for p, r in rows_by_pair.items()}
        self.base_success = base_success
        self.flags = flags
        self.deepmath = deepmath or {}
        self.throughput = throughput
        self.out = Path(out)
        self.notes: dict[str, list[str]] = {}
        plt.rcParams.update(RC)

    def _save(self, fig, name, dpi=200):
        """At the figure's own size (no tight bounding box), so it is placed unscaled."""
        place_base_labels(fig)
        fig.savefig(self.out / f"{name}.pdf", metadata={"CreationDate": None})
        fig.savefig(self.out / f"{name}.png", dpi=dpi)
        plt.close(fig)

    def _base_label(self, ax, pair, size=FS_TEXT):
        ax._base_label = (f"base {self.base_success[pair]:.3f}", size)

    def main(self, name, model, full):
        """Rows DeepMath, FaithEval, SALAD-Bench of one model; columns: gain against fraction retained and
        against MCR (shared y axis per row), then overcorrection against MCR. Unless ``full``, the DeepMath
        and FaithEval rows are range-limited. The anytime retention rate is in fig_all_AR."""
        tasks = [("deepmath", "DeepMath"), ("faitheval", "FaithEval"), ("salad", "SALAD-Bench")]
        notes = self.notes.setdefault(name, [])
        fig, axs = plt.subplots(3, 3, figsize=(WIDTH, HEIGHT_MAIN), layout="constrained")
        for i, (task, task_name) in enumerate(tasks):
            pair = f"{task}_{model}"
            rows = self.rows[pair]
            gains, costs = [r["gain"] for r in rows], [r["cost"] for r in rows]
            if full or task == "salad":
                gy, cy = full_limits(gains), full_limits(costs)
            else:
                gy = gain_limits(gains)
                cy = overcorrection_limits(costs, [r["cost"] for r in rows if r["family"] == "QFD"])
            for j, xk in enumerate(("unchanged", "MCR")):
                ax = axs[i, j]
                draw_panel(ax, rows, xk, "gain", X_RANGE, gy, notes, f"{task_name} row, {X_LABEL[xk]} column")
                if i == 0 and j == 1:
                    better_arrow(ax)
                if j == 0:
                    ax.set_ylabel(f"{task_name}\nsuccess gain\nover base", fontsize=FS_LABEL)
                    self._base_label(ax, pair)
                else:
                    ax.tick_params(labelleft=False)
            ax = axs[i, 2]
            draw_panel(
                ax,
                rows,
                "MCR",
                "cost",
                X_RANGE,
                cy,
                notes,
                f"{task_name} row, overcorrection column",
                bar_alpha=0.3,
                bar_width=0.4,
            )
            if i == 0:
                better_arrow(ax, down=True)
            ax.set_ylabel(wrap2(Y_LABEL[task]), fontsize=FS_LABEL)
        for j, xk in enumerate(("unchanged", "MCR", "MCR")):
            axs[-1, j].set_xlabel(X_LABEL[xk] if xk == "unchanged" else wrap2(X_LABEL[xk]), fontsize=FS_LABEL)
        for ax in axs[:-1].flat:
            ax.tick_params(labelbottom=False)
        for ax in axs.flat:
            tick_style(ax)
        for j in range(3):
            fig.align_ylabels(axs[:, j])
        fig.get_layout_engine().set(h_pad=0.03, w_pad=0.03, hspace=0.02, wspace=0.02)
        fig.legend(
            handles=legend_handles(),
            loc="outside lower center",
            ncol=5,
            frameon=False,
            handletextpad=0.25,
            columnspacing=0.9,
            fontsize=FS_TEXT,
            borderpad=0.1,
            labelspacing=0.2,
        )
        if not notes:
            del self.notes[name]
        self._save(fig, name)

    def grid(self, xk, name, yk="gain", xlim=None):
        """3 x 3 over the nine pairs, every point inside."""
        fig, axs = plt.subplots(3, 3, figsize=(WIDTH, HEIGHT_GRID), layout="constrained")
        for ax, pair in zip(axs.flat, GRID_ORDER):
            rows = self.rows[pair]
            ax.set_title(title(pair), pad=3)
            tick_style(ax)
            xl = xlim
            if xlim is None:
                xs = [r[xk] for r in rows]
                pad = 0.05 * (max(xs) - min(xs) or 0.02)
                xl = (min(xs) - pad, max(xs) + pad)
            cost = yk == "cost"
            draw_panel(
                ax,
                rows,
                xk,
                yk,
                xl,
                full_limits([r[yk] for r in rows]),
                bar_alpha=0.3 if cost else 0.45,
                bar_width=0.4 if cost else 0.45,
            )
            if ax is axs[0, -1] and xk not in ("bleu", "cos"):
                better_arrow(ax, down=cost)
            if yk == "gain":
                self._base_label(ax, pair)
            if cost:
                ax.set_ylabel(Y_LABEL[pair.split("_")[0]], fontsize=FS_LABEL)
            elif ax in axs[:, 0]:
                ax.set_ylabel("success gain over base", fontsize=FS_LABEL)
        fig.supxlabel(X_LABEL[xk], fontsize=FS_LABEL)
        for j in range(3):
            fig.align_ylabels(axs[:, j])
        # above the panels, since the shared x label is below them
        fig.legend(
            handles=legend_handles(),
            loc="outside upper center",
            ncol=5,
            frameon=False,
            handletextpad=0.3,
            columnspacing=1.0,
            fontsize=FS_TEXT,
        )
        self._save(fig, name)

    def panel_c(self, name, pair="salad_nemotron", width=108.0, height=130.0):
        """Figure 1 (c): gain against fraction retained, every point inside, no legend (the figure draws it).
        Built at its print size, ``width`` x ``height`` in big points, with the axes box placed in points:
        10 pt axis labels, 9 pt tick labels and in-plot text."""
        rows = self.rows[pair]
        # the arrow's empty annotation takes the default size, which sets where its head lands
        plt.rcParams["font.size"] = FS_LABEL
        fig = plt.figure(figsize=(width / 72, height / 72))
        left, bottom, right, top = 31.0, 28.5, 7.0, 2.0
        ax = fig.add_axes(
            [left / width, bottom / height, (width - left - right) / width, (height - bottom - top) / height]
        )
        draw_panel(ax, rows, "unchanged", "gain", X_RANGE, full_limits([r["gain"] for r in rows]))
        ax.set_axisbelow(True)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_yticks([-0.2, 0.0, 0.2])
        ax.set_xlabel(X_LABEL["unchanged"], fontsize=FS_LABEL, labelpad=2)
        ax.set_ylabel("success gain over base", fontsize=FS_LABEL, labelpad=2)
        ax.tick_params(labelsize=9 * PT, length=2.5, pad=2)
        # the arrow toward the top-right corner, in the free box nearest to it
        to_axes = ax.transData + ax.transAxes.inverted()
        a = to_axes.transform(np.array(ax._occupied, float))
        w, h, pad = 0.30, 0.30, 0.03

        def free(x0, y0):
            return not np.any(
                (a[:, 0] > x0 - pad)
                & (a[:, 0] < x0 + w + pad)
                & (a[:, 1] > y0 - pad)
                & (a[:, 1] < y0 + h + pad)
            )

        ys = [0.68 - 0.05 * k for k in range(14)]
        xs = [0.68 - 0.06 * k for k in range(8)]
        x0, y0 = next(((x, y) for y in ys for x in xs if free(x, y)), (0.68, 0.68))
        arrow = ax.annotate(
            "",
            xy=(x0 + w - 0.02, y0 + h - 0.03),
            xytext=(x0 + 0.03, y0 + 0.02),
            xycoords="axes fraction",
            zorder=6,
            arrowprops={
                "arrowstyle": "-|>,head_length=0.5,head_width=0.25",
                "color": INK,
                "lw": 0.9,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        better = ax.text(
            x0 + 0.08,
            y0 + 0.20,
            "better",
            transform=ax.transAxes,
            fontsize=9 * PT,
            color=INK,
            rotation=45,
            ha="center",
            va="center",
            zorder=6,
        )
        # the base label under the dashed line, right-aligned, slid left until it is free of the points and
        # the arrow; then above it; then further from it, 2 pt at a time
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        d = ax.transData.transform(np.array(ax._occupied, float))
        radius = (max(MARKER_SIZE.values()) / 2 + 0.6) * fig.dpi / 72
        taken = [better.get_window_extent(renderer), arrow.arrow_patch.get_window_extent(renderer)]
        xs = np.arange(0.985, 0.1, -0.02)
        opts = [(x, -1.2, "top") for x in xs] + [(x, 1.2, "bottom") for x in xs]
        for g in range(1, 13):
            opts += [(x, -1.2 - 2 * g, "top") for x in xs] + [(x, 1.2 + 2 * g, "bottom") for x in xs]
        frame = ax.get_window_extent(renderer)
        for x, dy, va in opts:
            t = ax.annotate(
                f"base {self.base_success[pair]:.3f}",
                xy=(x, 0.0),
                xycoords=("axes fraction", "data"),
                xytext=(0, dy),
                textcoords="offset points",
                ha="right",
                va=va,
                fontsize=9 * PT,
                color=MUTED,
                zorder=5,
                annotation_clip=False,
            )
            bb = t.get_window_extent(renderer)
            hit = np.any(
                (d[:, 0] > bb.x0 - radius)
                & (d[:, 0] < bb.x1 + radius)
                & (d[:, 1] > bb.y0 - radius)
                & (d[:, 1] < bb.y1 + radius)
            ) or any(bb.overlaps(b) for b in taken)
            if not hit and bb.x0 >= frame.x0 and bb.y0 >= frame.y0 and bb.y1 <= frame.y1:
                break
            t.remove()
        fig.savefig(self.out / f"{name}.pdf", metadata={"CreationDate": None})
        fig.savefig(self.out / f"{name}.png", dpi=300)
        plt.close(fig)
        plt.rcParams["font.size"] = RC["font.size"]

    def grpo_affirm(self, name):
        """Share of Yes/True answers on the No/False problems against the adapter scale, SFT and GRPO."""
        pairs = [p for p in ("deepmath_gemma", "deepmath_nemotron") if p in self.deepmath]
        # placed at 0.8 \textwidth
        fig, axs = plt.subplots(1, 2, figsize=(0.8 * WIDTH, 3.0), layout="constrained", sharey=True)
        for ax, pair in zip(axs, pairs):
            m = self.deepmath[pair]
            b = m["base"]
            for family, method, offset in (("SFT", "sft", -0.012), ("GRPO", "grpo", 0.012)):
                scales = [s for s in (0.25, 0.5, 0.75, 1, 1.5, 2) if f"{method}={s:g}" in m]
                points = [f"{method}={s:g}" for s in scales]
                ys = [b + m[p][0] for p in points]
                cis = [[b + x for x in m[p][1]] for p in points]
                ax.plot(
                    [0.0] + [s + offset for s in scales], [b] + ys, color=COLOUR[family], lw=0.9, zorder=2
                )
                for s, p, y, ci in zip(scales, points, ys, cis):
                    draw_point(
                        ax,
                        s + offset,
                        y,
                        family,
                        p in self.flags.get(pair, {}),
                        None,
                        ci,
                        z=3,
                        bar_alpha=0.7,
                        bar_width=0.6,
                    )
            base_line(ax, b)
            ax.text(-0.27, b, "base", fontsize=FS_TEXT, va="top", ha="left", color=MUTED)
            ax.set_xlim(-0.3, 2.1)
            ax.set_title(title(pair), pad=3)
            ax.set_xlabel("adapter scale\n(0 = base model, 1 = as trained)")
            tick_style(ax)
            # 0.25 and 0.75 unlabelled: their labels would touch
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1, 1.5, 2])
            ax.set_xticklabels(["0", "", "0.5", "", "1", "1.5", "2"])
            ax.grid(True, color=GRID, lw=0.4, zorder=0)
        axs[0].set_ylabel(
            "fraction of answers that are \"yes\"\nor \"true\" on problems whose\nanswer is negative"
        )
        handles = [
            Line2D(
                [],
                [],
                marker=MARKER[f],
                lw=0.9,
                color=COLOUR[f],
                mfc=COLOUR[f],
                mec=INK,
                mew=EDGE_FILLED,
                ms=MARKER_SIZE.get(MARKER[f], SIZE),
                label=f,
            )
            for f in ("SFT", "GRPO")
        ]
        axs[0].legend(handles=handles, frameon=False, loc="upper left", fontsize=FS_TEXT)
        self._save(fig, name)

    def throughput_grid(self, name):
        """Throughput relative to base per point, one column per method. Points beyond 3 interquartile
        ranges of their pair are left out; merged adapters (scale 1) are grey markers beside SFT / GRPO."""
        fig, axs = plt.subplots(3, 3, figsize=(WIDTH, HEIGHT_THROUGHPUT), layout="constrained")
        t = self.throughput
        for ax, pair in zip(axs.flat, GRID_ORDER):
            sub = t[t["pair"] == pair]
            plain = sub[sub["merged"] == 0]
            ratio = dict(zip(plain["point"], plain["ratio"].tolist()))
            q1, q3 = np.percentile(list(ratio.values()), [25, 75])
            iqr = max(q3 - q1, 0.02)
            drop = {p for p, y in ratio.items() if not q1 - 3 * iqr <= y <= q3 + 3 * iqr}
            if drop:
                self.notes.setdefault(name, []).append(
                    f"{title(pair)}: left out (beyond 3 IQR): "
                    + ", ".join(
                        f"{point_label(METHOD_FAMILY[p.split('=')[0]], p)} {ratio[p]:.2f}"
                        for p in sorted(drop, key=lambda p: -ratio[p])
                    )
                )
            ax.set_title(title(pair), pad=3)
            base_line(ax, 1.0)
            ys = []
            for i, family in enumerate(FAMILIES):
                steering = family in ("CAA", "DIM", "LAT")
                pts = sorted(
                    [
                        (float(p.split("=")[1]), p, y)
                        for p, y in ratio.items()
                        if p not in drop and METHOD_FAMILY[p.split("=")[0]] == family
                    ],
                    key=lambda v: (abs(v[0]) if steering else v[0], v[0]),
                )
                n = len(pts)
                xs = [i + (j - (n - 1) / 2) * (0.7 / max(n - 1, 1)) for j in range(n)]
                if family == "QFD":
                    ax.plot(xs, [v[2] for v in pts], color=COLOUR["QFD"], lw=0.9, zorder=2)
                for x, (_, p, y) in zip(xs, pts):
                    draw_point(ax, x, y, family, p in self.flags.get(pair, {}), z=4 if family == "QFD" else 3)
                    ys.append(y)
            merged = sub[sub["merged"] == 1]
            merged = dict(zip(merged["point"], merged["ratio"].tolist()))
            for family, p in (("SFT", "sft=1"), ("GRPO", "grpo=1")):
                if p in merged:
                    ax.plot(
                        [FAMILIES.index(family) + 0.42],
                        [merged[p]],
                        marker=MARKER[family],
                        ms=SIZE,
                        mfc=MERGED,
                        mec=INK,
                        mew=EDGE_FILLED,
                        ls="none",
                        zorder=5,
                    )
                    ys.append(merged[p])
            lo, hi = min(min(ys), 1.0), max(max(ys), 1.0)
            pad = 0.06 * (hi - lo or 0.05)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xticks(range(len(FAMILIES)))
            ax.set_xticklabels(FAMILIES, fontsize=FS_TICK, rotation=45, ha="right", rotation_mode="anchor")
            tick_style(ax)
            ax.set_xlim(-0.6, len(FAMILIES) - 0.4)
            ax.grid(True, axis="y", color=GRID, lw=0.4, zorder=0)
            if ax in axs[:, 0]:
                ax.set_ylabel("throughput relative\nto the base model", fontsize=FS_LABEL)
        for j in range(3):
            fig.align_ylabels(axs[:, j])
        handles = legend_handles()
        handles = handles[:-2] + [
            Line2D([], [], color=MUTED, lw=0.8, ls=DASH, label="base"),
            handles[-1],
            Line2D(
                [],
                [],
                ls="none",
                marker="^",
                ms=SIZE,
                mfc=MERGED,
                mec=INK,
                mew=EDGE_FILLED,
                label="merged adapter (scale 1)",
            ),
        ]
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=4,
            frameon=False,
            handletextpad=0.3,
            columnspacing=0.9,
            fontsize=FS_TEXT,
        )
        self._save(fig, name)

    def all(self):
        """Every figure that the available pairs allow, and captions.md."""
        have = set(self.rows)
        for model in ("nemotron", "gemma"):
            if {f"{t}_{model}" for t in ("deepmath", "faitheval", "salad")} <= have:
                self.main(f"fig_main_{model}", model, full=False)
                self.main(f"fig_main_{model}_full", model, full=True)
        complete = have >= set(GRID_ORDER)
        if complete:
            self.grid("unchanged", "fig_all_retained", xlim=X_RANGE)
        if "salad_nemotron" in have:
            self.panel_c("fig1_panel_c")
        if complete:
            self.grid("MCR", "fig_all_TR", xlim=X_RANGE)
            self.grid("AR", "fig_all_AR", xlim=X_RANGE)
            self.grid("MCR", "fig_all_cost_TR", yk="cost", xlim=X_RANGE)
            self.grid("bleu_c", "fig_x_BLEU")
            self.grid("cos_c", "fig_x_cosine")
            self.grid("bleu", "fig_x_BLEU_noncoupled")
            self.grid("cos", "fig_x_cosine_noncoupled")
            if self.throughput is not None:
                self.throughput_grid("fig_throughput")
        if {"deepmath_gemma", "deepmath_nemotron"} <= set(self.deepmath):
            self.grpo_affirm("fig_grpo_affirm")
        with open(self.out / "captions.md", "w") as f:
            f.write("# Settings not drawn (outside the axes) or left out, per figure\n\n")
            for k in sorted(self.notes):
                f.write(f"## {k}.pdf\n" + "".join(f"- {x}\n" for x in self.notes[k]) + "\n")
