"""Reusable millimetre primitives for mechanism and calibration panels."""

import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

CS = ("hrs", "elsa", "share", "charls", "mhas")
GROUPS = ("G0", "G1", "G2", "G3")
INK, SUB, EDGE, GRID = "#16293B", "#475F71", "#A1B4C0", "#DDE6EA"
BLUE, TEAL, GOLD, RED, VIOLET = "#0072B2", "#008A6A", "#CB8100", "#D55E00", "#A54D8F"
COL = dict(
    G0=BLUE,
    G1=GOLD,
    G2=TEAL,
    G3=VIOLET,
    PP_only=RED,
    PC_only=BLUE,
    overall=INK,
    edu1=RED,
    edu2=TEAL,
    edu3=BLUE,
)
MARK = dict(
    G0="o",
    G1="s",
    G2="^",
    G3="D",
    PP_only="^",
    PC_only="o",
    overall="D",
    edu1="s",
    edu2="^",
    edu3="o",
)
LABEL = dict(
    G0="G0",
    G1="G1",
    G2="G2",
    G3="G3",
    PP_only="PP",
    PC_only="PC",
    overall="All",
    edu1="Low",
    edu2="Middle",
    edu3="High",
)
DF = r"$\Delta_f$"
DD = r"$\Delta\Delta_f$"
T2 = r"$t^*(0.20)$"
WIDTH = 190.0
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.1,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.labelsize": 7.3,
    "axes.labelpad": 3.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": EDGE,
    "axes.linewidth": 0.55,
    "axes.axisbelow": True,
    "axes.unicode_minus": True,
    "xtick.color": SUB,
    "ytick.color": SUB,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.pad": 1.8,
    "ytick.major.pad": 1.8,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "grid.color": GRID,
    "grid.linewidth": 0.45,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.formatter.useoffset": False,
    "lines.solid_capstyle": "round",
}


def get(o, *keys, default=None):
    for key in keys:
        if not isinstance(o, dict) or key not in o:
            return default
        o = o[key]
    return o


def number(x):
    try:
        y = float(x)
    except (TypeError, ValueError):
        return np.nan
    return y if np.isfinite(y) else np.nan


def val(x):
    return number(x.get("estimate") if isinstance(x, dict) else x)


def ci(x):
    a = get(x, "ci95")
    return tuple(map(number, a)) if a is not None and len(a) == 2 else (np.nan, np.nan)


def pretty(x, p=2, signed=False):
    v = val(x)
    if not np.isfinite(v):
        return "—"
    if abs(v) < 0.5 * 10 ** (-p):
        v = 0
    return (f"{v:+.{p}f}" if signed else f"{v:.{p}f}").replace("-", "−")


def estimate_ci(o, p=2):
    lo, hi = ci(o)

    def fmt(v):
        return pretty(v, 4 if p == 2 and 0 < abs(val(v)) < 0.005 else p)

    return fmt(o) + (f" [{fmt(lo)}, {fmt(hi)}]" if np.isfinite(lo + hi) else "")


def model(z, c, g, m, block="main"):
    if c == "meta":
        return get(z, "means", block, g, m, "REML")
    return get(z, "cohorts", c, "models", block, g, m)


def contrast(z, c, g, m="delta_f", block="main", method="REML"):
    if c == "meta":
        return get(z, "meta", block, g, m, method)
    return get(z, "cohorts", c, "contrasts", block, g, m)


def cohort(c):
    return "REML" if c == "meta" else c.upper()


def bounds(stats, include=(), margin=0.07, default=(-1, 1)):
    vals = [val(x) for x in stats] + [y for x in stats for y in ci(x)] + list(include)
    vals = [s for s in vals if np.isfinite(s)]
    if len(vals) < 2 or np.ptp(vals) == 0:
        return default
    return min(vals) - np.ptp(vals) * margin, max(vals) + np.ptp(vals) * margin


def marker(ax, x, y, color, style="o", size=4.3, open_=False, z=5):
    ax.plot(
        x,
        y,
        ls="none",
        marker=style,
        ms=size,
        mew=0.8 if open_ else 0.46,
        mec=color if open_ else "white",
        mfc="white" if open_ else color,
        zorder=z,
    )


def whisk(ax, x, y, color, style="o", size=4.3, open_=False, horiz=True):
    a, b = ci(x)
    q = val(x)
    if not np.isfinite(q):
        return
    if np.isfinite(a + b):
        xx, yy = ([a, b], [y, y]) if horiz else ([y, y], [a, b])
        ax.plot(
            xx, yy, color=color, lw=0.8, marker="|" if horiz else "_", ms=2.6, mew=0.7, zorder=3
        )
    marker(ax, q if horiz else y, y if horiz else q, color, style, size, open_)


def ref(ax, v, vertical=True):
    (ax.axvline if vertical else ax.axhline)(v, c=SUB, lw=0.8, dashes=(3, 2.5), zorder=1)


def forest(ax, stats, n=4, include=(0,)):
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.set_xlim(*bounds(stats, include))
    ax.xaxis.set_major_locator(MaxNLocator(n, min_n_ticks=3))
    ax.grid(axis="x")
    if 0 in include:
        ref(ax, 0)


def caption(ax, s, x=0.5, y=1.04, size=7.3):
    ax.text(x, y, s, transform=ax.transAxes, ha="center", va="bottom", weight="bold", fontsize=size)


class Page:
    def __init__(self, h):
        self.h = h
        self.fig = plt.figure(figsize=(WIDTH / 25.4, h / 25.4))

    def axes(self, x, y, w, h):
        return self.fig.add_axes([x / WIDTH, 1 - (y + h) / self.h, w / WIDTH, h / self.h])

    def text(self, x, y, s, size=7.2, c=INK, ha="left", bold=False, **kw):
        return self.fig.text(
            x / WIDTH,
            1 - y / self.h,
            s,
            va="center",
            ha=ha,
            fontsize=size,
            color=c,
            fontweight="bold" if bold else "normal",
            **kw,
        )

    def line(self, x, y, u, v, color=GRID, lw=0.55):
        self.fig.add_artist(
            Line2D(
                [x / WIDTH, u / WIDTH],
                [1 - y / self.h, 1 - v / self.h],
                lw=lw,
                c=color,
                transform=self.fig.transFigure,
            )
        )

    def rect(self, x, y, w, h, color):
        self.fig.add_artist(
            Rectangle(
                (x / WIDTH, 1 - (y + h) / self.h),
                w / WIDTH,
                h / self.h,
                fc=color,
                ec="none",
                transform=self.fig.transFigure,
                zorder=-1,
            )
        )

    def title(self, x, y, k, title):
        self.text(x, y, k, 10.5, INK, bold=True)
        self.text(x + 6, y, title, 8.9, INK, bold=True)

    def foot(self, y, s):
        self.text(3.7, y, s, 6.9, SUB)

    def key(self, x, y, t, c, style="o", open_=False):
        self.fig.add_artist(
            Line2D(
                [x / WIDTH],
                [1 - y / self.h],
                marker=style,
                ms=4.4,
                ls="none",
                mec=c,
                mfc="white" if open_ else c,
                mew=0.85 if open_ else 0.4,
                transform=self.fig.transFigure,
            )
        )
        self.text(x + 2.5, y, t, 7.1)

    def keys(self, x, y, gs, dx):
        for i, g in enumerate(gs):
            self.key(x + dx * i, y, LABEL[g], COL[g], MARK[g])


def fit_axis(ax, values):
    """Expand an axis if resampling puts an endpoint outside its default range."""
    left, right = ax.get_xlim()
    step = (right - left) * 0.04
    if min(values) <= left or max(values) >= right:
        ax.set_xlim(min(left, min(values) - step), max(right, max(values) + step))
