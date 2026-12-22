"""Aggregate-only dynamic panel figures, 190 mm at final size."""

from .chart_elements import fit_axis
from src.config import OUTPUT_DIR as OUT
from .chart_elements import CS as COHORTS
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

BLUE = "#0072B2"
GREEN = "#009E73"
ORANGE = "#D55E00"
VIOLET = "#CC79A7"
INK = "#172E45"
SOFT = "#415970"
FAINT = "#E3EBF1"
STRIPE = "#F2F6F9"
SNOW = "#FFFFFF"
ZERO = "#50647A"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.5,
    "text.color": INK,
    "xtick.color": SOFT,
    "ytick.color": INK,
    "axes.edgecolor": SOFT,
    "axes.labelcolor": INK,
    "axes.unicode_minus": True,
    "axes.linewidth": 0.45,
    "xtick.labelsize": 6.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
}
STATES = ["S0_clean", "S0_iso", "P1_cross", "G1", "PP_2+", "PC_2+", "G3_2+", "Dead"]
LABELS = ["S0 clean", "S0 isolated", "P1 cross", "G1", "PP 2+", "PC 2+", "G3 2+", "Death"]
CORE = [0, 3, 4, 5, 6]
HOR = ["55_70", "65_75"]
COLS = [(BLUE, "o"), (ORANGE, "s")]


def text(fig, x, y, s, size=7.5, heavy=False, align="left", color=INK):
    fig.text(
        x,
        1 - y,
        s,
        ha=align,
        va="center",
        fontsize=size,
        weight="bold" if heavy else "normal",
        color=color,
    )


def rule(fig, y):
    fig.add_artist(
        Line2D(
            [0.02, 0.98], [1 - y] * 2, transform=fig.transFigure, color="#CBD6DF", linewidth=0.65
        )
    )


def head(fig, y, letter, title):
    text(fig, 0.02, y, letter, 10.8, True)
    text(fig, 0.052, y, title, 9.0, True)


def key(fig, x, y, txt, color, shape="o", open_mark=False):
    if shape == "bar":
        fig.add_artist(
            Rectangle(
                (x - 0.006, 1 - y - 0.004),
                0.012,
                0.008,
                transform=fig.transFigure,
                color=color,
                lw=0,
            )
        )
    else:
        fig.add_artist(
            Line2D(
                [x],
                [1 - y],
                transform=fig.transFigure,
                marker=shape,
                ms=4.0,
                markeredgewidth=0.9,
                markerfacecolor=SNOW if open_mark else color,
                markeredgecolor=color,
                lw=0,
            )
        )
    text(fig, x + 0.012, y, txt, 7.0)


def band(fig, y, h, n):
    for j in range(n):
        if j % 2 == 0:
            fig.add_artist(
                Rectangle(
                    (0.018, 1 - y - (j + 1) * h / n),
                    0.964,
                    h / n,
                    transform=fig.transFigure,
                    facecolor=STRIPE,
                    edgecolor="none",
                    zorder=-5,
                )
            )


def axes(fig, x, y, w, h, n, lim, ticks):
    ax = fig.add_axes([x, 1 - y - h, w, h], facecolor="none")
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(*lim)
    ax.set_xticks(ticks)
    ax.tick_params(axis="x", length=2.4, width=0.45, pad=2.1)
    ax.set_yticks([])
    for s in ["top", "left", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, axis="x", color=FAINT, lw=0.5)
    if lim[0] < 0 < lim[1]:
        ax.axvline(0, color=ZERO, lw=0.65, ls=(0, (2, 2)))
    return ax


def trace(ax, y, s, col, marker="o", scale=1.0):
    x = scale * s["estimate"]
    a, b = sorted(v * scale for v in s["ci95"])
    assert a <= x <= b
    fit_axis(ax, [a, b])
    ax.plot([a, b], [y, y], color=col, lw=0.8, marker="|", ms=3.2, mew=0.8, zorder=3)
    ax.plot(x, y, marker=marker, ms=4.1, mfc=col, mec=SNOW, mew=0.45, ls="none", zorder=4)


def mark(fig, x, y, w):
    text(fig, x, y, w, 7.4, True, "center")


def row(fig, y, h, labels):
    band(fig, y, h, len(labels))
    for k, l in enumerate(labels):
        text(fig, 0.025, y + h * (k + 0.5) / len(labels), l, 7.1)


def fig5(z):
    fig = plt.figure(figsize=(190 / 25.4, 220 / 25.4))
    md = z["dynamic_meta"]["primary"]
    head(fig, 0.024, "A", "Four-year state occupancy in held-out households")
    key(fig, 0.71, 0.024, "Observed", ORANGE, "s", True)
    key(fig, 0.846, 0.024, "Predicted", BLUE, "o")
    y = 0.092
    h = 0.19
    row(fig, y, h, LABELS)
    text(fig, 0.025, 0.061, "State", 7.5, True)
    for i, c in enumerate(COHORTS):
        t = z["dynamic"][c]["holdout"]["4"]
        x = 0.142 + 0.17 * i
        w = 0.15
        mark(fig, x + w / 2, 0.053, c.upper())
        text(fig, x + w / 2, 0.073, f"TV {t['tv']:.3f}", 6.8, False, "center", SOFT)
        ax = axes(fig, x, y, w, h, 8, (-2, 48), [0, 20, 40])
        for j, g in enumerate(STATES):
            a = t["observed"][g]
            b = t["predicted"][g] * 100
            if isinstance(a, str):
                continue
            ax.plot([a * 100, b], [j - 0.11, j + 0.11], lw=0.65, c=SOFT, zorder=2)
            ax.plot(a * 100, j - 0.11, marker="s", mec=ORANGE, mfc=SNOW, mew=0.9, ms=3.5, zorder=3)
            ax.plot(b, j + 0.11, marker="o", mfc=BLUE, mec=SNOW, mew=0.3, ms=3.9, zorder=4)
    text(fig, 0.55, 0.317, "Proportion in each state (%)", 7.3, False, "center")
    text(
        fig,
        0.023,
        0.34,
        "TV is total variation across the eight states. The nominal four-year window spans 3 to <5 years. Death is absorbing.",
        6.8,
        color=SOFT,
    )
    rule(fig, 0.358)
    head(fig, 0.38, "B", "Restricted years alive by starting state")
    key(fig, 0.568, 0.38, "Below 0.20", BLUE, "bar")
    key(fig, 0.716, 0.38, "At or above 0.20", "#BBE1D5", "bar")
    y = 0.43
    h = 0.145
    text(fig, 0.025, 0.409, "Initial state", 7.4, True)
    for j, idx in enumerate(CORE):
        text(fig, 0.025, y + h * (j + 0.5) / 5, LABELS[idx], 7.2)
    for i, age in enumerate(HOR):
        x = 0.14 + 0.429 * i
        w = 0.366
        mx = [15, 10][i]
        mark(fig, x + w / 2, 0.409, ["Ages 55–70", "Ages 65–75"][i])
        ax = axes(fig, x, y, w, h, 5, (0, mx), np.arange(0, mx + 1, [3, 2][i]))
        for j, index in enumerate(CORE):
            t = md["years"][age][STATES[index]]
            a = t["Below"]["estimate"]
            b = t["Above"]["estimate"]
            assert abs(a + b - t["LE"]["estimate"]) < 1.0e-10
            ax.barh(j, a, height=0.7, color=BLUE)
            ax.barh(j, b, height=0.7, color="#BBE1D5", left=a)
            for xx, val, cl in [(a / 2, a, SNOW), (a + b / 2, b, INK)]:
                ax.text(xx, j, f"{val:.2f}", color=cl, fontsize=7.0, va="center", ha="center")
    text(fig, 0.54, 0.61, "Projected years alive", 7.4, False, "center")
    text(
        fig,
        0.024,
        0.633,
        "Both segments use the same REML weights. Their sum equals total years alive before rounding. The threshold refers to functional burden.",
        6.7,
        color=SOFT,
    )
    rule(fig, 0.651)
    head(fig, 0.674, "C", "Differences in years alive below the functional threshold")
    key(fig, 0.748, 0.674, "Ages 55–70", BLUE)
    key(fig, 0.874, 0.674, "Ages 65–75", GREEN, "s")
    y = 0.725
    h = 0.178
    contrasts = [(3, 0), (4, 0), (5, 0), (6, 0), (4, 3), (5, 3), (6, 3), (4, 5)]
    row(fig, y, h, [LABELS[i] + " − " + LABELS[j] for i, j in contrasts])
    text(fig, 0.025, 0.702, "Initial state contrast", 7.4, True)
    for ix, age in enumerate(HOR):
        x = 0.228 + 0.383 * ix
        w = 0.192
        mark(fig, x + w / 2, 0.702, ["Ages 55–70", "Ages 65–75"][ix])
        mark(fig, x + w + 0.099, 0.702, "Years [95% CI]")
        ax = axes(fig, x, y, w, h, 8, (-3.7, 0.4), [-3, -2, -1, 0])
        for j, (u, v) in enumerate(contrasts):
            t = md["year_diff"][age][STATES[u] + "_" + STATES[v]]["Below"]
            trace(ax, j, t, [BLUE, GREEN][ix], ["o", "s"][ix])
            a, b = t["ci95"]
            right = f"{b:.3f}" if abs(b) < 0.005 else f"{b:.2f}"
            txt = f"{t['estimate']:.2f} [{a:.2f}, {right}]".replace("-", "−")
            text(fig, x + w + 0.099, y + h * (j + 0.5) / 8, txt, 6.95, False, "center")
    text(
        fig,
        0.023,
        0.946,
        "Contrasts use paired household resamples before pooling. Intervals show modified Hartung–Knapp inference across five cohorts.",
        6.8,
        color=SOFT,
    )
    text(
        fig,
        0.023,
        0.966,
        "PP, PC and G3 require at least two physical diseases plus psychological symptoms, low cognition or both. G1 has neither additional domain.",
        6.8,
        color=SOFT,
    )
    text(
        fig,
        0.023,
        0.986,
        "These are model-based projections. Short-term calibration does not establish accuracy over 10 or 15 years.",
        6.8,
        color=SOFT,
    )
    return fig


def supp1(z):
    fig = plt.figure(figsize=(190 / 25.4, 190 / 25.4))
    data = z["dynamic_meta"]["primary"]["lever"]
    for k, (label, title, left, right, lim, ticks, unit) in enumerate(
        [
            (
                "A",
                "Change in years below the functional threshold",
                "D × 0.80",
                "R × 1.25",
                (-0.05, 1.65),
                [0, 0.4, 0.8, 1.2, 1.6],
                "Additional years alive below 0.20",
            ),
            (
                "B",
                "Matched contrasts on the log-rate scale",
                "Factor 1.25",
                "Factor 1.20",
                (-78, 33),
                [-75, -50, -25, 0, 25],
                "Difference in days below 0.20, repair minus damage reduction",
            ),
            (
                "C",
                "Local sensitivity to a 1% perturbation",
                "−Elasticity of D",
                "Elasticity of R",
                (-0.02, 0.82),
                [0, 0.2, 0.4, 0.6, 0.8],
                "Elasticity of years below 0.20, oriented toward benefit",
            ),
        ]
    ):
        top = 0.03 + k * 0.286
        head(fig, top, label, title)
        colors = [BLUE, ORANGE] if k != 1 else [VIOLET, GREEN]
        key(fig, 0.661, top, left, colors[0], "o")
        key(fig, 0.844, top, right, colors[1], "s")
        y = top + 0.06
        h = 0.162
        text(fig, 0.025, top + 0.037, "Initial state", 7.4, True)
        row(fig, y, h, [LABELS[j] for j in CORE])
        for i, wname in enumerate(["55_65", "65_75", "75_85"]):
            x = 0.145 + i * 0.287
            w = 0.245
            mark(fig, x + w / 2, top + 0.037, "Ages " + wname.replace("_", "–"))
            ax = axes(fig, x, y, w, h, len(CORE), lim, ticks)
            for jj, g in enumerate(CORE):
                s = data[wname][STATES[g]]
                desc = [
                    [("D080", 1.0), ("R125", 1.0)],
                    [("net125", 365.25), ("net120", 365.25)],
                    [("elastic_D", -1.0), ("elastic_R", 1.0)],
                ][k]
                for n, (metric, scale) in enumerate(desc):
                    trace(ax, jj + [-0.145, 0.145][n], s[metric], colors[n], ["o", "s"][n], scale)
        text(fig, 0.548, top + 0.262, unit, 7.4, False, "center")
        if k == 2:
            rule(fig, top + 0.28)
    text(
        fig,
        0.022,
        0.902,
        "All projections start at age 55 and end at 85. Only the indicated ten-year window is perturbed. The mortality equation is unchanged.",
        6.85,
        color=SOFT,
    )
    text(
        fig,
        0.022,
        0.924,
        "For a factor a, the paired contrast compares R × a with D ÷ a. Both change log(D/R) by −log(a). A negative value favors reducing D.",
        6.85,
        color=SOFT,
    )
    text(
        fig,
        0.022,
        0.946,
        "Local elasticities use the change in log years divided by log(1.01) for R or −log(1.01) for D. Panel C reverses the sign for D.",
        6.85,
        color=SOFT,
    )
    text(
        fig,
        0.022,
        0.968,
        "Whiskers are modified Hartung–Knapp 95% intervals. These model sensitivities do not measure causal effects or cost effectiveness.",
        6.85,
        color=SOFT,
    )
    return fig


def render(z):
    with mpl.rc_context(STYLE):
        for directory, stem, draw in [
            ("figures_supp", "coupled_short_term_health_years", fig5),
            ("figures_supp", "symmetric_parameter_sensitivity", supp1),
        ]:
            fig = draw(z)
            path = OUT / directory / stem
            fig.savefig(path.with_suffix(".png"), dpi=300)
            fig.savefig(
                path.with_suffix(".pdf"),
                metadata={"Creator": "Health projections", "CreationDate": None, "ModDate": None},
            )
            plt.close(fig)
