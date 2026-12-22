"""Figure 3. Printed units are mm. The plot reads only aggregate estimates."""

from .chart_elements import fit_axis
from src.config import OUTPUT_DIR as OUT, BOOTSTRAP_REPS
from .chart_elements import CS as COHORTS
from .chart_elements import Page, STYLE, INK, SUB, EDGE, BLUE, RED, whisk, ref, pretty, marker
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

STEM = "nonhomog_ODE_and_holdout_calibration"
TEAL = "#009E73"
VIOLET = "#CC79A7"
BAND = "#F0F5F8"
MODELS = ("integral", "ctmc", "ode")
TONE = (SUB, RED, BLUE)
MARKERS = ("o", "s", "D")


def _axis(page, x, y, w, h, xlim, ticks):
    ax = page.axes(x, y, w, h)
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.set_ylim(h, 0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.patch.set_visible(False)
    return ax


def _shape(p, z):
    p.title(3.6, 5, "A", "Functional feedback by transition model")
    p.key(82, 5, "One-way integral", SUB, "o")
    p.key(111, 5, "Homogeneous CTMC", RED, "s")
    p.key(149, 5, "Time-varying ODE", BLUE, "D")
    p.text(4, 17, "Cohort", 7.1, SUB, bold=True)
    p.line(102.6, 9, 102.6, 80)
    y0 = 20.5
    step = 11.1
    for i, c in enumerate(COHORTS):
        if not i % 2:
            p.rect(3.6, y0 + i * step, 182.8, step, BAND)
        p.text(4.4, y0 + (i + 0.5) * step, c.upper(), 7.25, bold=True)
    for j, (g, title) in enumerate(
        [("overall", "All eligible observations"), ("S0_clean", "S0 clean reference")]
    ):
        x = 23.3 + 81.9 * j
        p.text(x + 38.5, 11.5, title, 7.7, INK, "center", True)
        p.line(x, 14, x + 78, 14)
        p.text(x + 23, 17, r"$\Delta_f$ and 95% CI", 7.05, SUB, "center", True)
        p.text(x + 53.4, 17, "Estimate", 7.0, SUB, "center", True)
        p.text(x + 71, 17, r"$\Delta_f>4$ (%)", 7.05, SUB, "center", True)
        a = _axis(p, x, y0, 46.5, step * 5, (0.80, 6.27), range(1, 7))
        ref(a, 4)
        for i, c in enumerate(COHORTS):
            for b, k in enumerate(MODELS):
                s = z[c][k]["models"][g]["delta_f"]
                assert 0 <= s["above4"] <= 1
                fit_axis(a, s["ci95"])
                y = (i + 0.5) * step + (b - 1) * 3.25
                whisk(a, s, y, TONE[b], MARKERS[b], 3.95)
                p.text(x + 53.4, y0 + y, pretty(s["estimate"], 2), 6.9, TONE[b], "center", b == 2)
                p.text(x + 71, y0 + y, f"{100 * s['above4']:.1f}", 6.9, TONE[b], "center", b == 2)
    p.foot(
        83,
        r"Dashes mark $\Delta_f=4$. Percentages show household bootstrap fits above 4. This condition alone cannot establish a tipping point.",
    )
    p.line(3.6, 87, 186.4, 87)


def _validation(p, z):
    p.title(3.6, 92, "B", "Calibration in the 20% household holdout")
    p.key(94, 92, "Observed", INK, "o", True)
    p.key(116, 92, "ODE", BLUE, "D")
    p.key(134, 92, "ODE with overdispersion", TEAL, "^")
    p.text(4, 99, "Cohort", 7.1, SUB, bold=True)
    p.text(23.1, 99, "Years", 7.1, SUB, "center", True)
    y0 = 103.0
    step = 13.1
    for i, c in enumerate(COHORTS):
        if i % 2 == 0:
            p.rect(3.6, y0 + i * step, 182.8, step, BAND)
        p.text(4.4, y0 + (i + 0.5) * step, c.upper(), 7.2, bold=True)
        for k, h in enumerate([2, 4, 6]):
            p.text(23.1, y0 + (i + 0.5) * step + (k - 1) * 4.15, str(h), 7.0, SUB, "center")
    spec = [
        ("mean", r"Mean $f$", (0.072, 0.205), [0.08, 0.13, 0.18]),
        ("zero", r"$P(f=0)$", (0.088, 0.603), [0.1, 0.3, 0.5]),
        ("tail", r"$P(f\geq0.20)$", (0.151, 0.449), [0.2, 0.3, 0.4]),
        ("p01", "Onset (0 to 1)", (0.03, 0.155), [0.04, 0.09, 0.14]),
        ("p10", "Repair (1 to 0)", (0.22, 0.803), [0.3, 0.5, 0.7]),
    ]
    for j, (key, title, xlim, ticks) in enumerate(spec):
        x = 29.0 + 32 * j
        p.text(x + 13.5, 99, title, 7.3, INK, "center", True)
        a = _axis(p, x, y0, 27.6, step * 5, xlim, ticks)
        for i, c in enumerate(COHORTS):
            cal = z[c]["validation"]["calibration"]
            for k, h in enumerate(["2", "4", "6"]):
                y = (i + 0.5) * step + (k - 1) * 4.15
                q = cal["ode"][h][key]
                observed = q["observed"]
                raw = q["predicted"]
                neff = cal["ode_neff"][h][key]["predicted"]
                fit_axis(a, [observed, raw, neff])
                corr = key in ["zero", "tail"]
                # Offset vertically to keep overlapping predictions readable.
                w = 0.94 if corr else 0.65
                points = [observed, raw, neff] if corr else [observed, raw]
                a.plot([min(points), max(points)], [y, y], lw=0.85, c=EDGE, zorder=1)
                marker(a, observed, y - w, INK, "o", 3.05, True)
                marker(a, raw, y if corr else y + w, BLUE, "D", 3.2)
                if corr:
                    marker(a, neff, y + w, TEAL, "^", 3.9)
    p.foot(
        175,
        "Years denote target windows. Markers show age-specific rates averaged with participant weights. Onset and repair refer to matched items.",
    )
    p.foot(
        179,
        "The variance correction changes the probabilities of zero deficits and high frailty, with no change to mean frailty or item transition rates.",
    )
    p.line(3.6, 183, 186.4, 183)


def _neff(p, z):
    p.title(3.6, 188, "C", "Calibration error for the probability of high frailty")
    p.key(118, 188, "ODE", BLUE, "D")
    p.key(136, 188, "ODE with overdispersion", TEAL, "^")
    p.text(4, 195, "Cohort", 7.1, SUB, bold=True)
    p.text(47, 195, "RMSE (percentage points)", 7.2, INK, "center", True)
    p.text(92.5, 195, "Before / after", 7.2, INK, "center", True)
    p.text(129, 195, "Change in RMSE", 7.2, INK, "center", True)
    p.text(168, 195, "Change [95% CI]", 7.2, INK, "center", True)
    y0 = 199.0
    step = 6.75
    a = _axis(p, 23, y0, 49, step * 5, (0, 5.12), [0, 1, 2, 3, 4, 5])
    b = _axis(p, 109, y0, 40, step * 5, (-3.16, 0.14), [-3, -2, -1, 0])
    ref(b, 0)
    for i, c in enumerate(COHORTS):
        y = (i + 0.5) * step
        if i % 2 == 0:
            p.rect(3.6, y0 + i * step, 182.8, step, BAND)
        p.text(4.4, y0 + y, c.upper(), 7.2, bold=True)
        cal = z[c]["validation"]["calibration"]
        x1, x2 = [100 * cal[e]["all"]["tail"]["rmse"] for e in ["ode", "ode_neff"]]
        a.plot([x1, x2], [y, y], lw=1.25, c=EDGE, zorder=2)
        marker(a, x1, y, BLUE, "D", 4.7)
        marker(a, x2, y, TEAL, "^", 5.45)
        p.text(92.5, y0 + y, f"{x1:.2f} / {x2:.2f}", 7, INK, "center")
        t = z[c]["validation"]["neff_test"]["all"]["tail"]
        v = t["estimate"] * 100
        l, h = np.array(t["ci95"]) * 100
        fit_axis(a, [x1, x2])
        fit_axis(b, [l, h])
        whisk(b, dict(estimate=v, ci95=[l, h]), y, INK, "o", 4.2)
        p.text(168, y0 + y, f"{v:.2f} [{l:.2f}, {h:.2f}]".replace("-", "−"), 7, INK, "center")
    p.foot(
        240,
        r"High frailty is defined as $f\geq0.20$. RMSE uses age-by-window cells, weighted by participant count. Negative changes indicate smaller errors.",
    )
    p.foot(
        244,
        f"The beta-binomial correction uses training data only. Paired intervals use {BOOTSTRAP_REPS} household resamples of the holdout, conditional on the training fit.",
    )


def render(z):
    with mpl.rc_context(STYLE):
        p = Page(248)
        _shape(p, z["cohorts"])
        _validation(p, z["cohorts"])
        _neff(p, z["cohorts"])
        path = OUT / "figures_supp" / STEM
        path.parent.mkdir(exist_ok=True)
        fig = p.fig
        fig.savefig(
            path.with_suffix(".pdf"),
            dpi=300,
            metadata={
                "Title": "Transition models and held-out calibration",
                "CreationDate": None,
                "ModDate": None,
            },
        )
        fig.savefig(path.with_suffix(".png"), dpi=300, metadata={"Software": "Matplotlib"})
        plt.close(fig)
