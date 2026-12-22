"""Supplementary Fig. S2. Pairwise screening agreement and threshold sensitivity."""

from .chart_elements import fit_axis
from src.config import OUTPUT_DIR as OUT
from .chart_elements import Page, STYLE, INK, SUB, BLUE, RED, whisk, ref, pretty
import matplotlib as mpl
import matplotlib.pyplot as plt

STEM = "cognition_thresholds"
BAND = "#F0F5F8"
TEAL = "#009E73"
GROUPS = [
    ("edu1_edu23", "Low − mid/high education"),
    ("PP_2+_G1", "PP 2+ − G1"),
    ("PC_2+_G1", "PC 2+ − G1"),
    ("G3_2+_G1", "G3 2+ − G1"),
    ("PP_2+_PC_2+", "PP 2+ − PC 2+"),
]


def _interval(s, pct=False):
    multiplier, digits = (100, 1) if pct else (1, 3)
    point, lo, hi = [pretty(v * multiplier, digits) for v in [s["estimate"], *s["ci95"]]]
    return point + " [" + lo + ", " + hi + "]"


def _screening(p, a):
    p.title(3.6, 5, "A", "Agreement of low-cognition screens in CHARLS")
    p.text(186, 5, "Paired interval starts", 7.25, SUB, "right")
    p.text(4.1, 19, "Recall", 7.1, SUB, bold=True)
    p.text(4.1, 28.8, "Positive", 7.15)
    p.text(4.1, 41.7, "Negative", 7.15)
    p.line(96, 9, 96, 48)
    p.text(99, 12.4, "Measure", 7.1, INK, bold=True)
    p.text(99, 18.7, "Estimate [95% CI]", 6.8, SUB)
    rows = [("agreement", "Overall, %"), ("PPA", "PPA, %"), ("kappa", "Cohen’s κ")]
    p.line(99, 21.6, 186, 21.6)
    p.rect(99, 30, 87, 8.6, BAND)
    for i, (_, label) in enumerate(rows):
        p.text(99.6, 25.9 + i * 8.4, label, 7.1, INK, bold=i == 1)
    for j, (key, title, short) in enumerate(
        [
            ("total_cognition", "Total cognition", "Total cognition"),
            ("z_cog29", "Composite (z_cog29)", "Composite"),
        ]
    ):
        block = a[key]
        v = block["cells"]
        x = 20 + j * 38
        p.text(x + 17.5, 12.4, title, 7.35, INK, "center", True)
        p.line(x, 15, x + 35, 15)
        p.text(x + 8.6, 18.8, "Positive", 6.9, SUB, "center")
        p.text(x + 26.4, 18.8, "Negative", 6.9, SUB, "center")
        for i, metric in enumerate(["both_positive", "recall_only", "other_only", "both_negative"]):
            n = v[metric]
            diag = i in (0, 3)
            assert n == "<10" or n >= 10
            x0 = x + 17.85 * (i % 2)
            y0 = 22.5 + 12.9 * (i // 2)
            p.rect(x0, y0, 17.3, 12.35, BLUE if diag else "#E2EFF6")
            p.text(
                x0 + 8.65,
                y0 + 6.175,
                f"{n:,}" if isinstance(n, int) else n,
                8.0,
                "white" if diag else INK,
                "center",
                True,
            )
        u = 139.1 + 31.8 * j
        p.text(u, 12.4, short, 7.2, INK, "center", True)
        p.text(u, 18.7, "vs recall", 6.85, SUB, "center")
        for i, (metric, _) in enumerate(rows):
            p.text(
                u,
                25.9 + i * 8.4,
                _interval(block[metric], metric != "kappa"),
                6.95,
                BLUE if i == 1 else INK,
                "center",
                i == 1,
            )
    p.foot(
        52.3,
        "Rows indicate recall status and columns indicate status on the alternative screen. Dark cells show agreement. Positive denotes low cognition.",
    )
    p.foot(
        56.7,
        "Positive percent agreement (PPA) is twice the jointly positive count divided by the sum of positive counts. CIs use household resampling.",
    )
    p.line(3.6, 61, 186.4, 61)


def _contrast(p, z, adjusted):
    letter, title, top = (
        ("B", "Adjusted differences by cognitive threshold", 66)
        if adjusted
        else ("C", "Unadjusted differences from the time-varying ODE", 148)
    )
    p.title(3.6, top, letter, title)
    p.key(102.5, top, "Education-specific norms", BLUE, "o")
    p.key(146.8, top, "One norm per cohort", RED, "s", True)
    p.text(4.3, top + 8.6, "Contrast", 7.2, SUB, bold=True)
    pairs = GROUPS if adjusted else GROUPS[1:]
    modes = ("adjust_state", "adjust_state_unstrat") if adjusted else ("ode", "unstrat")
    y0 = top + 13.3
    step = 10.2
    h = step * len(pairs)
    for i, (tag, desc) in enumerate(pairs):
        if not i % 2:
            p.rect(3.6, y0 + i * step, 182.8, step, BAND)
        p.text(4.3, y0 + (i + 0.5) * step, desc, 7.0, INK, bold=tag in ["edu1_edu23", "PC_2+_G1"])
    specs = [
        ("delta_f", r"Feedback $\Delta_f$", (-2.12, 1.64), [-2, -1, 0, 1], 1),
        ("D70", r"Damage $D_{70}$", (-21, 65), [-20, 0, 20, 40, 60], 1000),
        ("R70", r"Repair $R_{70}$", (-69, 53), [-60, -30, 0, 30], 1000),
    ]
    specs += (
        [("v70", r"Net drift $v_{70}$", (-6, 37), [0, 10, 20, 30], 1000)]
        if adjusted
        else [("kappa70", r"Return rate $\kappa_{70}$", (-44, 99), [-40, 0, 40, 80], 1000)]
    )
    for col, (s, name, limits, ticks, scale) in enumerate(specs):
        x = 39.9 + 37.45 * col
        p.text(x + 16.0, top + 8.6, name, 7.3, INK, "center", True)
        a = p.axes(x, y0, 32.55, h)
        a.set_xlim(*limits)
        a.set_ylim(h, 0)
        a.set_xticks(ticks)
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        a.patch.set_visible(False)
        a.grid(axis="x")
        ref(a, 0)
        for i, (tag, desc) in enumerate(pairs):
            for j, method in enumerate(modes):
                r = z[method]["contrasts"][tag][s]
                assert r["k"] == 5
                stat = dict(estimate=r["estimate"] * scale, ci95=[scale * v for v in r["ci95"]])
                fit_axis(a, stat["ci95"])
                whisk(
                    a,
                    stat,
                    (i + 0.5) * step + (-1.8 if j == 0 else 1.8),
                    [BLUE, RED][j],
                    ["o", "s"][j],
                    4.25,
                    bool(j),
                )
    if adjusted:
        p.foot(
            137,
            "Panel B adjusts for education, sex, disease types and count. Predictions average individual rates over a common covariate distribution.",
        )
        p.line(3.6, 142, 186.4, 142)
    else:
        p.foot(
            209,
            "Both panels compare cognitive cutoffs based on ages 50–64. All groups have at least two physical conditions. G1 has no other positive screen.",
        )
        p.foot(
            213.6,
            "PP, PC and G3 denote additional depressive symptoms, low cognition and both, respectively. Each estimate is the first group minus the second.",
        )
        p.foot(
            218.2,
            r"Annual rates and net drift are multiplied by 1,000. Rates use age 70 and $f=0.20$, except for $\kappa$, evaluated at the lowest stable equilibrium.",
        )
        p.foot(
            222.8,
            "Whiskers in B and C show 95% intervals from five-cohort REML with modified Hartung–Knapp inference. The dashed vertical lines mark zero.",
        )


def render(z):
    with mpl.rc_context(STYLE):
        p = Page(227)
        _screening(p, z["cohorts"]["charls"]["audit"]["C_only"])
        for adjusted in (True, False):
            _contrast(p, z["meta"], adjusted)
        path = OUT / "figures_supp" / STEM
        path.parent.mkdir(exist_ok=True)
        p.fig.savefig(
            path.with_suffix(".pdf"),
            dpi=300,
            metadata={
                "Title": "Cognitive screening and threshold sensitivity",
                "CreationDate": None,
                "ModDate": None,
            },
        )
        p.fig.savefig(path.with_suffix(".png"), dpi=300, metadata={"Software": "Matplotlib"})
        plt.close(p.fig)
