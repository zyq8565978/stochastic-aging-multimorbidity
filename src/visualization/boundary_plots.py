"""Publication plates from the same pooled results and holdout rows used in tables."""

from src.config import OUTPUT_DIR as OUT
from .chart_elements import (
    CS,
    DF,
    EDGE,
    INK,
    MaxNLocator,
    Page,
    STYLE,
    SUB,
    bounds,
    ci,
    estimate_ci,
    marker,
    mpl,
    np,
    number,
    plt,
    pretty,
    ref,
    val,
    whisk,
)
from pathlib import Path

FIGS = ("tipping_mechanisms_summary", "conditional_tipping_boundary")
from matplotlib.colors import to_rgb

ROWS = (*CS, "pooled")
BASE = "#516577"
NEW = "#007DA0"
DEEP = "#005B74"
HOT = "#C45823"
VIO = "#845494"
STRONG = "#006C83"
TREND = "#B6E3EB"
UNCERTAIN = "#F2F0E8"
BELOW = "#EAD2C1"
BAND = "#F0F5F7"
POOL = "#DFEEF3"
LIGHT = "#F3F6F7"
RISK = "#ECAC7C"
S0 = "S0_clean"
PP = "PP_2+"
ALL = "overall"
MIX = ["heterogeneity_frailty_fixed", "heterogeneity_frailty_free", "nonlinear_feedback"]


class Results:
    def __init__(self, z):
        self.e = {(r["experiment"], r["cohort"], r["group"], r["metric"]): r for r in z["effects"]}
        self.v = {
            (r["experiment"], r["cohort"], r["group"], int(r["horizon"])): r
            for r in z["calibration"]
        }

    def point(self, e, c, g, key="delta_f"):
        row = self.e.get((e, c, g, key), {})
        return {
            **row,
            "estimate": number(row.get("estimate")),
            "ci95": [number(row.get("lower")), number(row.get("upper"))],
        }

    def test(self, e, c, g, h):
        return self.v.get((e, c, g, h), {})

    def passed(self, e, c, g):
        flags = [self.test(e, c, g, h).get("passed") for h in [2, 4, 6]]
        if any(x == False for x in flags):
            return False
        if all(x == True for x in flags):
            return True
        return None


def save(p, folder, i):
    path = folder / FIGS[i]
    p.fig.savefig(
        path.with_suffix(".pdf"),
        metadata={"Title": FIGS[i].replace("_", " "), "CreationDate": None, "ModDate": None},
    )
    p.fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(p.fig)


def head(p, x, y, s):
    p.text(x, y, s, 7.3, INK, "center", True)


def bands(p, x, w, top, dy):
    for i, c in enumerate(ROWS):
        if i % 2 == 0 or c == "pooled":
            p.rect(x, top + i * dy, w, dy, POOL if c == "pooled" else BAND)
        p.text(
            x + 0.8,
            top + (i + 0.5) * dy,
            "Pooled" if c == "pooled" else c.upper(),
            7,
            INK,
            bold=c == "pooled",
        )


def axis(p, x, y, w, h, limits, threshold, n=5):
    a = p.axes(x, y, w, h)
    a.set_ylim(h, 0)
    a.set_xlim(*limits)
    a.spines["left"].set_visible(False)
    a.patch.set_visible(False)
    a.set_yticks([])
    a.xaxis.set_major_locator(MaxNLocator(n, min_n_ticks=3, steps=[1, 2, 4, 5, 10]))
    values = a.get_xticks()
    gap = values[1] - values[0]
    if not np.any(np.isclose(values, threshold)):
        chosen = [
            v for v in values if limits[0] < v < limits[1] and abs(v - threshold) > 0.78 * gap
        ]
        a.set_xticks(sorted(chosen + [threshold]))
        a.set_xlim(*limits)
    a.grid(axis="x", color="#D1DDE2")
    ref(a, threshold)
    return a


def blocks(p, z):
    # Two states in every origin, in matched held-out visits.
    p.title(3.6, 5, "A", "Coupled count dynamics and six-year repair")
    p.key(109, 5, "Fixed-origin ODE", BASE, "o", True)
    p.key(150, 5, "Count process", NEW, "D")
    top = 21.5
    dy = 6.05
    h = dy * 6
    bands(p, 3.5, 183, top, dy)
    groups = [ALL, S0]
    estimates = [
        z.point(e, c, g) for e in ("base", "master_equation") for c in ROWS for g in groups
    ]
    delta_range = bounds(estimates, [4], 0.085)
    repair = [
        100 * number(z.test("master_equation", c, g, 6).get(k))
        for c in CS
        for g in groups
        for k in ["base_repair_error", "repair_error"]
    ]
    repair_range = bounds(repair, [0], 0.09)
    for j, g in enumerate(groups):
        x = 23 + 83 * j
        head(
            p,
            x + 38.4,
            11.6,
            "All eligible origins" if j == 0 else "S0  ·  0–1 conditions, both screens negative",
        )
        p.line(x, 14, x + 77, 14, EDGE)
        head(p, x + 18.4, 17.7, "Feedback  " + DF)
        head(p, x + 59, 17.7, "Repair error (pp)")
        df = axis(p, x, top, 36.8, h, delta_range, 4, 4)
        rr = axis(p, x + 41, top, 36, h, repair_range, 0, 4)
        for i, c in enumerate(ROWS):
            y = dy * (i + 0.5)
            for e, offset, col, shape in [
                ("base", -1.35, BASE, "o"),
                ("master_equation", 1.35, NEW, "D"),
            ]:
                stat = z.point(e, c, g)
                whisk(df, stat, y + offset, col, shape, 4.3, e == "base")
            if c == "pooled":
                p.text(x + 59, top + y, "Cohort scores only", 6.3, SUB, "center")
                continue
            rec = z.test("master_equation", c, g, 6)
            q, r = [number(rec.get(key)) * 100 for key in ("base_repair_error", "repair_error")]
            if not np.isfinite(q + r):
                rr.text(
                    0.5, 1 - y / h, "—", ha="center", va="center", transform=rr.transAxes, c=SUB
                )
                continue
            rr.plot([q, r], [y, y], color=EDGE, lw=1.2)
            marker(rr, q, y, BASE, "o", 4.5, True)
            marker(rr, r, y, NEW, "D", 4.5)
    p.foot(
        65.5,
        "Repair error is predicted minus observed recovery in percentage points (pp). Dashed lines mark Δf = 4 and zero error.",
    )
    items = [z.test("master_equation", c, ALL, h) for c in CS for h in (2, 4, 6)]
    if all(
        np.isfinite(number(r.get(k)))
        for r in items
        for k in ("loss", "count_loss", "base_loss", "base_count_loss")
    ):
        wins = lambda k: sum(r[k] < r["base_" + k] for r in items)
        p.foot(
            70,
            f"Overall, count log loss improved in {wins('count_loss')}/15 cohort–horizon comparisons and item log loss improved in {wins('loss')}/15.",
        )
    else:
        p.foot(
            70,
            "Recovery tracks the same item over time, conditional on survival. Net count change cannot identify individual item transitions.",
        )
    p.line(3.5, 74, 186.5, 74)


def middle(p, z):
    p.title(3.6, 79, "B", "Feedback by index across all origins")
    p.title(98.5, 79, "C", "Functional feedback by education and morbidity")
    p.key(6, 86, "Function", BASE, "o", True)
    p.key(32, 86, "Extended", NEW, "D")
    p.key(61, 86, "Full anchor", HOT, "s")
    p.text(4, 92, "Full anchor available in HRS and ELSA only.", 6.8, SUB)
    p.key(101, 86, "S0, middle/high", NEW, "D")
    p.key(145, 86, "S0, low", BASE, "o", True)
    p.key(101, 92, "G1, middle/high", HOT, "s")
    p.key(145, 92, "PP 2+, middle/high", VIO, "^")
    designs = [
        [
            ("base", ALL, BASE, "o"),
            ("index_extended", ALL, NEW, "D"),
            ("index_full", ALL, HOT, "s"),
        ],
        [
            ("heterogeneity_education_func", S0 + "_MH", NEW, "D"),
            ("heterogeneity_education_func", S0 + "_L", BASE, "o"),
            ("heterogeneity_education_func", "G1_MH", HOT, "s"),
            ("heterogeneity_education_func", PP + "_MH", VIO, "^"),
        ],
    ]
    top = 96
    dy = 9.1
    h = dy * 6
    for j, items in enumerate(designs):
        x = 3.5 + j * 95
        bands(p, x, 88, top, dy)
        data = [z.point(e, c, g) for c in ROWS for e, g, _, _ in items]
        extent = bounds(data, [4], 0.07)
        a = axis(p, x + 19, top, 68, h, extent, 4, 6)
        for i, c in enumerate(ROWS):
            for t, (e, g, col, sym) in enumerate(items):
                w = z.point(e, c, g)
                offset = (t - (len(items) - 1) / 2) * 2.16
                whisk(a, w, dy * (i + 0.5) + offset, col, sym, 4.0, sym == "o")
    p.foot(
        158,
        "Feedback Δf with 95% intervals. Dashed lines mark Δf = 4. Pooled estimates use REML with modified Hartung–Knapp intervals.",
    )
    p.line(3.5, 162, 186.5, 162)


def diff(z, e, c, g, j):
    fields = ["loss", "tail_rmse", "repair_error"]
    k = fields[j]
    seq = []
    for h in [6] if j == 2 else [2, 4, 6]:
        r = z.test(e, c, g, h)
        a, b = number(r.get(k)), number(r.get("base_" + k))
        seq.append((abs(a) - abs(b)) * (1000 if j == 0 else 100))
    return float(np.mean(seq))


def lower(p, z):
    p.title(3.6, 167.8, "D", "Changes in held-out prediction error")
    for x, col, t in [
        (127, "#A7DCE4", "Lower"),
        (149, "#F5BE9A", "Higher"),
        (171, LIGHT, "Near zero"),
    ]:
        p.rect(x, 166.25, 3.5, 3, col)
        p.text(x + 4.5, 167.8, t, 6.65, SUB)
    top = 184.6
    dy = 4.92
    w = 16.4
    groups = [(c, g) for g in [ALL, S0] for c in CS]
    for i, (c, g) in enumerate(groups):
        y = top + i * dy
        if i == 5:
            p.line(3.5, y - 0.1, 186.5, y - 0.1, EDGE, 0.8)
        if i in (0, 5):
            p.rect(3.5, y + 0.25, 10, dy * 5 - 0.5, BAND)
            p.text(8.5, y + dy * 2.5, "All" if g == ALL else "S0", 7.1, INK, "center", True)
        p.text(15, y + dy * 0.5, c.upper(), 6.75)
    for j, title in enumerate(
        ["Log loss × 1,000", "RMSE of P(f ≥ 0.20) (pp)", "Absolute repair error (pp)"]
    ):
        x = 34 + 51.6 * j
        head(p, x + w * 1.5, 174.8, title)
        p.line(x, 177.3, x + 3 * w, 177.3, EDGE)
        vals = np.array([[diff(z, e, c, g, j) for e in MIX] for c, g in groups])
        scale = max([abs(x) for x in vals.ravel() if np.isfinite(x)] + [1.0e-8])
        for k, desc in enumerate(["γ = 1", "Free γ", "Quadratic"]):
            u = x + w * k
            p.text(u + w / 2, 181.1, desc, 6.9, SUB, "center", True)
            for i, v in enumerate(vals[:, k]):
                y = top + i * dy
                if np.isfinite(v):
                    frac = np.sqrt(abs(v) / scale)
                    base = np.array(to_rgb("#F6F8F9"))
                    col = base + (np.array(to_rgb("#8CD0DB" if v < 0 else "#F4AD7D")) - base) * frac
                    t = pretty(v, 2, True)
                    if 0 < abs(v) < 0.005:
                        t = (
                            pretty(v, 3, True)
                            if abs(v) >= 0.0005
                            else ("−" if v < 0 else "+") + "<0.001"
                        )
                else:
                    col = LIGHT
                    t = "—"
                p.rect(u + 0.14, y + 0.14, w - 0.28, dy - 0.28, col)
                p.text(u + w / 2, y + dy / 2, t, 6.8, INK, "center")
    p.foot(
        238,
        "Entries subtract the fixed-origin ODE. The first two measures average 2, 4 and 6 years equally. Repair uses year 6 only.",
    )
    p.foot(
        242.5,
        "γ denotes random-effect coupling. Color intensity scales within each measure. No average overrides a worse individual score.",
    )
    p.foot(
        247,
        "G1 and PP 2+ have ≥2 physical conditions. Both screens are negative in G1. Only the depression screen is positive in PP 2+.",
    )


def fig1(z, folder):
    p = Page(251)
    blocks(p, z)
    middle(p, z)
    lower(p, z)
    save(p, folder, 0)


def tilecolor(r):
    v = val(r)
    a, b = ci(r)
    pr = number(r.get("above4"))
    if not np.isfinite(v):
        return "#FFFFFF"
    if a > 4 and pr >= 0.95:
        return STRONG
    if v > 4:
        return TREND
    if b < 4:
        return BELOW
    return UNCERTAIN


def passcount(z, e, g):
    if e == "base":
        return "Ref."
    selected = CS[:2] if e == "index_full" else CS
    vals = [z.passed(e, c, g) for c in selected]
    if all(y is None for y in vals):
        return "—"
    good = sum(y == True for y in vals)
    missing = sum(y is None for y in vals)
    return str(good) + "/" + str(len(vals)) + ("†" if missing else "")


def rowdefs():
    plain = [(ALL, "All"), (S0, "S0"), ("G1", "G1"), (PP, "PP 2+")]
    joint = [
        (g + "_" + u, l + "  ·  " + q)
        for u, q in [("MH", "middle/high"), ("L", "low")]
        for g, l in plain[1:]
    ]
    return [
        ("Function, all education levels", [("base", g, l) for g, l in plain]),
        ("Extended index, all education levels", [("index_extended", g, l) for g, l in plain]),
        ("Function, by education", [("heterogeneity_education_func", g, l) for g, l in joint]),
        ("Extended index, by education", [("heterogeneity_education_ext", g, l) for g, l in joint]),
        (
            "Alternative processes and anchor",
            [
                ("master_equation", ALL, "Count  ·  all"),
                ("master_equation", S0, "Count  ·  S0"),
                ("master_equation", "G1", "Count  ·  G1"),
                ("master_equation", PP, "Count  ·  PP 2+"),
                ("heterogeneity_frailty_fixed", ALL, "Fixed γ = 1  ·  all"),
                ("heterogeneity_frailty_fixed", S0, "Fixed γ = 1  ·  S0"),
                ("heterogeneity_frailty_free", ALL, "Estimated γ  ·  all"),
                ("heterogeneity_frailty_free", S0, "Estimated γ  ·  S0"),
                ("index_full", ALL, "Full anchor  ·  all"),
            ],
        ),
    ]


def boundary(p, z):
    p.title(3.6, 5, "A", "Conditions for feedback above four")
    for x, col, t in [
        (4, STRONG, "Strong support for Δf > 4"),
        (54, TREND, "Point estimate > 4 only"),
        (103, UNCERTAIN, "Δf ≤ 4, interval reaches 4"),
        (154, BELOW, "Upper limit < 4"),
    ]:
        p.rect(x, 10.1, 4.3, 3.3, col)
        p.text(x + 5.8, 11.8, t, 6.8, SUB)
    top = 22
    dy = 4.52
    w = 13.1
    hh = 5.15
    p.text(4, 18.4, "Model and group", 7.1, INK, bold=True)
    for j, c in enumerate(CS):
        p.text(39 + (j + 0.5) * w, 18.4, c.upper(), 6.8, INK, "center", True)
    head(p, 125, 18.4, "Pooled Δf")
    head(p, 158, 18.4, "Estimate [95% CI]")
    head(p, 181.2, 18.4, "Pass")
    stats = [z.point(e, "pooled", g) for _, spec in rowdefs() for e, g, _ in spec]
    low, high = bounds(stats, [4], 0.055)
    y = top
    for section, rows in rowdefs():
        p.rect(3.5, y, 183, hh - 0.2, BAND)
        p.text(4.3, y + hh / 2, section, 7.0, BASE, bold=True)
        y += hh
        ax = axis(p, 107.6, y, 34.8, dy * len(rows), (low, high), 4, 4)
        if section != rowdefs()[-1][0]:
            ax.tick_params(axis="x", bottom=False, labelbottom=False)
            ax.spines["bottom"].set_visible(False)
        for i, (e, g, t) in enumerate(rows):
            yy = y + dy * (i + 0.5)
            if i == 3 and len(rows) == 6:
                p.line(3.5, yy - dy / 2, 186.5, yy - dy / 2, EDGE, 0.7)
            p.text(4.3, yy, t, 6.9)
            for j, c in enumerate(CS):
                s = z.point(e, c, g)
                col = tilecolor(s)
                u = 39 + j * w
                p.rect(u + 0.15, yy - dy * 0.5 + 0.15, w - 0.3, dy - 0.3, col)
                p.text(
                    u + w / 2,
                    yy,
                    pretty(s),
                    6.9,
                    "white" if col == STRONG else INK,
                    "center",
                    col == STRONG,
                )
            m = z.point(e, "pooled", g)
            color = DEEP if ci(m)[0] > 4 else BASE
            whisk(ax, m, dy * (i + 0.5), color, "D", 3.8)
            p.text(158.4, yy, estimate_ci(m, 2), 6.55, color, "center", ci(m)[0] > 4)
            p.text(181.2, yy, passcount(z, e, g), 6.85, SUB, "center")
        y += dy * len(rows)
    p.foot(
        186,
        "Strong support requires a lower 95% limit above 4 and ≥95% of household refits above 4. Shading uses unrounded estimates.",
    )
    p.foot(
        190.5,
        "Pass shows the share of cohorts meeting all criteria across all horizons. † Incomplete evidence. Ref. indicates the baseline model.",
    )
    p.foot(
        195,
        "S0 has 0–1 physical conditions and both screens negative. G1 and PP 2+ have ≥2 conditions and differ in depressive symptoms.",
    )
    p.line(3.5, 199, 186.5, 199)


def nonlinear(p, z):
    p.title(3.6, 204, "B", "Local instability under quadratic feedback")
    p.text(
        186,
        204,
        r"$M(f) = \Delta_{\mathrm{eff}}(f)\, f \,(1-f),\quad 0.05 \leq f \leq 0.50$",
        7.2,
        SUB,
        "right",
    )
    top = 214.7
    dy = 4.95
    bounds_m = bounds(
        [z.point("nonlinear_feedback", c, g, "Mmax") for c in ROWS for g in [ALL, S0]], [1], 0.07
    )
    for j, g in enumerate([ALL, S0]):
        x = 3.5 + j * 94
        bands(p, x, 89, top, dy)
        p.text(x + 1, 211, "All" if j == 0 else "S0", 7.1, INK, bold=True)
        head(p, x + 35, 211, "Maximum M")
        p.text(x + 64, 211, "Estimate [95% CI]", 6.7, INK, "center", True)
        p.text(x + 84, 211, ">1 (%)", 6.7, INK, "center", True)
        a = axis(p, x + 18.9, top, 31, dy * 6, bounds_m, 1, 4)
        for i, c in enumerate(ROWS):
            row = z.point("nonlinear_feedback", c, g, "Mmax")
            col = HOT if val(row) > 1 else BASE
            whisk(a, row, dy * (i + 0.5), col, "D" if i == 5 else "o", 4.0)
            yy = top + (i + 0.5) * dy
            p.text(x + 64, yy, estimate_ci(row), 6.55, col, "center", c == "pooled")
            v = number(row.get("above1"))
            p.text(x + 84, yy, pretty(100 * v, 0) if i < 5 else "—", 6.75, col, "center")
    p.foot(
        251.3,
        "A crossing alone does not locate a fold at an observed age. Cohorts passing all holdout criteria for the quadratic model, all "
        + passcount(z, "nonlinear_feedback", ALL)
        + ", S0 "
        + passcount(z, "nonlinear_feedback", S0)
        + ".",
    )
    p.foot(
        255.8,
        "The last column reports the percentage of household refits with maximum M above 1. Pooled estimates use modified Hartung–Knapp.",
    )


def fig2(z, folder):
    p = Page(260)
    boundary(p, z)
    nonlinear(p, z)
    save(p, folder, 1)


def render(z, folder=None):
    folder = Path(folder or OUT / "figures_supp")
    folder.mkdir(parents=True, exist_ok=True)
    z = Results(z)
    with mpl.rc_context(STYLE):
        fig1(z, folder)
        fig2(z, folder)
