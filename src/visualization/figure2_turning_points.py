"""Age-dependent ODE drift, turning points and standardized onset and recovery."""

import math
import numpy as np
import pandas as pd
from scipy import stats
from src.config import OUTPUT_DIR
from .plate_style import Plate, DATA, INK, RED, BLUE, GREEN, GOLD, PURPLE

STEM = "Figure2_Phenotype_Turning_Points"
SUM = "Random-effects summary"
CS = {
    "hrs": "HRS (United States)",
    "elsa": "ELSA (England)",
    "share": "SHARE (Europe)",
    "charls": "CHARLS (China)",
    "mhas": "MHAS (Mexico)",
}
PH = [
    ("S0_clean", "Multimorbidity-free", GREEN),
    ("G1", "Physical-only", BLUE),
    ("PC_2+", "Physical–cognitive", GOLD),
    ("PP_2+", "Physical–psychological", RED),
    ("G3_2+", "Triple-domain", PURPLE),
]
CONTRASTS = [
    ("PP_2+_G1", "Physical–psychological", "physical-only"),
    ("PC_2+_G1", "Physical–cognitive", "physical-only"),
    ("PP_2+_PC_2+", "Physical–psychological", "physical–cognitive"),
    ("G3_2+_G1", "Triple-domain", "physical-only"),
]
METRICS = [
    ("D70", "Difficulty onset difference", RED, "o"),
    ("R70", "Difficulty recovery difference", BLUE, "s"),
]
AG = np.linspace(50.0, 90.0, 81)
F = 0.20


DYN = OUTPUT_DIR
STD = OUTPUT_DIR / "tables" / "standardized_rates.csv"


def pool_curves(data):
    """Pointwise REML on the original variance grid with modified Hartung–Knapp scaling."""
    yi = np.stack([z[0] for z in data], 1)
    vi = np.stack([z[3] ** 2 for z in data], 1)
    df = yi.shape[1] - 1
    bank = np.r_[0.0, np.logspace(-12, 1, 300)]
    variances = vi[:, None, :] + bank[None, :, None]
    wt = 1 / variances
    sw = wt.sum(2)
    mu = (wt * yi[:, None, :]).sum(2) / sw
    q = (wt * (yi[:, None, :] - mu[:, :, None]) ** 2).sum(2)
    nll = 0.5 * (np.log(variances).sum(2) + np.log(sw) + q)
    rows = np.arange(len(yi))
    sel = nll.argmin(axis=1)
    center = mu[rows, sel]
    se = np.sqrt(np.maximum(1.0, q / df) / sw)[rows, sel]
    hw = stats.t.ppf(0.975, df) * se
    return (center, center - hw, center + hw, se), bank[sel]


def single(frame, **match):
    z = frame
    for k, v in match.items():
        z = z.loc[z[k] == v]
    assert len(z) == 1
    row = z.iloc[0]
    assert np.isfinite([row.estimate, row.lower, row.upper]).all() and row.lower <= row.upper
    return row


def angular_cross(m):
    pair = np.flatnonzero(m[1:] * m[:-1] <= 0)
    if not len(pair):
        return None
    assert len(pair) == 1
    j = pair[0]
    return AG[j] - m[j] * (AG[j + 1] - AG[j]) / (m[j + 1] - m[j])


def extract():
    DATA.mkdir(exist_ok=True, parents=True)
    raw = pd.read_csv(DYN / "tables" / "functional_dynamics.csv")
    raw = raw.loc[(raw.engine == "ode") & (raw.type == "models")]
    standardized = pd.read_csv(STD)
    standardized = standardized.loc[standardized.threshold == "state"]
    curves = {}
    ages = {}
    cols = {}
    meta = {}
    for code, name in CS.items():
        with np.load(DYN / "draws" / (code + "_ode.npz"), allow_pickle=False) as d:
            for key, label, color in PH:
                a = d[key]
                assert a.ndim == 2 and a.shape[1] == 9 and a.shape[0] >= 3 and np.isfinite(a).all()
                D = np.exp(a[:, [0]] + F * a[:, [1]] + a[:, [2]] * AG)
                R = np.exp(a[:, [3]] + F * a[:, [4]] + a[:, [5]] * AG)
                v = (1 - F) * D - F * R
                curves[name, label] = (
                    v[0],
                    *np.percentile(v[1:], [2.5, 97.5], axis=0),
                    v[1:].std(0, ddof=1),
                )
                annual = single(raw, cohort=code, comparison=key, metric="v70")
                assert np.allclose(
                    [arr[40] for arr in curves[name, label]],
                    [annual.estimate, annual.lower, annual.upper, annual.se],
                    rtol=0,
                    atol=1.0e-12,
                )
                t20 = single(raw, cohort=code, comparison=key, metric="t20")
                point = a[0]
                exact = (np.log(F / (1 - F)) - point[0] + point[3] - F * (point[1] - point[4])) / (
                    point[2] - point[5]
                )
                assert abs(t20.estimate - exact) < 1.0e-10
                ages[name, label] = [t20.estimate, t20.lower, t20.upper]
    for key, label, color in PH:
        cur, info = pool_curves([curves[name, label] for name in CS.values()])
        curves[SUM, label] = cur
        meta[label] = info
        t20 = single(raw, cohort="REML_mHK", comparison=key, metric="t20")
        ages[SUM, label] = [t20.estimate, t20.lower, t20.upper]
        assert t20.k == 5
    for k, one, two in CONTRASTS:
        for metric, lbl, _, _ in METRICS:
            for code, name in list(CS.items()) + [("pooled", SUM)]:
                r = single(standardized, cohort=code, contrast=k, metric=metric)
                if name == SUM:
                    assert r.k == 5 and np.isfinite(r.I2)
                cols[name, one, two, lbl] = [
                    r.estimate,
                    r.lower,
                    r.upper,
                    r.I2 if name == SUM else None,
                ]
    saved_a = []
    saved_b = []
    saved_c = []
    zeros = {}
    for code, name in list(CS.items()) + [("pooled", SUM)]:
        for key, label, color in PH:
            series = curves[name, label]
            m = series[0]
            cross = angular_cross(m)
            point, low, high = ages[name, label]
            if name != SUM:
                cross = point if 50 <= point <= 90 else None
            zeros[name, label] = cross
            for j, age in enumerate(AG):
                saved_a.append(
                    dict(
                        cohort=name,
                        phenotype=label,
                        age_years=age,
                        deficit_fraction=F,
                        annual_net_change=m[j],
                        lower_95=series[1][j],
                        upper_95=series[2][j],
                        standard_error=series[3][j],
                        zero_drift_age_on_display=cross,
                        interval_method="Modified Hartung–Knapp"
                        if name == SUM
                        else "Paired household bootstrap percentiles",
                        between_cohort_variance=meta[label][j] if name == SUM else None,
                    )
                )
            saved_b.append(
                dict(
                    cohort=name,
                    phenotype=label,
                    turning_age_years=point,
                    lower_95=low,
                    upper_95=high,
                    displayed_marker=(name == SUM or 50 <= point <= 90),
                    displayed_interval=name == SUM,
                )
            )
        for _, one, two in CONTRASTS:
            for _, lbl, _, _ in METRICS:
                e, lo, hi, i2 = cols[name, one, two, lbl]
                saved_c.append(
                    dict(
                        cohort=name,
                        contrast=one + " vs " + two,
                        measure=lbl,
                        age_years=70,
                        deficit_fraction=F,
                        rate_difference_per_year=e,
                        lower_95=lo,
                        upper_95=hi,
                        I_squared_percent=i2,
                        displayed_interval=name == SUM,
                    )
                )
    for name, rows, key in [
        ("a_Net_change", saved_a, 2430),
        ("b_Turning_ages", saved_b, 30),
        ("c_Rate_differences", saved_c, 48),
    ]:
        assert len(rows) == key
        pd.DataFrame(rows).to_csv(
            DATA / ("Figure2" + name + ".csv"), encoding="utf-8-sig", index=False
        )
    return curves, zeros, ages, cols


RULE = "#B4BEC6"
WHITE = "#FFFFFF"


def draw_a(p, curves, zeros):
    p.text(1.9, 4.1, "a", 10.4, bold=True)
    gap = 5.5
    pt = 8.0
    total = sum(p.width(lbl, pt) + 6.8 for k, lbl, c in PH) + gap * 4
    x = (180.0 - total) / 2
    for k, lbl, col in PH:
        p.line(x, 4.1, x + 5.4, 4.1, col, 1.65)
        p.text(x + 6.8, 4.1, lbl, pt)
        x += p.width(lbl, pt) + 6.8 + gap
    y0 = 17.0
    y1 = 66.5
    # Expand only when a new run exceeds the manuscript scale.
    ticks = (-0.08, -0.04, 0.0, 0.04, 0.08, 0.12)
    lower, span = -0.09, 0.215
    all_values = np.array([series[:3] for series in curves.values()])
    if all_values.min() <= lower or all_values.max() >= 0.125:
        step = max(0.04, math.ceil(max(-all_values.min() / 2, all_values.max() / 3) * 100) / 100)
        ticks = tuple(step * j for j in range(-2, 4))
        lower, span = -2.25 * step, 5.375 * step
    sy = lambda value: y1 - (value - lower) / span * (y1 - y0)
    p.text(2.85, (y0 + y1) / 2, "Net functional change, v (year⁻¹)", 8.1, "center", rotation=90)
    x0 = 13.6
    sep = 4.60
    w = (177.0 - x0 - 5 * sep) / 6.0
    for j, name in enumerate([*CS.values(), SUM]):
        left = x0 + j * (w + sep)
        right = left + w
        sx = lambda age: left + (age - 50) * w / 40.0
        cap = "Random-effects\nsummary" if name == SUM else name.replace(" (", "\n(")
        for top, caption in zip((10.55, 14.12), cap.splitlines(), strict=True):
            p.text(left + w / 2, top, caption, 8.05, "center", name == SUM, va="baseline")
        p.line(left, sy(0), right, sy(0), lw=0.65, ls=(0, (3, 2)), z=1)
        for i, (_, label, col) in enumerate(PH):
            m, lo, hi, se = curves[name, label]
            assert np.all((sy(hi) >= y0) & (sy(lo) <= y1))
            p.ax.fill_between(sx(AG), sy(hi), sy(lo), color=col, lw=0, alpha=0.13, zorder=2)
            p.ax.plot(sx(AG), sy(m), color=col, linewidth=1.07, zorder=3)
            cross = zeros[name, label]
            if cross is not None:
                # Keep coincident-looking zeroes separate, without moving them.
                others = [
                    abs(sx(cross) - sx(z))
                    for (c, g), z in zeros.items()
                    if c == name and g != label and z is not None
                ]
                gap = (
                    min([2 * (sx(cross) - left) - 0.20, 2 * (right - sx(cross)) - 0.20, *others])
                    * 72
                    / 25.4
                )
                rim = 0.23 if gap < 3.1 else 0.46
                size = min(3.05, gap - rim - 0.025)
                size = max(size, 1.3)
                p.dot(sx(cross), sy(0), col, "o", size, edge=WHITE, lw=rim, z=5)
        for tt in ticks:
            p.line(left - 0.78, sy(tt), left, sy(tt), lw=0.53)
            if j == 0:
                p.text(
                    left - 1.32, sy(tt), f"{tt:.2f}".replace("-", "−") if tt else "0", 7.1, "right"
                )
        for age in (50, 70, 90):
            p.line(sx(age), y1, sx(age), y1 + 0.88, lw=0.55)
            p.text(sx(age), y1 + 2.77, str(age), 7.2, "center")
        lw = 0.9 if name == SUM else 0.6
        p.line(left, y0, left, y1, lw=lw, z=4)
        p.line(left, y1, right, y1, lw=lw, z=4)
        if not j:
            p.text(left + 1.2, sy(0.101), "Net decline", 7.5, italic=True)
            p.text(left + 1.2, sy(-0.069), "Net recovery", 7.5, italic=True)
    p.text((x0 + 177.0) / 2, 73.05, "Age (years)", 8.1, "center")
    p.line(1.9, 76.2, 178.1, 76.2, RULE, 0.5)


def marker_key(p, x, y, s, color, marker="o", fill=True):
    p.dot(x, y, color if fill else WHITE, marker, 4.2, edge=color, lw=0.6)
    p.text(x + 1.75, y, s, 7.5)


def whisker(p, scale, y, vals, col, shape, size):
    m, l, h = vals[:3]
    x = scale(m)
    lo = scale(l)
    hi = scale(h)
    p.line(lo, y, hi, y, col, 1.0, z=3)
    for u in (lo, hi):
        p.line(u, y - 0.67, u, y + 0.67, col, 0.75, z=3)
    p.dot(x, y, col, shape, size, edge=WHITE, lw=0.38, z=5)


def xaxis(p, left, right, bottom, scale, vals, lab, fmt):
    p.line(left, bottom, right, bottom, lw=0.6)
    for v in vals:
        x = scale(v)
        p.line(x, bottom, x, bottom + 0.73, lw=0.6)
        p.text(x, bottom + 2.55, fmt(v), 7.15, "center")
    p.text((left + right) / 2, 139.55, lab, 7.55, "center")


def jitter(xs, offsets, minimum):
    # Fixed, deterministic vertical offsets only. Never displace the estimate.
    placed = []
    for x in xs:
        for d in offsets:
            if all(math.hypot(x - u, d - a) > minimum for u, a in placed):
                placed.append((x, d))
                break
        else:
            raise ValueError("Dot collisions")
    return placed


def draw_b(p, ages):
    p.text(1.9, 80.3, "b", 10.4, bold=True)
    marker_key(p, 8.5, 80.3, "Individual cohort", INK, "o", False)
    marker_key(p, 34.5, 80.3, SUM, INK, "D")
    p.text(2.0, 86.0, "Phenotype", 7.5, bold=True)
    p.text(76.7, 86.0, "Turning age, yr (95% CI)", 7.5, "right", True)
    p.line(1.9, 88.5, 76.8, 88.5, RULE, 0.5)
    left = 28.7
    right = 56.2
    bottom = 132.65
    bounds = [value for _, label, _ in PH for value in ages[SUM, label]]
    low = min(40, 10 * math.floor((min(bounds) - 0.5) / 10))
    high = max(92, 10 * math.ceil(max(bounds) / 10) + 2)
    sx = lambda z: left + (z - low) / (high - low) * (right - left)
    p.line(sx(70), 88.7, sx(70), bottom, lw=0.52, ls=(0, (2.5, 2)))
    for j, (_, lab, col) in enumerate(PH):
        y = 92.9 + 8.72 * j
        p.text(2.0, y, lab, 7.5)
        m, l, h = ages[SUM, lab]
        p.text(76.7, y, f"{m:.1f} ({l:.1f}–{h:.1f})", 7.5, "right")
        assert low < l < h < high
        xs = [sx(ages[c, lab][0]) for c in CS.values() if 50 <= ages[c, lab][0] <= 90]
        for x, delta in jitter(xs, [-1.72, 1.72, -3.0, 3.0], 1.13):
            p.dot(x, y + delta, WHITE, "o", 2.68, edge=col, lw=0.59, z=2)
        whisker(p, sx, y, (m, l, h), col, "D", 4.55)
    xaxis(
        p,
        left,
        right,
        bottom,
        sx,
        range(low, high, 10 * math.ceil((high - low) / 60)),
        "Zero-drift turning age (years)",
        str,
    )


def signed(x):
    return f"{x:+.3f}".replace("-", "−")


def draw_c(p, cols):
    p.line(78.7, 79.0, 78.7, 140.5, RULE, 0.42)
    p.text(80.7, 80.3, "c", 10.4, bold=True)
    marker_key(p, 87.5, 80.3, METRICS[0][1], RED, "o")
    marker_key(p, 123.5, 80.3, METRICS[1][1], BLUE, "s")
    p.text(80.8, 86.0, "Contrast", 7.5, bold=True)
    p.text(169.0, 86.0, "Difference, yr⁻¹ (95% CI)", 7.5, "right", True)
    p.text(177.9, 86.0, "I²", 7.5, "right", True)
    p.line(80.7, 88.5, 178.1, 88.5, RULE, 0.5)
    left = 107.55
    right = 138.9
    bottom = 132.65
    largest = max(abs(v) for key, s in cols.items() for v in s[: 3 if key[0] == SUM else 1])
    half = 0.07 if largest < 0.07 else math.ceil(110 * largest) / 100
    sx = lambda z: left + (z + half) / (2 * half) * (right - left)
    p.line(sx(0), 88.7, sx(0), bottom, lw=0.55, ls=(0, (2.5, 2)))
    for j, (_, one, two) in enumerate(CONTRASTS):
        y = 94.0 + j * 10.9
        p.text(80.8, y, one + "\nvs " + two, 7.5, linespacing=1.24)
        if j > 0:
            p.line(80.75, y - 5.45, 178.05, y - 5.45, "#D7DEE4", 0.37, z=0)
        for k, (_, lbl, col, shape) in enumerate(METRICS):
            yy = y + (-2.4 if not k else 2.4)
            vals = cols[SUM, one, two, lbl]
            m, l, h, I = vals
            assert -half < l < h < half
            p.text(169.0, yy, f"{signed(m)} ({signed(l)} to {signed(h)})", 7.3, "right")
            p.text(177.9, yy, f"{I:.0f}%", 7.3, "right")
            xs = [sx(cols[name, one, two, lbl][0]) for name in CS.values()]
            assert all(left <= x <= right for x in xs)
            for x, delta in jitter(xs, [-1.15, 1.15, -2.07, 2.07, 0.0], 0.9):
                p.dot(x, yy + delta, col, shape, 2.45, edge=col, lw=0.15, z=2, alpha=0.39)
            whisker(p, sx, yy, vals, col, shape, 4.5)
    xaxis(
        p,
        left,
        right,
        bottom,
        sx,
        [-(half - 0.01), 0, half - 0.01],
        "Rate difference at age 70 (yr⁻¹)",
        lambda v: f"{v:.2f}".replace("-", "−") if v else "0",
    )


def render():
    curves, zeros, ages, cols = extract()
    p = Plate(142.5)
    draw_a(p, curves, zeros)
    draw_b(p, ages)
    draw_c(p, cols)
    result = p.save(STEM)
    assert not result["overlap"] and not result["clip"]
    return result


if __name__ == "__main__":
    render()
