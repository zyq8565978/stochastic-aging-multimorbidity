"""Counterfactual gains and dose curves over observed odds shifts."""

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from src.config import OUTPUT_DIR
from .plate_style import Plate, DATA, INK, RED, BLUE, GREEN, GOLD

STEM = "Figure4_Counterfactual_Symptom_Interventions"
COHORTS = ("hrs", "elsa", "share", "charls", "mhas")
NAMES = ("HRS", "ELSA", "SHARE", "CHARLS", "MHAS")
SYMBOLS = ("o", "s", "^", "v", "D")
STRATEGIES = (
    "Symptom remission promotion",
    "Symptom onset prevention",
    "Combined prevention and remission",
    "Population symptom-score reduction",
)
WRAPPED = (
    "Symptom remission\npromotion",
    "Symptom onset\nprevention",
    "Combined prevention\nand remission",
    "Population\nsymptom-score reduction",
)
SHORT = ("Remission", "Prevention", "Combined", "Score reduction")
TREATMENTS = (("AIPW", "P1"), ("AIPW", "P2"), ("AIPW", "P3"), ("LMTP_logit", "LMTP"))
OUTCOMES = (
    ("independent", "Alive and independent", BLUE, "o"),
    ("limited", "Alive with functional limitation", GOLD, "s"),
    ("death", "Deceased", RED, "^"),
)
METHODS = (
    ("AIPW", "Doubly robust AIPW"),
    ("IPW", "Inverse-probability weighting"),
    ("OR", "Sequential outcome regression"),
    ("gformula", "Parametric g-formula"),
    ("LMTP", "Discrete-score LMTP (linear)"),
    ("LMTP_logit", "Discrete-score LMTP (logistic)"),
)
INK2 = "#334155"
RULE = "#9AA9B5"
LIGHT = "#DAE2E9"
SERIES = ((BLUE, "o", "-"), (RED, "s", (0, (4, 2))), (GREEN, "^", (0, (5, 1.5, 1, 1.5))))


SOURCE = OUTPUT_DIR / "scarring_causal" / "tables" / "ipsi_lmtp_gformula_3state_effects.csv"


def signed(v):
    return ("0.0" if abs(v) < 0.05 else f"{v:+.1f}").replace("-", "−")


def describe(r):
    return f"{signed(r['delta_per_1000'])} ({signed(r['lower_per_1000'])} to {signed(r['upper_per_1000'])})"


def extract():
    DATA.mkdir(exist_ok=True, parents=True)
    columns = [
        "cohort",
        "horizon",
        "outcome",
        "spec",
        "subgroup",
        "method",
        "policy",
        "delta",
        "state",
        "included",
        "population",
        "k",
        "estimate",
        "lower",
        "upper",
        "delta_per_1000",
        "lower_per_1000",
        "upper_per_1000",
    ]
    data = pd.read_csv(
        SOURCE,
        usecols=columns,
        encoding="utf-8-sig",
        low_memory=False,
        float_precision="round_trip",
    )
    data = data[(data.spec == "main") & (data.outcome == "F") & (data.subgroup == "all")]
    data = data.loc[~data.population.eq("extrapolated_W5")].copy()
    assert not data.cohort.eq("charls_w5").any()
    records = {k: [] for k in "abcd"}

    def row(h, c, method, policy, state="independent", delta=1.5):
        full = data[
            (data.cohort == c)
            & (data.horizon == h)
            & (data.method == method)
            & (data.policy == policy)
            & (data.state == state)
        ]
        if policy != "LMTP":
            full = full[full.delta.eq(delta)]
        assert len(full) == 1, (h, c, method, policy, state, delta)
        r = full.iloc[0].to_dict()
        if c.startswith("pool"):
            assert c == ("pooled" if h == 2 else "pooled3")
            assert int(r["k"]) == (5 if h == 2 else 3)
            assert r["included"] == "|".join(COHORTS[: int(r["k"])])
        r.update(
            estimate_unrounded_per_1000=1000 * r["estimate"],
            lower_unrounded_per_1000=1000 * r["lower"],
            upper_unrounded_per_1000=1000 * r["upper"],
        )
        assert r["lower"] <= r["estimate"] <= r["upper"]
        return r

    for h in (2, 4):
        cohort_list = COHORTS if h == 2 else COHORTS[:3]
        summary = "pooled" if h == 2 else "pooled3"
        for i, (method, policy) in enumerate(TREATMENTS):
            for j, c in enumerate([*cohort_list, summary]):
                r = row(h, c, method, policy)
                is_summary = c == summary
                records["a"].append(
                    dict(
                        panel="a",
                        strategy=STRATEGIES[i],
                        strategy_order=i + 1,
                        **r,
                        show_ci=is_summary,
                        label_ci=describe(r) if is_summary else "",
                        marker="o" if is_summary else SYMBOLS[j],
                        vertical_offset_mm=0.0
                        if is_summary
                        else (-1.78, -1.78, 1.78, 1.78, -1.78)[j],
                    )
                )
            state_rows = []
            for j, (state, label, _, symbol) in enumerate(OUTCOMES):
                r = row(h, summary, method, policy, state)
                state_rows.append(
                    dict(
                        panel="b",
                        strategy=STRATEGIES[i],
                        strategy_order=i + 1,
                        **r,
                        state_label=label,
                        marker=symbol,
                        vertical_offset_mm=(j - 1) * 1.89,
                    )
                )
            assert abs(sum(z["estimate"] for z in state_rows)) < 1.0e-12
            assert abs(sum(z["delta_per_1000"] for z in state_rows)) < 1.0e-12
            records["b"].extend(state_rows)
    for i, (method, policy) in enumerate(TREATMENTS[:3]):
        for odds in (0, 10, 25, 50):
            r = row(2, "pooled", method, policy if odds else "Natural", delta=1.0 + odds / 100)
            if odds == 0:
                assert r["estimate"] == 0 and r["lower"] == 0 and r["upper"] == 0
            records["c"].append(
                dict(
                    panel="c",
                    strategy=STRATEGIES[i],
                    strategy_order=i + 1,
                    odds_increase_pct=odds,
                    **r,
                )
            )
    for j, (method, label) in enumerate(METHODS):
        r = row(2, "pooled", method, "P3" if j < 4 else "LMTP")
        records["d"].append(
            dict(panel="d", estimator=label, estimator_order=j + 1, **r, label_ci=describe(r))
        )
    assert tuple(len(rr) for rr in records.values()) == (40, 24, 12, 6)
    for key, rows in records.items():
        pd.DataFrame(rows).to_csv(
            DATA / ("Figure4" + key + ".csv"), index=False, encoding="utf-8-sig"
        )
    return records


def heading(p, x, y, tag):
    p.text(x, y, tag, 10.6, bold=True)


def key_row(p, left, right, y, keys, size=7.5):
    widths = [2.80 + p.width(label, size) for label, _, _, _ in keys]
    gap = (right - left - sum(widths)) / (len(keys) - 1)
    assert gap > 0.75, gap
    x = left
    for (label, color, marker, filled), width in zip(keys, widths):
        p.dot(
            x + 0.90, y, color if filled else "white", marker, 3.65 if filled else 3.1, color, 0.65
        )
        p.text(x + 2.80, y, label, size)
        x += width + gap


def xaxis(p, x1, x2, ylim, limits, ticks, items):
    points = [
        r[k + "_unrounded_per_1000"]
        for r in items
        for k in ("lower", "estimate", "upper")
        if r.get("show_ci", True) or k == "estimate"
    ]
    lo, hi = min(points), max(points)
    if lo < limits[0] or hi > limits[1]:
        limits = min(limits[0], lo - 0.25), max(limits[1], hi + 0.25)
    ytop, ybot = ylim

    def sx(v):
        assert limits[0] <= v <= limits[1], v
        return x1 + (v - limits[0]) / (limits[1] - limits[0]) * (x2 - x1)

    for tick in ticks:
        x = sx(tick)
        if tick == 0:
            p.line(x, ytop, x, ybot, INK, 0.55, (0, (3.2, 2.3)), 1)
        else:
            p.line(x, ytop, x, ybot, LIGHT, 0.36, "-", 1)
        p.line(x, ybot, x, ybot + 0.83, INK, 0.50)
        p.text(x, ybot + 2.62, str(tick).replace("-", "−"), 7.1, "center")
    p.line(x1, ybot, x2, ybot, INK, 0.55)
    return sx


def point_ci(p, sx, r, y, color, marker="o", size=4.0, lw=0.8, cap=0.56):
    a, x, b = [sx(r[k + "_unrounded_per_1000"]) for k in ("lower", "estimate", "upper")]
    p.line(a, y, b, y, color, lw, z=2)
    for u in (a, b):
        p.line(u, y - cap, u, y + cap, color, 0.65, z=2)
    p.dot(x, y, color, marker, size, "white", 0.40, z=5)


def row_y(h, i):
    return (15.7 if h == 2 else 46.8) + (i - 1) * 6.50


def panel_a(p, items):
    heading(p, 1.7, 3.8, "a")
    legend = [(n, INK2, m, False) for n, m in zip(NAMES, SYMBOLS)] + [
        ("Random-effects summary", BLUE, "o", True)
    ]
    key_row(p, 6.8, 92.5, 4.0, legend, 7.2)
    p.line(1.75, 7.22, 92.55, 7.22, RULE, 0.53)
    for h, label, ytop, ybot in (
        (2, "2-year intervention (5 cohorts)", 12.45, 38.82),
        (4, "4-year sustained intervention (3 cohorts)", 43.60, 70.9),
    ):
        p.text(1.8, ytop - 2.30, label, 7.85, bold=True)
        p.text(92.5, ytop - 2.30, "Gain per 1,000 (95% CI)", 7.4, "right", True)
        if h == 4:
            p.line(1.75, 38.75, 92.55, 38.75, RULE, 0.46, (0, (1.4, 1.9)))
    sx = xaxis(p, 32.4, 69.5, (12.45, 70.90), (-0.62, 8.04), (0, 2, 4, 6, 8), items)
    # Keep the horizon subtitle free of vertical reference lines.
    p.rect(31.7, 38.89, 40.2, 4.85, "white", z=1.5)
    for r in items:
        y = row_y(r["horizon"], r["strategy_order"])
        if r["show_ci"]:
            for off, part in zip((-1.525, 1.525), WRAPPED[r["strategy_order"] - 1].splitlines()):
                p.text(1.85, y + off, part, 7.50)
            point_ci(p, sx, r, y, BLUE, "o", 4.9, 1.0, 0.72)
            p.text(92.5, y, r["label_ci"], 7.3, "right")
        else:
            p.dot(
                sx(r["estimate_unrounded_per_1000"]),
                y + r["vertical_offset_mm"],
                "white",
                r["marker"],
                2.78,
                INK2,
                0.58,
            )
    p.text(50.95, 77.65, "Gain per 1,000 adults", 7.6, "center")


def panel_b(p, items):
    heading(p, 96.9, 3.8, "b")
    key_row(p, 102.0, 178.05, 4.0, [(s, c, m, True) for _, s, c, m in OUTCOMES], 7.2)
    p.line(96.85, 7.22, 178.18, 7.22, RULE, 0.53)
    for y, label in ((10.15, "2-year intervention"), (41.3, "4-year sustained intervention")):
        p.text(97.0, y, label, 7.85, bold=True)
    sx = xaxis(p, 119.15, 177.55, (12.45, 70.9), (-8.1, 8.1), (-8, -4, 0, 4, 8), items)
    p.line(96.85, 38.75, 178.15, 38.75, RULE, 0.46, (0, (1.4, 1.9)))
    p.rect(118.5, 38.89, 59.7, 4.85, "white", z=1.5)
    for r in items:
        y = row_y(r["horizon"], r["strategy_order"])
        j = [t[0] for t in OUTCOMES].index(r["state"])
        if not j:
            p.text(97.0, y, SHORT[r["strategy_order"] - 1], 7.6)
        point_ci(
            p, sx, r, y + r["vertical_offset_mm"], OUTCOMES[j][2], OUTCOMES[j][3], 3.95, 0.8, 0.48
        )
    p.text(148.35, 77.65, "Change per 1,000 adults", 7.6, "center")


def panel_c(p, items):
    heading(p, 1.05, 84.45, "c")
    left, right, yt, yb = 12.15, 84.35, 84.45, 125.45
    sx = lambda x: left + (0.8 + x) * (right - left) / 52.4
    low = min(-0.42, min(r["lower_unrounded_per_1000"] for r in items) - 0.03)
    high = max(4.83, max(r["upper_unrounded_per_1000"] for r in items) + 0.03)
    sy = lambda v: yb - (v - low) * (yb - yt) / (high - low)
    p.line(left, yt, left, yb, INK, 0.6)
    p.line(left, yb, right, yb, INK, 0.6)
    for v in range(int(np.ceil(low)), int(np.floor(high)) + 1):
        y = sy(v)
        p.line(left - 0.85, y, left, y, INK, 0.5)
        if v == 0:
            p.line(left, y, right, y, INK, 0.48, (0, (3, 2)), 1)
        p.text(left - 1.75, y, v, 7.2, "right")
    for v in (0, 10, 25, 50):
        x = sx(v)
        p.line(x, yb, x, yb + 0.85, INK, 0.5)
        p.text(x, yb + 2.75, "0%" if v == 0 else f"+{v}%", 7.1, "center")
    p.text(
        7.05,
        (yt + yb) / 2.0,
        "Additional independent survivors per 1,000",
        7.5,
        "center",
        rotation=90,
    )
    p.text((left + right) / 2.0, 133.15, "Increase in odds of low-symptom status", 7.58, "center")
    path = []
    for j, (color, marker, ls) in enumerate(SERIES):
        r = [row for row in items if row["strategy_order"] == j + 1]
        grid = np.array([z["odds_increase_pct"] for z in r])
        y = np.array(
            [[v[key + "_unrounded_per_1000"] for key in ("estimate", "lower", "upper")] for v in r]
        )
        # Shape-preserving interpolation for display only. Mark only the evaluated doses.
        dense = np.linspace(0, 50, 201)
        values = PchipInterpolator(grid, y, axis=0)(dense)
        assert np.allclose(values[grid * 4], y, atol=1.0e-13, rtol=0.0)
        mid, lo, hi = values.T
        assert (
            np.all(lo <= mid) and np.all(hi >= mid) and np.min(sy(hi)) > yt and np.max(sy(lo)) < yb
        )
        p.ax.fill_between(
            sx(dense), sy(hi), sy(lo), color=color, alpha=0.13, edgecolor="none", zorder=2
        )
        p.ax.plot(sx(dense), sy(mid), color=color, ls=ls, lw=1.10, zorder=4)
        for v, z in zip(grid[1:], y[1:, 0]):
            p.dot(sx(v), sy(z), color, marker, 4.05, "white", 0.40, 5)
        for v, pt in zip(dense, values):
            path.append(
                dict(
                    strategy=STRATEGIES[j],
                    odds_increase_pct=v,
                    gain_per_1000=pt[0],
                    lower_per_1000=pt[1],
                    upper_per_1000=pt[2],
                    point_type="evaluated" if v in grid else "visual interpolation",
                )
            )
        keyy = 87.55 + j * 4.28
        p.line(14.9, keyy, 21.3, keyy, color, 1.05, ls, 6)
        p.dot(18.1, keyy, color, marker, 4.05, "white", 0.40, 7)
        p.text(22.65, keyy, STRATEGIES[j], 7.5)
    p.dot(sx(0), sy(0), "white", "o", 3.55, INK, 0.65, 8)
    pd.DataFrame(path).to_csv(DATA / "Figure4c_display_curves.csv", index=False)


def panel_d(p, items):
    heading(p, 90.15, 84.45, "d")
    p.text(95.5, 84.45, "Estimator", 7.8, bold=True)
    p.text(178.1, 84.45, "Gain per 1,000 (95% CI)", 7.45, "right", True)
    p.line(90.15, 87.55, 178.15, 87.55, RULE, 0.5)
    p.line(90.15, 113.10, 178.15, 113.10, RULE, 0.48, (0, (1.4, 1.9)))
    sx = xaxis(p, 126.35, 155.7, (89.85, 125.45), (-0.25, 5.43), (0, 1, 2, 3, 4, 5), items)
    for j, r in enumerate(items):
        y = 92.50 + 5.82 * j + (1.2 if j >= 4 else 0.0)
        p.text(90.27, y, r["estimator"], 7.50)
        point_ci(p, sx, r, y, BLUE if j < 4 else GREEN, "D", 4.4, 0.9, 0.74)
        p.text(178.1, y, r["label_ci"], 7.3, "right")
    p.text(141.0, 133.15, "Gain per 1,000 adults", 7.6, "center")


def main():
    src = extract()
    p = Plate(137)
    for key, func in zip("abcd", (panel_a, panel_b, panel_c, panel_d)):
        func(p, src[key])
    p.line(94.65, 1.5, 94.65, 79.2, LIGHT, 0.63)
    p.line(1.7, 81.2, 178.2, 81.2, RULE, 0.6)
    p.line(87.4, 83.05, 87.4, 134.65, LIGHT, 0.63)
    qa = p.save(STEM)
    assert not qa["overlap"] and not qa["clip"]


if __name__ == "__main__":
    main()
