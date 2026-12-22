"""Empirical transitions and standardized contrasts by functional and symptom history."""

import numpy as np
import pandas as pd
from matplotlib.patches import Polygon
from src.config import OUTPUT_DIR
from .plate_style import Plate, DATA, INK, RED, BLUE, GREEN

STEM = "Figure3_Functional_Scarring_and_Symptom_Transitions"
COHORTS = ("hrs", "elsa", "share", "charls", "mhas", "pooled")
NAMES = (
    "HRS (United States)",
    "ELSA (England)",
    "SHARE (Europe)",
    "CHARLS (China)",
    "MHAS (Mexico)",
    "Random-effects summary",
)
PAIRS = {
    "a": (
        BLUE,
        "Recovery (%)",
        "Newly emerged difficulty",
        "Persistent difficulty (≥2 waves)",
        "rate_new_recovered",
        "rate_persistent_recovered",
    ),
    "b": (
        RED,
        "Emergence (%)",
        "Recently resolved difficulty",
        "Stably intact item (≥2 waves)",
        "rate_just_recovered_recurrent",
        "rate_stable_healthy_incident",
    ),
}
PANELS = {"c": (RED, "Low_High-Low_Low"), "d": (GREEN, "High_Low-High_High")}
COLUMNS = [
    ("Incident difficulty\nonset", "item_history", "D_new", (-0.04, 0.04), (-0.03, 0, 0.03)),
    ("Recurrent difficulty\nonset", "item_history", "D_relapse", (-0.16, 0.16), (-0.10, 0, 0.10)),
    (
        "Persistent-difficulty\nrecovery",
        "item_history",
        "R_chronic",
        (-0.10, 0.10),
        (-0.08, 0, 0.08),
    ),
    ("Net annual\nfunctional change", "lag_adjusted", "v70", (-0.034, 0.034), (-0.03, 0, 0.03)),
]
RULE = "#A0ACB4"
LIGHT = "#D9E0E5"
DARK = "#384B5A"


SOURCE = OUTPUT_DIR / "scarring_causal" / "tables" / "temporal_ode_and_persistence_history.csv"


def fmt(x):
    return f"{x:+.3f}".replace("-", "−")


def summary_text(r):
    return f"{fmt(r.estimate)} ({fmt(r.lower)} to {fmt(r.upper)})"


def extract():
    DATA.mkdir(exist_ok=True, parents=True)
    d = pd.read_csv(SOURCE, encoding="utf-8-sig", float_precision="round_trip")
    out = {}

    def ordered(model, contrast, metric):
        part = d[
            (d.model == model)
            & (d.contrast == contrast)
            & (d.metric == metric)
            & d.cohort.isin(COHORTS)
        ]
        assert len(part) == 6 and part.cohort.nunique() == 6
        part = part.set_index("cohort").loc[list(COHORTS)].reset_index()
        assert (part.valid > 0).all() and part.iloc[-1].k == 5
        assert (part["lower"] <= part.estimate).all() and (part.estimate <= part["upper"]).all()
        return part

    for tag, (col, axis, first, second, k1, k2) in PAIRS.items():
        a = ordered("empirical", "All", k1)
        b = ordered("empirical", "All", k2)
        records = []
        for i, c in enumerate(COHORTS):
            left = a.iloc[i]
            right = b.iloc[i]
            ratio = left.estimate / right.estimate
            records.append(
                dict(
                    panel=tag,
                    cohort=c,
                    display=NAMES[i],
                    event=axis[:-4],
                    first_label=first,
                    second_label=second,
                    first_key=k1,
                    second_key=k2,
                    first_pct=left.estimate * 100,
                    second_pct=right.estimate * 100,
                    first_lower_pct=left.lower * 100,
                    first_upper_pct=left.upper * 100,
                    second_lower_pct=right.lower * 100,
                    second_upper_pct=right.upper * 100,
                    plot_ci=c == "pooled",
                    ratio=ratio,
                    display_ratio=f"{ratio:.1f}×",
                    summary_first=f"{left.estimate:.1%}" if c == "pooled" else "",
                    summary_second=f"{right.estimate:.1%}" if c == "pooled" else "",
                )
            )
        out[tag] = pd.DataFrame(records)
    for tag, (col, contrast) in PANELS.items():
        records = []
        for j, (name, model, metric, bounds, ticks) in enumerate(COLUMNS):
            q = ordered(model, contrast, metric)
            # Marker areas scale with precision up to the prespecified size limits.
            prec = 1 / np.square(q.se.to_numpy()[:5])
            size = np.clip(5 * np.sqrt(prec / prec.max()), 2.5, 5.0)
            if q.lower.min() <= bounds[0] or q.upper.max() >= bounds[1]:
                half = np.ceil(110 * max(abs(q.lower.min()), abs(q.upper.max()))) / 100
                bounds = (-half, half)
            for i, c in enumerate(COHORTS):
                r = q.iloc[i]
                records.append(
                    dict(
                        panel=tag,
                        column=j + 1,
                        endpoint=name.replace("\n", " "),
                        cohort=c,
                        display=NAMES[i],
                        model=model,
                        contrast=contrast,
                        metric=metric,
                        year_units=r.units,
                        estimate=r.estimate,
                        lower=r.lower,
                        upper=r.upper,
                        se=r.se,
                        I2_pct=r.I2 if i == 5 else None,
                        precision=prec[i] if i < 5 else None,
                        marker_width_pt=size[i] if i < 5 else None,
                        display_ci=summary_text(r) if i == 5 else "",
                        axis_left=bounds[0],
                        axis_right=bounds[1],
                    )
                )
        out[tag] = pd.DataFrame(records)
    for tag, rows in out.items():
        rows.to_csv(DATA / ("Figure3" + tag + ".csv"), encoding="utf-8-sig", index=False)
    return out


def panel_letter(p, x, y, tag):
    p.text(x, y, tag, 10.6, bold=True)


def dumbbell(p, tag, rows, x):
    col, axis, first, second, *_ = PAIRS[tag]
    panel_letter(p, x, 3.8, tag)
    left = x + 32.6
    right = x + 74.8
    largest = max(
        rows.first_pct.max(),
        rows.second_pct.max(),
        rows.first_upper_pct.iloc[-1],
        rows.second_upper_pct.iloc[-1],
    )
    max_percent = max(60, int(np.ceil(largest / 20)) * 20)

    def sx(value):
        assert 0 <= value <= max_percent
        return left + (right - left) * value / max_percent

    for i, (label, offset) in enumerate(((first, 6.2), (second, 40.35))):
        p.dot(x + offset, 4.0, col if i == 0 else "white", "o", 4.2, col, 0.85)
        p.text(x + offset + 2.1, 4.0, label, 7.5)
    p.text(x + 85.3, 4.0, "Ratio", 7.5, "right", True)
    p.line(x, 7.5, x + 85.3, 7.5, RULE, 0.45)
    for tick in range(0, max_percent + 1, 20):
        u = sx(tick)
        p.line(u, 8.75, u, 40.35, LIGHT, 0.4, z=1)
        p.line(u, 40.35, u, 41.25, INK, 0.48)
        p.text(u, 43.1, tick, 7.2, "center")
    p.line(left, 40.35, right, 40.35, INK, 0.52)
    p.text((left + right) / 2.0, 46.6, axis, 7.6, "center")
    p.line(x, 33.05, x + 85.3, 33.05, RULE, 0.55, (0, (1.2, 2.2)))
    for i, r in rows.iterrows():
        total = i == 5
        y = 10.7 + i * 4.95 if not total else 36.8
        p.text(x, y, r.display, 7.65, bold=total)
        p.text(x + 85.3, y, r.display_ratio, 7.9, "right", total)
        x1 = sx(r.first_pct)
        x2 = sx(r.second_pct)
        p.line(x1, y, x2, y, col, 1.05 if total else 0.75, alpha=0.38)
        for j, key in enumerate(("first", "second")):
            px = sx(r[key + "_pct"])
            if total:
                lo, hi = sx(r[key + "_lower_pct"]), sx(r[key + "_upper_pct"])
                p.line(lo, y, hi, y, col, 1.0)
                for xx in (lo, hi):
                    p.line(xx, y - 0.84, xx, y + 0.84, col, 0.65)
            p.dot(px, y, col if not j else "white", "o", 4.7 if total else 4.1, col, 0.85)
        if total:
            p.text(x, 41.3, f"{r.summary_first} vs {r.summary_second}", 7.5, italic=True)


def forest(p, tag, rows, y0):
    col, _ = PANELS[tag]
    panel_letter(p, 1.8, y0 + 5.24, tag)
    ez = y0 + 41.2
    p.text(52.25 + 1.5 * 35.65, ez + 5.8, "Rate difference at age 70 (yr⁻¹)", 7.55, "center")
    cy = [y0 + 13.25 + i * 4.82 for i in range(5)] + [y0 + 38.5]
    p.line(1.8, y0 + 10.4, 178.1, y0 + 10.4, RULE, 0.48)
    p.line(1.8, y0 + 35.38, 178.1, y0 + 35.38, RULE, 0.50, (0, (1.3, 2.1)))
    p.rect(1.55, y0 + 49.6, 176.9, 8.8, "#F3F6F8")
    for i, name in enumerate(NAMES):
        p.text(1.8, cy[i], name, 7.65, bold=i == 5)
    p.text(1.8, y0 + 52.05, "Summary (95% CI)", 7.6, bold=True)
    p.text(1.8, y0 + 56.15, "Heterogeneity I²", 7.6)
    for j, (name, model, metric, bounds, ticks) in enumerate(COLUMNS):
        xm = 52.25 + 35.65 * j
        xl = xm - 15.6
        xr = xm + 15.6
        for off, part in zip((-1.60, 1.60), name.splitlines()):
            p.text(xm, y0 + 7.23 + off, part, 7.6, "center", True, va="baseline")
        vectors = rows[rows.column.eq(j + 1)]
        bounds = (vectors.axis_left.iloc[0], vectors.axis_right.iloc[0])

        def sx(v):
            return xl + (v - bounds[0]) / (bounds[1] - bounds[0]) * (xr - xl)

        p.line(sx(0), y0 + 11, sx(0), ez, INK, 0.52, (0, (3.2, 2.7)), 1)
        p.line(xl, ez, xr, ez, INK, 0.5)
        for t in ticks:
            xt = sx(t)
            p.line(xt, ez, xt, ez + 0.96, INK, 0.5)
            p.text(xt, ez + 2.9, "0" if not t else f"{t:.2f}".replace("-", "−"), 7.05, "center")
        assert len(vectors) == 6
        for i, r in enumerate(vectors.itertuples(index=False)):
            y = cy[i]
            lo, xd, hi = sx(r.lower), sx(r.estimate), sx(r.upper)
            if i < 5:
                p.line(lo, y, hi, y, DARK, 0.7)
                for tick in (lo, hi):
                    p.line(tick, y - 0.54, tick, y + 0.54, DARK, 0.5)
                p.dot(xd, y, col, "s", r.marker_width_pt, col, 0.0)
            else:
                p.ax.add_patch(
                    Polygon(
                        [[lo, y], [xd, y - 0.99], [hi, y], [xd, y + 0.99]],
                        closed=True,
                        facecolor=col,
                        edgecolor=col,
                        lw=0.32,
                        zorder=4,
                    )
                )
                p.text(xm, y0 + 52.05, r.display_ci, 7.2, "center", True)
                p.text(xm, y0 + 56.15, f"{r.I2_pct:.0f}%", 7.45, "center")


def main():
    src = extract()
    p = Plate(168)
    dumbbell(p, "a", src["a"], 1.8)
    dumbbell(p, "b", src["b"], 92.8)
    p.line(89.95, 1.9, 89.95, 47.2, LIGHT, 0.6)
    p.line(1.8, 49.95, 178.1, 49.95, RULE, 0.58)
    forest(p, "c", src["c"], 49.0)
    forest(p, "d", src["d"], 107.6)
    qa = p.save(STEM)
    assert not qa["overlap"] and not qa["clip"]


if __name__ == "__main__":
    main()
