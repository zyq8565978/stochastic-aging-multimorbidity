"""Study design, eligible intervals and conceptual transitions."""

import csv
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch
from src.config import BOOTSTRAP_REPS, OUTPUT_DIR
from .plate_style import BLUE, RED, DATA, Plate

STEM = "Figure1_Study_Architecture"
PAPER = "#FFFFFF"
BG = "#F6F8FA"
STRIP = "#E2E8F0"
DIV = "#CBD5E1"
HEADER = "#EEF2F6"
EDGE = "#94A3B8"
ARROW = "#334155"


def store(name, fields, rows):
    with (DATA / ("Figure1_" + name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(fields)
        out.writerows(rows)


ITEMS = {
    "stoopa": "Stooping/kneeling",
    "climsa": "Climbing stairs",
    "chaira": "Rising from chair",
    "dressa": "Dressing",
    "shopa": "Shopping",
    "batha": "Bathing",
    "eata": "Eating",
}


def population():
    """Reconstruct entry in age time, breaking age ties by wave. Keep only counts."""
    from src.harmonization.cohort_setup import setup
    from src.harmonization.vital_mortality import MAIN, ROOT, _get, _key

    windows = pd.read_csv(OUTPUT_DIR / "scarring_causal" / "tables" / "window_history.csv")
    windows = windows.loc[(windows["group"] == "All") & (windows.window == 3)]
    flow = []
    states = []
    n_countries = 4
    n_positive = pd.Series(0, index=ITEMS)
    n_observed = n_positive.copy()
    for c in ("hrs", "elsa", "share", "charls", "mhas"):
        intervals, visits, *_ = setup(c)
        entry = intervals.sort_values(["pid", "age", "w"], kind="stable").drop_duplicates("pid")
        if c == "share":
            key = MAIN[c][1]
            country = _get(ROOT / "core" / "share.parquet", [key, "wave", "country"])
            country.index = pd.MultiIndex.from_arrays([_key(country[key.lower()], c), country.wave])
            ix = pd.MultiIndex.from_arrays([_key(visits.person, c), visits.wave])
            countries = country.country.reindex(ix).reset_index(drop=True)
            n_countries += countries.loc[entry.index].nunique()
        scope = "W1-9" if c == "elsa" else "full"
        (info,) = windows.loc[(windows.cohort == c) & (windows.scope == scope)].itertuples()
        flow.append(
            dict(
                cohort=c.upper(),
                participants=len(entry),
                intervals=len(intervals),
                surviving_pairs=int((~intervals.dead).sum()),
                deaths=int(intervals.dead.sum()),
                landmark_adults=int(info.n_people),
                landmarks=int(info.n_windows),
            )
        )
        states.append(intervals.state.value_counts())
        items = visits.loc[entry.index, list(ITEMS)]
        n_positive += items.sum().astype(int)
        n_observed += items.count()
    flow = pd.DataFrame(flow)
    counts = pd.concat(states, axis=1).fillna(0).sum(axis=1).astype(int)
    prev = []
    for k, name in ITEMS.items():
        n = int(n_observed[k])
        m = int(n_positive[k])
        if not 10 <= m <= n - 10:
            raise ValueError("Insufficient counts for baseline prevalence")
        prev.append(
            dict(
                item=name,
                positive=m,
                observed=n,
                entrants=flow.participants.sum(),
                percent=100 * m / n,
            )
        )
    prev = pd.DataFrame(prev).sort_values("percent", ascending=False, ignore_index=True)
    flow.to_csv(DATA / "Figure1_cohort_flow.csv", index=False)
    prev.to_csv(DATA / "Figure1_baseline_item_prevalence.csv", index=False)
    return flow, prev, counts, n_countries


def backing():
    a, items, counts, n_countries = population()
    states = [
        ("S0_clean", "Multimorbidity-free", "0–1", "−", "−"),
        ("G1", "Physical-only", "≥2", "−", "−"),
        ("PP_2+", "Physical–psychological", "≥2", "+", "−"),
        ("PC_2+", "Physical–cognitive", "≥2", "−", "+"),
        ("G3_2+", "Triple-domain", "≥2", "+", "+"),
    ]
    rows = [(name, n, p, c, int(counts[key])) for key, name, n, p, c in states]
    other = int(counts.sum() - sum(t[-1] for t in rows))
    assert counts.sum() == sum(a.intervals)
    store(
        "a3_interval_classification",
        ["phenotype", "physical_count", "elevated_symptoms", "cognitive_impairment", "intervals"],
        rows + [("Other or undetermined", "", "", "", other)],
    )

    # Explicitly handcrafted synthetic code patterns. A and B are not data-derived.
    def mask(size, active):
        return "".join("1" if j in active else "0" for j in range(size))

    examples = []
    for label in ("A", "B"):
        for wave in range(3):
            # Illustrate short-lived versus persistent changes using hypothetical items.
            if label == "A":
                affected = {12, 11} if wave == 1 else {12}
                diseases = {0, 4, 1} if wave else {0, 4}
                score = (1, 4, 2)[wave]
                recall = (6, 5, 6)[wave]
                delayed = (5, 4, 4)[wave]
            else:
                affected = {8, 11, 12} | ({14} if wave else set()) | ({1} if wave == 1 else set())
                diseases = {0, 1, 5} if wave == 2 else {0, 1}
                score = (5, 2, 1)[wave]
                recall = (4, 5, 4)[wave]
                delayed = 3 + int(wave == 2)
            bits = mask(15, affected)
            fields = " ".join(bits[i : i + 5] for i in range(0, 15, 5))
            examples.append((label, wave, fields, mask(7, diseases), score, recall, delayed))
    for i, r in enumerate(examples):
        if i % 3:
            assert all(x <= y for x, y in zip(examples[i - 1][3], r[3]))
        assert len(r[2].replace(" ", "")) == 15 and len(r[3]) == 7
    store(
        "a2_synthetic_questionnaire",
        [
            "illustration",
            "wave",
            "basic_ADL",
            "instrumental_ADL",
            "mobility",
            "physical_conditions",
            "difficulty_fraction",
            "CES_D8_score",
            "immediate",
            "delayed",
            "total_recall",
        ],
        [
            ("Synthetic " + t, "t" + str(j), *f.split(), ch, f.count("1") / 15, ps, u, v, u + v)
            for t, j, f, ch, ps, u, v in examples
        ],
    )
    store(
        "b1_transitions",
        ["from_state", "to_state", "rate"],
        [
            ("Intact", "Difficulty", "D(f,t)"),
            ("Difficulty", "Intact", "R(f,t)"),
            ("Intact", "Confirmed death", "h(f,t)"),
            ("Difficulty", "Confirmed death", "h(f,t)"),
        ],
    )
    store(
        "b2_discretization",
        ["substep", "start_fraction", "midpoint_fraction", "end_fraction"],
        [(i, (i - 1) / 8, (i - 0.5) / 8, i / 8) for i in range(1, 9)],
    )
    curve = np.linspace(0, 1, 101)
    flux1 = 0.17 + 0.66 * (np.exp(1.05 * curve) - 1) / (np.exp(1.05) - 1)
    flux2 = flux1[::-1]
    store(
        "b3_conceptual_balance",
        [
            "illustration_only",
            "relative_age",
            "onset_flux_arbitrary_units",
            "recovery_flux_arbitrary_units",
        ],
        [("Schematic", x, y, z) for x, y, z in zip(curve, flux1, flux2)],
    )
    hist = [
        ("0 → 0", "Stably intact", "Incident onset"),
        ("1 → 0", "Recently resolved", "Recurrent onset"),
        ("0 → 1", "Newly emerged", "Recovery after onset"),
        ("1 → 1", "Persistent", "Recovery if persistent"),
    ]
    store("c1_landmark_history", ["history", "item_at_landmark", "next_transition"], hist)
    ops = [
        ("Symptom remission promotion", "Previously high symptoms", "Odds of low symptoms"),
        ("Symptom onset prevention", "Previously low symptoms", "Odds of low symptoms"),
        ("Combined prevention and remission", "All", "Odds of low symptoms"),
        ("Population symptom-score reduction", "Currently high symptoms", "Integer score shift"),
    ]
    store("c2_regimens", ["regimen", "eligible", "operator"], ops)
    return a, items, rows, other, examples, curve, flux1, flux2, hist, ops, n_countries


def arr(p, x, y, u, v, col=ARROW, lw=0.7, scale=5.4):
    p.ax.add_patch(
        FancyArrowPatch(
            (x, y),
            (u, v),
            arrowstyle="-|>",
            mutation_scale=scale,
            shrinkA=0,
            shrinkB=0,
            color=col,
            lw=lw,
            zorder=4,
            joinstyle="miter",
            capstyle="butt",
        )
    )


def route(p, points, col=ARROW, lw=0.65):
    for a, b in zip(points[:-2], points[1:-1]):
        p.line(*a, *b, col, lw, z=3)
    arr(p, *points[-2], *points[-1], col, lw)


def title(p, x, y, s, size=7.5):
    return p.text(x, y, s, size, "center", True)


def tier(p, label, y, h):
    p.rect(1.2, y, 177.6, h, BG, DIV, 0.7, 0.9)
    p.rect(1.4, y + 0.18, 7.35, h - 0.36, STRIP, "none", 0, 0.65)
    p.line(8.8, y, 8.8, y + h, DIV, 0.65)
    p.text(5.1, y + h / 2, label, 9.0, "center", True, rotation=90)


def card(p, x, y, w, h, label, accent=False):
    p.rect(x, y, w, h, PAPER, EDGE, 0.6, 1.0, 1)
    p.rect(x + 0.15, y + 0.15, w - 0.3, 5.65, HEADER, "none", 0, 0.83, 1.1)
    if accent:
        p.rect(x + 0.14, y + 0.14, w - 0.28, 1.0, BLUE, "none", 0, 0.42, 1.3)
    p.line(x, y + 5.8, x + w, y + 5.8, EDGE, 0.5)
    title(p, x + w / 2, y + (3.27 if accent else 2.9), label, 8.2)


def top(p, a, items, rows, other, examples, n_countries):
    tier(p, "Cohorts and measurements", 1.2, 68.2)
    x, y, w, h = 10.5, 3.0, 42.0, 64.6
    card(p, x, y, w, h, f"Five cohorts · {n_countries} countries")
    names = [
        "HRS (United States)",
        "ELSA (England)",
        "SHARE (Europe)",
        "CHARLS (China)",
        "MHAS (Mexico)",
    ]
    for j, (s, n) in enumerate(zip(names, a.participants)):
        v = 12.4 + j * 4.8
        p.text(x + 1.6, v, s, 7.35)
        p.text(x + w - 5.1, v, f"{n:,}", 7.35, "right", True)
        p.line(x + w - 4.2, v, x + w - 2.3, v, ARROW, 0.5)
    route(p, [(x + w - 2.3, 12.4), (x + w - 2.3, 35.0), (x + w / 2, 35.0), (x + w / 2, 37.15)])
    p.rect(x + 1.7, 37.55, w - 3.4, 6.8, BG, BLUE, 0.7, 0.65, 2)
    title(p, x + w / 2, 40.95, f"{a.participants.sum():,} adults aged ≥50 years", 7.5)
    arr(p, x + w / 2, 44.7, x + w / 2, 47.5)
    title(p, x + w / 2, 49.7, f"{a.intervals.sum():,} longitudinal intervals", 7.6)
    p.line(x + w / 2, 51.9, x + w / 2, 53.7, ARROW, 0.65)
    for col, a1, s, n in [
        (BLUE, 10.8, "Surviving pairs", f"{a.surviving_pairs.sum():,}"),
        (RED, 31.2, "Confirmed deaths", f"{a.deaths.sum():,}"),
    ]:
        route(p, [(x + w / 2, 53.7), (x + a1, 53.7), (x + a1, 56.0)])
        p.line(x + a1 - 8.5, 56.5, x + a1 + 8.5, 56.5, col, 1.2)
        title(p, x + a1, 59.7, n, 8.3)
        p.text(x + a1, 63.6, s, 7.05, "center")
    x, w = 55.0, 65.4
    card(p, x, y, w, h, "Harmonized questionnaire across waves")
    p.text(x + 1.7, 11.35, "Synthetic profiles", 7.2, bold=True)
    for j, v in enumerate(["0", "1"]):
        q = x + 24 + j * 5.7
        p.rect(q, 10.53, 1.58, 1.58, BLUE if j else PAPER, BLUE, 0.45, z=3)
        p.text(q + 2.0, 11.35, v, 7)
    p.text(x + w - 1.5, 11.35, "f = difficulties / 15", 7.15, "right", italic=True)
    for txt, x1 in [
        ("Wave", 4.6),
        ("Basic", 13),
        ("Instr.", 19.7),
        ("Move", 26.4),
        ("Disease", 35),
        ("CES-D", 45),
        ("Recall", 54.2),
        ("f", 62),
    ]:
        title(p, x + x1, 15.2, txt, 7.0)
    p.line(x + 1.5, 17, x + w - 1.5, 17, EDGE, 0.45)
    for i, (profile, j, func, ch, score, u, v) in enumerate(examples):
        yy = 18.95 + 3.12 * i + (i // 3) * 0.65
        p.text(x + 1.6, yy, profile + "  t" + "₀₁₂"[j], 7.1)
        for k, g in enumerate(func.split()):
            for n, d in enumerate(g):
                p.rect(
                    x + 13.0 + k * 6.7 + (n - 2) * 1.17 - 0.49,
                    yy - 0.49,
                    0.98,
                    0.98,
                    BLUE if d == "1" else PAPER,
                    BLUE,
                    0.28,
                    z=3,
                )
        for n, d in enumerate(ch):
            p.rect(
                x + 35 + (n - 3) * 1.17 - 0.49,
                yy - 0.49,
                0.98,
                0.98,
                BLUE if d == "1" else PAPER,
                BLUE,
                0.28,
                z=3,
            )
        for z, txt in [(45, str(score)), (54.2, f"{u} + {v}"), (62, f"{func.count('1') / 15:.2f}")]:
            p.text(x + z, yy, txt, 7, "center")
    p.line(x + 1.5, 27.08, x + w - 1.5, 27.08, DIV, 0.45)
    p.rect(x + 0.17, 37.0, w - 0.34, 4.6, HEADER, z=2)
    title(p, x + w / 2, 39.3, f"Baseline difficulty among {a.participants.sum():,} entrants", 7.5)
    for i, row in items.iterrows():
        yy = 43.65 + i * 3.57
        p.text(x + 1.65, yy, row["item"], 7.05)
        p.rect(x + 22.0, yy - 0.74, 32.8, 1.48, HEADER, z=2)
        p.rect(x + 22.0, yy - 0.74, 32.8 * row.percent / items.percent.max(), 1.48, BLUE, z=3)
        p.text(x + w - 1.65, yy, f"{row.percent:.1f}%", 7.05, "right")
    x, w = 122.9, 54.2
    card(p, x, y, w, h, "Multimorbidity at each interval")
    title(p, x + w / 2, 12, "Physical conditions and two screens", 7.45)
    p.text(x + w / 2, 16, "Depression (D) and cognitive impairment (C)", 7.05, "center")
    centers = [(2.0, "Phenotype"), (29.6, "Count"), (35.7, "D"), (39.9, "C"), (47.7, "Intervals")]
    for j, (a1, label) in enumerate(centers):
        p.text(x + a1, 21.55, label, 7.05, "center" if j else "left", True)
    p.line(x + 1.5, 23.9, x + w - 1.5, 23.9, EDGE, 0.55)
    for i, (name, n, d, c, v) in enumerate(rows):
        yy = 27.3 + i * 5.25
        if not i:
            p.rect(x + 1.15, yy - 2.35, w - 2.3, 4.7, BG, z=2)
        p.text(x + 2, yy, name, 7.15, bold=False)
        for j, t in enumerate((n, d, c)):
            p.text(x + centers[j + 1][0], yy, t, 7.4, "center")
        p.text(x + w - 1.7, yy, f"{v:,}", 7.15, "right", True)
    p.line(x + 1.5, 51.1, x + w - 1.5, 51.1, DIV, 0.5)
    p.text(x + 2, 54.4, "Other or undetermined", 7.15)
    p.text(x + w - 1.7, 54.4, f"{other:,}", 7.15, "right")
    p.line(x + 1.5, 57.8, x + w - 1.5, 57.8, EDGE, 0.5)
    title(p, x + w / 2, 60.9, "Shared physical threshold", 7.35)
    p.text(x + w / 2, 64.15, "≥2 conditions for all four morbidity groups", 7.1, "center")
    for mid in (53.75, 121.65):
        arr(p, mid - 1.0, 32.8, mid + 1.0, 32.8, scale=4.0)


def mixed_line(p, x, y, size, terms):
    # Align native type runs without converting equations to outlines.
    runs = []
    for s, italic, shift in terms:
        pt = 7.0 if shift else size
        runs.append((s, italic, shift, pt, p.width(s, pt, italic=italic)))
    gap = 0.08
    pos = x - (sum(q[-1] for q in runs) + gap * (len(runs) - 1)) / 2
    for s, italic, shift, pt, advance in runs:
        # SVG viewers can trim leading/trailing spaces. Preserve the measured
        # advance as explicit position offsets instead of relying on whitespace.
        lead = s[: len(s) - len(s.lstrip())]
        offset = p.width(lead, pt, italic=italic) if lead else 0.0
        p.text(pos + offset, y + shift, s.strip(), pt, italic=italic)
        pos += advance + gap


def middle(p, curve, f1, f2):
    y, h = 73.0, 53.8
    tier(p, "Deficit dynamics", 71.1, 57.6)
    x, w = 10.5, 53.7
    card(p, x, y, w, h, "Transitions of a functional item")
    mixed_line(
        p,
        x + w / 2,
        81.75,
        7.1,
        [
            ("Current burden ", False, 0),
            ("f", True, 0),
            (" and age ", False, 0),
            ("t", True, 0),
            (" govern both rates", False, 0),
        ],
    )
    p.line(x + 7.65, 84.3, x + w - 7.65, 84.3, ARROW, 0.55)
    for xx in (x + 7.65, x + w - 7.65):
        arr(p, xx, 84.3, xx, 87.1, lw=0.55, scale=4.6)
    for xx, t, color in [
        (x + 7.65, "Intact\nitem (0)", BLUE),
        (x + w - 7.65, "Difficulty\n(1)", RED),
    ]:
        p.rect(xx - 6.25, 87.5, 12.5, 10.0, PAPER, color, 0.85, 1.0, 2)
        for j, part in enumerate(t.split("\n")):
            title(p, xx, 90.82 + j * 3.36, part, 7.1)
    a = x + 14.45
    b = x + w - 14.45
    arr(p, a, 90.55, b, 90.55, RED, 0.95, 6)
    arr(p, b, 94.5, a, 94.5, BLUE, 0.95, 6)
    p.text(x + w / 2, 88.0, "Onset D(f, t)", 7.45, "center", italic=True)
    p.text(x + w / 2, 97.1, "Recovery R(f, t)", 7.45, "center", italic=True)
    for xx, side in [(x + 7.65, 1), (x + w - 7.65, -1)]:
        route(
            p,
            [(xx, 98.0), (xx, 101.1), (xx + 6.0 * side, 101.1), (xx + 6.0 * side, 104.2)],
            RED,
            0.75,
        )
    p.text(x + w / 2, 101.15, "Death hazard h(f, t)", 7.1, "center", italic=True)
    p.rect(x + 8, 104.6, w - 16, 5.85, PAPER, RED, 0.75, 0.75, 2)
    title(p, x + w / 2, 107.5, "Confirmed death (absorbing)", 7.3)
    p.line(x + 1.8, 112.5, x + w - 1.8, 112.5, DIV, 0.55)
    # Real baseline-aligned subscripts, all at least 7 pt.
    for j, (upper, lower) in enumerate([("D", "d"), ("R", "r")]):
        terms = [
            ("log", False, 0),
            (" " + upper + "(f, t) = " + lower + "₀ + " + lower, True, 0),
            ("f", True, 1.05),
            (" f + " + lower, True, 0),
            ("t", True, 1.05),
            (" t", True, 0),
        ]
        mixed_line(p, x + w / 2, 116.25 + 5.8 * j, 8.5, terms)
    x, w = 66.65, 59.6
    card(p, x, y, w, h, "Age-dependent transition model", accent=True)
    p.text(x + 2, 81.75, "Conventional models", 7.5, bold=True)
    p.text(x + 2, 85.15, "A net slope combines onset and failed recovery.", 7.25)
    p.text(x + 2, 88.4, "A fixed-age step may omit deaths before 6 months.", 7.15)
    p.line(x + 1.65, 90.9, x + w - 1.65, 90.9, DIV, 0.6)
    p.text(x + 2, 93.65, "Eight matrix-exponential steps", 7.55, bold=True)
    for i in range(8):
        left = x + 2 + i * 6.95
        p.rect(left, 96, 6.12, 4.1, BG, BLUE, 0.53, 0.4, z=2)
        title(p, left + 3.06, 98.05, str(i + 1), 7.05)
    mixed_line(
        p,
        x + w / 2,
        103.2,
        8.25,
        [
            ("P(t₀ → t₁) = ", True, 0),
            ("∏ ", False, 0),
            ("exp", False, 0),
            ("[Q(f₀, tₘ) Δτ]", True, 0),
        ],
    )
    mixed_line(
        p,
        x + w / 2,
        106.95,
        7.25,
        [("m", True, 0), (" = 1 to 8       ", False, 0), ("Δτ = Δt / 8", True, 0)],
    )
    p.line(x + 1.65, 109.3, x + w - 1.65, 109.3, DIV, 0.6)
    for j, t in enumerate(
        [
            "Include early deaths in the risk set.",
            "Standardize by count (2, 3, ≥4) and disease type.",
            f"Resample households {BOOTSTRAP_REPS} times in paired draws.",
            "Combine by REML with modified Hartung–Knapp.",
        ]
    ):
        yy = 112.1 + 3.83 * j
        p.rect(x + 1.92, yy - 0.47, 0.94, 0.94, BLUE, z=3)
        p.text(x + 4, yy, t, 7.1)
    x, w = 128.7, 48.4
    card(p, x, y, w, h, "Zero-drift turning age")
    p.text(x + w / 2, 81.75, "Conceptual balance at fixed burden", 7.2, "center", italic=True)
    l, r = x + 4, x + w - 3.3
    yy = 107.1
    hh = 21.6
    mid = (l + r) / 2
    assert np.isclose(f1[len(f1) // 2], f2[len(f2) // 2])
    cross = yy - hh * f1[len(f1) // 2]
    arr(p, l, yy, r + 1, yy, lw=0.65)
    arr(p, l, yy, l, yy - hh - 1, lw=0.65)
    p.line(mid, yy, mid, cross, ARROW, 0.6, (0, (2, 2)))
    for val, color in [(f1, RED), (f2, BLUE)]:
        p.ax.plot(l + (r - l) * curve, yy - hh * val, color=color, lw=1.25, zorder=3)
    p.dot(mid, cross, ARROW, "o", 4.6, PAPER, 0.6, z=4)
    for xx, t in [(l + 10.2, "Net recovery"), (r - 9.0, "Net decline")]:
        p.text(xx, 86.5, t, 7.1, "center", bold=True)
    for xx, t in [(l + 6.9, "v < 0"), (r - 6.9, "v > 0")]:
        p.text(xx, 96.1, t, 7.5, "center", italic=True)
    p.text(mid, 109.55, "t*", 8.0, "center", italic=True)
    p.text(r + 0.25, 109.55, "Age", 7.2, "right")
    p.line(x + 3, 113.95, x + 9, 113.95, RED, 1.25)
    p.text(x + 10.4, 113.95, "Onset flux (1 − f)D(f, t)", 7.35)
    p.line(x + 3, 117.6, x + 9, 117.6, BLUE, 1.25)
    p.text(x + 10.4, 117.6, "Recovery flux fR(f, t)", 7.35)
    p.line(x + 1.5, 119.98, x + w - 1.5, 119.98, DIV, 0.55)
    p.text(x + w / 2, 123.12, "At t*,  v = (1 − f)D − fR = 0", 7.95, "center", italic=True)
    for mid in (65.43, 127.47):
        arr(p, mid - 1.0, 97.8, mid + 1.0, 97.8, scale=4.0)


def lower(p, hist, ops, a):
    tier(p, "Longitudinal design", 130.4, 53.4)
    x, y, w, h = 10.5, 132.15, 69.7, 49.9
    card(p, x, y, w, h, "Three-wave landmark design")
    title(
        p,
        x + w / 2,
        141.0,
        f"{a.landmark_adults.sum():,} adults  ·  {a.landmarks.sum():,} landmarks",
        7.65,
    )
    times = [x + 4.8, x + 24.8, x + 44.8, x + 64.8]
    for i, xx in enumerate(times):
        p.dot(xx, 148.6, BLUE if i < 3 else PAPER, "o", 4.8, BLUE, 0.9)
        p.text(xx, 145.54, ["t₀", "t₁", "t₂", "t₃"][i], 7.65, "center", italic=True)
        if i:
            arr(p, times[i - 1] + 1.3, 148.6, xx - 1.3, 148.6, ARROW, 0.65)
    for i, s in enumerate(["History", "Outcome", "4-year extension"]):
        p.text((times[i] + times[i + 1]) / 2, 151.5, s, 7.05, "center")
    p.line(x + 1.7, 153.55, x + w - 1.7, 153.55, DIV, 0.5)
    title(p, x + 16.9, 156.15, "Item history (t₀ → t₁)", 7.25)
    title(p, x + 51.5, 156.15, "Transition after t₁", 7.25)
    for i, (codes, status, event) in enumerate(hist):
        yy = 160.05 + 3.5 * i
        p.text(x + 2.0, yy, codes, 7.25, bold=True)
        p.text(x + 10.5, yy, status, 7.2)
        arr(p, x + 31, yy, x + 34.6, yy, RED if i < 2 else BLUE, 0.65, 4.1)
        p.text(x + 36, yy, event, 7.05)
        p.text(x + 59.55, yy - 0.15, "D" if i < 2 else "R", 7.8, italic=True)
        p.text(x + 61.75, yy + 0.72, ["new", "rec", "new", "pers"][i], 7.0)
    p.line(x + 1.7, 172.6, x + w - 1.7, 172.6, DIV, 0.5)
    title(p, x + w / 2, 174.95, "Depressive symptoms from t₀ to t₁", 7.35)
    p.text(x + w / 2, 178.7, "Low → high (onset)      High → low (remission)", 7.35, "center")
    x, w = 82.75, 94.35
    arr(p, 80.45, 154.0, 82.5, 154.0, scale=4.1)
    card(p, x, y, w, h, "Time-varying histories, interventions and outcomes")
    xx = [x + 6.7, x + 26.7, x + 46.7, x + 66.7, x + 86.7]
    cy = 143.5
    for i, loc in enumerate(xx):
        col = BLUE if i in (1, 3) else ARROW
        p.rect(loc - 4.35, cy - 2.55, 8.7, 5.1, PAPER, col, 0.75, 0.85, 2)
        title(p, loc, cy, ["L₁", "A₁", "L₂", "A₂", "Y"][i], 8.05)
        if i:
            arr(p, xx[i - 1] + 4.62, cy, loc - 4.6, cy)
    for j in (1, 3):
        loc = xx[j]
        p.text(loc + 8.0, 149.2, ["C₁", "C₂"][j // 2], 7.5, "center", True)
        route(p, [(loc, 146.3), (loc, 149.2), (loc + 5.55, 149.2)], ARROW, 0.55)
        route(
            p,
            [
                (loc - 20, 146.3),
                (loc - 20, 151.32),
                (loc + 3.7, 151.32),
                (loc + 3.7, 149.2),
                (loc + 5.55, 149.2),
            ],
            ARROW,
            0.5,
        )
    p.text(
        x + w / 2,
        154.15,
        "L, health history     A, symptoms     C, censoring     Y, outcome",
        7.2,
        "center",
    )
    p.line(x + 1.6, 156.48, x + w - 1.6, 156.48, DIV, 0.5)
    title(p, x + 24.45, 159.1, "Symptom interventions", 7.45)
    title(p, x + 73.35, 159.1, "Competing outcomes", 7.45)
    for i, r in enumerate(ops):
        yy = 163.5 + 4.26 * i
        p.text(x + 1.75, yy, r[0], 7.25)
        p.line(x + 44.7, yy, x + 46.45, yy, ARROW, 0.55)
    p.line(x + 46.45, 163.5, x + 46.45, 176.28, ARROW, 0.55)
    arr(p, x + 46.45, 169.89, x + 51.45, 169.89, ARROW, 0.8, 5.6)
    for i, (s, col) in enumerate(
        [
            ("Alive and independent", BLUE),
            ("Alive with functional limitation", ARROW),
            ("Deceased", RED),
        ]
    ):
        v = 165.35 + i * 4.55
        p.dot(x + 53.5, v, col, ["o", "s", "^"][i], 3.8)
        p.text(x + 55.65, v, s, 7.35)
    p.text(
        x + w / 2,
        179.5,
        "Stabilized weights account for time-varying censoring.",
        7.05,
        "center",
        italic=True,
    )


def build():
    DATA.mkdir(exist_ok=True, parents=True)
    a, items, rows, other, examples, curve, f1, f2, hist, ops, n_countries = backing()
    p = Plate(185)
    top(p, a, items, rows, other, examples, n_countries)
    middle(p, curve, f1, f2)
    lower(p, hist, ops, a)
    for xx, yy in [(93, 69.55), (95, 128.82)]:
        arr(p, xx, yy, xx, yy + 1.35, lw=0.6, scale=4.0)
    result = p.save(STEM)
    assert not result["overlap"] and not result["clip"]
    return result


if __name__ == "__main__":
    build()
