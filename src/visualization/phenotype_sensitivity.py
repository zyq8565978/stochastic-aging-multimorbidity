"""Supplementary sensitivity panels. All quantities are read from aggregate output."""

from .chart_elements import (
    BLUE,
    CS,
    GOLD,
    INK,
    MaxNLocator,
    Page,
    RED,
    STYLE,
    SUB,
    TEAL,
    VIOLET,
    estimate_ci,
    forest,
    mpl,
    np,
    plt,
    ref,
    whisk,
)
from src.config import OUTPUT_DIR as OUT
from src.harmonization.cohort_setup import CORE
from scipy.special import logit

BAND = "#F0F5F8"
colors = [BLUE, GOLD, RED, TEAL, VIOLET]
shapes = ["o", "s", "^", "v", "D"]
names = ["S0 clean", "G1", "PP 2+", "PC 2+", "G3 2+"]
agebands = ["50-59", "60-69", "70-79", "80-84", "85+"]


def labels(p, y):
    for i, t in enumerate(names):
        p.key(56 + 26 * i, y, t, colors[i], shapes[i])


def save(p, name):
    base = OUT / "figures_supp" / name
    p.fig.savefig(
        base.with_suffix(".pdf"),
        metadata={"Title": name.replace("_", " "), "CreationDate": None, "ModDate": None},
    )
    p.fig.savefig(base.with_suffix(".png"), dpi=300)
    plt.close(p.fig)


def forest_axis(p, box, stats, center=True):
    ax = p.axes(*box)
    forest(ax, stats, 4, (0,) if center else ())
    ax.set_ylim(box[3], 0)
    ax.patch.set_visible(False)
    return ax


def fig1(z):
    p = Page(215)
    p.title(3.6, 5, "A", "Mutually exclusive groups and observed follow-up")
    p.text(4, 13, "Group", 7.2, bold=True)
    p.text(37, 13, "Physical conditions", 7.2, bold=True)
    p.text(76, 13, "Depressive symptoms", 7.2, bold=True)
    p.text(116, 13, "Low cognition", 7.2, bold=True)
    p.text(150, 13, "Visit intervals", 7.2, bold=True)
    for i, g in enumerate(CORE):
        y = 19 + 5.5 * i
        if not i % 2:
            p.rect(3.5, y - 2.65, 183, 5.3, BAND)
        p.key(5.7, y, names[i], colors[i], shapes[i])
        p.text(37, y, "0–1" if i == 0 else "≥2")
        p.text(76, y, "Positive" if i in (2, 4) else "Negative")
        p.text(116, y, "Positive" if i >= 3 else "Negative")
        cnt = sum(z["cohorts"][c]["audit"]["states"][g]["visits"] for c in CS)
        p.text(150, y, f"{cnt:,}", 7.1, bold=True)
    p.foot(
        48,
        "Groups are assigned at each origin. Other low-burden states and unclassified origins are tabulated separately.",
    )
    for j, c in enumerate(CS):
        x = 24 + j * 32.7
        p.text(x + 15.2, 55, c.upper(), 7.6, INK, "center", True)
        data = z["cohorts"][c]["validation"]["support"]["age_group"]
        for k, band in enumerate(agebands):
            p.text(x + 3.12 + k * 6.26, 60, ["50", "60", "70", "80", "85+"][k], 6.7, SUB, "center")
            for i, g in enumerate(CORE):
                t = next(a for a in data if a["age"] == band and a["group"] == g)
                y = 63 + i * 5.25
                u = x + k * 6.26
                if j == 0 and k == 0:
                    p.text(4, y + 2.5, names[i], 7)
                num = t["visit_people"]
                col = (
                    ("#D4E8F1" if num < 500 else "#76B6CF" if num < 1500 else "#16638A")
                    if t["dense"]
                    else "#F7E3CA"
                )
                p.rect(u, y, 5.98, 5, col)
                if not t["dense"]:
                    p.text(u + 3, y + 2.5, "×", 8, RED, "center", True)
    for i, (col, title) in enumerate(
        [
            ("#D4E8F1", "100–499"),
            ("#76B6CF", "500–1,499"),
            ("#16638A", "≥1,500"),
            ("#F7E3CA", "Sparse"),
        ]
    ):
        x = 62 + i * 26
        p.rect(x, 92.7, 4.5, 2.8, col)
        p.text(x + 6, 94, title, 6.8)
    p.text(4, 94, "People with a follow-up visit", 7, INK, bold=True)
    p.foot(
        100,
        "Columns start at ages 50, 60, 70, 80 and 85 years. Blue cells require ≥100 people, ≥50 changes and ≥10 intervals in each direction.",
    )
    p.line(3.5, 104, 186, 104)
    p.title(3.6, 110, "B", "Local dynamics at age 70")
    labels(p, 110)
    rows = (*CS, "meta")
    step = 12.4
    top = 124
    for i, c in enumerate(rows):
        y = top + (i + 0.5) * step
        if i == 5 or not i % 2:
            p.rect(3.5, y - step / 2, 183, step, "#DEEFF4" if i == 5 else BAND)
        p.text(4, y, "Pooled" if i == 5 else c.upper(), 7.2, INK, bold=i == 5)
    for j, (key, title) in enumerate(
        [
            ("D70", "Damage D (per year)"),
            ("R70", "Repair R (per year)"),
            ("tau70", "Return time τ (years)"),
        ]
    ):
        series = [
            [(z["meta"] if c == "meta" else z["cohorts"][c])["ode"]["models"][g][key] for g in CORE]
            for c in rows
        ]
        x = 24 + j * 55
        p.text(x + 25, 119, title, 7.6, INK, "center", True)
        a = forest_axis(p, [x, top, 50, step * 6], sum(series, []), False)
        for i, row in enumerate(series):
            for k, est in enumerate(row):
                whisk(a, est, step * (i + 0.5) + 2.42 * (k - 2), colors[k], shapes[k], 3.9)
    p.foot(
        206,
        "Damage and repair are evaluated at f = 0.20. Return time is evaluated at the lowest stable root of the frozen-age drift.",
    )
    p.foot(
        211,
        "Whiskers show 95% household bootstrap intervals by cohort and modified Hartung–Knapp intervals for REML estimates.",
    )
    save(p, "design_support_and_DR_kappa")


def fig2(z):
    p = Page(241)
    p.title(3.6, 5, "A", "Rates and drift by age")
    labels(p, 5)
    age = np.linspace(50, 89.95, 401)
    fi = np.linspace(0.003, 0.65, 801)
    for j, c in enumerate(CS):
        x = 17 + j * 34.2
        p.text(x + 14.4, 13, c.upper(), 7.8, INK, "center", True)
        s = z["cohorts"][c]
        for i, title in enumerate(["Damage D", "Repair R", "Drift v", "Nullcline f"]):
            y = 17 + 23 * i
            ax = p.axes(x, y, 29.5, 19)
            if j == 0:
                ax.set_ylabel(title, fontsize=7.1)
            ax.set_xlim(50, 90)
            ax.set_xticks([50, 60, 70, 80, 90])
            if i != 3:
                ax.tick_params(labelbottom=False)
            ax.tick_params(axis="both", labelsize=6)
            ax.set_ylim(*[(0, 0.23), (0, 0.77), (-0.14, 0.14), (0, 0.65)][i])
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.grid(axis="y")
            if j:
                ax.tick_params(labelleft=False)
            if i == 2:
                ref(ax, 0, False)
            for k, g in enumerate(CORE):
                t = s["ode"]["models"][g]
                d0, df, dt, r0, rf, rt = [
                    t[q]["estimate"] for q in ["d0", "df", "dt", "r0", "rf", "rt"]
                ]
                D = np.exp(d0 + 0.2 * df + dt * age)
                R = np.exp(r0 + 0.2 * rf + rt * age)
                alive = np.zeros(len(age), bool)
                cells = s["validation"]["support"]["cells"]
                for h, band in enumerate(agebands):
                    if band not in s["validation"]["support"]["dense_limit"][g]["bands"]:
                        continue
                    alive |= (age >= [50, 60, 70, 80, 85][h]) & (age < [60, 70, 80, 85, 90][h])
                if i < 3:
                    v = [D, R, 0.8 * D - 0.2 * R][i]
                    ax.plot(age, np.where(alive, v, np.nan), c=colors[k], lw=1.0)
                else:
                    # Draw the nullcline only inside actually supported age × f cells.
                    if t["t20"].get("status"):
                        continue
                    xx = (logit(fi) - d0 + r0 - (df - rf) * fi) / (dt - rt)
                    ok = np.zeros(len(fi), bool)
                    for cell in cells:
                        if cell["group"] != g or not cell["dense"]:
                            continue
                        h = agebands.index(cell["age"])
                        ok |= (
                            (fi >= cell["f_lo"])
                            & (fi < (cell["f_hi"] or 1.0))
                            & (xx >= [50, 60, 70, 80, 85][h])
                            & (xx < [60, 70, 80, 85, 90][h])
                        )
                    ax.plot(np.where(ok, xx, np.nan), fi, c=colors[k], lw=1.05)
    p.text(100, 116, "Age (years)", 7.1, INK, "center")
    p.foot(
        122,
        "Annual rates and drift at f = 0.20 are limited to supported age bands. Nullclines show zero drift only in dense age × f cells.",
    )
    p.foot(
        127,
        "Nullclines with unstable age ratios are omitted. The 85+ band ends at 90 in this display. Zero drift does not imply onset.",
    )
    p.line(4, 131, 186, 131)
    p.title(3.6, 137, "B", "Contrasts across five cohorts at age 70")
    groups = ["G1_S0_clean", "PP_2+_S0_clean", "PP_2+_G1", "PC_2+_G1", "G3_2+_G1", "PP_2+_PC_2+"]
    labs = [
        "G1 − S0 clean",
        "PP 2+ − S0 clean",
        "PP 2+ − G1",
        "PC 2+ − G1",
        "G3 2+ − G1",
        "PP 2+ − PC 2+",
    ]
    for i, txt in enumerate(labs):
        if i % 2 == 0:
            p.rect(3.6, 151 + i * 6.1, 182.8, 6.1, BAND)
        p.text(4, 154 + i * 6.1, txt, 7.1)
    for j, (key, title) in enumerate(
        [
            ("D70", "Damage difference"),
            ("R70", "Repair difference"),
            ("kappa70", "Return-rate difference"),
            ("delta_f", "Feedback difference"),
        ]
    ):
        stats = [z["meta"]["ode"]["contrasts"][k][key] for k in groups]
        x = 42 + j * 36.8
        p.text(x + 16.6, 146, title, 7.0, INK, "center", True)
        ax = forest_axis(p, [x, 151, 32.0, 36.6], stats)
        ax.xaxis.set_major_locator(MaxNLocator(3, min_n_ticks=2, prune="both"))
        for i, t in enumerate(stats):
            whisk(ax, t, 3 + i * 6.1, BLUE, "D", 4.4)
    p.title(3.6, 199, "C", "Individual education within physical multimorbidity")
    p.text(
        4,
        206,
        "Low minus middle or high education, standardized to the same physical conditions and group distribution",
        7.1,
        SUB,
    )
    for j, (key, title) in enumerate(
        [("D70", "Damage D"), ("R70", "Repair R"), ("delta_f", "Feedback Δf")]
    ):
        x = 5 + 62 * j
        est = z["meta"]["adjust_state"]["contrasts"]["edu1_edu23"][key]
        p.text(x, 213, title, 7.1, INK, bold=True)
        p.text(x, 220, estimate_ci(est, 3), 8.1, TEAL, bold=True)
    p.foot(
        230,
        "Panel B uses time-varying transition rates. Panel C uses the covariate-adjusted one-way model. Intervals are modified HK 95% CIs.",
    )
    p.foot(
        235,
        "D and R are evaluated at f = 0.20. The return rate is evaluated at equilibrium. Feedback is the log-rate slope difference.",
    )
    save(p, "dynamics_nullclines_and_edu")


def fig4(z):
    p = Page(210)
    p.title(3.6, 5, "A", "Annual change in measured grip strength")
    styles = [
        ("grip", "Observed", BLUE, "o"),
        ("ipw", "Retest IPW", TEAL, "D"),
        ("gap2", "2-year", GOLD, "s"),
        ("gap4", "4-year", RED, "^"),
    ]
    for j, (_, title, color, mark) in enumerate(styles):
        p.key(92 + 24 * j, 5, title, color, mark)
    rows = ["hrs", "elsa", "share", "charls", "meta", "klosa"]
    top = 22
    step = 12.8
    for i, c in enumerate(rows):
        if not i % 2:
            p.rect(3.6, top + step * i, 182.8, step, "#DDEFF4" if c == "meta" else BAND)
        p.text(
            4,
            top + step * (i + 0.5),
            ("Pooled" if i == 4 else "KLoSA" if i == 5 else c.upper()),
            7.2,
            INK,
            bold=i == 4,
        )
    for i, k in enumerate(["PP_G0", "PP_G1", "PP_PC"]):
        x = 24 + i * 55
        p.text(x + 25, 14, k.replace("_", " − "), 8.2, INK, "center", True)
        p.text(x + 25, 18.5, "Slope difference (kg/year)", 6.9, SUB, "center")
        pts = []
        for j, c in enumerate(rows):
            t = z["grip_meta"] if c == "meta" else z["grip_validation"][c]
            for h, (b, _, col, mk) in enumerate(styles):
                if b in t and k in t[b]["contrasts"]:
                    pts.append(
                        (t[b]["contrasts"][k]["slope"], step * (j + 0.5) + (h - 1.5) * 3, col, mk)
                    )
        ax = forest_axis(p, [x, top, 49, step * 6], [a[0] for a in pts])
        for pt, y, color, mk in pts:
            whisk(ax, pt, y, color, mk, 4)
    p.foot(
        107,
        "Negative values indicate a faster decline in PP. Retest weights include both survival and availability for repeat measurement.",
    )
    p.foot(
        112,
        "The 2-year pool includes SHARE and CHARLS only. Other pools include four cohorts. KLoSA is an independent comparison.",
    )
    p.line(4, 117, 186, 117)
    p.title(3.6, 123, "B", "Triangulation across functional outcomes")
    p.key(99, 123, "Basic ADL", TEAL, "s")
    p.key(132, 123, "Equal domain weights", BLUE, "o")
    groups = ["PP_G0", "PP_G1_orig", "PP_PC", "G1_S0_clean", "PP_2+_G1", "PC_2+_G1", "PP_2+_PC_2+"]
    labs = [
        "PP − G0",
        "PP − G1",
        "PP − PC",
        "G1 − S0 clean",
        "PP 2+ − G1",
        "PC 2+ − G1",
        "PP 2+ − PC 2+",
    ]
    y0 = 137
    step = 7.1
    for i, g in enumerate(groups):
        if not i % 2:
            p.rect(3.5, y0 + step * i, 183, step, BAND)
        p.text(4, y0 + step * (i + 0.5), labs[i], 7.2)
    for i, (k, t) in enumerate(
        [("D70", "Damage D (per year)"), ("R70", "Repair R (per year)"), ("delta_f", "Feedback Δf")]
    ):
        x = 42 + i * 49.5
        p.text(x + 22, 132, t, 7.3, INK, "center", True)
        r = [
            (z["meta"][b]["contrasts"][g][k], step * (j + 0.5) + dy, col, mk)
            for b, dy, col, mk in [("badl", -1.45, TEAL, "s"), ("equal", 1.45, BLUE, "o")]
            for j, g in enumerate(groups)
        ]
        ax = forest_axis(p, [x, y0, 44, step * len(groups)], [s[0] for s in r])
        for t, y, col, mk in r:
            whisk(ax, t, y, col, mk, 4.4)
    p.foot(
        195,
        "Basic ADL uses the one-way integral model. The domain-weighted index uses time-varying rates. Both use all five cohorts.",
    )
    p.foot(
        200,
        "PP and PC require at least one physical condition. The 2+ contrasts retain prior diagnoses and require at least two conditions.",
    )
    p.foot(
        205,
        "Intervals are household bootstrap 95% CIs within cohorts and modified Hartung–Knapp 95% CIs across cohorts.",
    )
    save(p, "objective_grip_and_badl_triangulation")


def render(z):
    with mpl.rc_context(STYLE):
        fig1(z)
        fig2(z)
        fig4(z)
