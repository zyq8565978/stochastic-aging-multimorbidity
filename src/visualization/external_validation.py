"""External replication of the functional index and grip analysis in KLoSA."""

from src.config import OUTPUT_DIR as OUT, BOOTSTRAP_REPS
import numpy as np
from .chart_elements import Page, STYLE, BLUE, TEAL, RED, GOLD, INK, SUB
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

STEM = "KLoSA_validation"
PALE = "#F0F5F8"


def forest(p, x, top, w, pitch, title, series, unit=1, zero=False):
    """Horizontal point intervals, all endpoints inside a data-dependent axis."""
    rows = len(series[0][0])
    p.text(x + w / 2, top - 3, title, 7.1, INK, "center", True)
    ax = p.axes(x, top, w, pitch * rows)
    ax.set_ylim(rows - 0.5, -0.5)
    ax.set_yticks([])
    ax.grid(axis="x")
    ax.patch.set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3, steps=[1, 2, 2.5, 5, 10]))
    coords = [0.0] if zero else []
    for h, (vals, color, symbol) in enumerate(series):
        off = 0.22 * (h - (len(series) - 1) / 2)
        for i, r in enumerate(vals):
            m = unit * r["estimate"]
            lo, hi = (unit * v for v in r["ci95"])
            coords.extend([lo, m, hi])
            y = i + off
            ax.plot([lo, hi], [y, y], lw=0.8, c=color, solid_capstyle="butt")
            ax.plot([lo, hi], [y, y], ls="none", marker="|", ms=3.2, c=color, mew=0.65)
            ax.plot(m, y, marker=symbol, ms=3.9, mfc=color, mec="white", mew=0.4, linestyle="none")
    pad = 0.065 * np.ptp(coords)
    ax.set_xlim(min(coords) - pad, max(coords) + pad)
    if zero:
        ax.axvline(0, c=SUB, ls=(0, (3, 3)), lw=0.75, zorder=1)


def labels(p, names, y, h):
    for i, name in enumerate(names):
        if i % 2 == 0:
            p.rect(3.6, y + h * i, 182.7, h, PALE)
        p.text(4.3, y + h * (i + 0.5), name, 7.3, INK, bold=True)


def render(z):
    k = z["grip_validation"]["klosa"]
    d = k["death"]
    u = k["audit"]
    a = u["korea"]
    alt = u["cognitive_rebuild"]
    with mpl.rc_context(STYLE):
        p = Page(242)
        p.title(3.6, 5, "A", "Mortality follow-up and cognitive coverage")
        p.text(186, 5, "KLoSA    /    Waves 3–8    /    2010–2020", 7.0, SUB, "right")
        p.line(3.6, 9, 186.3, 9)
        p.text(4, 14, "Analysis set", 7.3, SUB, bold=True)
        for i, h in enumerate(
            ["Intervals", "Deaths", "Cognitive scores in wave 5", "Classified intervals"]
        ):
            p.text([70, 93, 147, 185][i], 14, h, 7.05, SUB, "right", True)
        rows = [
            (
                "Original death window",
                d["old_intervals"],
                d["old_deaths"],
                alt["w5_before"]["n"],
                d["old_classified"],
            ),
            (
                "Restored early deaths",
                d["intervals"],
                d["deaths"],
                alt["w5_before"]["n"],
                a["classified"]["intervals"],
            ),
            (
                "Rebuilt cognitive scores",
                d["intervals"],
                d["deaths"],
                alt["w5_after"]["n"],
                u["function_native"]["classified"]["intervals"],
            ),
        ]
        for j, (lab, n, e, m, c) in enumerate(rows):
            y = 20.5 + j * 6.9
            if j != 1:
                p.rect(3.6, y - 3.3, 182.7, 6.6, PALE)
            p.text(4, y, lab, 7.25, INK, bold=(j == 1))
            for x, t in zip(
                [70, 93, 147, 185],
                [f"{n:,}", f"{e:,}", f"{m:,} of {alt['w5_after']['denom']:,}", f"{c:,}"],
            ):
                p.text(x, y, t, 7.3, INK, "right", j == 1)
        p.foot(
            41,
            f"Deaths within six months were restored ({d['early_recovered']:,}). The visit interval remains 0.5–4.5 years. Deaths are eligible from the start of follow-up.",
        )
        p.foot(
            46,
            "Cognitive scores were reconstructed from 19 item fields in waves 3–7 and matched the corresponding survey totals.",
        )
        p.line(3.6, 50.5, 186.3, 50.5)
        p.title(3.6, 56, "B", "Ten-item assistance index at age 70")
        p.key(96, 56, "Core cognitive scores", BLUE, "o")
        p.key(138, 56, "Rebuilt cognitive scores", RED, "s")
        groups = ["G0", "G1", "G2", "G3", "PP", "PC", "edu1", "edu23"]
        labels(p, groups[:6] + ["Low edu.", "Mid/high edu."], 69, 7.8)
        axes = [
            ("D70", "Damage", 1000),
            ("R70", "Repair", 1000),
            ("h70", "Mortality", 1000),
            ("delta_f", r"Feedback $\Delta_f$", 1),
            ("kappa70", r"$\kappa$ (yr$^{-1}$)", 1),
            ("tau70", r"$\tau$ (yr)", 1),
        ]
        for i, (m, lab, scale) in enumerate(axes):
            forest(
                p,
                25 + i * 27.45,
                69,
                23.6,
                7.8,
                lab,
                [
                    ([k[b]["models"][g][m] for g in groups], co, sh)
                    for b, co, sh in [("function", BLUE, "o"), ("function_native", RED, "s")]
                ],
                scale,
            )
        p.foot(
            141,
            "Annual rates at f = 0.20 are multiplied by 1,000. Local recovery is evaluated at the lowest stable equilibrium.",
        )
        p.foot(
            146,
            "PP and PC exclude the third domain. G2 includes these subgroups and G3. Education strata span all morbidity groups.",
        )
        p.line(3.6, 151, 186.3, 151)
        p.title(3.6, 156.5, "C", "Difference in annual grip change")
        p.text(185, 156.5, "kg per year", 7.2, SUB, "right")
        keys = [
            ("grip", "Unweighted", BLUE, "o"),
            ("ipw", "Repeat-assessment IPW", TEAL, "s"),
            ("gap4", "Four-year pairs", GOLD, "D"),
            ("grip_native", "Rebuilt cognition", RED, "^"),
        ]
        for xx, (_, lab, color, sh) in zip([5, 42, 104, 146], keys):
            p.key(xx, 163.5, lab, color, sh)
        comparisons = ["PP_G0", "PP_G1", "PP_PC", "PP_2+_G1_hist", "PP_2+_PC_2+"]
        labels(
            p,
            ["PP − G0", "PP − G1", "PP − PC", "PP (≥2) − G1 (history)", "PP (≥2) − PC (≥2)"],
            173,
            8.7,
        )
        forest(
            p,
            52,
            173,
            78,
            8.7,
            "Grip slope difference",
            [
                ([k[key]["contrasts"][g]["slope"] for g in comparisons], color, sh)
                for key, lab, color, sh in keys
            ],
            zero=True,
        )
        p.text(185, 170, "Unweighted difference [95% CI]", 7.15, INK, "right", True)
        for i, g in enumerate(comparisons):
            r = k["grip"]["contrasts"][g]["slope"]
            lo, hi = r["ci95"]
            p.text(
                185,
                173 + (i + 0.5) * 8.7,
                f"{r['estimate']:.3f}  [{lo:.3f}, {hi:.3f}]".replace("-", "−"),
                7.3,
                INK,
                "right",
            )
        p.foot(
            226,
            "The first three contrasts use current disease reports. The lower two retain past diagnoses and require at least two physical diseases.",
        )
        p.foot(
            231,
            "Grip slopes adjust for initial strength, age, sex and education. IPW uses the inverse probability of survival with an observed repeat measure.",
        )
        p.foot(
            236,
            f"Intervals use {BOOTSTRAP_REPS} household bootstrap refits. The Korean cohort is an independent analysis and does not enter pooled estimates.",
        )
        path = OUT / "figures_supp" / STEM
        path.parent.mkdir(exist_ok=True)
        p.fig.savefig(path.with_suffix(".png"), dpi=300, metadata={"Software": "Matplotlib"})
        p.fig.savefig(
            path.with_suffix(".pdf"),
            metadata={"Title": "KLoSA external validation", "CreationDate": None, "ModDate": None},
        )
        plt.close(p.fig)
