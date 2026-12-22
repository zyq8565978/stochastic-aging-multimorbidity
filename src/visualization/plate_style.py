"""Shared millimetre coordinates for editable PDF, SVG and print PNG exports."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib import font_manager as fm
from matplotlib.text import Text
from PIL import Image
from src.config import OUTPUT_DIR

DATA = OUTPUT_DIR / "source_data"


def serif_family():
    """Use installed fonts, including platform-specific system directories."""

    def known(family):
        try:
            fm.findfont(fm.FontProperties(family=family), fallback_to_default=False)
        except ValueError:
            return False
        return True

    preferred = "Times New Roman"
    if not known(preferred):
        for path in fm.findSystemFonts():
            if not Path(path).stem.lower().startswith(("times", "tnr")):
                continue
            try:
                if fm.FontProperties(fname=path).get_name() == preferred:
                    fm.fontManager.addfont(path)
            except (OSError, RuntimeError):
                continue
    return next(name for name in (preferred, "Liberation Serif", "DejaVu Serif") if known(name))


FAMILY = serif_family()
# Keep labels inside the design boxes when substituting a wider font.
TYPE_SCALE = {"Times New Roman": 1.0, "Liberation Serif": 0.97, "DejaVu Serif": 0.78}[FAMILY]

mpl.rcParams.update(
    {
        "font.family": [FAMILY],
        "font.serif": [FAMILY],
        "font.size": 7.5,
        "mathtext.fontset": "custom",
        "mathtext.rm": FAMILY,
        "mathtext.it": FAMILY + ":italic",
        "mathtext.bf": FAMILY + ":bold",
        "mathtext.fallback": None,
        "svg.fonttype": "none",
        "svg.hashsalt": "stochastic-aging-mm",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "text.usetex": False,
        "text.hinting": "none",
        "text.hinting_factor": 8,
        "savefig.bbox": None,
        "savefig.facecolor": "white",
        "lines.solid_capstyle": "butt",
        "axes.unicode_minus": True,
    }
)
BLUE = "#2B5B84"
RED = "#B84A39"
GREEN = "#1B7F5C"
GOLD = "#C68B2C"
PURPLE = "#6A4C93"
INK = "#000000"


class Plate:
    def __init__(self, height):
        self.h = float(height)
        self.w = 180.0
        self.fig = plt.figure(
            figsize=(180 / 25.4, height / 25.4), dpi=300, facecolor="white", layout=None
        )
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, 180), ylim=(height, 0))
        self.ax.axis("off")
        self.ax.set_autoscale_on(False)

    def text(
        self, x, y, s, size=7.5, ha="left", bold=False, italic=False, rotation=0, va="center", **kw
    ):
        assert size >= 7
        opts = dict(
            fontsize=size * TYPE_SCALE,
            fontfamily=FAMILY,
            weight="bold" if bold else "normal",
            style="italic" if italic else "normal",
            ha=ha,
            va=va,
            rotation=rotation,
            color=INK,
            zorder=10,
            linespacing=1.03,
            clip_on=False,
            parse_math=False,
        )
        opts.update(kw)
        return self.ax.text(x, y, str(s), **opts)

    def width(self, s, size=7.5, bold=False, italic=False):
        fp = fm.FontProperties(
            family=FAMILY,
            size=size * TYPE_SCALE,
            weight="bold" if bold else "normal",
            style="italic" if italic else "normal",
        )
        render = self.fig.canvas.get_renderer()
        return (
            max(render.get_text_width_height_descent(t, fp, False)[0] for t in str(s).split("\n"))
            * 25.4
            / self.fig.dpi
        )

    def line(self, x1, y1, x2, y2, color=INK, lw=0.6, ls="-", z=2, **kw):
        return self.ax.plot([x1, x2], [y1, y2], c=color, lw=lw, ls=ls, zorder=z, **kw)[0]

    def dot(self, x, y, color=BLUE, marker="o", size=4, edge=None, lw=0.5, z=4, **kw):
        return self.ax.plot(
            [x],
            [y],
            ls="none",
            marker=marker,
            ms=size,
            mfc=color,
            mec=(color if edge is None else edge),
            mew=lw,
            zorder=z,
            **kw,
        )[0]

    def rect(self, x, y, w, h, fill="white", edge="none", lw=0.5, r=0, z=0, **kw):
        opts = dict(facecolor=fill, edgecolor=edge, lw=lw, zorder=z, **kw)
        q = (
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=" + str(r), **opts)
            if r
            else Rectangle((x, y), w, h, **opts)
        )
        self.ax.add_patch(q)
        return q

    def measure(self):
        self.fig.canvas.draw()
        ren = self.fig.canvas.get_renderer()
        labels = []
        problems = []
        cuts = []
        for artist in self.fig.findobj(Text):
            if not artist.get_visible() or not artist.get_text().strip():
                continue
            x, y, u, v = artist.get_window_extent(ren).extents * 25.4 / self.fig.dpi
            y, v = self.h - v, self.h - y
            size = artist.get_fontsize()
            assert (
                size >= 7 * TYPE_SCALE - 1.0e-8
                and artist.get_fontfamily() == [FAMILY]
                and mpl.colors.to_hex(artist.get_color()) == INK
            )
            k = len(labels)
            for j, rec in enumerate(labels):
                a, b, c, d = rec["bbox_mm"]
                dx = min(u, c) - max(x, a)
                dy = min(v, d) - max(y, b)
                if dx > 1.0e-6 and dy > 1.0e-6:
                    problems.append([j, k, round(dx, 4), round(dy, 4)])
            if min(x, y, 180 - u, self.h - v) < 0:
                cuts.append(k)
            labels.append(
                dict(
                    text=artist.get_text(),
                    pt=size,
                    bbox_mm=[x, y, u, v],
                    weight=artist.get_weight(),
                )
            )
        return dict(
            labels=labels,
            count=len(labels),
            min_pt=min(t["pt"] for t in labels),
            width=180,
            height=self.h,
            overlap=problems,
            clip=cuts,
        )

    def save(self, stem):
        """Report any protruding labels and write the three graphics formats."""
        target = OUTPUT_DIR / "figures"
        target.mkdir(parents=True, exist_ok=True)
        out = target / stem
        try:
            qa = self.measure()
            if qa["overlap"] or qa["clip"]:
                raise ValueError(
                    f"Inspect {stem} text layout with {FAMILY}: {qa['overlap']}, {qa['clip']}"
                )
            self.fig.savefig(
                out.with_suffix(".pdf"),
                metadata={"Title": stem.replace("_", " "), "CreationDate": None, "ModDate": None},
            )
            self.fig.savefig(
                out.with_suffix(".svg"), metadata={"Date": None, "Creator": "Matplotlib"}
            )
            self.fig.savefig(out.with_suffix(".png"), dpi=600, metadata={"Software": "Matplotlib"})
            with Image.open(out.with_suffix(".png")) as image:
                if any(abs(d - 600) > 0.01 for d in image.info["dpi"]):
                    raise ValueError(f"Unexpected resolution for {stem}")
                image.verify()
            return qa
        finally:
            plt.close(self.fig)
