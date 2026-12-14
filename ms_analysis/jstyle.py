"""Shared journal style for the Climate Dynamics manuscript figures.
Arial-metric font (Liberation Sans), 7-8 pt text, 174 / 84 mm widths, 600 dpi TIFF + vector PDF.
Colour: diverging = RdBu_r (blue / white / red), sequential = Crameri 'oslo' reversed (one hue),
lines = Okabe-Ito blue / vermillion / green plus near-black for the global reference (validated for CVD)."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import cmcrameri.cm as cmc

mpl.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.linewidth": 0.3,
    "grid.color": "0.85", "lines.linewidth": 1.0, "savefig.dpi": 600, "figure.dpi": 150, "pdf.fonttype": 42,
    "ps.fonttype": 42, "legend.frameon": False, "mathtext.default": "regular"})
for f in ("Arial", "Liberation Sans", "Helvetica", "TeX Gyre Heros"):
    if any(f == x.name for x in fm.fontManager.ttflist):
        mpl.rcParams["font.family"] = f
        break

MM = 1 / 25.4
W2, W1 = 174 * MM, 84 * MM
DIV = plt.get_cmap("RdBu_r")   # red-blue, as preferred by the author
SEQ = plt.get_cmap("Blues")   # one hue, light to dark (red is kept for 'increase' in trend maps)
C_GLOBAL, C_OCEAN, C_LAND, C_GREEN = "#1f1f1f", "#0072B2", "#D55E00", "#009E73"
UNIT_TR = "m s$^{-1}$ decade$^{-1}$"
UNIT_V = "m s$^{-1}$"


def panel(ax, letter, text="", x=0.0, y=1.0, va="bottom", **kw):
    """Bold panel letter + plain title, placed outside the top-left corner of the axes."""
    t = ax.text(x, y, f"$\\bf{{{letter}}}$  {text}", transform=ax.transAxes, va=va, ha="left", fontsize=8, **kw)
    return t


def save(fig, name):
    import os
    os.makedirs("manuscript/figs", exist_ok=True); os.makedirs("manuscript/preview", exist_ok=True)
    fig.savefig(f"manuscript/figs/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"manuscript/figs/{name}.tif", bbox_inches="tight", pad_inches=0.02, dpi=600,
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(f"manuscript/preview/{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=170)
    plt.close(fig)
