"""Map helpers: Equal Earth (global) and polar stereographic (poleward of 50 deg) without cartopy."""
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection

NE = "data/ne/"
A1, A2, A3, A4 = 1.340264, -0.081106, 0.000893, 0.003796


def equal_earth(lon_d, lat_d):
    lam = np.deg2rad(lon_d); phi = np.deg2rad(lat_d)
    th = np.arcsin(np.sqrt(3) / 2 * np.sin(phi)); t2 = th * th; t6 = t2 ** 3
    x = 2 * np.sqrt(3) * lam * np.cos(th) / (3 * (A1 + 3 * A2 * t2 + t6 * (7 * A3 + 9 * A4 * t2)))
    return x, th * (A1 + A2 * t2 + t6 * (A3 + A4 * t2))


def _features(path):
    for ft in json.load(open(path))["features"]:
        g = ft["geometry"]
        if g["type"] in ("LineString", "MultiLineString"):
            for p in (g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]):
                yield np.asarray(p)
        else:
            polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
            for poly in polys:
                yield np.asarray(poly[0])


COAST_LL = list(_features(NE + "ne_50m_coastline.geojson"))
COAST = [np.c_[equal_earth(p[:, 0], p[:, 1])] for p in []]
COAST = [np.column_stack(equal_earth(p[:, 0], p[:, 1])) for p in COAST_LL]
_gl = np.linspace(-90, 90, 361); _lo = np.linspace(-180, 180, 721)
GRAT = [np.column_stack(equal_earth(np.full_like(_gl, lo), _gl)) for lo in range(-120, 121, 60)]
GRAT += [np.column_stack(equal_earth(_lo, np.full_like(_lo, la))) for la in (-60, -30, 0, 30, 60)]
_FR = np.linspace(-90, 90, 181)
_bx = np.r_[equal_earth(np.full_like(_FR, -180), _FR)[0], equal_earth(np.full_like(_FR, 180), _FR[::-1])[0]]
_by = np.r_[equal_earth(np.full_like(_FR, -180), _FR)[1], equal_earth(np.full_like(_FR, 180), _FR[::-1])[1]]
YMAX = equal_earth(0, 90)[1]


def map_axes(ax, labels=True, fs=7):
    ax.add_collection(LineCollection(GRAT, colors="0.45", linewidths=0.25, linestyles=(0, (1.5, 1.5)), alpha=0.6, zorder=3))
    ax.add_collection(LineCollection(COAST, colors="0.15", linewidths=0.3, zorder=5))
    ax.plot(np.r_[_bx, _bx[0]], np.r_[_by, _by[0]], color="0.2", lw=0.5, zorder=6)
    if labels:
        for la, lab in {60: "60°N", 30: "30°N", 0: "0°", -30: "30°S", -60: "60°S"}.items():
            x, y = equal_earth(-180, la)
            ax.text(x - 0.04, y, lab, ha="right", va="center", fontsize=fs, color="0.25")
    ax.set_xlim(-2.72 if labels else -2.64, 2.64); ax.set_ylim(-YMAX * 1.01, YMAX * 1.01)
    ax.set_aspect("equal"); ax.axis("off")


def edges(lat_c, lon_c):
    dla, dlo = abs(lat_c[1] - lat_c[0]), abs(lon_c[1] - lon_c[0]); sg = np.sign(lat_c[1] - lat_c[0])
    ela = np.clip(np.r_[lat_c - dla / 2 * sg, lat_c[-1] + dla / 2 * sg], -90, 90)
    elo = np.clip(np.r_[lon_c - dlo / 2, lon_c[-1] + dlo / 2], -180, 180)
    return equal_earth(*np.meshgrid(elo, ela))


def ubins(lim, step):
    return list(np.round(np.arange(-lim, lim + step / 2, step), 4))


def discrete(cmap, bounds, extend="both"):
    n = len(bounds) - 1 + (2 if extend == "both" else 1 if extend in ("min", "max") else 0)
    cm = mcolors.ListedColormap(cmap(np.linspace(0.04, 0.96, n)))
    cm.set_bad("0.82")
    return cm, mcolors.BoundaryNorm(bounds, cm.N, extend=extend)


def plot_map(ax, field, lat, lon, cmap, bounds, stipple=None, labels=True, extend="both", thin=3, step=1):
    if step > 1:
        field = field[::step, ::step]; lat = lat[::step]; lon = lon[::step]
        stipple = None if stipple is None else stipple[::step, ::step]
    X, Y = edges(lat, lon)
    cm, norm = discrete(cmap, bounds, extend)
    m = ax.pcolormesh(X, Y, np.ma.masked_invalid(field), cmap=cm, norm=norm, shading="flat", rasterized=True)
    if stipple is not None:
        L2, O2 = np.meshgrid(lon, lat)
        yy, xx = np.nonzero(stipple[::thin, ::thin])
        sx, sy = equal_earth(L2[::thin, ::thin][yy, xx], O2[::thin, ::thin][yy, xx])
        ax.scatter(sx, sy, s=0.3, c="k", lw=0, zorder=8)
    map_axes(ax, labels)
    return m


def box(ax, lo0, lo1, la0, la1, label=None, color="k", fs=7, ha="left"):
    lo = np.r_[np.linspace(lo0, lo1, 50), np.full(30, lo1), np.linspace(lo1, lo0, 50), np.full(30, lo0)]
    la = np.r_[np.full(50, la0), np.linspace(la0, la1, 30), np.full(50, la1), np.linspace(la1, la0, 30)]
    x, y = equal_earth(lo, la); ax.plot(x, y, color=color, lw=0.6, zorder=9)
    if label:
        tx, ty = equal_earth(lo0 if ha == "left" else lo1, la1)
        ax.text(tx, ty + 0.02, label, fontsize=fs, ha=ha, va="bottom", color=color, zorder=10,
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.3))


def cbar(fig, m, cax, label, bounds, every=2, orientation="horizontal"):
    cb = fig.colorbar(m, cax=cax, orientation=orientation)
    b = np.asarray(bounds); i0 = int(np.argmin(np.abs(b)))
    ticks = b[i0 % every::every] if abs(b[i0]) < 1e-9 else b[::every]
    cb.set_ticks(ticks); cb.set_label(label, labelpad=2)
    cb.ax.tick_params(length=2, width=0.4, pad=1.5); cb.outline.set_linewidth(0.4)
    cb.ax.xaxis.set_tick_params(which="minor", length=0); cb.ax.yaxis.set_tick_params(which="minor", length=0)
    return cb


def align_zonal(fig, ax_map, ax_z):
    """Put a zonal-mean axes beside a map so that its latitudes line up with the map's rows."""
    fig.canvas.draw()
    pm = ax_map.get_position(); pz = ax_z.get_position()
    ylim = ax_map.get_ylim()
    ax_z.set_position([pz.x0, pm.y0, pz.width, pm.height]); ax_z.set_ylim(*ylim)
    lats = [-60, -30, 0, 30, 60]
    ax_z.set_yticks([equal_earth(0, l)[1] for l in lats])
    ax_z.set_yticklabels(["60°S", "30°S", "0°", "30°N", "60°N"])


def zonal_y(lat):
    return equal_earth(np.zeros_like(lat), lat)[1]


# ---------------- polar stereographic (poleward of 50 deg)
EDGE = 50.0
RMAX = 2 * np.tan(np.deg2rad(90 - EDGE) / 2)


def pproj(lo, la, north):
    lo, la = np.asarray(lo, float), np.asarray(la, float)
    colat = np.deg2rad(90 - la) if north else np.deg2rad(90 + la)
    r = 2 * np.tan(colat / 2); t = np.deg2rad(lo)
    return (r * np.sin(t), -r * np.cos(t)) if north else (r * np.sin(t), r * np.cos(t))


def _pcoast(north):
    out = []
    for p in COAST_LL:
        keep = p[:, 1] >= EDGE - 1 if north else p[:, 1] <= -EDGE + 1
        if keep.sum() < 2:
            continue
        x, y = pproj(p[:, 0], p[:, 1], north); seg = np.c_[x, y]; seg[~keep] = np.nan; out.append(seg)
    return out


PCOAST = {True: _pcoast(True), False: _pcoast(False)}


def polar_map(ax, field, lat, lon, north, cmap, bounds, stipple=None, extend="both"):
    dla, dlo = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    sel = lat >= EDGE - dla if north else lat <= -EDGE + dla
    la = lat[sel]; sg = np.sign(la[0] - la[-1]) if len(la) > 1 else 1
    ela = np.clip(np.r_[la + dla / 2 * sg, la[-1] - dla / 2 * sg], -90, 90)
    elo = np.r_[lon - dlo / 2, lon[-1] + dlo / 2]
    X, Y = pproj(*np.meshgrid(elo, ela), north)
    cm, norm = discrete(cmap, bounds, extend)
    m = ax.pcolormesh(X, Y, np.ma.masked_invalid(field[sel]), cmap=cm, norm=norm, shading="flat", rasterized=True)
    from matplotlib.patches import Circle
    m.set_clip_path(Circle((0, 0), RMAX, transform=ax.transData))
    if stipple is not None:
        L2, O2 = np.meshgrid(lon, la); s = stipple[sel].astype(bool)
        sx, sy = pproj(L2[s], O2[s], north)
        # thin in map space so the dots do not crowd near the pole
        key = np.round(sx / (RMAX / 45)).astype(int) * 10000 + np.round(sy / (RMAX / 45)).astype(int)
        _, idx = np.unique(key, return_index=True)
        ax.scatter(sx[idx], sy[idx], s=0.35, c="k", lw=0, zorder=8)
    ax.add_collection(LineCollection(PCOAST[north], colors="0.15", linewidths=0.35, zorder=5))
    th = np.linspace(0, 2 * np.pi, 400)
    for l in (60, 70, 80):
        r = 2 * np.tan(np.deg2rad(90 - l) / 2); ax.plot(r * np.cos(th), r * np.sin(th), color="0.55", lw=0.2, ls=(0, (2, 2)), zorder=4)
    for lo in range(0, 360, 60):
        x, y = pproj([lo, lo], [EDGE, 89.5] if north else [-EDGE, -89.5], north)
        ax.plot(x, y, color="0.55", lw=0.2, ls=(0, (2, 2)), zorder=4)
    ax.plot(RMAX * np.cos(th), RMAX * np.sin(th), color="0.2", lw=0.5, zorder=6)
    ax.set_xlim(-RMAX * 1.02, RMAX * 1.02); ax.set_ylim(-RMAX * 1.02, RMAX * 1.02); ax.set_aspect("equal"); ax.axis("off")
    return m
