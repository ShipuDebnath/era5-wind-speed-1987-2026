"""Figures of Online Resource 1 in the journal style of the main text. Run: python3 esm_figs.py [names...]"""
import sys, json, os
sys.path.insert(0, "ms_analysis")
from jstyle import *
from jmaps import *
import numpy as np, pandas as pd, xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from scipy import stats
from mkcorr import mk_ts

R = "outputs/"; T = R + "tables/"
OUT = "manuscript/esm/"; PREV = "manuscript/preview/esm/"
os.makedirs(PREV, exist_ok=True); os.makedirs(OUT, exist_ok=True)
d = xr.open_dataset(R + "wind_speed_results.nc")
latc, lonc, lat, lon = d.lat_c.values, d.lon_c.values, d.lat.values, d.lon.values
E = np.load("ms_analysis/esm_fields.npz")
YEARS = np.arange(1987, 2027)
S4 = ["DJF", "MAM", "JJA", "SON"]
DEC = ["1987–1996", "1997–2006", "2007–2016", "2017–2026"]
OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
UNIT_PH = "% of hours decade$^{-1}$"
LETTERS = "abcdefghijklmnopqrstuvwxyz"


# lighter coastlines for the supplement (Douglas-Peucker in map units; invisible at print size)
import jmaps as _jm


def _rdp(p, eps):
    if len(p) < 3:
        return p
    a, b = p[0], p[-1]; ab = b - a; n = np.hypot(*ab)
    q = p - a; d = np.abs(ab[0] * q[:, 1] - ab[1] * q[:, 0]) / n if n > 0 else np.hypot(q[:, 0], q[:, 1])
    i = int(np.argmax(d))
    if d[i] > eps:
        return np.vstack([_rdp(p[:i + 1], eps)[:-1], _rdp(p[i:], eps)])
    return np.vstack([a, b])


def _simp(lines, eps):
    out = []
    for c in lines:
        ok = np.isfinite(c).all(1)
        if ok.all():
            out.append(_rdp(c, eps))
        else:   # keep NaN breaks (polar coasts)
            seg, cur = [], []
            for q, g in zip(c, ok):
                if g:
                    cur.append(q)
                elif cur:
                    seg.append(_rdp(np.array(cur), eps)); seg.append(np.array([[np.nan, np.nan]])); cur = []
            if cur:
                seg.append(_rdp(np.array(cur), eps))
            out.append(np.vstack(seg))
    return out


import sys as _s
_s.setrecursionlimit(20000)
_jm.COAST = _simp(_jm.COAST, 0.004)
_jm.PCOAST = {k: _simp(v, 0.0015) for k, v in _jm.PCOAST.items()}


def save_esm(fig, name):
    fig.savefig(OUT + name + ".pdf", bbox_inches="tight", pad_inches=0.02, dpi=300)
    fig.savefig(PREV + name + ".png", bbox_inches="tight", pad_inches=0.02, dpi=130)
    plt.close(fig)


def amean(f, la, mask=None):
    w = np.cos(np.deg2rad(la))[:, None] * np.ones_like(f); ok = np.isfinite(f) & (True if mask is None else mask)
    return np.sum(f[ok] * w[ok]) / np.sum(w[ok])


def fmtp(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


# ------------------------------------------------------------------ generic map grid (Equal Earth)
def mapgrid(fields, titles, la, lo, cmap, B, label, name, ncols=2, stip=None, extend="both", step=1, every=2,
            notes=None, cbars=None):
    """cbars: None -> one shared colour bar; list of (B, label, cmap, every) per column -> one bar under each column."""
    n = len(fields); nrows = int(np.ceil(n / ncols))
    colw = 174 / ncols; mapw = colw - 1.5; maph = mapw / 2.015
    rowgap = 5.0 + (9.0 if cbars else 0.0)
    top = 5.0; bot = 9.0 if cbars else 11.0
    Hmm = top + nrows * maph + (nrows - 1) * rowgap + bot
    fig = plt.figure(figsize=(W2, Hmm * MM))
    axs = []
    for i in range(n):
        r, c = divmod(i, ncols)
        y0 = Hmm - (top + r * (maph + rowgap) + maph)
        ax = fig.add_axes([(c * colw + 0.5) / 174, y0 / Hmm, mapw / 174, maph / Hmm]); axs.append(ax)
        if cbars:
            Bc, labc, cmc_, ev = cbars[c]
        else:
            Bc, cmc_ = B, cmap
        m = plot_map(ax, fields[i], la, lo, cmc_, Bc, stipple=None if stip is None else stip[i], labels=(c == 0),
                     extend=extend, step=step)
        panel(ax, LETTERS[i], titles[i], x=0.035 if c == 0 else 0.0, y=1.0)
        if notes is not None and notes[i]:
            ax.text(1.0, 1.0, notes[i], transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="0.25")
        if cbars and r == nrows - 1 or (cbars and i + ncols >= n):
            cax = fig.add_axes([(c * colw + colw * 0.2) / 174, (y0 - 5.5) / Hmm, colw * 0.6 / 174, 1.8 / Hmm])
            cbar(fig, m, cax, labc, Bc, every=ev)
    if not cbars:
        cbar(fig, m, fig.add_axes([0.32, 5.5 / Hmm, 0.36, 2.2 / Hmm]), label, B, every=every)
    return fig, axs


def polargrid(fields, titles, cmap, B, label, name, stip=None, cbars=None, la=None, lo=None, extend="both"):
    """2 rows (Arctic, Antarctic) x 4 columns of polar maps."""
    la = latc if la is None else la; lo = lonc if lo is None else lo
    colw = 174 / 4; pw = colw - 4; top = 8.0; rowgap = 9.0
    Hmm = top + 2 * pw + rowgap + (16.0 if cbars else 14.0)
    fig = plt.figure(figsize=(W2, Hmm * MM))
    for i in range(8):
        r, c = divmod(i, 4)
        y0 = Hmm - (top + r * (pw + rowgap) + pw)
        ax = fig.add_axes([(c * colw + 2) / 174, y0 / Hmm, pw / 174, pw / Hmm])
        Bc, cm_ = (cbars[c][0], cbars[c][2]) if cbars else (B, cmap)
        m = polar_map(ax, fields[i], la, lo, r == 0, cm_, Bc, stipple=None if stip is None else stip[i], extend=extend)
        ax.text(0.5, 1.03, f"$\\bf{{{LETTERS[i]}}}$  {titles[i]}", transform=ax.transAxes, ha="center", va="bottom", fontsize=7)
        if cbars and r == 1:
            cax = fig.add_axes([(c * colw + colw * 0.15) / 174, (y0 - 7) / Hmm, colw * 0.7 / 174, 1.8 / Hmm])
            cbar(fig, m, cax, cbars[c][1], Bc, every=cbars[c][3])
    if not cbars:
        cbar(fig, m, fig.add_axes([0.32, 5.0 / Hmm, 0.36, 2.2 / Hmm]), label, B)
    return fig


# ------------------------------------------------------------------ S: data checks
def esm_checks():
    inv = pd.read_csv(T + "inventory.csv")
    mg = E_mon = np.load(R + "cache/seasonal_1987_2026.npz")["mon_glob"]   # global, land, ocean
    t = 1986 + 11.5 / 12 + np.arange(480) / 12
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 55 * MM), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.28))
    for k, (lab, c) in enumerate([("Global", C_GLOBAL), ("Land", C_LAND), ("Ocean", C_OCEAN)]):
        a.plot(t, mg[:, k], color=c, lw=0.6, label=lab)
    a.set_ylabel(f"Monthly mean speed ({UNIT_V})"); a.set_xlim(1986.5, 2027); a.grid(axis="y")
    a.legend(loc="center", ncol=3, bbox_to_anchor=(0.5, 0.40))
    panel(a, "a", "Area-weighted monthly mean 10 m wind speed", y=1.02)
    tt = inv.year + (inv.month - 0.5) / 12
    b.plot(tt, inv.expected, color=C_LAND, lw=0, marker="_", ms=4, mew=0.8, label="Hours in the calendar month")
    b.plot(tt, inv.n_hours, color=C_OCEAN, lw=0, marker="o", ms=1.0, label="Hours in the file")
    b.set_ylim(600, 780); b.grid(axis="y"); b.set_xlim(1986.5, 2027); b.set_ylabel("Hours in the monthly file")
    b.legend(loc="lower left", fontsize=7)
    b.text(0.98, 0.985, f"{int(inv.ok.sum())} of {len(inv)} months complete\n{int(inv.n_hours.sum()):,} hours".replace(",", " "),
           transform=b.transAxes, ha="right", va="top", fontsize=7)
    panel(b, "b", "Completeness of the monthly files", y=1.02)
    save_esm(fig, "esm_checks")


def esm_clim():
    f = [d.decadal_mean_ws.sel(period=s).mean("decade").values for s in S4]
    B = list(np.arange(0, 14.1, 1.0))
    notes = [f"global {amean(x, lat):.2f} {UNIT_V}" for x in f]
    fig, _ = mapgrid(f, S4, lat, lon, SEQ, B, f"Mean 10 m wind speed ({UNIT_V})", "esm_clim", extend="max", step=2, notes=notes)
    save_esm(fig, "esm_clim")


def esm_steady():
    B = list(np.round(np.arange(0, 1.01, 0.1), 2))
    fig = plt.figure(figsize=(W2, 98 * MM)); ax = fig.add_axes([0.0, 0.15, 1.0, 0.83])
    m = plot_map(ax, E["steady"], latc, lonc, plt.get_cmap("viridis"), B, extend="neither")
    cbar(fig, m, fig.add_axes([0.3, 0.07, 0.4, 0.022]), "Steadiness  |mean wind vector| / mean speed  (1 = constant direction)", B)
    save_esm(fig, "esm_steady")


def esm_dist():
    LAND = E["LAND"]; w = np.cos(np.deg2rad(lat))[:, None] * np.ones((721, 1440))
    bins = np.arange(0, 14.01, 0.25); cols = plt.get_cmap("Blues")(np.linspace(0.4, 0.95, 4))
    fig = plt.figure(figsize=(W2, 112 * MM))
    a = fig.add_axes([0.07, 0.64, 0.39, 0.31]); b = fig.add_axes([0.58, 0.64, 0.39, 0.31])
    for ax, msk, nm in [(a, LAND, "Land"), (b, ~LAND, "Ocean")]:
        for k in range(4):
            f = d.decadal_mean_ws.sel(period="ANN").isel(decade=k).values
            ok = msk & np.isfinite(f)
            h, e = np.histogram(f[ok], bins=bins, weights=w[ok], density=True)
            med = np.median(np.repeat(f[ok][::7], 1))
            ax.plot(0.5 * (e[1:] + e[:-1]), h, color=cols[k], lw=0.9, label=f"{DEC[k]}")
        ax.set_xlabel(f"Decadal mean speed ({UNIT_V})"); ax.set_ylabel("Area-weighted density"); ax.set_xlim(0, 14); ax.grid(axis="y")
        ax.legend(loc="upper right", fontsize=7)
        panel(ax, "a" if nm == "Land" else "b", f"{nm}: distribution of decadal mean speed", y=1.02)
    ax = fig.add_axes([0.18, 0.10, 0.64, 0.38])
    B = ubins(0.12, 0.02)
    m = plot_map(ax, E["tr_ws_std_ANN"], latc, lonc, DIV, B, stipple=E["sig_ws_std_ANN"])
    panel(ax, "c", "Trend of the within-month standard deviation of hourly speed, 1987–2026", x=0.035)
    cbar(fig, m, fig.add_axes([0.32, 0.045, 0.36, 0.018]), f"Trend ({UNIT_TR})", B)
    save_esm(fig, "esm_dist")


def _dchg(p):
    dm = d.decadal_mean_ws.sel(period=p).values
    return [dm[1] - dm[0], dm[2] - dm[1], dm[3] - dm[2], dm[3] - dm[0]], dm


def esm_dchg_ann():
    f, _ = _dchg("ANN")
    t = ["1987–1996 to 1997–2006", "1997–2006 to 2007–2016", "2007–2016 to 2017–2026", "1987–1996 to 2017–2026"]
    notes = [f"global {amean(x, lat):+.3f} {UNIT_V}" for x in f]
    fig, _ = mapgrid(f, t, lat, lon, DIV, ubins(0.6, 0.1), f"Change in decadal mean speed ({UNIT_V})", "x", step=2, notes=notes)
    save_esm(fig, "esm_dchg_ann")


def esm_dchg_pct():
    f = []
    for s in S4:
        _, dm = _dchg(s); f.append(100 * (dm[3] - dm[0]) / dm[0])
    notes = []
    for s in S4:
        _, dm = _dchg(s); notes.append(f"global {100 * (amean(dm[3], lat) - amean(dm[0], lat)) / amean(dm[0], lat):+.2f}%")
    fig, _ = mapgrid(f, [f"{s}, 1987–1996 to 2017–2026" for s in S4], lat, lon, DIV, ubins(12, 2),
                     "Change in mean speed (%)", "x", step=2, notes=notes)
    save_esm(fig, "esm_dchg_pct")


def esm_dchg_seas():
    f, t, notes = [], [], []
    pairs = ["1987–96 to 1997–06", "1997–06 to 2007–16", "2007–16 to 2017–26"]
    for s in S4:
        ff, _ = _dchg(s)
        for k in range(3):
            f.append(ff[k]); t.append(f"{s}, {pairs[k]}"); notes.append("")
    fig, _ = mapgrid(f, t, lat, lon, DIV, ubins(0.6, 0.1), f"Change in decadal mean speed ({UNIT_V})", "x", ncols=3, step=2)
    save_esm(fig, "esm_dchg_seas")


def _two_seg(t, y, b):
    X = np.c_[np.ones_like(t), t - b, np.clip(t - b, 0, None)]
    c, *_ = np.linalg.lstsq(X, y, rcond=None); return X @ c


def esm_series():
    st = pd.read_csv(T + "series_trends_stilling_seasonal.csv").set_index(["domain", "season"])
    doms = ["Global", "Ocean", "Land", "Northern land (20-70N)"]
    fig, axs = plt.subplots(4, 4, figsize=(W2, 150 * MM), sharex=True)
    t = YEARS.astype(float)
    for i, dm in enumerate(doms):
        for j, s in enumerate(S4):
            ax = axs[i, j]; y = E[f"ser_{dm}_{s}"]; r = st.loc[(dm, s)]
            ax.plot(t, y, color="0.35", lw=0.5, marker="o", ms=1.4)
            sl, ic = stats.theilslopes(y, t)[:2]
            ax.plot(t, ic + sl * t, color=C_OCEAN, lw=0.9, ls="--")
            ax.plot(t, _two_seg(t, y, r["break year"]), color=C_LAND, lw=0.9)
            ax.text(0.03, 0.97, f"TS {r['trend (m/s/dec)']:+.3f}, p {fmtp(r['MK p'])}\nbreak {int(r['break year'])}",
                    transform=ax.transAxes, va="top", fontsize=7, color="0.15")
            ax.grid(axis="y"); ax.tick_params(labelsize=7)
            lo_, hi_ = ax.get_ylim(); ax.set_ylim(lo_, hi_ + 0.3 * (hi_ - lo_))
            if i == 0:
                ax.set_title(s, fontsize=7)
            if j == 0:
                ax.set_ylabel(f"{dm.replace(' (20-70N)', chr(10) + '(20–70°N)')}\n({UNIT_V})", fontsize=7)
            ax.text(-0.02, 1.02, f"$\\bf{{{LETTERS[4 * i + j]}}}$", transform=ax.transAxes, fontsize=7, ha="right", va="bottom")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color="0.35", lw=0.5, marker="o", ms=1.4), Line2D([], [], color=C_OCEAN, ls="--"),
                Line2D([], [], color=C_LAND)], ["Seasonal mean", "Theil–Sen trend", "Continuous two-segment fit"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.96, bottom=0.07, wspace=0.32, hspace=0.18)
    save_esm(fig, "esm_series")


def esm_zonal():
    fig = plt.figure(figsize=(W2, 72 * MM))
    a = fig.add_axes([0.07, 0.15, 0.25, 0.77]); b = fig.add_axes([0.42, 0.15, 0.50, 0.77])
    zz = np.abs(latc) <= 85
    cs = {"DJF": OKABE[0], "MAM": OKABE[2], "JJA": OKABE[1], "SON": OKABE[3]}
    for s in S4:
        a.plot(np.nanmean(d.trend_ws_per_decade.sel(period=s).values, 1)[zz], latc[zz], color=cs[s], lw=0.7, label=s)
    a.plot(np.nanmean(d.trend_ws_per_decade.sel(period="ANN").values, 1)[zz], latc[zz], color="k", lw=1.3, label="Year")
    a.axvline(0, color="0.4", lw=0.4); a.set_ylim(-85, 85); a.set_yticks(range(-80, 81, 20))
    a.set_xlabel(f"Zonal-mean trend ({UNIT_TR})"); a.set_ylabel("Latitude (°)"); a.grid(axis="x"); a.legend(fontsize=7, loc="upper right")
    panel(a, "a", "Zonal-mean trend, 1987–2026", y=1.02)
    B = ubins(0.6, 0.1); cm, norm = discrete(DIV, B)
    hv = E["hov"]
    m = b.pcolormesh(np.r_[YEARS - 0.5, 2026.5], np.r_[lat + 0.125, lat[-1] - 0.125], hv.T, cmap=cm, norm=norm, rasterized=True)
    b.set_ylim(-85, 85); b.set_yticks(range(-80, 81, 20)); b.set_ylabel("Latitude (°)"); b.set_xlabel("Year")
    panel(b, "b", "Zonal-mean annual speed anomaly (relative to 1987–2026)", y=1.02)
    cb = fig.colorbar(m, cax=fig.add_axes([0.935, 0.15, 0.012, 0.77])); cb.set_ticks(B[::2]); cb.set_label(f"Anomaly ({UNIT_V})")
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(length=2, width=0.4)
    save_esm(fig, "esm_zonal")


def esm_regions():
    REG = json.load(open("ms_analysis/regions.json"))
    rt = pd.read_csv(T + "regional_trends.csv"); rt = rt[rt.Season == "ANN"].set_index("Region")
    fig = plt.figure(figsize=(W2, 190 * MM))
    ax = fig.add_axes([0.12, 0.735, 0.76, 0.255])
    clim = d.decadal_mean_ws.sel(period="ANN").mean("decade").values
    plot_map(ax, clim, lat, lon, plt.get_cmap("Greys"), list(np.arange(0, 24.1, 2)), extend="neither", step=4)
    for k, (nm, defs) in enumerate(REG.items(), 1):
        col = C_OCEAN if defs[0][4] == "ocean" else C_LAND
        for (lo0, lo1, la0, la1, kind) in defs:
            box(ax, lo0, lo1, max(la0, -85), min(la1, 85), color=col)
        LP = {1: (-150, -55), 2: (-135, 0), 3: (-30, 50), 4: (-165, 45), 5: (20, 73), 6: (65, 12), 7: (-95, 37), 8: (15, 52),
              9: (122, 35), 10: (80, 17), 11: (132, -25), 12: (10, 15)}
        x, y = equal_earth(*LP[k])
        ax.text(x, y, str(k), fontsize=7, fontweight="bold", color=col, ha="center", va="center", zorder=12,
                bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
    panel(ax, "a", "Regions (blue: ocean cells only; orange: land cells only)", x=0.04)
    t = YEARS.astype(float)
    for k, nm in enumerate(REG):
        r, c = divmod(k, 3)
        a = fig.add_axes([0.075 + c * 0.315, 0.555 - r * 0.17, 0.26, 0.12])
        y = E[f"reg_{nm}"]; rr = rt.loc[nm]
        a.plot(t, y, color="0.3", lw=0.5, marker="o", ms=1.2)
        sl = rr["trend (m/s/dec)"]
        a.plot(t, y.mean() + sl / 10 * (t - t.mean()), color=C_LAND if rr["MK p"] < 0.05 else "0.5",
               lw=1.0, ls="-" if rr["MK p"] < 0.05 else "--")
        a.grid(axis="y"); a.tick_params(labelsize=7); a.set_xlim(1986, 2027)
        short = nm.split(" (")[0]
        a.text(0.0, 1.03, f"$\\bf{{{LETTERS[k + 1]}}}$  {k + 1}. {short}", transform=a.transAxes, fontsize=7, va="bottom")
        a.text(0.98, 0.97, f"{sl:+.3f} {UNIT_TR}\np {fmtp(rr['MK p'])}", transform=a.transAxes, ha="right", va="top", fontsize=7)
        lo_, hi_ = a.get_ylim(); a.set_ylim(lo_, hi_ + 0.35 * (hi_ - lo_))
        if c == 0:
            a.set_ylabel(f"Speed ({UNIT_V})", fontsize=7)
    save_esm(fig, "esm_regions")


def esm_fieldsig():
    b1 = pd.read_csv(T + "B1_field_significance.csv").set_index("period")
    fig, axs = plt.subplots(1, 5, figsize=(W2, 44 * MM), gridspec_kw=dict(wspace=0.35))
    for k, (ax, p) in enumerate(zip(axs, S4 + ["ANN"])):
        null = E[f"fs_null_{p}"]; obs = float(E[f"fs_obs_{p}"])
        ax.hist(null, bins=25, color="0.72", lw=0)
        ax.axvline(obs, color=C_LAND, lw=1.2)
        ax.axvline(np.percentile(null, 95), color="0.3", lw=0.6, ls="--")
        ax.set_xlim(0, max(obs, null.max()) * 1.15)
        if k == 0:
            ax.set_ylabel("Permutations")
        lab = "Year" if p == "ANN" else p
        panel(ax, LETTERS[k], lab, y=1.02)
        ax.text(0.97, 0.97, f"observed {obs:.1f}%\nfield p = {b1.loc[p, 'field p']:.3f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7, bbox=dict(fc="white", ec="none", pad=0.5))
    fig.text(0.5, -0.04, "Share of area with an ordinary least-squares trend at p < 0.05 (%)", ha="center", va="top")
    save_esm(fig, "esm_fieldsig")


def esm_rolling():
    rl = pd.read_csv(T + "B2_rolling_trends.csv"); rl["start"] = rl.window.str[:4].astype(int)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 74 * MM), gridspec_kw=dict(wspace=0.25))
    fig.subplots_adjust(bottom=0.33, top=0.92)
    doms = [("Global", C_GLOBAL), ("Ocean", OKABE[0]), ("Land", OKABE[1]), ("Northern land (20-70N)", OKABE[2]),
            ("Southern land (south of 0)", OKABE[3]), ("Tropical land (20S-20N)", OKABE[4])]
    for nm, c in doms:
        x = rl[rl.series == nm]; a.plot(x.start, x.trend, color=c, lw=1.2 if nm == "Global" else 0.8, marker="o", ms=1.6,
                                        label=nm.replace("(20-70N)", "(20–70°N)").replace("(south of 0)", "(south of 0°)").replace("(20S-20N)", "(20°S–20°N)"))
    lands = ["North America land (25-50N, 125-65W)", "Europe land (35-70N, 10W-40E)", "East Asia land (20-50N, 100-145E)",
             "South Asia land (5-30N, 65-95E)", "Australia land", "Sahel (10-20N, 15W-35E)"]
    for nm, c in zip(lands, OKABE):
        x = rl[rl.series == nm]; b.plot(x.start, x.trend, color=c, lw=0.8, marker="o", ms=1.6, label=nm.split(" (")[0])
    for ax, L, t in [(a, "a", "Domains"), (b, "b", "Land regions")]:
        ax.axhline(0, color="0.4", lw=0.4); ax.set_xlabel("First year of the 20-year window"); ax.set_ylabel(f"Trend ({UNIT_TR})")
        ax.grid(axis="y"); ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.24))
        panel(ax, L, f"{t}: rolling 20-year Theil–Sen trends", y=1.02)
    save_esm(fig, "esm_rolling")


def esm_eof():
    es = pd.read_csv(T + "EOF_seasonal_summary.csv").set_index("season")
    fig = plt.figure(figsize=(W2, 150 * MM)); Hmm = 150
    B = ubins(0.6, 0.1)
    for k, s in enumerate(S4):
        r, c = divmod(k, 2)
        ax = fig.add_axes([(c * 87 + 0.5) / 174, (Hmm - (5 + r * 48 + 42.6)) / Hmm, 85.5 / 174, 42.4 / Hmm])
        m = plot_map(ax, E[f"eof_{s}"], latc, lonc, DIV, B, labels=(c == 0))
        panel(ax, LETTERS[k], f"{s}: EOF1 ({100 * float(E[f'var_{s}'][0]):.1f}% of variance)", x=0.035 if c == 0 else 0.0)
    cbar(fig, m, fig.add_axes([0.32, (Hmm - 102) / Hmm, 0.36, 2.0 / Hmm]), f"Speed anomaly per unit PC ({UNIT_V})", B)
    a = fig.add_axes([0.08, 0.055, 0.88, 0.17])
    cs = {"DJF": OKABE[0], "MAM": OKABE[2], "JJA": OKABE[1], "SON": OKABE[3]}
    for s in S4:
        a.plot(YEARS, E[f"pc_{s}"], color=cs[s], lw=0.8, marker="o", ms=1.4,
               label=f"{s} (trend {es.loc[s, 'PC1 trend per decade']:+.2f} decade$^{{-1}}$, p {fmtp(es.loc[s, 'MK p'])})")
    a.axhline(0, color="0.4", lw=0.4); a.set_ylabel("PC1 (standardized)"); a.set_xlim(1986, 2027); a.grid(axis="y")
    a.legend(fontsize=7, ncol=2, loc="upper left"); lo_, hi_ = a.get_ylim(); a.set_ylim(lo_, hi_ + 0.4 * (hi_ - lo_))
    panel(a, "e", "Principal components of the leading EOFs", y=1.02)
    save_esm(fig, "esm_eof")


def esm_ext():
    fig = plt.figure(figsize=(W2, 156 * MM)); Hmm = 156
    specs = [(d.trend_ws_p90_ANN.values, "sig_ws_p90_ANN", "90th percentile", ubins(0.3, 0.05), UNIT_TR),
             (d.trend_ws_p99_ANN.values, "sig_ws_p99_ANN", "99th percentile", ubins(0.6, 0.1), UNIT_TR),
             (d.trend_ws_dmax_ANN.values, "sig_ws_dmax_ANN", "Mean daily maximum", ubins(0.3, 0.05), UNIT_TR),
             (d.trend_f_ge10p8_ANN.values, "sig_f_ge10p8_ANN", "Hours ≥ 10.8 m s$^{-1}$", ubins(3, 0.5), UNIT_PH),
             (d.trend_f_ge17p2_ANN.values, "sig_f_ge17p2_ANN", "Hours ≥ 17.2 m s$^{-1}$", ubins(0.6, 0.1), UNIT_PH),
             (d.trend_f_lt3_ANN.values, "sig_f_lt3_ANN", "Hours < 3 m s$^{-1}$", ubins(3, 0.5), UNIT_PH)]
    colw = 58; mapw = 56.5; maph = mapw / 2.015
    for k, (f, sk, t, B, u) in enumerate(specs):
        r, c = divmod(k, 3)
        y0 = Hmm - (5 + r * (maph + 18) + maph)
        ax = fig.add_axes([(c * colw + 0.5) / 174, y0 / Hmm, mapw / 174, maph / Hmm])
        m = plot_map(ax, f, latc, lonc, DIV, B, stipple=E[sk], labels=(c == 0), thin=5)
        panel(ax, LETTERS[k], t, x=0.05 if c == 0 else 0.0)
        ev = 3 if B[1] - B[0] < 0.2 else 2
        cbar(fig, m, fig.add_axes([(c * colw + 12) / 174, (y0 - 5) / Hmm, 34 / 174, 1.6 / Hmm]), f"Trend ({u})", B, every=ev)
    a = fig.add_axes([0.07, 0.07, 0.36, 0.30]); b = fig.add_axes([0.58, 0.07, 0.38, 0.30])
    x = d.trend_ws_per_decade.sel(period="ANN").values.ravel(); y = d.trend_ws_p99_ANN.values.ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    a.hexbin(x[ok], y[ok], gridsize=60, bins="log", cmap="Greys", extent=(-0.4, 0.4, -0.8, 0.8), linewidths=0)
    sl = np.polyfit(x[ok], y[ok], 1)[0]
    a.plot([-0.4, 0.4], [-0.4, 0.4], color=C_LAND, lw=0.8, label="1:1")
    a.plot([-0.4, 0.4], [-0.4 * sl, 0.4 * sl], color=C_OCEAN, lw=0.8, ls="--", label=f"Least-squares slope {sl:.2f}")
    a.set_xlim(-0.4, 0.4); a.set_ylim(-0.8, 0.8); a.legend(fontsize=7, loc="upper left")
    a.set_xlabel(f"Trend of mean speed ({UNIT_TR})"); a.set_ylabel(f"Trend of 99th percentile ({UNIT_TR})")
    panel(a, "g", "Grid cells: 99th percentile against mean", y=1.02)
    zz = np.abs(latc) <= 85
    for f, c, lab, lw in [(d.trend_ws_per_decade.sel(period="ANN").values, "k", "Mean", 1.2), (d.trend_ws_p90_ANN.values, OKABE[4], "90th percentile", 0.8),
                          (d.trend_ws_p99_ANN.values, OKABE[1], "99th percentile", 0.8), (d.trend_ws_dmax_ANN.values, OKABE[3], "Daily maximum", 0.8)]:
        b.plot(latc[zz], np.nanmean(f, 1)[zz], color=c, lw=lw, label=lab)
    b.axhline(0, color="0.4", lw=0.4); b.set_xlim(-85, 85); b.set_xticks(range(-80, 81, 20))
    b.set_xlabel("Latitude (°)"); b.set_ylabel(f"Zonal-mean trend ({UNIT_TR})"); b.legend(fontsize=7, loc="upper right"); b.grid(axis="y")
    panel(b, "h", "Zonal-mean trends", y=1.02)
    save_esm(fig, "esm_ext")


def esm_p99seas():
    f = [E[f"tr_ws_p99_{s}"] for s in S4]; st = [E[f"sig_ws_p99_{s}"] for s in S4]
    fig, _ = mapgrid(f, S4, latc, lonc, DIV, ubins(0.6, 0.1), f"Trend of the 99th percentile ({UNIT_TR})", "x", stip=st)
    save_esm(fig, "esm_p99seas")


def esm_f108seas():
    f = [E[f"tr_f_ge10p8_{s}"] for s in S4]; st = [E[f"sig_f_ge10p8_{s}"] for s in S4]
    fig, _ = mapgrid(f, S4, latc, lonc, DIV, ubins(3, 0.5), f"Trend of the share of hours ≥ 10.8 m s$^{{-1}}$ ({UNIT_PH})", "x", stip=st)
    save_esm(fig, "esm_f108seas")


def _sitemap(ax, df, col, cmap, B, ext=None, s=4, labels=True):
    cm, norm = discrete(cmap, B, "neither" if B[0] >= -1e-9 and cmap is not DIV else "both")
    x, y = equal_earth(df.lon.values, df.lat.values)
    map_axes(ax, labels and ext is None)
    sc = ax.scatter(x, y, c=df[col].values, cmap=cm, norm=norm, s=s, lw=0.15, edgecolors="0.2", zorder=10)
    if ext:
        x0, y0 = equal_earth(ext[0], ext[2]); x1, y1 = equal_earth(ext[1], ext[3]); ax.set_xlim(x0 - 0.12, x1); ax.set_ylim(y0, y1)
        for la_ in (-20, 0, 20):
            xx, yy = equal_earth(ext[0], la_)
            ax.text(xx - 0.02, yy, f"{abs(la_)}°{'N' if la_ > 0 else 'S' if la_ < 0 else ''}", ha="right", va="center", fontsize=7, color="0.25")
    return sc


def _scatter(ax, a, b, lim, xl, yl, r=True):
    ok = np.isfinite(a) & np.isfinite(b)
    ax.scatter(a[ok], b[ok], s=3, color="0.2", lw=0, alpha=0.75)
    ax.plot(lim, lim, color=C_LAND, lw=0.7); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid()
    if r:
        rr = np.corrcoef(a[ok], b[ok])[0, 1]
        ax.text(0.04, 0.96, f"n = {ok.sum()}\nr = {rr:.2f}", transform=ax.transAxes, va="top", fontsize=7)


def esm_station():
    st = pd.read_csv(T + "C_station_validation.csv").dropna(subset=["corr_monthly"])
    fig = plt.figure(figsize=(W2, 120 * MM))
    a = fig.add_axes([0.0, 0.55, 0.49, 0.40]); b = fig.add_axes([0.51, 0.55, 0.49, 0.40])
    s1 = _sitemap(a, st, "corr_anomaly", SEQ, list(np.round(np.arange(0, 1.01, 0.1), 1)))
    s2 = _sitemap(b, st, "bias", DIV, ubins(3, 0.5), labels=False)
    panel(a, "a", "Correlation of monthly anomalies", x=0.04); panel(b, "b", f"Mean bias, ERA5 minus station ({UNIT_V})")
    for sc_, ax, lab, B in [(s1, a, "Anomaly correlation", list(np.round(np.arange(0, 1.01, 0.1), 1))), (s2, b, f"Bias ({UNIT_V})", ubins(3, 0.5))]:
        p = ax.get_position(); cbar(fig, sc_, fig.add_axes([p.x0 + p.width * 0.25, 0.53, p.width * 0.5, 0.014]), lab, B)
    c = fig.add_axes([0.06, 0.08, 0.25, 0.32]); e1 = fig.add_axes([0.40, 0.08, 0.25, 0.32]); e2 = fig.add_axes([0.74, 0.08, 0.25, 0.32])
    bins = np.arange(-0.3, 1.01, 0.05)
    c.hist(st.corr_monthly, bins=bins, color=C_OCEAN, alpha=0.75, label=f"Monthly (median {st.corr_monthly.median():.2f})")
    c.hist(st.corr_anomaly, bins=bins, color=C_LAND, alpha=0.6, label=f"Anomalies (median {st.corr_anomaly.median():.2f})")
    c.set_xlabel("Correlation, ERA5 vs station"); c.set_ylabel("Stations"); c.legend(fontsize=7, loc="upper left")
    panel(c, "c", "Correlations", y=1.02)
    _scatter(e1, st.obs_mean.values, st.era5_mean.values, (0, 14), f"Station mean ({UNIT_V})", f"ERA5 mean ({UNIT_V})")
    panel(e1, "d", "Long-term mean speed", y=1.02)
    _scatter(e2, st.trend_obs.values, st.trend_era5.values, (-0.8, 0.8), f"Station trend ({UNIT_TR})", f"ERA5 trend ({UNIT_TR})")
    panel(e2, "e", "Trends, 1987–2026", y=1.02)
    save_esm(fig, "esm_station")


def esm_tao():
    tb = pd.read_csv(T + "D_buoy_validation.csv").dropna(subset=["corr_monthly"])
    fig = plt.figure(figsize=(W2, 95 * MM))
    a = fig.add_axes([0.0, 0.62, 1.0, 0.33])
    B = list(np.round(np.arange(0.3, 1.01, 0.05), 2))
    s1 = _sitemap(a, tb, "corr_anomaly", SEQ, B, ext=(-180, 180, -25, 25), s=6)
    panel(a, "a", "Correlation of monthly anomalies of vector-mean speed at the tropical moored buoys", x=0.04, y=1.02)
    cbar(fig, s1, fig.add_axes([0.32, 0.585, 0.36, 0.016]), "Anomaly correlation", B, every=2)
    b = fig.add_axes([0.10, 0.08, 0.30, 0.38]); c = fig.add_axes([0.60, 0.08, 0.30, 0.38])
    _scatter(b, tb.obs_mean.values, tb.era5_mean.values, (0, 10), f"Buoy vector-mean speed ({UNIT_V})", f"ERA5 ({UNIT_V})")
    panel(b, "b", "Long-term mean", y=1.02)
    _scatter(c, tb.trend_obs.values, tb.trend_era5.values, (-0.8, 0.8), f"Buoy trend ({UNIT_TR})", f"ERA5 trend ({UNIT_TR})")
    panel(c, "c", "Trends", y=1.02)
    save_esm(fig, "esm_tao")


def esm_ndbc():
    nd = pd.read_csv(T + "E_ndbc_validation.csv").dropna(subset=["corr_monthly"])
    fig = plt.figure(figsize=(W2, 108 * MM))
    a = fig.add_axes([0.06, 0.58, 0.42, 0.36])
    B = list(np.round(np.arange(0.3, 1.01, 0.05), 2)); cm, norm = discrete(SEQ, B, "neither")
    from jmaps import COAST_LL
    from matplotlib.collections import LineCollection
    a.add_collection(LineCollection([p for p in COAST_LL], colors="0.3", linewidths=0.3))
    sc_ = a.scatter(nd.lon, nd.lat, c=nd.corr_anomaly, cmap=cm, norm=norm, s=6, lw=0.15, edgecolors="0.2", zorder=5)
    a.set_xlim(-180, -55); a.set_ylim(-5, 65); a.set_aspect(1.0)
    a.set_xticks(range(-180, -59, 30)); a.set_xticklabels([f"{-x}°W" for x in range(-180, -59, 30)])
    a.set_yticks(range(0, 61, 20)); a.set_yticklabels([f"{y}°N" if y else "0°" for y in range(0, 61, 20)])
    panel(a, "a", "NDBC buoys: anomaly correlation", y=1.02)
    p = a.get_position(); cbar(fig, sc_, fig.add_axes([p.x0 + 0.04, 0.50, p.width - 0.08, 0.013]), "Anomaly correlation", B)
    b = fig.add_axes([0.58, 0.58, 0.38, 0.36])
    bins = np.arange(0.2, 1.01, 0.025)
    b.hist(nd.corr_monthly, bins=bins, color=C_OCEAN, alpha=0.75, label=f"Monthly (median {nd.corr_monthly.median():.2f})")
    b.hist(nd.corr_anomaly, bins=bins, color=C_LAND, alpha=0.6, label=f"Anomalies (median {nd.corr_anomaly.median():.2f})")
    b.set_xlabel("Correlation, ERA5 vs buoy"); b.set_ylabel("Buoys"); b.legend(fontsize=7, loc="upper left")
    panel(b, "b", "Correlations", y=1.02)
    c = fig.add_axes([0.10, 0.07, 0.30, 0.30]); e = fig.add_axes([0.60, 0.07, 0.30, 0.30])
    _scatter(c, nd.obs_mean.values, nd.era5_mean.values, (2, 10), f"Buoy mean at 10 m ({UNIT_V})", f"ERA5 mean ({UNIT_V})")
    panel(c, "c", "Long-term mean", y=1.02)
    _scatter(e, nd.trend_obs.values, nd.trend_era5.values, (-0.6, 0.6), f"Buoy trend ({UNIT_TR})", f"ERA5 trend ({UNIT_TR})")
    panel(e, "d", "Trends", y=1.02)
    save_esm(fig, "esm_ndbc")


def esm_6h():
    f = [E["d6_mean"], E["d6_trend"], E["d6_p99"], E["d6_f108"]]
    t = ["Mean speed", "Trend of mean speed", "99th percentile", "Share of hours ≥ 10.8 m s$^{-1}$"]
    cb = [(ubins(0.3, 0.05), f"6-hourly minus hourly ({UNIT_V})", DIV, 2), (ubins(0.03, 0.005), f"6-hourly minus hourly ({UNIT_TR})", DIV, 2)]
    # two columns -> bars under each column describe bottom row; build manually for four different scales
    fig = plt.figure(figsize=(W2, 120 * MM)); Hmm = 120
    specs = [(ubins(0.1, 0.02), UNIT_V), (ubins(0.01, 0.002), UNIT_TR), (ubins(0.4, 0.05), UNIT_V), (ubins(0.2, 0.05), "% points")]
    for k in range(4):
        r, c = divmod(k, 2)
        y0 = Hmm - (5 + r * 60 + 42.4)
        ax = fig.add_axes([(c * 87 + 0.5) / 174, y0 / Hmm, 85.5 / 174, 42.4 / Hmm])
        m = plot_map(ax, f[k], latc, lonc, DIV, specs[k][0], labels=(c == 0))
        notes = f"global {amean(f[k], latc):+.5f}" if k == 1 else f"global {amean(f[k], latc):+.3f}"
        panel(ax, LETTERS[k], t[k], x=0.035 if c == 0 else 0.0)
        ax.text(1.0, 1.0, notes, transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="0.25")
        cbar(fig, m, fig.add_axes([(c * 87 + 22) / 174, (y0 - 5) / Hmm, 43 / 174, 1.6 / Hmm]), f"6-hourly minus hourly ({specs[k][1]})", specs[k][0], every=[2, 5, 4, 2][k])
    save_esm(fig, "esm_6h")


def _pmean(f, north, la):
    m = (la >= 50) if north else (la <= -50)
    return amean(np.where(m[:, None], f, np.nan), la)


def esm_polar_mean():
    dm = d.decadal_mean_ws.sel(period="ANN").values
    f, t = [], []
    for north, nm in [(True, "Arctic"), (False, "Antarctic")]:
        for k in range(4):
            f.append(dm[k]); t.append(f"{nm}, {DEC[k]}\narea mean {_pmean(dm[k], north, lat):.2f} {UNIT_V}")
    fig = polargrid(f, t, SEQ, list(np.arange(0, 14.1, 1)), f"Decadal mean 10 m wind speed ({UNIT_V})", "x", la=lat, lo=lon, extend="max")
    save_esm(fig, "esm_polar_mean")


def esm_polar_chg():
    dm = d.decadal_mean_ws.sel(period="ANN").values; chg = dm[3] - dm[0]
    chg_c = chg[:720, :].reshape(360, 2, 720, 2).mean(axis=(1, 3))
    tr = d.trend_ws_per_decade.sel(period="ANN").values; sg = d.trend_sig_FDR.sel(period="ANN").values > 0
    p99 = d.trend_ws_p99_ANN.values; gale = d.trend_f_ge17p2_ANN.values
    f, t, st = [], [], []
    for north, nm in [(True, "Arctic"), (False, "Antarctic")]:
        f += [chg_c, tr, p99, gale]; st += [None, sg, None, None]
        t += [f"{nm}: change, 2017–26\nminus 1987–96", f"{nm}: trend of\nmean speed", f"{nm}: trend of\n99th percentile",
              f"{nm}: trend of hours\n≥ 17.2 m s$^{{-1}}$"]
    st = [np.zeros_like(sg) if s is None else s for s in st]
    cb = [(ubins(0.6, 0.1), f"Change ({UNIT_V})", DIV, 3), (ubins(0.3, 0.05), f"Trend ({UNIT_TR})", DIV, 6),
          (ubins(0.6, 0.1), f"Trend ({UNIT_TR})", DIV, 3), (ubins(1.0, 0.2), f"Trend ({UNIT_PH})", DIV, 5)]
    fig = polargrid(f, t, DIV, None, None, "x", stip=st, cbars=cb)
    save_esm(fig, "esm_polar_chg")


def esm_polar_trseas():
    f, t, st = [], [], []
    for north, nm in [(True, "Arctic"), (False, "Antarctic")]:
        for s in S4:
            x = d.trend_ws_per_decade.sel(period=s).values
            f.append(x); st.append(d.trend_sig_FDR.sel(period=s).values > 0)
            t.append(f"{nm}, {s}\nmean of cell trends {_pmean(x, north, latc):+.3f}")
    fig = polargrid(f, t, DIV, ubins(0.3, 0.05), f"Trend ({UNIT_TR})", "x", stip=st)
    save_esm(fig, "esm_polar_trseas")


def esm_polar_chgseas():
    f, t = [], []
    for north, nm in [(True, "Arctic"), (False, "Antarctic")]:
        for s in S4:
            dm = d.decadal_mean_ws.sel(period=s).values; x = dm[3] - dm[0]
            f.append(x); t.append(f"{nm}, {s}\narea mean {_pmean(x, north, lat):+.3f} {UNIT_V}")
    fig = polargrid(f, t, DIV, ubins(0.6, 0.1), f"Change, 2017–2026 minus 1987–1996 ({UNIT_V})", "x", la=lat, lo=lon)
    save_esm(fig, "esm_polar_chgseas")


ALL = ["esm_checks", "esm_clim", "esm_steady", "esm_dist", "esm_dchg_ann", "esm_dchg_pct", "esm_dchg_seas", "esm_series",
       "esm_zonal", "esm_regions", "esm_fieldsig", "esm_rolling", "esm_eof", "esm_ext", "esm_p99seas", "esm_f108seas",
       "esm_station", "esm_tao", "esm_ndbc", "esm_6h", "esm_polar_mean", "esm_polar_chg", "esm_polar_trseas", "esm_polar_chgseas"]
if __name__ == "__main__":
    for n in (sys.argv[1:] or ALL):
        globals()[n](); print("done", n, flush=True)
