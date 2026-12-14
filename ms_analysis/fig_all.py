"""Main-text figures for the Climate Dynamics manuscript. Run: python3 ms_analysis/fig_all.py [names...]"""
import sys
sys.path.insert(0, "ms_analysis")
from jstyle import *
from jmaps import *
import numpy as np, pandas as pd, xarray as xr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
from mkcorr import mk_ts

R = "outputs/"
T = R + "tables/"
d = xr.open_dataset(R + "wind_speed_results.nc")
latc, lonc, lat, lon = d.lat_c.values, d.lon_c.values, d.lat.values, d.lon.values
YEARS = np.arange(1987, 2027)
TR = ubins(0.3, 0.05)


def wmean2(f, la):
    w = np.cos(np.deg2rad(la))[:, None] * np.ones_like(f); ok = np.isfinite(f)
    return np.sum(f[ok] * w[ok]) / np.sum(w[ok])


def fmtp(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def theilsen(y, t):
    s = stats.theilslopes(y, t); return s.slope, s.intercept


# ------------------------------------------------------------------ Fig 1: climatology + observing networks
def fig01():
    clim = d.decadal_mean_ws.sel(period="ANN").mean("decade").values
    st = pd.read_csv(T + "C_station_validation.csv").dropna(subset=["corr_monthly"])
    nd = pd.read_csv(T + "E_ndbc_validation.csv").dropna(subset=["corr_monthly"])
    tb = pd.read_csv(T + "D_buoy_validation.csv").dropna(subset=["corr_monthly"])
    fig = plt.figure(figsize=(W2, 84 * MM))
    ax = fig.add_axes([0.0, 0.17, 0.80, 0.76])
    B = list(np.arange(0, 12.1, 1.0))
    m = plot_map(ax, clim, lat, lon, SEQ, B, extend="max", step=2)
    for df, mk, c, lab, s in [(st, "^", "#D55E00", f"Land stations (n = {len(st)})", 5),
                              (nd, "o", "#E69F00", f"NDBC buoys (n = {len(nd)})", 5),
                              (tb, "s", "#009E73", f"Tropical moored buoys (n = {len(tb)})", 5)]:
        x, y = equal_earth(df.lon.values, df.lat.values)
        ax.scatter(x, y, marker=mk, s=s, c=c, edgecolors="white", linewidths=0.25, zorder=12, label=lab)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, -0.13), ncol=3, fontsize=7, handletextpad=0.3, columnspacing=1.2,
              markerscale=1.6)
    panel(ax, "a", "Mean 10 m wind speed, 1987–2026, and the validation networks", y=1.01)
    cbar(fig, m, fig.add_axes([0.22, 0.045, 0.36, 0.025]), f"Wind speed ({UNIT_V})", B)
    az = fig.add_axes([0.835, 0.17, 0.15, 0.76])
    for p, c, ls, lab in [("ANN", C_GLOBAL, "-", "Year"), ("DJF", C_OCEAN, "-", "DJF"), ("JJA", C_LAND, "--", "JJA")]:
        f = d.decadal_mean_ws.sel(period=p).mean("decade").values
        zz = np.abs(lat) <= 85
        az.plot(np.nanmean(f, 1)[zz], zonal_y(lat[zz]), color=c, ls=ls, lw=0.9 if p == "ANN" else 0.7, label=lab)
    align_zonal(fig, ax, az)
    az.set_xlabel(f"Zonal mean ({UNIT_V})"); az.set_xlim(0, 11); az.grid(axis="x")
    az.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7, handlelength=1.0, columnspacing=0.6)
    panel(az, "b", "", x=-0.32, y=1.0)
    save(fig, "Fig01")


# ------------------------------------------------------------------ Fig 2: series, two-segment fit, rolling trends
def fig02():
    S = pd.read_csv(T + "annual_mean_series.csv", index_col=0)
    tab = pd.read_csv(T + "series_trends_stilling.csv").set_index("domain")
    roll = pd.read_csv(T + "B2_rolling_trends.csv")
    fig, axs = plt.subplots(2, 2, figsize=(W2, 100 * MM))
    doms = [("Global", C_GLOBAL), ("Ocean", C_OCEAN), ("Land", C_LAND)]
    for k, (ax, (dname, c)) in enumerate(zip([axs[0, 0], axs[0, 1], axs[1, 0]], doms)):
        y = S[dname].values; a = y - y.mean(); r = tab.loc[dname]
        ax.bar(YEARS, a, color=np.where(a >= 0, c, "0.65"), width=0.75, alpha=0.85, lw=0)
        sl, ic = theilsen(a, YEARS)
        ax.plot(YEARS, ic + sl * YEARS, color="k", lw=0.9, ls="--")
        b = int(r["break year"]); X = np.c_[np.ones(40), YEARS - b, np.clip(YEARS - b, 0, None)]
        cf, *_ = np.linalg.lstsq(X, a, rcond=None); ax.plot(YEARS, X @ cf, color=C_GREEN, lw=1.1)
        ax.axvline(int(r["Pettitt year"]) - 0.5, color="0.4", lw=0.6, ls=":")
        ax.axhline(0, color="0.3", lw=0.4)
        txt = (f"Theil–Sen {r['trend (m/s/dec)']:+.3f} {UNIT_TR} (p {fmtp(r['MK p'])})\n"
               f"Two-segment fit, break {b}: {r['slope before (m/s/dec)']:+.3f} / {r['slope after (m/s/dec)']:+.3f}\n"
               f"Pettitt change point {int(r['Pettitt year'])} (p {fmtp(r['Pettitt p'])})")
        ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", fontsize=7, linespacing=1.25)
        ax.set_xlim(1986, 2027); ax.set_ylabel(f"Anomaly ({UNIT_V})")
        lim = max(0.16, np.abs(a).max() * 2.7); ax.set_ylim(-lim * 0.6, lim)
        panel(ax, "abc"[k], f"{dname} (mean {y.mean():.2f} {UNIT_V})")
    ax = axs[1, 1]
    for dname, c in doms:
        q = roll[roll.series == dname]
        ax.plot(q.centre, q.trend, color=c, lw=1.0, label=dname)
        sig = q[q.p < 0.05]; ax.scatter(sig.centre, sig.trend, s=6, color=c, zorder=5, lw=0)
    ax.axhline(0, color="0.3", lw=0.4); ax.set_xlabel("20-year window"); ax.set_ylabel(f"Trend ({UNIT_TR})")
    ax.legend(loc="upper right", fontsize=7); ax.grid(axis="y")
    ax.set_xticks([1997, 2002, 2007, 2012, 2017]); ax.set_xticklabels(["1987–06", "1992–11", "1997–16", "2002–21", "2007–26"])
    ax.text(0.02, 0.04, "dots: Mann–Kendall p < 0.05", transform=ax.transAxes, fontsize=7, color="0.3")
    panel(ax, "d", "Rolling 20-year trends")
    h = [Line2D([], [], color="k", ls="--", lw=0.9), Line2D([], [], color=C_GREEN, lw=1.1), Line2D([], [], color="0.4", ls=":", lw=0.6)]
    fig.legend(h, ["Theil–Sen trend", "Two-segment fit", "Pettitt change point"], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.005), fontsize=7)
    fig.tight_layout(h_pad=1.6, w_pad=1.5, rect=(0, 0.04, 1, 1))
    save(fig, "Fig02")


# ------------------------------------------------------------------ Fig 3: annual trend map + zonal mean
REGS = [(-180, 180, -65, -45, "Southern Ocean", "left"), (-180, -90, -15, 15, "Tropical Pacific", "left")]


def fig03():
    tr = d.trend_ws_per_decade.sel(period="ANN").values; sig = d.trend_sig_FDR.sel(period="ANN").values > 0
    fig = plt.figure(figsize=(W2, 84 * MM))
    ax = fig.add_axes([0.0, 0.17, 0.80, 0.76])
    m = plot_map(ax, tr, latc, lonc, DIV, TR, stipple=sig)
    for lo0, lo1, la0, la1, lab, ha in REGS:
        box(ax, lo0, lo1, la0, la1, lab, ha=ha)
    g = wmean2(tr, latc); fs = 100 * np.sum(np.cos(np.deg2rad(latc))[:, None] * sig) / np.sum(np.cos(np.deg2rad(latc))[:, None] * np.ones_like(sig))
    ax.text(1.0, -0.035, f"Global mean {g:+.3f} {UNIT_TR}\nFDR-significant area {fs:.1f}%", transform=ax.transAxes,
            ha="right", va="top", fontsize=7)
    panel(ax, "a", "Trend of annual mean 10 m wind speed, 1987–2026", y=1.01)
    cbar(fig, m, fig.add_axes([0.22, 0.07, 0.36, 0.025]), f"Trend ({UNIT_TR})", TR)
    az = fig.add_axes([0.835, 0.17, 0.15, 0.76])
    for p, c, ls, lab in [("ANN", C_GLOBAL, "-", "Year"), ("DJF", C_OCEAN, "-", "DJF"), ("JJA", C_LAND, "--", "JJA")]:
        f = d.trend_ws_per_decade.sel(period=p).values
        zz = np.abs(latc) <= 85
        az.plot(np.nanmean(f, 1)[zz], zonal_y(latc[zz]), color=c, ls=ls, lw=0.9 if p == "ANN" else 0.7, label=lab)
    align_zonal(fig, ax, az)
    az.axvline(0, color="0.4", lw=0.4); az.set_xlim(-0.08, 0.17); az.grid(axis="x")
    az.set_xlabel(f"Zonal mean\n({UNIT_TR})"); az.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7, handlelength=1.0, columnspacing=0.6)
    panel(az, "b", "", x=-0.32, y=1.0)
    save(fig, "Fig03")


# ------------------------------------------------------------------ Fig 4: seasonal trends
def fig04():
    tab = pd.read_csv(T + "trend_area_summary.csv").set_index(["period", "domain"])
    fig, axs = plt.subplots(2, 2, figsize=(W2, 98 * MM))
    for k, (ax, s) in enumerate(zip(axs.flat, ["DJF", "MAM", "JJA", "SON"])):
        m = plot_map(ax, d.trend_ws_per_decade.sel(period=s).values, latc, lonc, DIV, TR,
                     stipple=d.trend_sig_FDR.sel(period=s).values > 0, labels=(k % 2 == 0))
        r = tab.loc[(s, "global")]
        panel(ax, "abcd"[k], s, x=0.035 if k % 2 == 0 else 0.0)
        ax.text(1.0, 1.0, f"global {r['mean trend (m/s/dec)']:+.3f} {UNIT_TR};  FDR area {r['% area FDR-sig']:.1f}%",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="0.25")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.13, wspace=0.03, hspace=0.14)
    cbar(fig, m, fig.add_axes([0.32, 0.065, 0.36, 0.022]), f"Trend ({UNIT_TR})", TR)
    save(fig, "Fig04")


# ------------------------------------------------------------------ Fig 5: extremes
def fig05():
    ext = pd.read_csv(T + "extremes_trend_summary.csv").set_index(["variable", "domain"])
    spec = [("trend_ws_p99_ANN", "99th percentile of hourly speed", ubins(0.6, 0.1), UNIT_TR, "99th percentile"),
            ("trend_ws_dmax_ANN", "Mean daily maximum speed", ubins(0.6, 0.1), UNIT_TR, "Mean daily maximum"),
            ("trend_f_ge10p8_ANN", "Share of hours ≥ 10.8 m s$^{-1}$", ubins(3, 0.5), "percentage points decade$^{-1}$", "Strong-wind hours (≥10.8 m/s)"),
            ("trend_f_lt3_ANN", "Share of hours < 3 m s$^{-1}$", ubins(3, 0.5), "percentage points decade$^{-1}$", "Light-wind hours (<3 m/s)")]
    fig, axs = plt.subplots(2, 2, figsize=(W2, 124 * MM))
    for k, (ax, (v, title, B, unit, key)) in enumerate(zip(axs.flat, spec)):
        m = plot_map(ax, d[v].values, latc, lonc, DIV, B, labels=(k % 2 == 0))
        panel(ax, "abcd"[k], title, x=0.035 if k % 2 == 0 else 0.0, y=1.06)
        r = ext.loc[(key, "global")]
        ax.text(1.0, 1.0, f"global {r['mean trend per decade']:+.3f};  FDR area +{r['% area FDR-sig increase']:.1f}% / −{r['% area FDR-sig decrease']:.1f}%",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="0.25")
        ax.texts[-1].set_position((1.0, 1.0))
        pos = ax.get_position()
        if k >= 2 or True:
            pass
        ax._cb = (m, B, unit)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.10, wspace=0.03, hspace=0.60)
    for k, ax in enumerate(axs.flat):
        m, B, unit = ax._cb; p = ax.get_position()
        cbar(fig, m, fig.add_axes([p.x0 + p.width * 0.22, p.y0 - 0.035, p.width * 0.56, 0.016]), f"Trend ({unit})", B)
    save(fig, "Fig05")


# ------------------------------------------------------------------ Fig 6: polar regions
def fig06():
    ps = pd.read_csv(T + "polar_summary.csv").set_index(["region", "period"])
    tr = d.trend_ws_per_decade.sel(period="ANN").values; sig = d.trend_sig_FDR.sel(period="ANN").values > 0
    p99 = d.trend_ws_p99_ANN.values
    fig = plt.figure(figsize=(W2, 112 * MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1, 1, 1.05], wspace=0.16, hspace=0.24,
                          left=0.01, right=0.99, top=0.95, bottom=0.13)
    TRp = ubins(0.3, 0.05); P99 = ubins(0.6, 0.1)
    for row, (north, name) in enumerate([(True, "Arctic"), (False, "Antarctic")]):
        a1 = fig.add_subplot(gs[row, 0]); a2 = fig.add_subplot(gs[row, 1])
        m1 = polar_map(a1, tr, latc, lonc, north, DIV, TRp, stipple=sig)
        m2 = polar_map(a2, p99, latc, lonc, north, DIV, P99)
        r = ps.loc[(name, "ANN")]
        panel(a1, "ad"[row], f"{name}: trend of mean speed")
        panel(a2, "be"[row], f"{name}: trend of 99th percentile")
        a1.text(0.5, -0.02, f"cell mean {r['mean trend (m/s/dec)']:+.3f};  FDR +{r['% area FDR-sig faster']:.1f}% / −{r['% area FDR-sig slower']:.1f}%",
                transform=a1.transAxes, fontsize=7, va="top", ha="center", color="0.25")
        a3 = fig.add_subplot(gs[row, 2])
        PS = pd.read_csv(T + "polar_annual_series.csv", index_col=0)
        def rm5(x):
            return pd.Series(x).rolling(5, center=True, min_periods=3).mean().values
        scol = {"DJF": C_OCEAN, "MAM": C_GREEN, "JJA": C_LAND, "SON": "#CC79A7"}
        ann = PS[f"{name}_ANN"].values; base = ann.mean()
        a3.bar(YEARS, ann - base, color=np.where(ann - base >= 0, "#E8A39B", "#A9C4E0"), width=0.75, lw=0, label="Year")
        for sname, c in scol.items():
            v = PS[f"{name}_{sname}"].values
            a3.plot(YEARS, rm5(v - v.mean()), color=c, lw=0.8, label=f"{sname} (5-yr mean)")
        a3.plot(YEARS, rm5(ann - base), color="k", lw=1.4, label="Year (5-yr mean)")
        sl_, p_ = mk_ts(ann, YEARS)
        a3.text(0.02, 0.03, f"annual trend {sl_:+.3f} {UNIT_TR} (p {fmtp(p_)})", transform=a3.transAxes, fontsize=7, va="bottom")
        a3.axhline(0, color="0.4", lw=0.4); a3.set_xlim(1986, 2027)
        a3.set_ylabel(f"Anomaly ({UNIT_V})"); a3.grid(axis="y")
        if row == 0:
            a3.legend(loc="upper left", ncol=2, fontsize=7, handlelength=1.0, columnspacing=0.6, labelspacing=0.2)
        lo_, hi_ = a3.get_ylim(); a3.set_ylim(lo_ - 0.25 * (hi_ - lo_), hi_ + 0.85 * (hi_ - lo_))
        panel(a3, "cf"[row], f"{name}: area-mean anomaly")
    cbar(fig, m1, fig.add_axes([0.05, 0.06, 0.27, 0.018]), f"Mean-speed trend ({UNIT_TR})", TRp)
    cbar(fig, m2, fig.add_axes([0.37, 0.06, 0.27, 0.018]), f"P99 trend ({UNIT_TR})", P99)
    save(fig, "Fig06")


# ------------------------------------------------------------------ Fig 9: EOF
def fig09():
    z = np.load(R + "cache/seasonal_1987_2026.npz")
    A = np.mean([z[f"ws_mean_{s}"].astype(float) for s in ["DJF", "MAM", "JJA", "SON"]], 0)   # (40, 360, 720)
    A = A.reshape(40, 180, 2, 360, 2).mean((2, 4)); la1 = latc.reshape(180, 2).mean(1); lo1 = lonc.reshape(360, 2).mean(1)
    wq = np.sqrt(np.cos(np.deg2rad(la1)))[:, None]
    X = (A - A.mean(0)) * wq; Xf = X.reshape(40, -1); ok = np.all(np.isfinite(Xf), 0)
    U, S, Vt = np.linalg.svd(Xf[:, ok], full_matrices=False); var = S ** 2 / np.sum(S ** 2)
    oni = None
    fig = plt.figure(figsize=(W2, 96 * MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], wspace=0.12, hspace=0.3, left=0.01, right=0.99, top=0.95, bottom=0.14)
    B = ubins(0.6, 0.1)
    for k in range(2):
        pat = np.full(Xf.shape[1], np.nan); pat[ok] = Vt[k] * S[k] / np.sqrt(40); pat = pat.reshape(180, 360) / wq
        pc = U[:, k] * np.sqrt(40)
        if np.nanmean(pat) < 0:
            pat, pc = -pat, -pc
        ax = fig.add_subplot(gs[k, 0]); m = plot_map(ax, pat, la1, lo1, DIV, B)
        panel(ax, "ac"[k], f"EOF{k + 1} ({100 * var[k]:.1f}% of variance)", x=0.035)
        ap = fig.add_subplot(gs[k, 1])
        ap.bar(YEARS, pc, color=np.where(pc >= 0, "#C0392B", "#2E6DA4"), width=0.75, lw=0)
        s_, i_ = theilsen(pc, YEARS); ap.plot(YEARS, i_ + s_ * YEARS, "k--", lw=0.8)
        _, p = mk_ts(pc, YEARS)
        ap.text(0.02, 0.97, f"trend {10 * s_:+.2f} per decade (MK p = {p:.2f})", transform=ap.transAxes, va="top", fontsize=7)
        ap.axhline(0, color="0.3", lw=0.4); ap.set_xlim(1986, 2027); ap.set_ylabel(f"PC{k + 1} (standardized)")
        panel(ap, "bd"[k], f"PC{k + 1}")
        np.save(f"ms_analysis/pc{k + 1}.npy", pc)
    cbar(fig, m, fig.add_axes([0.13, 0.07, 0.36, 0.022]), f"Speed anomaly per unit PC ({UNIT_V})", B)
    save(fig, "Fig09")


# ------------------------------------------------------------------ Fig 10: speed change vs direction change
def fig10():
    z = np.load("ms_analysis/sec12_fields.npz")
    t = pd.read_csv(T + "speed_vs_direction_change_ownuv.csv")
    lab = ["0–5", "5–10", "10–20", "20–45", ">45"]
    fig, axs = plt.subplots(1, 4, figsize=(W2, 52 * MM), sharey=True)
    for k, (ax, s) in enumerate(zip(axs, ["DJF", "MAM", "JJA", "SON"])):
        dth, dV = z[f"dth_{s}"], z[f"dV_{s}"]; ok = np.isfinite(dth) & np.isfinite(dV)
        cls = np.digitize(np.abs(dth[ok]), [5, 10, 20, 45]); x = dV[ok]
        data = [x[cls == i] for i in range(5)]
        bp = ax.boxplot(data, showfliers=False, widths=0.62, patch_artist=True, medianprops=dict(color="k", lw=1.0),
                        boxprops=dict(lw=0.5), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
        q = t[t.season == s]
        shares = q[q["|dir change| class (deg)"].isin(["0-5", "5-10", "10-20", "20-45", ">45"])]["share of area %"].values
        for b, sh in zip(bp["boxes"], shares):
            b.set_facecolor(cmc.oslo_r(0.15 + 0.6 * sh / 70)); b.set_edgecolor("0.2")
        for i, sh in enumerate(shares):
            ax.text(i + 1, -0.93, f"{sh:.0f}%", ha="center", fontsize=7, color="0.3")
        rho = q[q["|dir change| class (deg)"].str.startswith("Spearman")]["median speed change (m/s)"].values[0]
        ax.axhline(0, c="0.4", lw=0.5, ls="--")
        ax.set_xticks(range(1, 6)); ax.set_xticklabels(lab, rotation=35); ax.set_ylim(-1.0, 0.9)
        ax.set_xlabel("|Δθ| (°)")
        panel(ax, "abcd"[k], s)
        ax.text(1.0, 1.01, f"ρ = {rho:+.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
    axs[0].set_ylabel(f"Speed change ({UNIT_V})")
    fig.tight_layout(w_pad=0.5)
    save(fig, "Fig10")


# ------------------------------------------------------------------ Fig 7: homogeneity against independent networks
def fig07():
    """ERA5 and observed anomalies at the same sites and months (fixed networks), and site-level steps."""
    dz = np.load("ms_analysis/decomp_series.npz")
    H8 = pd.read_csv(T + "H8_decomposition_ERA5_OBS.csv").set_index(["network", "sample"])
    H9 = pd.read_csv(T + "H9_step_after_amplitude_term.csv").set_index("network")
    z = np.load("ms_analysis/matched_series.npz", allow_pickle=True)
    fig = plt.figure(figsize=(W2, 118 * MM))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.28, left=0.08, right=0.99, top=0.95, bottom=0.08)
    specs = [("Tropical buoys", "Tropical_buoys__fixed_network", "a"), ("Land stations", "Land_stations__fixed_network", "b"),
             ("NDBC buoys", "NDBC_buoys__fixed_network", "c")]
    for k, (name, key, let) in enumerate(specs):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        mo, me, md = dz[key]
        ax.plot(YEARS, me, color="#C0392B", lw=1.1, marker="o", ms=1.8, label="ERA5 at the sites")
        ax.plot(YEARS, mo, color="0.15", lw=1.1, marker="s", ms=1.6, label="Observed")
        for y_, c_ in [(me, "#C0392B"), (mo, "0.15")]:
            ax.hlines(np.nanmean(y_[YEARS < 1998]), 1987, 1997.5, color=c_, lw=0.7, ls="--")
            ax.hlines(np.nanmean(y_[YEARS >= 1998]), 1997.5, 2026, color=c_, lw=0.7, ls="--")
        r = H8.loc[(name, "fixed network")]; q = H9.loc[name]
        ax.axvline(1997.5, color="0.6", lw=0.5, ls=":"); ax.axhline(0, color="0.3", lw=0.4)
        ax.set_xlim(1986.5, 2026.5); ax.set_ylabel(f"Anomaly ({UNIT_V})"); ax.grid(axis="y")
        txt = (f"step after 1998: ERA5 {r['ERA5 step']:+.2f}, observed {r['OBS step']:+.2f} {UNIT_V}\n"
               f"ERA5 step not explained by observations: {q['ERA5 step not explained by OBS (m/s)']:+.2f} {q['step CI']}")
        ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", fontsize=7, linespacing=1.3)
        lo, hi = ax.get_ylim(); ax.set_ylim(lo - 0.3 * (hi - lo), hi + 0.55 * (hi - lo))
        if k == 0:
            ax.legend(loc="lower right", fontsize=7, ncol=2)
        panel(ax, let, f"{name} (fixed network, n = {int(r['sites'])})")
    # site-level steps: ERA5 vs observed
    ax = fig.add_subplot(gs[1, 1])
    YR = YEARS; ym, mm = z["years_m"], z["months_m"]
    def site_steps(o, e, v):
        O, E = z[o].astype(float), z[e].astype(float); V = z[v].astype(bool) & np.isfinite(E) & np.isfinite(O)
        out = []
        for X in (O, E):
            X = np.where(V, X, np.nan)
            with np.errstate(all="ignore"):
                for m_ in range(1, 13):
                    s_ = mm == m_; X[:, s_] -= np.nanmean(X[:, s_], 1, keepdims=True)
                A = np.full((X.shape[0], 40), np.nan)
                for kk, yv in enumerate(YR):
                    s_ = ym == yv; c_ = np.isfinite(X[:, s_]).sum(1); A[:, kk] = np.where(c_ >= 6, np.nanmean(X[:, s_], 1), np.nan)
            out.append(A)
        AO, AE = out; pre, post = YR < 1998, YR >= 1998
        keep = (np.isfinite(AO[:, pre]).sum(1) >= 5) & (np.isfinite(AO[:, post]).sum(1) >= 5)
        so = np.nanmean(AO[keep][:, post], 1) - np.nanmean(AO[keep][:, pre], 1)
        se = np.nanmean(AE[keep][:, post], 1) - np.nanmean(AE[keep][:, pre], 1)
        return so, se
    for (o, e, v), c, lab, mk, sz in [(("st_o", "st_e", "st_v"), "#E69F00", "Land stations", "^", 3),
                                      (("nd_o", "nd_e", "nd_v"), C_OCEAN, "NDBC buoys", "o", 5),
                                      (("tb_o", "tb_e", "tb_v"), C_GREEN, "Tropical buoys", "s", 7)]:
        so, se = site_steps(o, e, v)
        ax.scatter(so, se, s=sz, color=c, marker=mk, alpha=0.6 if c != C_GREEN else 0.9, lw=0, label=lab)
    lim = [-1.0, 1.0]; ax.plot(lim, lim, color="0.3", lw=0.6); ax.plot(lim, [0, 0], color="0.6", lw=0.4); ax.plot([0, 0], lim, color="0.6", lw=0.4)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Observed step ({UNIT_V})"); ax.set_ylabel(f"ERA5 step ({UNIT_V})")
    ax.legend(loc="lower right", fontsize=7, markerscale=1.5)
    panel(ax, "d", "Step after 1998 at each site (1:1 line)")
    save(fig, "Fig07")


# ------------------------------------------------------------------ Fig 8: sub-period trends
def fig08():
    sp = np.load("ms_analysis/subperiod_trends.npz")
    H2 = pd.read_csv(T + "H2_subperiod_trend_maps.csv").set_index(["period", "season"])
    H10 = pd.read_csv(T + "H10_trends_with_CI.csv")
    step = np.load("ms_analysis/step98_map.npy")
    fig = plt.figure(figsize=(W2, 150 * MM))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.3, 1], hspace=0.32, wspace=0.42, left=0.01, right=0.99, top=0.96, bottom=0.07)
    ax = fig.add_subplot(gs[0, 0]); SB = ubins(0.6, 0.1)
    m0 = plot_map(ax, step, latc, lonc, DIV, SB)
    panel(ax, "a", "Mean, 1998–2026 minus 1987–1997", x=0.035)
    ax.text(1.0, 1.0, "global +0.073", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="0.25")
    p0 = ax.get_position()
    TRs = ubins(0.6, 0.1)
    for k, per in enumerate(["1987-1999", "2000-2026"]):
        ax = fig.add_subplot(gs[k + 1, 0])
        m = plot_map(ax, sp[f"trend_ANN_{per}"], latc, lonc, DIV, TRs, stipple=sp[f"sig_ANN_{per}"])
        r = H2.loc[(per, "ANN")]
        panel(ax, "bc"[k], f"Trend {per.replace('-', '–')}", x=0.035)
        ax.text(1.0, 1.0, f"mean {r['mean trend (m/s/dec)']:+.3f}; FDR +{abs(r['% area FDR-sig faster']):.1f}%/−{abs(r['% area FDR-sig slower']):.1f}%",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="0.25")
    fig.canvas.draw()
    cbar(fig, m0, fig.add_axes([0.03, 0.035, 0.24, 0.012]), f"Difference ({UNIT_V})", SB)
    cbar(fig, m, fig.add_axes([0.31, 0.035, 0.24, 0.012]), f"Trend ({UNIT_TR})", TRs)
    ab = fig.add_subplot(gs[:, 1])
    names = {"Global": "Global", "Ocean": "Ocean", "Land": "Land", "Tropical Pacific (15S-15N, 180-90W)": "Tropical Pacific",
             "Southern Ocean (45-65S)": "Southern Ocean", "Arctic (north of 50N)": "Arctic"}
    regs = list(names); yb = np.arange(len(regs))[::-1] * 1.0
    cols = {"1987-2026": "0.25", "1987-1999": "#9ecae1", "2000-2026": "#C0392B"}
    off = {"1987-2026": 0.27, "1987-1999": 0.0, "2000-2026": -0.27}
    for per in cols:
        q = H10[H10.period == per].set_index("series").loc[regs]
        yy = yb + off[per]
        ab.errorbar(q.trend, yy, xerr=[q.trend - q["CI low"], q["CI high"] - q.trend], fmt="o", ms=3.2, color=cols[per],
                    ecolor=cols[per], elinewidth=0.9, capsize=1.5, label=per.replace("-", "–"))
        for x_, y_, p_ in zip(q.trend, yy, q["MK p"]):
            if p_ < 0.05:
                ab.text(x_, y_ + 0.09, "*", ha="center", va="bottom", fontsize=7, color=cols[per])
    ab.set_yticks(yb); ab.set_yticklabels([names[r] for r in regs]); ab.axvline(0, color="0.3", lw=0.5)
    ab.set_xlim(-0.2, 0.3); ab.set_xlabel(f"Theil–Sen trend ({UNIT_TR})"); ab.grid(axis="x")
    ab.legend(loc="upper center", bbox_to_anchor=(0.45, -0.07), ncol=3, fontsize=7)
    ab.spines["left"].set_visible(False); ab.tick_params(axis="y", length=0)
    ab.text(0.99, 0.005, "intervals clipped at the axis limits", transform=ab.transAxes, ha="right", fontsize=7, color="0.4")
    panel(ab, "d", "Trends with 95% intervals (* MK p < 0.05)")
    save(fig, "Fig08")


def figS27():
    sp = np.load("ms_analysis/subperiod_trends.npz")
    H2 = pd.read_csv(T + "H2_subperiod_trend_maps.csv").set_index(["period", "season"])
    fig, axs = plt.subplots(2, 2, figsize=(W2, 104 * MM)); TRs = ubins(0.6, 0.1)
    for k, (ax, s) in enumerate(zip(axs.flat, ["DJF", "MAM", "JJA", "SON"])):
        m = plot_map(ax, sp[f"trend_{s}_2000-2026"], latc, lonc, DIV, TRs, stipple=sp[f"sig_{s}_2000-2026"], labels=(k % 2 == 0))
        r = H2.loc[("2000-2026", s)]
        panel(ax, "abcd"[k], f"{s}, 2000–2026", x=0.035 if k % 2 == 0 else 0.0)
        ax.text(1.0, 1.0, f"global {r['mean trend (m/s/dec)']:+.3f};  FDR area {r['% area FDR-sig']:.1f}%", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7, color="0.25")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.13, wspace=0.03, hspace=0.16)
    cbar(fig, m, fig.add_axes([0.32, 0.065, 0.36, 0.022]), f"Trend ({UNIT_TR})", TRs)
    save(fig, "FigS27")


def figS28():
    cp = np.load("ms_analysis/changepoint_map.npz")
    fig = plt.figure(figsize=(W2, 80 * MM)); ax = fig.add_axes([0.0, 0.16, 1.0, 0.78])
    B = ubins(0.4, 0.05)
    m = plot_map(ax, np.where(cp["sig"], cp["step"], np.nan), latc, lonc, DIV, B)
    panel(ax, "", "Step size at significant change points (mean after minus mean before)", x=0.03)
    cbar(fig, m, fig.add_axes([0.32, 0.08, 0.36, 0.03]), f"Step ({UNIT_V})", B)
    save(fig, "FigS28")


if __name__ == "__main__":
    names = sys.argv[1:] or ["fig01", "fig02", "fig03", "fig04", "fig05", "fig06", "fig07", "fig08", "fig09", "fig10"]
    for n in names:
        globals()[n](); print("done", n)


