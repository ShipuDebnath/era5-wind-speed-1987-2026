"""Fields for the Online Resource 1 figures (same statistics as the analysis notebook)."""
import json, sys
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
from rasterio.features import rasterize
from rasterio.transform import from_origin
sys.path.insert(0, "ms_analysis")
from mapstats import mk_ts_grid, fdr

R = "outputs/"
z = np.load(R + "cache/seasonal_1987_2026.npz")
S4 = ["DJF", "MAM", "JJA", "SON"]
YEARS = np.arange(1987, 2027).astype(float); NY = 40

d = xr.open_dataset(R + "wind_speed_results.nc")
lat, lon = d.lat.values, d.lon.values
land_geo = json.load(open("data/ne/ne_50m_land.geojson"))
LAND = rasterize(((f["geometry"], 1) for f in land_geo["features"]), out_shape=(721, 1440),
                 transform=from_origin(lon[0] - 0.125, lat[0] + 0.125, 0.25, 0.25), fill=0, dtype="uint8").astype(bool)


def block_mean(a, k=2):
    Hh, Ww = a.shape[-2] // k * k, a.shape[-1] // k * k
    a = a[..., :Hh, :Ww]
    return a.reshape(a.shape[:-2] + (Hh // k, k, Ww // k, k)).mean(axis=(-3, -1))


LANDc = block_mean(LAND.astype(float)) >= 0.5
out = {"LAND": LAND, "LANDc": LANDc}


def sc(v, p):
    return np.mean([z[f"{v}_{s}"] for s in S4], 0) if p == "ANN" else z[f"{v}_{p}"]


def trend(A3):
    sl, pv = mk_ts_grid(A3.reshape(NY, -1), YEARS)
    return sl.reshape(A3.shape[1:]), pv.reshape(A3.shape[1:])


# annual trends of extremes, wind classes and variability
for v in ["ws_p90", "ws_p99", "ws_dmax", "f_ge10p8", "f_ge17p2", "f_lt3", "ws_std", "ws_mean_6h"]:
    sl, pv = trend(sc(v, "ANN")); out[f"tr_{v}_ANN"] = sl; out[f"sig_{v}_ANN"] = fdr(pv, 0.10)
    print(v, "done", flush=True)
for v in ["ws_p99", "f_ge10p8"]:
    for s in S4:
        sl, pv = trend(sc(v, s)); out[f"tr_{v}_{s}"] = sl; out[f"sig_{v}_{s}"] = fdr(pv, 0.10)
    print(v, "seasons done", flush=True)

# 6-hourly minus hourly (time means)
out["d6_mean"] = np.nanmean(sc("ws_mean_6h", "ANN") - sc("ws_mean", "ANN"), 0)
out["d6_p99"] = np.nanmean(sc("ws_p99_6h", "ANN") - sc("ws_p99", "ANN"), 0)
out["d6_f108"] = np.nanmean(sc("f_ge10p8_6h", "ANN") - sc("f_ge10p8", "ANN"), 0)
out["d6_trend"] = out["tr_ws_mean_6h_ANN"] - d.trend_ws_per_decade.sel(period="ANN").values

# steadiness, distributions
u, v_, ws = sc("u_mean", "ANN"), sc("v_mean", "ANN"), sc("ws_mean", "ANN")
out["steady"] = np.nanmean(np.hypot(u, v_) / np.maximum(ws, 0.1), 0)

# EOFs (as notebook: 1 deg blocks, sqrt(cos) weights)
latc = d.lat_c.values
la1 = block_mean(np.repeat(latc[:, None], 720, 1), 2); wq = np.sqrt(np.cos(np.deg2rad(la1)))


def eof2(A3):
    A = block_mean(A3, 2); X = (A - A.mean(0)) * wq; Xf = X.reshape(NY, -1); ok = np.all(np.isfinite(Xf), 0)
    U, S, V = np.linalg.svd(Xf[:, ok], full_matrices=False); var = S ** 2 / np.sum(S ** 2)
    pat = np.full(Xf.shape[1], np.nan); pat[ok] = V[0] * S[0] / np.sqrt(NY); pat = pat.reshape(A.shape[1:]) / wq
    pc = U[:, 0] * np.sqrt(NY)
    if np.nanmean(pat) < 0:
        pat, pc = -pat, -pc
    return np.repeat(np.repeat(pat, 2, 0), 2, 1), pc, var


for s in S4:
    pat, pc, var = eof2(sc("ws_mean", s)); out[f"eof_{s}"] = pat; out[f"pc_{s}"] = pc; out[f"var_{s}"] = var[:2]
    print(s, "EOF1 %.2f%%" % (100 * var[0]))

# field significance, same random sequence as the notebook (default_rng(42), used only here)
RNG = np.random.default_rng(42)
Wc = np.cos(np.deg2rad(np.repeat(latc[:, None], 720, 1)))


def ols_p(A, t):
    t = t - t.mean(); n = len(t)
    b = (t[:, None] * (A - A.mean(0))).sum(0) / (t ** 2).sum()
    res = A - A.mean(0) - b * t[:, None]
    se = np.sqrt((res ** 2).sum(0) / (n - 2) / (t ** 2).sum())
    return 2 * stats.t.sf(np.abs(b / np.maximum(se, 1e-12)), n - 2)


for p in S4 + ["ANN"]:
    A = block_mean(sc("ws_mean", p), 2).reshape(NY, -1); okc = np.all(np.isfinite(A), 0); A = A[:, okc]
    w1 = block_mean(Wc, 2).ravel()[okc]
    obs = 100 * np.sum(w1 * (ols_p(A, YEARS) < 0.05)) / w1.sum()
    null = np.array([100 * np.sum(w1 * (ols_p(A[RNG.permutation(NY)], YEARS) < 0.05)) / w1.sum() for _ in range(300)])
    out[f"fs_obs_{p}"] = obs; out[f"fs_null_{p}"] = null
    print(p, "field sig obs %.2f null mean %.2f" % (obs, null.mean()), flush=True)

# zonal-mean annual anomaly (Hovmoller) and domain seasonal series on the 0.25 deg grid
W25 = np.cos(np.deg2rad(lat))[:, None] * np.ones((721, 1440))
full = {s: z[f"full_{s}"] for s in S4}; full["ANN"] = np.mean([full[s] for s in S4], 0)
zm = np.nanmean(full["ANN"], 2); out["hov"] = zm - zm.mean(0)
NL = LAND & (lat[:, None] >= 20) & (lat[:, None] <= 70) * np.ones((1, 1440), bool)
masks = {"Global": np.ones_like(LAND), "Ocean": ~LAND, "Land": LAND, "Northern land (20-70N)": NL}
for p in S4 + ["ANN"]:
    for k, m in masks.items():
        out[f"ser_{k}_{p}"] = np.array([np.nansum(np.where(m & np.isfinite(f), f, 0) * W25) / np.sum(W25 * (m & np.isfinite(f)))
                                        for f in full[p]])
# regional annual series (0.5 deg, as notebook)
LATc2 = np.repeat(latc[:, None], 720, 1); LONc2 = np.repeat(d.lon_c.values[None], 360, 0)
REG = json.load(open("ms_analysis/regions.json"))
annc = sc("ws_mean", "ANN")
for name, defs in REG.items():
    mk = np.zeros(LATc2.shape, bool)
    for lo0, lo1, la0, la1, kind in defs:
        mm = (LONc2 >= lo0) & (LONc2 <= lo1) & (LATc2 >= la0) & (LATc2 <= la1)
        mk |= mm & (LANDc if kind == "land" else ~LANDc)
    out[f"reg_{name}"] = np.array([np.sum(np.where(mk & np.isfinite(f), f, 0) * Wc) / np.sum(Wc * (mk & np.isfinite(f))) for f in annc])
np.savez_compressed("ms_analysis/esm_fields.npz", **out)
print("saved")
