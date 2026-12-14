"""Trends for the homogeneous sub-period 2000-2026 (and 1987-1999 for contrast) on the 0.5 deg grid.
Same methods as the main analysis: Theil-Sen + Mann-Kendall (lag-1 corrected), Benjamini-Hochberg FDR (alpha 0.10)."""
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
z = np.load("outputs/cache/seasonal_1987_2026.npz")
YEARS = np.arange(1987, 2027)
lat = xr.open_dataset("outputs/wind_speed_results.nc").lat_c.values
W = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 720))
def mk_ts(A, t):
    n, P = A.shape; S = np.zeros(P)
    for i in range(n - 1): S += np.sum(np.sign(A[i + 1:] - A[i]), 0)
    var0 = n * (n - 1) * (2 * n + 5) / 18
    ii, jj = np.triu_indices(n, 1); dt = (t[jj] - t[ii])[:, None]
    sl = np.empty(P, np.float32)
    for c in range(0, P, 20000):
        sl[c:c + 20000] = np.median((A[jj, c:c + 20000] - A[ii, c:c + 20000]) / dt, 0)
    res = A - sl[None] * (t - t.mean())[:, None]; res -= res.mean(0)
    r1 = np.sum(res[1:] * res[:-1], 0) / np.maximum(np.sum(res ** 2, 0), 1e-12)
    var = var0 * (1 + 2 * (1 - 1 / n) * np.clip(r1, 0, None))
    Zs = np.where(S > 0, (S - 1) / np.sqrt(var), np.where(S < 0, (S + 1) / np.sqrt(var), 0))
    return sl * 10, 2 * stats.norm.sf(np.abs(Zs))
def fdr(p, a=0.10):
    ok = np.isfinite(p); ps = p[ok]; n = ps.size; o = np.sort(ps); thr = a * np.arange(1, n + 1) / n
    pas = o <= thr; out = np.zeros_like(p, bool)
    if pas.any(): out[ok] = ps <= o[np.max(np.nonzero(pas)[0])]
    return out
res = {}; rows = []
seas = {s: z[f"ws_mean_{s}"].astype(np.float32) for s in ["DJF", "MAM", "JJA", "SON"]}
seas["ANN"] = np.mean([seas[s] for s in ["DJF", "MAM", "JJA", "SON"]], 0)
for per, (a, b) in {"2000-2026": (2000, 2026), "1987-1999": (1987, 1999)}.items():
    for p in ["ANN", "DJF", "MAM", "JJA", "SON"]:
        sel = (YEARS >= a) & (YEARS <= b); A = seas[p][sel].reshape(sel.sum(), -1)
        ok = np.all(np.isfinite(A), 0); sl = np.full(A.shape[1], np.nan, np.float32); pv = np.full(A.shape[1], np.nan)
        sl[ok], pv[ok] = mk_ts(A[:, ok], YEARS[sel].astype(float))
        sig = fdr(pv); sl, pv, sig = sl.reshape(360, 720), pv.reshape(360, 720), sig.reshape(360, 720)
        res[f"trend_{p}_{per}"] = sl; res[f"sig_{p}_{per}"] = sig
        okw = np.isfinite(sl)
        rows.append({"period": per, "season": p, "mean trend (m/s/dec)": np.sum(sl[okw] * W[okw]) / W[okw].sum(),
                     "% area FDR-sig": 100 * np.sum(W * sig) / W.sum(),
                     "% area FDR-sig faster": 100 * np.sum(W * (sig & (sl > 0))) / W.sum(),
                     "% area FDR-sig slower": 100 * np.sum(W * (sig & (sl < 0))) / W.sum()})
        print(rows[-1], flush=True)
np.savez_compressed("ms_analysis/subperiod_trends.npz", **res)
pd.DataFrame(rows).to_csv("outputs/tables/H2_subperiod_trend_maps.csv", index=False)
