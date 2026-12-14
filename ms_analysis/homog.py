"""Homogeneity check of ERA5 10 m wind speed against independent in situ networks.
For every site: monthly difference D = ERA5 - observation (matched months), seasonal cycle of D removed per site.
Network series: per year (Dec-Nov), median over sites of the site-mean anomaly of D (site needs >= 6 valid months in the year).
Tests: Theil-Sen trend + Mann-Kendall p (lag-1 corrected as in the main analysis), Pettitt change point,
and the mean difference before/after 1998 (Welch t). Site-level: Theil-Sen trend of annual D per site (>= 20 years)."""
import numpy as np, pandas as pd
from scipy import stats
z = np.load("ms_analysis/matched_series.npz", allow_pickle=True)
mon = z["months"]; years_m = z["years_m"]; months_m = z["months_m"]; YEARS = np.arange(1987, 2027)
def mk_p(y, t):
    n = len(y); S = sum(np.sign(y[j] - y[i]) for i in range(n - 1) for j in range(i + 1, n))
    sl = stats.theilslopes(y, t).slope; res = y - sl * (t - t.mean()); res = res - res.mean()
    r1 = max(0, np.sum(res[1:] * res[:-1]) / np.sum(res ** 2))
    var = n * (n - 1) * (2 * n + 5) / 18 * (1 + 2 * (1 - 1 / n) * r1)
    Z = (S - np.sign(S)) / np.sqrt(var); return sl * 10, 2 * stats.norm.sf(abs(Z))
def pettitt(x):
    n = len(x); U = np.array([np.sum(np.sign(x[j + 1:, None] - x[None, :j + 1])) for j in range(n - 1)])
    k = int(np.argmax(np.abs(U))); K = abs(U[k]); return k, min(1, 2 * np.exp(-6 * K ** 2 / (n ** 3 + n ** 2)))
out_series, rows, site_rows = {}, [], []
for net, o, e, v, minyrs in [("Tropical moored buoys", "tb_o", "tb_e", "tb_v", 15), ("NDBC buoys", "nd_o", "nd_e", "nd_v", 15),
                             ("Land stations", "st_o", "st_e", "st_v", 20)]:
    O, E, V = z[o].astype(float), z[e].astype(float), z[v].astype(bool) & np.isfinite(z[e])
    D = np.where(V, E - O, np.nan)
    for m in range(1, 13):
        s = months_m == m; D[:, s] -= np.nanmean(D[:, s], 1, keepdims=True)
    ann = np.full((D.shape[0], len(YEARS)), np.nan)
    for k, y in enumerate(YEARS):
        s = years_m == y; cnt = np.isfinite(D[:, s]).sum(1)
        with np.errstate(all="ignore"):
            ann[:, k] = np.where(cnt >= 6, np.nanmean(D[:, s], 1), np.nan)
    nsite = np.isfinite(ann).sum(0)
    ser = np.where(nsite >= 5, np.nanmedian(ann, 0), np.nan)
    ok = np.isfinite(ser); t = YEARS[ok].astype(float); y = ser[ok]
    sl, p = mk_p(y, t); k, pp = pettitt(y)
    pre, post = y[t < 1998], y[t >= 1998]
    tt = stats.ttest_ind(pre, post, equal_var=False) if len(pre) > 2 else None
    # site trends
    st = []
    for i in range(ann.shape[0]):
        g = np.isfinite(ann[i])
        if g.sum() >= minyrs:
            st.append(stats.theilslopes(ann[i][g], YEARS[g]).slope * 10)
    st = np.array(st)
    rows.append({"network": net, "years with >=5 sites": int(ok.sum()), "first year": int(t[0]), "median sites per year": float(np.median(nsite[ok])),
                 "trend of ERA5-obs (m/s/dec)": sl, "MK p": p, "Pettitt year": int(t[k + 1]), "Pettitt p": pp,
                 "mean before 1998": pre.mean() if len(pre) else np.nan, "mean 1998 on": post.mean(),
                 "Welch p (before vs after 1998)": tt.pvalue if tt is not None else np.nan,
                 "sites with trend": len(st), "median site trend of ERA5-obs (m/s/dec)": np.median(st),
                 "% sites ERA5-obs trend > 0": 100 * np.mean(st > 0)})
    out_series[net] = (ser, nsite)
tab = pd.DataFrame(rows); tab.to_csv("outputs/tables/H1_homogeneity_ERA5_minus_obs.csv", index=False)
np.savez("ms_analysis/homog_series.npz", **{k.replace(" ", "_"): v[0] for k, v in out_series.items()},
         **{"n_" + k.replace(" ", "_"): v[1] for k, v in out_series.items()})
pd.set_option("display.width", 250); print(tab.round(4).T.to_string())
