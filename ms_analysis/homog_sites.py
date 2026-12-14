"""Site-level step test: sites with >= 5 valid years both in 1987-1997 and 1998-2026.
Step = mean annual D (ERA5-obs, seasonal cycle removed per site) after minus before 1998.
Also the network series restricted to these sites. Sign test (binomial) for the share of positive steps."""
import numpy as np, pandas as pd
from scipy import stats
z = np.load("ms_analysis/matched_series.npz", allow_pickle=True); YEARS = np.arange(1987, 2027)
years_m, months_m = z["years_m"], z["months_m"]
rows = []; ser_out = {}
for net, o, e, v in [("Tropical moored buoys", "tb_o", "tb_e", "tb_v"), ("NDBC buoys", "nd_o", "nd_e", "nd_v"), ("Land stations", "st_o", "st_e", "st_v")]:
    O, E, V = z[o].astype(float), z[e].astype(float), z[v].astype(bool) & np.isfinite(z[e])
    D = np.where(V, E - O, np.nan)
    with np.errstate(all="ignore"):
        for m in range(1, 13):
            s = months_m == m; D[:, s] -= np.nanmean(D[:, s], 1, keepdims=True)
        ann = np.full((D.shape[0], 40), np.nan)
        for k, y in enumerate(YEARS):
            s = years_m == y; cnt = np.isfinite(D[:, s]).sum(1); ann[:, k] = np.where(cnt >= 6, np.nanmean(D[:, s], 1), np.nan)
    pre, post = YEARS < 1998, YEARS >= 1998
    keep = (np.isfinite(ann[:, pre]).sum(1) >= 5) & (np.isfinite(ann[:, post]).sum(1) >= 5)
    step = np.nanmean(ann[keep][:, post], 1) - np.nanmean(ann[keep][:, pre], 1)
    npos = int((step > 0).sum()); n = int(keep.sum())
    bt = stats.binomtest(npos, n, 0.5) if n else None
    w = stats.wilcoxon(step) if n > 5 else None
    sub = np.nanmedian(ann[keep], 0)
    ser_out[net] = sub
    rows.append({"network": net, "sites with >=5 yrs before and after 1998": n, "median step (m/s)": np.median(step) if n else np.nan,
                 "IQR low": np.percentile(step, 25) if n else np.nan, "IQR high": np.percentile(step, 75) if n else np.nan,
                 "% sites step > 0": 100 * npos / n if n else np.nan, "sign test p": bt.pvalue if bt else np.nan,
                 "Wilcoxon p": w.pvalue if w else np.nan})
t = pd.DataFrame(rows); t.to_csv("outputs/tables/H5_site_level_step_1998.csv", index=False)
np.savez("ms_analysis/homog_fixedsites.npz", **{k.replace(" ", "_"): v for k, v in ser_out.items()})
pd.set_option("display.width", 220); print(t.round(4).to_string())
