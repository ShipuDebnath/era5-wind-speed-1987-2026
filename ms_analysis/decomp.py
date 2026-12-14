"""Decompose D = ERA5 - obs into its ERA5 and OBS parts (per-site anomalies, annual median over sites).
Fixed network: sites with >= 5 valid years both 1987-1997 and 1998-2026."""
import numpy as np, pandas as pd
z = np.load("ms_analysis/matched_series.npz", allow_pickle=True); Y = np.arange(1987, 2027); ym, mm = z["years_m"], z["months_m"]
def anom_ann(X, V):
    X = np.where(V, X, np.nan).astype(float)
    with np.errstate(all="ignore"):
        for m in range(1, 13):
            s = mm == m; X[:, s] -= np.nanmean(X[:, s], 1, keepdims=True)
        A = np.full((X.shape[0], 40), np.nan)
        for k, y in enumerate(Y):
            s = ym == y; c = np.isfinite(X[:, s]).sum(1); A[:, k] = np.where(c >= 6, np.nanmean(X[:, s], 1), np.nan)
    return A
rows = []; out = {}
for net, o, e, v in [("Tropical buoys", "tb_o", "tb_e", "tb_v"), ("NDBC buoys", "nd_o", "nd_e", "nd_v"), ("Land stations", "st_o", "st_e", "st_v")]:
    O, E = z[o].astype(float), z[e].astype(float); V = z[v].astype(bool) & np.isfinite(E) & np.isfinite(O)
    AO, AE = anom_ann(O, V), anom_ann(E, V); AD = AE - AO
    pre, post = Y < 1998, Y >= 1998
    fixed = (np.isfinite(AO[:, pre]).sum(1) >= 5) & (np.isfinite(AO[:, post]).sum(1) >= 5)
    for lab, sel in [("all sites", np.ones(len(AO), bool)), ("fixed network", fixed)]:
        n = np.isfinite(AO[sel]).sum(0)
        mo, me, md = [np.where(n >= 5, np.nanmedian(A[sel], 0), np.nan) for A in (AO, AE, AD)]
        out[f"{net}|{lab}"] = (mo, me, md)
        r = {"network": net, "sample": lab, "sites": int(sel.sum())}
        for nm, s in [("OBS", mo), ("ERA5", me), ("D", md)]:
            r[f"{nm} step"] = np.nanmean(s[post]) - np.nanmean(s[pre])
        r["corr D,OBS post"] = np.corrcoef(md[post & np.isfinite(md)], mo[post & np.isfinite(md)])[0, 1]
        r["corr D,ERA5 post"] = np.corrcoef(md[post & np.isfinite(md)], me[post & np.isfinite(md)])[0, 1]
        rows.append(r)
t = pd.DataFrame(rows); t.to_csv("outputs/tables/H8_decomposition_ERA5_OBS.csv", index=False)
np.savez("ms_analysis/decomp_series.npz", **{k.replace(" ", "_").replace("|", "__"): np.vstack(v) for k, v in out.items()})
pd.set_option("display.width", 220); print(t.round(3).to_string())
