"""Tropical-buoy and network tests of (1) amplitude dependence of D and (2) a 1998 step after removing it.
Pooled site-year regression on the fixed network (sites with >=5 valid years before and after 1998):
  ERA5anom = a_site + b*OBSanom + c*Post98 + e      (c = step in ERA5 not explained by observed change)
Uncertainty: bootstrap over sites (2000 resamples)."""
import numpy as np, pandas as pd
z = np.load("ms_analysis/matched_series.npz", allow_pickle=True); Y = np.arange(1987, 2027); ym, mm = z["years_m"], z["months_m"]
rng = np.random.default_rng(7)
def anom_ann(X, V):
    X = np.where(V, X, np.nan).astype(float)
    with np.errstate(all="ignore"):
        for m in range(1, 13):
            s = mm == m; X[:, s] -= np.nanmean(X[:, s], 1, keepdims=True)
        A = np.full((X.shape[0], 40), np.nan)
        for k, y in enumerate(Y):
            s = ym == y; c = np.isfinite(X[:, s]).sum(1); A[:, k] = np.where(c >= 6, np.nanmean(X[:, s], 1), np.nan)
    return A
def fit(AO, AE, sites):
    rows_o, rows_e, rows_p, rows_s = [], [], [], []
    for i in sites:
        g = np.isfinite(AO[i]) & np.isfinite(AE[i])
        o, e = AO[i][g], AE[i][g]; p = (Y[g] >= 1998).astype(float)
        rows_o.append(o - o.mean()); rows_e.append(e - e.mean()); rows_p.append(p - p.mean())
    o, e, p = map(np.concatenate, (rows_o, rows_e, rows_p))
    X = np.c_[o, p]; coef, *_ = np.linalg.lstsq(X, e, rcond=None)
    # also plain step of D with no amplitude term
    d = e - o; cd, *_ = np.linalg.lstsq(p[:, None], d, rcond=None)
    # interannual slope of ERA5 on OBS, from detrended-by-period anomalies (within-period)
    return coef[0], coef[1], cd[0]
rows = []
for net, o, e, v in [("Tropical buoys", "tb_o", "tb_e", "tb_v"), ("NDBC buoys", "nd_o", "nd_e", "nd_v"), ("Land stations", "st_o", "st_e", "st_v")]:
    O, E = z[o].astype(float), z[e].astype(float); V = z[v].astype(bool) & np.isfinite(E) & np.isfinite(O)
    AO, AE = anom_ann(O, V), anom_ann(E, V)
    pre, post = Y < 1998, Y >= 1998
    fixed = np.where((np.isfinite(AO[:, pre]).sum(1) >= 5) & (np.isfinite(AO[:, post]).sum(1) >= 5))[0]
    b, c, cd = fit(AO, AE, fixed)
    bs = np.array([fit(AO, AE, rng.choice(fixed, len(fixed))) for _ in range(2000)])
    lo, hi = np.percentile(bs, [2.5, 97.5], 0)
    rows.append({"network": net, "fixed sites": len(fixed), "slope ERA5 on OBS": b, "slope CI": f"[{lo[0]:.2f}, {hi[0]:.2f}]",
                 "ERA5 step not explained by OBS (m/s)": c, "step CI": f"[{lo[1]:.3f}, {hi[1]:.3f}]",
                 "plain D step (m/s)": cd, "D step CI": f"[{lo[2]:.3f}, {hi[2]:.3f}]"})
t = pd.DataFrame(rows); t.to_csv("outputs/tables/H9_step_after_amplitude_term.csv", index=False)
pd.set_option("display.width", 250); print(t.round(3).to_string())
