"""Section 12 (revised): direction change from this study's own monthly u_mean/v_mean.
Decades 1987-1996 vs 2017-2026 (DJF uses Dec of the previous year). 0.5 deg grid.
Direction = direction of the decadal-mean wind vector (meteorological, from which it blows).
Cells where the mean vector speed < 0.5 m/s in either decade are excluded (direction ill-defined)."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
z = np.load("outputs/cache/seasonal_1987_2026.npz")
SEAS = ["DJF", "MAM", "JJA", "SON"]
lat = np.linspace(89.875, -89.625, 360)  # matches lat_c (89.88 .. -89.62)
W = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 720))
d1, d2 = slice(0, 10), slice(30, 40)
rows, out = [], {}
def wdir(u, v): return (np.degrees(np.arctan2(-u, -v)) + 360) % 360
for s in SEAS:
    u, v, ws = z[f"u_mean_{s}"].astype(float), z[f"v_mean_{s}"].astype(float), z[f"ws_mean_{s}"].astype(float)
    u1, v1, u2, v2 = u[d1].mean(0), v[d1].mean(0), u[d2].mean(0), v[d2].mean(0)
    dth = (wdir(u2, v2) - wdir(u1, v1) + 180) % 360 - 180
    dV = ws[d2].mean(0) - ws[d1].mean(0)
    ok = (np.hypot(u1, v1) >= 0.5) & (np.hypot(u2, v2) >= 0.5) & np.isfinite(dth) & np.isfinite(dV)
    out[s] = (np.where(ok, dth, np.nan), dV)
    bins = [5, 10, 20, 45]; lab = ["0-5", "5-10", "10-20", "20-45", ">45"]
    cls = np.digitize(np.abs(dth[ok]), bins); w = W[ok]; x = dV[ok]
    for i, l in enumerate(lab):
        m = cls == i
        rows.append({"season": s, "|dir change| class (deg)": l, "share of area %": 100 * w[m].sum() / w.sum(),
                     "median speed change (m/s)": np.median(x[m]), "median |speed change| (m/s)": np.median(np.abs(x[m]))})
    r = spearmanr(np.abs(dth[ok]), np.abs(x)).correlation
    rows.append({"season": s, "|dir change| class (deg)": "Spearman(|dtheta|,|dV|)", "share of area %": 100 * w.sum() / W.sum(),
                 "median speed change (m/s)": r, "median |speed change| (m/s)": np.nan})
t = pd.DataFrame(rows); t.to_csv("outputs/tables/speed_vs_direction_change_ownuv.csv", index=False)
np.savez_compressed("ms_analysis/sec12_fields.npz", **{f"dth_{s}": out[s][0] for s in SEAS}, **{f"dV_{s}": out[s][1] for s in SEAS})
pd.set_option("display.width", 200); print(t.round(3).to_string())
