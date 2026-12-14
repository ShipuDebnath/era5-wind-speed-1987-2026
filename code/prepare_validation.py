"""Monthly wind speed series from independent observations, Dec 1986 - Nov 2026.

1. Land weather stations: NOAA ISD-Lite (to 2024) and GHCNh (2025-2026), 681 stations with long records
   (raw files in data/raw). Monthly mean of all hourly speeds (calms included).
2. NOAA NDBC buoys: hourly WSPD from the standard meteorological files, monthly mean,
   later adjusted from the anemometer height to 10 m (log law over the sea, z0 = 0.0002 m).
3. Tropical moored buoys (TAO/TRITON, PIRATA, RAMA) are read in the analysis notebook (Part D).

Output: data/validation/stations_ws_monthly.npz, ndbc_ws_monthly.npz, and a check of the
ISD vs GHCNh overlap (Jan-Jul 2025).
"""
import gzip
import time
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("data/raw")
OUT = Path("data/validation"); OUT.mkdir(parents=True, exist_ok=True)
MONTHS = [(1986, 12)] + [(y, m) for y in range(1987, 2027) for m in range(1, 13) if not (y == 2026 and m == 12)]
MIDX = {ym: i for i, ym in enumerate(MONTHS)}
NM = len(MONTHS)


def monthly(df, arr_ws, arr_n, arr_nd, i):
    g = df.groupby(["y", "m"]).agg(ws=("ws", "mean"), n=("ws", "size"), nd=("d", "nunique"))
    for (y, m), r in g.iterrows():
        k = MIDX.get((int(y), int(m)))
        if k is not None:
            arr_ws[i, k], arr_n[i, k], arr_nd[i, k] = r.ws, r.n, r.nd


# ---------------- land stations ----------------
ST = pd.read_csv(D / "isd/stations_selected.csv", dtype={"USAF": str, "WBAN": str})
WS = np.full((len(ST), NM), np.nan); N = np.zeros((len(ST), NM), int); ND = np.zeros((len(ST), NM), int)
overlap = []
t0 = time.time()
for i, r in enumerate(ST.itertuples()):
    parts = []
    for y in range(1986, 2027):
        if y >= 2025:
            f = D / f"isd/ghcnh/{r.USAF}-{r.WBAN}-{y}.csv.gz"
            if f.exists():
                g = pd.read_csv(f)
                g = g[(g.ws >= 0) & (g.ws < 75)][["y", "m", "d", "h", "ws"]]
                g["src"] = "ghcnh"; parts.append(g)
        f = D / f"isd/raw/{r.USAF}-{r.WBAN}-{y}.gz"
        if y <= 2025 and f.exists() and f.stat().st_size > 0:
            try:
                g = pd.read_csv(f, sep=r"\s+", header=None, usecols=[0, 1, 2, 3, 8], compression="gzip",
                                names=["y", "m", "d", "h", "ws"])
            except Exception:
                continue
            g = g[g.ws >= 0].copy(); g["ws"] = g.ws / 10.0; g = g[g.ws < 75]
            g["src"] = "isd"; parts.append(g)
    if not parts:
        continue
    df = pd.concat(parts)
    # overlap check (2025, months when both sources exist)
    ov = df[df.y == 2025].groupby(["src", "m"]).ws.agg(["mean", "size"]).unstack(0)
    if ("mean", "isd") in ov and ("mean", "ghcnh") in ov:
        for m, row in ov.iterrows():
            if row[("size", "isd")] >= 60 and row[("size", "ghcnh")] >= 60:
                overlap.append((r.USAF, m, row[("mean", "isd")], row[("mean", "ghcnh")]))
    df = df[(df.y < 2025) | (df.src == "ghcnh")]                     # ISD to 2024, GHCNh from 2025
    df = df.drop_duplicates(subset=["y", "m", "d", "h"])
    monthly(df, WS, N, ND, i)
    if i % 100 == 0:
        print(f"stations {i}/{len(ST)}  {time.time() - t0:.0f} s", flush=True)
np.savez_compressed(OUT / "stations_ws_monthly.npz", ws=WS, n=N, nd=ND,
                    usaf=ST.USAF.values, wban=ST.WBAN.values, lat=ST.LAT.values, lon=ST.LON.values,
                    elev=ST["ELEV(M)"].values, name=ST["STATION NAME"].values)
ov = pd.DataFrame(overlap, columns=["usaf", "month", "isd", "ghcnh"])
ov.to_csv(OUT / "isd_vs_ghcnh_overlap_2025.csv", index=False)
if len(ov):
    d = ov.ghcnh - ov.isd
    print(f"ISD vs GHCNh overlap 2025: {len(ov)} station-months, median diff {d.median():+.3f} m/s, "
          f"mean diff {d.mean():+.3f}, corr {np.corrcoef(ov.isd, ov.ghcnh)[0, 1]:.3f}")
print(f"stations done in {time.time() - t0:.0f} s")


# ---------------- NDBC buoys ----------------
def read_ndbc(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", errors="ignore") as f:
        head = f.readline().replace("#", "").split()
        rows = [l.split() for l in f if not l.startswith("#")]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    ncol = min(len(head), df.shape[1]); df = df.iloc[:, :ncol]; df.columns = head[:ncol]
    ycol = "YYYY" if "YYYY" in df else ("YY" if "YY" in df else None)
    if ycol is None or "WSPD" not in df:
        return None
    out = pd.DataFrame({"y": pd.to_numeric(df[ycol], errors="coerce"), "m": pd.to_numeric(df["MM"], errors="coerce"),
                        "d": pd.to_numeric(df["DD"], errors="coerce"), "h": pd.to_numeric(df["hh"], errors="coerce"),
                        "ws": pd.to_numeric(df["WSPD"], errors="coerce")})
    out.loc[out.y < 100, "y"] += 1900
    out = out.dropna()
    out = out[(out.ws >= 0) & (out.ws < 90)]
    return out.drop_duplicates(subset=["y", "m", "d", "h"]).astype({"y": int, "m": int, "d": int, "h": int})


t0 = time.time()
files = sorted((D / "ndbc/raw").glob("*.txt.gz")) + sorted((D / "ndbc/rt").glob("*.txt"))
by_id = {}
for f in files:
    by_id.setdefault(f.name[:5].upper(), []).append(f)
IDS = sorted(s for s in by_id if s.isdigit())
NW = np.full((len(IDS), NM), np.nan); NN = np.zeros(NW.shape, int); NND = np.zeros(NW.shape, int)
for i, sid in enumerate(IDS):
    parts = [read_ndbc(f) for f in by_id[sid]]
    parts = [p for p in parts if p is not None and len(p)]
    if parts:
        monthly(pd.concat(parts).drop_duplicates(subset=["y", "m", "d", "h"]), NW, NN, NND, i)
np.savez_compressed(OUT / "ndbc_ws_monthly.npz", ids=np.array(IDS), ws=NW, n=NN, nd=NND)
print(f"NDBC: {len(IDS)} buoys in {time.time() - t0:.0f} s")
