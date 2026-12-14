"""Monthly 10 m wind speed statistics from hourly ERA5 (public ARCO-ERA5 bucket on Google Cloud).

For each month it downloads the daily hourly u10/v10 files (0.25 deg grid, 721 x 1440),
computes the hourly speed s = sqrt(u^2 + v^2) and writes one NetCDF per month with:
  ws_mean      mean of hourly speed (same definition as ERA5's monthly mean si10)   m/s
  ws_std       standard deviation of hourly speed                                    m/s
  ws_max       maximum hourly speed                                                  m/s
  ws_dmax      mean of daily maximum hourly speed                                    m/s
  ws_p90       90th percentile of hourly speed                                       m/s
  ws_p99       99th percentile of hourly speed                                       m/s
  u_mean       mean u10                                                              m/s
  v_mean       mean v10                                                              m/s
  hrs_lt3      hours with speed < 3 m/s (light wind)
  hrs_ge10p8   hours with speed >= 10.8 m/s (Beaufort 6, strong breeze)
  hrs_ge17p2   hours with speed >= 17.2 m/s (Beaufort 8, gale)
  ws_mean_6h   mean speed from 00/06/12/18 UTC only (6-hourly sampling)                     m/s
  ws_p99_6h    99th percentile from 00/06/12/18 UTC only                                       m/s
  hrs_ge10p8_6h  6-hourly samples with speed >= 10.8 m/s
  n_hours      number of hours used
The daily files are deleted after use.

Usage: python era5_speed_monthly.py OUTDIR YYYY-MM [YYYY-MM ...]
"""
import calendar
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import xarray as xr

BUCKET = "https://storage.googleapis.com/gcp-public-data-arco-era5/raw/date-variable-single_level"   # public, read with curl
VARS = {"u": "10m_u_component_of_wind", "v": "10m_v_component_of_wind"}
NPAR = int(os.environ.get("NPAR", "12"))


def download_month(year, month, tmp):
    nd = calendar.monthrange(year, month)[1]
    jobs = []
    for d in range(1, nd + 1):
        for k, name in VARS.items():
            dst = os.path.join(tmp, f"{d:02d}_{k}.nc")
            if not os.path.exists(dst):
                jobs.append((f"{BUCKET}/{year}/{month:02d}/{d:02d}/{name}/surface.nc", dst))
    for attempt in range(4):
        if not jobs:
            break
        procs, left = [], []
        for src, dst in jobs:
            procs.append((subprocess.Popen(["curl", "-s", "-f", "--retry", "3", "--max-time", "600", "-o", dst + ".part", src],
                                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE), src, dst))
            if len(procs) >= NPAR:
                p, s, d_ = procs.pop(0)
                p.wait()
                (os.replace(d_ + ".part", d_) if p.returncode == 0 else left.append((s, d_)))
        for p, s, d_ in procs:
            p.wait()
            (os.replace(d_ + ".part", d_) if p.returncode == 0 else left.append((s, d_)))
        jobs = left
        if jobs:
            time.sleep(10 * (attempt + 1))
    if jobs:
        raise RuntimeError(f"download failed for {len(jobs)} files, e.g. {jobs[0][0]}")
    return nd


def read(path):
    with xr.open_dataset(path) as ds:
        v = ds[list(ds.data_vars)[0]]
        return v.values.astype(np.float32), ds["latitude"].values, ds["longitude"].values


def build_month(year, month, outdir):
    out = os.path.join(outdir, f"era5_ws10_{year}_{month:02d}.nc")
    if os.path.exists(out):
        return out, 0.0
    t0 = time.time()
    tmp = os.path.join(outdir, f"tmp_{year}_{month:02d}")
    os.makedirs(tmp, exist_ok=True)
    nd = download_month(year, month, tmp)
    t_dl = time.time() - t0
    ny, nx = 721, 1440
    nh = nd * 24
    hours = np.empty((nh, ny * nx), np.uint16)          # speed in cm/s, for percentiles
    s1 = np.zeros(ny * nx); s2 = np.zeros(ny * nx); su = np.zeros(ny * nx); sv = np.zeros(ny * nx)
    smax = np.zeros(ny * nx, np.float32); sdmax = np.zeros(ny * nx)
    s6 = np.zeros(ny * nx); c6_10 = np.zeros(ny * nx, np.int32)
    c_lt3 = np.zeros(ny * nx, np.int32); c_10 = np.zeros(ny * nx, np.int32); c_17 = np.zeros(ny * nx, np.int32)
    h = 0
    for d in range(1, nd + 1):
        u, lat, lon = read(os.path.join(tmp, f"{d:02d}_u.nc"))
        v, _, _ = read(os.path.join(tmp, f"{d:02d}_v.nc"))
        if u.shape != (24, ny, nx) or v.shape != (24, ny, nx):
            raise RuntimeError(f"unexpected shape {u.shape} {v.shape} on {year}-{month:02d}-{d:02d}")
        u = u.reshape(24, -1); v = v.reshape(24, -1)
        s = np.hypot(u, v)
        s1 += s.sum(0, dtype=np.float64); s2 += (s.astype(np.float64) ** 2).sum(0)
        su += u.sum(0, dtype=np.float64); sv += v.sum(0, dtype=np.float64)
        dm = s.max(0); smax = np.maximum(smax, dm); sdmax += dm
        c_lt3 += (s < 3.0).sum(0); c_10 += (s >= 10.8).sum(0); c_17 += (s >= 17.2).sum(0)
        s6 += s[::6].sum(0, dtype=np.float64); c6_10 += (s[::6] >= 10.8).sum(0)
        hours[h:h + 24] = np.minimum(np.rint(s * 100), 65535).astype(np.uint16)
        h += 24
        os.remove(os.path.join(tmp, f"{d:02d}_u.nc")); os.remove(os.path.join(tmp, f"{d:02d}_v.nc"))
    k90, k99 = int(round(0.90 * (nh - 1))), int(round(0.99 * (nh - 1)))
    p90 = np.empty(ny * nx, np.uint16); p99 = np.empty(ny * nx, np.uint16)
    ch = 50000
    for i in range(0, ny * nx, ch):
        p = np.partition(hours[:, i:i + ch], [k90, k99], axis=0)
        p90[i:i + ch] = p[k90]; p99[i:i + ch] = p[k99]
    h6 = hours[::6]; n6 = h6.shape[0]; k6 = int(round(0.99 * (n6 - 1)))
    p99_6 = np.empty(ny * nx, np.uint16)
    for i in range(0, ny * nx, ch):
        p99_6[i:i + ch] = np.partition(h6[:, i:i + ch], k6, axis=0)[k6]
    del hours, h6
    mean = s1 / nh
    std = np.sqrt(np.maximum(s2 / nh - mean ** 2, 0))
    f = lambda a: a.reshape(ny, nx).astype(np.float32)
    ds = xr.Dataset(
        {"ws_mean": (("latitude", "longitude"), f(mean)),
         "ws_std": (("latitude", "longitude"), f(std)),
         "ws_max": (("latitude", "longitude"), f(smax)),
         "ws_dmax": (("latitude", "longitude"), f(sdmax / nd)),
         "ws_p90": (("latitude", "longitude"), f(p90 / 100.0)),
         "ws_p99": (("latitude", "longitude"), f(p99 / 100.0)),
         "u_mean": (("latitude", "longitude"), f(su / nh)),
         "v_mean": (("latitude", "longitude"), f(sv / nh)),
         "hrs_lt3": (("latitude", "longitude"), c_lt3.reshape(ny, nx).astype(np.int16)),
         "hrs_ge10p8": (("latitude", "longitude"), c_10.reshape(ny, nx).astype(np.int16)),
         "hrs_ge17p2": (("latitude", "longitude"), c_17.reshape(ny, nx).astype(np.int16)),
         "ws_mean_6h": (("latitude", "longitude"), f(s6 / n6)),
         "ws_p99_6h": (("latitude", "longitude"), f(p99_6 / 100.0)),
         "hrs_ge10p8_6h": (("latitude", "longitude"), c6_10.reshape(ny, nx).astype(np.int16))},
        coords={"latitude": lat, "longitude": lon, "time": np.datetime64(f"{year}-{month:02d}-01")},
        attrs={"source": "ERA5 hourly 10 m u/v, ARCO-ERA5 (gs://gcp-public-data-arco-era5/raw)",
               "n_hours": nh, "year": year, "month": month,
               "note": "ws_mean = mean of hourly speed; percentiles are nearest-rank of hourly speed (0.01 m/s steps)"})
    enc = {k: {"zlib": True, "complevel": 4, "dtype": "int16", "scale_factor": 0.01, "_FillValue": -32768}
           for k in ["ws_mean", "ws_std", "ws_max", "ws_dmax", "ws_p90", "ws_p99", "u_mean", "v_mean", "ws_mean_6h", "ws_p99_6h"]}
    enc.update({k: {"zlib": True, "complevel": 4} for k in ["hrs_lt3", "hrs_ge10p8", "hrs_ge17p2", "hrs_ge10p8_6h"]})
    ds.to_netcdf(out + ".part", encoding=enc)
    os.replace(out + ".part", out)
    shutil.rmtree(tmp, ignore_errors=True)
    return out, t_dl


if __name__ == "__main__":
    import threading
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    todo = [tuple(map(int, ym.split("-"))) for ym in sys.argv[2:]]
    todo = [(y, m) for y, m in todo if not os.path.exists(os.path.join(outdir, f"era5_ws10_{y}_{m:02d}.nc"))]

    def prefetch(y, m):
        tmp = os.path.join(outdir, f"tmp_{y}_{m:02d}")
        os.makedirs(tmp, exist_ok=True)
        try:
            download_month(y, m, tmp)
        except Exception as e:                       # build_month retries the download
            print(f"prefetch {y}-{m:02d} failed: {e}", flush=True)

    th = None
    for i, (y, m) in enumerate(todo):
        t = time.time()
        if th is not None:
            th.join()
        th = threading.Thread(target=prefetch, args=todo[i + 1]) if i + 1 < len(todo) else None
        if th is not None:
            th.start()
        out, t_dl = build_month(y, m, outdir)
        print(f"{y}-{m:02d} done in {time.time() - t:.0f} s (download wait {t_dl:.0f} s) -> {os.path.basename(out)}", flush=True)
