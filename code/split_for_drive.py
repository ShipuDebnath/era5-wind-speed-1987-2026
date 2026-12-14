"""Split each monthly file into two smaller NetCDF files (< 7.5 MB) for Google Drive.
part 1 (mean): ws_mean, u_mean, v_mean, ws_mean_6h, ws_std, hrs_lt3
part 2 (extremes): ws_max, ws_dmax, ws_p90, ws_p99, ws_p99_6h, hrs_ge10p8, hrs_ge17p2, hrs_ge10p8_6h
Merge back with xarray.merge([open_dataset(part1), open_dataset(part2)])."""
import glob, os, sys, xarray as xr
SRC = "data/era5_monthly"; DST = "data/drive_split"
G = {"mean": ["ws_mean", "u_mean", "v_mean", "ws_mean_6h", "ws_std", "hrs_lt3"],
     "extremes": ["ws_max", "ws_dmax", "ws_p90", "ws_p99", "ws_p99_6h", "hrs_ge10p8", "hrs_ge17p2", "hrs_ge10p8_6h"]}
for f in sorted(glob.glob(f"{SRC}/era5_ws10_*.nc")):
    base = os.path.basename(f)[:-3]
    for g, vs in G.items():
        out = f"{DST}/{g}/{base}_{g}.nc"
        if os.path.exists(out):
            continue
        with xr.open_dataset(f) as d:
            enc = {k: ({"zlib": True, "complevel": 6, "dtype": "int16", "scale_factor": 0.01, "_FillValue": -32768}
                       if d[k].dtype.kind == "f" else {"zlib": True, "complevel": 6}) for k in vs}
            d[vs].to_netcdf(out + ".part", encoding=enc)
        os.replace(out + ".part", out)
        if os.path.getsize(out) > 7.4e6:
            print("TOO BIG", out, os.path.getsize(out))
print(len(os.listdir(f"{DST}/mean")), len(os.listdir(f"{DST}/extremes")))
