"""Light, script version of the analysis notebook (cells 0-6, 8 and Parts C-E) that writes the matched
ERA5/observation series (matched_series.npz) used by homog.py, decomp.py and statedep.py."""
import matplotlib; matplotlib.use('Agg')

from IPython.display import display

# ---- 0.0 Google Colab: packages and your Google Drive ----
import os, sys, subprocess
from pathlib import Path
IN_COLAB = "google.colab" in sys.modules
WS_ROOT = Path("/content/drive/MyDrive/era5-wind-speed")   # change to your folder
RESULTS_DRIVE = WS_ROOT / "results"
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rasterio", "netCDF4"], check=False)
    from google.colab import drive
    drive.mount("/content/drive")
    WORK = Path("/content/wind_speed"); WORK.mkdir(parents=True, exist_ok=True); os.chdir(WORK)
    D = WS_ROOT / "data"
    os.environ.update({"WS_DATA": str(D / "era5_monthly"), "WS_VAL": str(D / "validation"), "WS_NE": str(D / "ne"),
                       "TAO_DIR": str(D / "tao"), "WS_UVCHK": str(D / "era5_uv_check")})
    n = len(list((D / "era5_monthly").glob("era5_ws10_*.nc")))
    print(f"Drive connected. Monthly files found: {n} (expected 480) in {D / 'era5_monthly'}")
else:
    print("not in Colab: data are read from the local data/ folder")

# ---- 0.1 Libraries, folders and settings ----
import os, json, re, time, warnings, glob, calendar
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy import stats
from IPython.display import display

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 250, "font.size": 10, "font.family": "serif",
                     "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.titlesize": 12, "axes.labelsize": 10})

DATA_DIR = Path(os.environ.get("WS_DATA", "data/era5_monthly"))   # era5_ws10_YYYY_MM.nc
VAL_DIR = Path(os.environ.get("WS_VAL", "data/validation")); NE_DIR = Path(os.environ.get("WS_NE", "data/ne"))
UVCHK_DIR = Path(os.environ.get("WS_UVCHK", "data/era5_uv_check"))   # independent ERA5 u/v for 2024 (data check)
TAO_DIR = Path(os.environ.get("TAO_DIR", "data/tao/yr"))
OUT = Path("outputs"); FIG = OUT / "figures"; TAB = OUT / "tables"; CACHE = OUT / "cache"
for p in (OUT, FIG, TAB, CACHE):
    p.mkdir(parents=True, exist_ok=True)

START, END = int(os.environ.get("WS_START", 1987)), int(os.environ.get("WS_END", 2026))
YEARS = np.arange(START, END + 1); NY = len(YEARS)
_dec = [(START + 10 * k, START + 10 * k + 9) for k in range(4)]
DECADES = [d for d in _dec if d[1] <= END] if NY >= 40 else [(START, START + NY // 2 - 1), (START + NY // 2, END)]
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
PERIODS = list(SEASONS) + ["ANN"]
COARSEN = 2            # 2 x 2 blocks (0.5 deg) for trends and tests
ALPHA_FDR = 0.10       # Wilks (2016): alpha_FDR = 2 x alpha_global (0.05)
RNG = np.random.default_rng(42)
print(f"period {START}-{END} ({NY} years); decades {DECADES}")

# ---- 0.2 Grid, land mask and area weights ----
files = sorted(DATA_DIR.glob("era5_ws10_*.nc"))
AVAIL = {(int(f.stem.split("_")[2]), int(f.stem.split("_")[3])): f for f in files}
print(f"monthly files on disk: {len(AVAIL)}  ({min(AVAIL)} .. {max(AVAIL)})")
with xr.open_dataset(files[0]) as d0:
    LAT = d0.latitude.values.astype(float)                       # 90 .. -90
    LON0 = d0.longitude.values.astype(float)                     # 0 .. 359.75
H, W = LAT.size, LON0.size
SHIFT = W // 2                                                   # roll to -180 .. 179.75
LON = np.r_[LON0[SHIFT:] - 360, LON0[:SHIFT]]
LON2, LAT2 = np.meshgrid(LON, LAT)
AREA_W = np.cos(np.deg2rad(LAT2))

land_geo = json.load(open(NE_DIR / "ne_50m_land.geojson"))
LAND = rasterize(((f["geometry"], 1) for f in land_geo["features"]), out_shape=(H, W),
                 transform=from_origin(LON[0] - 0.125, LAT[0] + 0.125, 0.25, 0.25), fill=0, dtype="uint8").astype(bool)
print(f"grid {H} x {W}; land share of area: {100 * (AREA_W * LAND).sum() / AREA_W.sum():.1f}%")

def roll(a):
    return np.roll(a, SHIFT, axis=-1)

def block_mean(a, k=COARSEN):
    Hh, Ww = a.shape[-2] // k * k, a.shape[-1] // k * k
    a = a[..., :Hh, :Ww]
    return a.reshape(a.shape[:-2] + (Hh // k, k, Ww // k, k)).mean(axis=(-3, -1))

LATc, LONc = block_mean(LAT2), block_mean(LON2); Wc = np.cos(np.deg2rad(LATc))
LANDc = block_mean(LAND.astype(float)) >= 0.5
HC, WC = LATc.shape
print(f"coarse grid for trends: {HC} x {WC} (0.5 deg)")

# ---- 0.3 Helper functions: statistics ----
def wmean(a, w=None, mask=None):
    w = (AREA_W if a.shape[-2:] == (H, W) else Wc) if w is None else w
    ok = np.isfinite(a) & (True if mask is None else mask)
    return float(np.sum(np.where(ok, a, 0) * w) / np.sum(w * ok))

def bh_fdr(p, alpha):
    p = np.asarray(p); out = np.zeros(p.shape, bool); ok = np.isfinite(p); ps = p[ok]; n = ps.size
    if n == 0:
        return out
    o = np.argsort(ps); passed = ps[o] <= alpha * np.arange(1, n + 1) / n
    if passed.any():
        out[ok] = ps <= ps[o][np.max(np.nonzero(passed)[0])]
    return out

def mk_theilsen(A, t):
    # A: (n, P). Theil-Sen slope (per decade), Mann-Kendall p (two-sided) with lag-1 variance correction
    n, P = A.shape; t = np.asarray(t, float)
    S = np.zeros(P)
    for i in range(n - 1):
        S += np.nansum(np.sign(A[i + 1:] - A[i]), axis=0)
    var0 = n * (n - 1) * (2 * n + 5) / 18.0
    ii, jj = np.triu_indices(n, 1); dt = (t[jj] - t[ii])[:, None]
    slope = np.empty(P, np.float32)
    for c0 in range(0, P, 15000):
        c1 = min(P, c0 + 15000)
        slope[c0:c1] = np.nanmedian((A[jj, c0:c1] - A[ii, c0:c1]) / dt, axis=0)
    res = A - slope[None] * (t - t.mean())[:, None]; res = res - np.nanmean(res, 0)
    r1 = np.nansum(res[1:] * res[:-1], 0) / np.maximum(np.nansum(res ** 2, 0), 1e-12)
    var = var0 * (1 + 2 * (1 - 1 / n) * np.clip(r1, 0, None))
    Z = np.where(S > 0, (S - 1) / np.sqrt(var), np.where(S < 0, (S + 1) / np.sqrt(var), 0.0))
    return slope * 10.0, 2 * stats.norm.sf(np.abs(Z))

def ts_1d(y, t=None):
    # Theil-Sen slope per decade + MK p for one series (NaNs dropped)
    y = np.asarray(y, float); t = YEARS[:len(y)] if t is None else np.asarray(t, float)
    ok = np.isfinite(y)
    if ok.sum() < 8:
        return np.nan, np.nan
    s, p = mk_theilsen(y[ok][:, None], t[ok])
    return float(s[0]), float(p[0])

def pettitt(x):
    x = np.asarray(x, float); n = len(x)
    U = np.array([np.sum(np.sign(x[j + 1:, None] - x[None, :j + 1])) for j in range(n - 1)])
    k = int(np.argmax(np.abs(U))); K = np.abs(U[k])
    return k, min(1.0, 2 * np.exp(-6 * K ** 2 / (n ** 3 + n ** 2)))

def piecewise_break(t, y, lo, hi):
    # continuous two-segment fit; break year chosen by least squares between lo and hi
    best = None
    if hi < lo + 1:
        lo, hi = int(t.min()) + 2, int(t.max()) - 2
    for b in range(lo, hi + 1):
        X = np.c_[np.ones_like(t), t - b, np.clip(t - b, 0, None)]
        c, res, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = np.sum((y - X @ c) ** 2)
        if best is None or sse < best[0]:
            best = (sse, b, c)
    sse, b, c = best
    return b, c[1] * 10, (c[1] + c[2]) * 10      # break year, slope before / after (per decade)

def pearson(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 5 else np.nan

print("helpers loaded")

# ---- 0.4 Helper functions: maps (Equal Earth projection) ----
A1, A2, A3, A4 = 1.340264, -0.081106, 0.000893, 0.003796
def equal_earth(lon_d, lat_d):
    lam = np.deg2rad(lon_d); phi = np.deg2rad(lat_d)
    th = np.arcsin(np.sqrt(3) / 2 * np.sin(phi)); t2 = th * th; t6 = t2 ** 3
    x = 2 * np.sqrt(3) * lam * np.cos(th) / (3 * (A1 + 3 * A2 * t2 + t6 * (7 * A3 + 9 * A4 * t2)))
    return x, th * (A1 + A2 * t2 + t6 * (A3 + A4 * t2))

def load_lines(path):
    out = []
    for ft in json.load(open(path))["features"]:
        g = ft["geometry"]; parts = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
        for p in parts:
            p = np.asarray(p); x, y = equal_earth(p[:, 0], p[:, 1]); out.append(np.c_[x, y])
    return out

COAST = load_lines(NE_DIR / "ne_50m_coastline.geojson")
_gl = np.linspace(-90, 90, 361); _lo = np.linspace(-180, 180, 721)
GRAT = [np.c_[equal_earth(np.full_like(_gl, lo), _gl)] for lo in range(-150, 151, 30)]
GRAT = [np.c_[equal_earth(np.full_like(_gl, lo), _gl)[0], equal_earth(np.full_like(_gl, lo), _gl)[1]] for lo in range(-150, 151, 30)]
GRAT += [np.c_[equal_earth(_lo, np.full_like(_lo, la))[0], equal_earth(_lo, np.full_like(_lo, la))[1]] for la in (-60, -30, 0, 30, 60)]
FR = np.linspace(-90, 90, 181)

def map_axes(ax, labels=True):
    ax.add_collection(LineCollection(GRAT, colors="k", linewidths=0.3, zorder=3))
    ax.add_collection(LineCollection(COAST, colors="0.15", linewidths=0.6, zorder=5))
    for lo in (-180, 180):
        x, y = equal_earth(np.full_like(FR, lo), FR); ax.plot(x, y, "k", lw=0.7, zorder=6)
    for pole in (-90, 90):
        x, y = equal_earth(np.array([-180, 180]), np.array([pole, pole])); ax.plot(x, y, "k", lw=0.7, zorder=6)
    if labels:
        for la, lab in {60: "60°N", 30: "30°N", 0: "0°", -30: "30°S", -60: "60°S"}.items():
            x, y = equal_earth(-180, la); ax.text(x - 0.06, y, lab, ha="right", va="center", fontsize=8)
    ax.set_xlim(-2.95, 2.75); ax.set_aspect("equal"); ax.axis("off")

def _edges(lat_c, lon_c, step):
    dla, dlo = abs(lat_c[1] - lat_c[0]), abs(lon_c[1] - lon_c[0])
    ela = np.clip(np.r_[lat_c - dla / 2 * np.sign(lat_c[1] - lat_c[0]), lat_c[-1] + dla / 2 * np.sign(lat_c[1] - lat_c[0])], -90, 90)
    elo = np.clip(np.r_[lon_c - dlo / 2, lon_c[-1] + dlo / 2], -180, 180)
    return equal_earth(*np.meshgrid(elo, ela))

PS = 2   # plot every 2nd cell of the 0.25 deg grid
EXF, EYF = _edges(LAT[:H // PS * PS:PS], LON[::PS], PS)
EXC, EYC = _edges(LATc[:, 0], LONc[0], 1)

def plot_map(ax, field, cmap, bounds=None, vmin=None, vmax=None, stipple=None, labels=True, extend="both"):
    f = np.asarray(field, float)
    if f.shape == (H, W):
        f = f[:H // PS * PS:PS, ::PS]; X, Y = EXF, EYF
    else:
        X, Y = EXC, EYC
    cm = plt.get_cmap(cmap).copy() if isinstance(cmap, str) else cmap.copy(); cm.set_bad("0.85")
    norm = mcolors.BoundaryNorm(bounds, cm.N, extend=extend) if bounds is not None else mcolors.Normalize(vmin, vmax)
    m = ax.pcolormesh(X, Y, np.ma.masked_invalid(f), cmap=cm, norm=norm, shading="flat", rasterized=True)
    if stipple is not None:
        yy, xx = np.nonzero(stipple[::3, ::3])
        sx, sy = equal_earth(LONc[::3, ::3][yy, xx], LATc[::3, ::3][yy, xx])
        ax.scatter(sx, sy, s=0.9, c="k", lw=0, alpha=0.8, zorder=8)
    map_axes(ax, labels)
    return m

SPEED_B = list(range(0, 15))                           # m/s classes
SPEED_CM = plt.get_cmap("turbo", len(SPEED_B) + 1)
def ubins(lim, step):                                   # equal steps from -lim to +lim
    return list(np.round(np.arange(-lim, lim + step / 2, step), 4))
CHG_B = ubins(0.6, 0.1)            # m/s, equal 0.1 steps
TR_B = ubins(0.3, 0.05)            # m/s per decade, equal 0.05 steps
PCT_B = ubins(12, 2)               # percent, equal 2% steps
DIV_CM = plt.get_cmap("RdBu_r", len(CHG_B) + 1)

# label every second class boundary (always including 0) so colour-bar labels never overlap
import matplotlib.figure as _mfig
_orig_colorbar = _mfig.Figure.colorbar
def _colorbar(self, mappable, *a, **k):
    cb = _orig_colorbar(self, mappable, *a, **k)
    b = getattr(getattr(mappable, "norm", None), "boundaries", None)
    if b is not None and len(b) > 9:
        b = np.asarray(b); i0 = int(np.argmin(np.abs(b)))
        cb.set_ticks(b[i0 % 2::2] if abs(b[i0]) < 1e-9 else b[::2])
    return cb
_mfig.Figure.colorbar = _colorbar

def four_panel(fields, titles, suptitle, bounds, cmap, label, fname, stipples=None, extend="both"):
    fig, axs = plt.subplots(2, 2, figsize=(14, 8.4))
    for k, ax in enumerate(axs.flat):
        if k >= len(fields):
            ax.axis("off"); continue
        m = plot_map(ax, fields[k], cmap, bounds, stipple=None if stipples is None else stipples[k], extend=extend)
        ax.set_title(f"({'abcd'[k]}) {titles[k]}", fontsize=11)
    fig.suptitle(suptitle, fontsize=13, y=0.985)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.93, bottom=0.12, wspace=0.06, hspace=0.12)
    cb = fig.colorbar(m, cax=fig.add_axes([0.3, 0.06, 0.4, 0.022]), orientation="horizontal", extend=extend)
    cb.set_label(label)
    fig.savefig(FIG / fname, bbox_inches="tight"); plt.show(); plt.close(fig)

def one_map(field, title, bounds, cmap, label, fname, stipple=None, extend="both"):
    fig, ax = plt.subplots(figsize=(11, 6))
    m = plot_map(ax, field, cmap, bounds, stipple=stipple, extend=extend)
    ax.set_title(title, fontsize=12)
    cb = fig.colorbar(m, ax=ax, orientation="horizontal", fraction=0.045, pad=0.03, extend=extend); cb.set_label(label)
    fig.savefig(FIG / fname, bbox_inches="tight"); plt.show(); plt.close(fig)

print("map helpers loaded")

# validation point locations (read here so ERA5 can be sampled while the files are read)
STZ = np.load(VAL_DIR / "stations_ws_monthly.npz", allow_pickle=True)
ndbc_z = np.load(VAL_DIR / "ndbc_ws_monthly.npz", allow_pickle=True)

def ndbc_station_table(path):
    rows = []
    for line in open(path, encoding="latin-1"):
        if line.startswith("#"):
            continue
        p = [x.strip() for x in line.split("|")]
        if len(p) < 7:
            continue
        m = re.match(r"([\d.]+)\s*([NS])\s+([\d.]+)\s*([EW])", p[6])
        if m:
            rows.append({"id": p[0].upper(), "name": p[4], "lat": float(m.group(1)) * (1 if m.group(2) == "N" else -1),
                         "lon": float(m.group(3)) * (1 if m.group(4) == "E" else -1)})
    return pd.DataFrame(rows).drop_duplicates("id").set_index("id")

NDBC_META = ndbc_station_table(VAL_DIR / "ndbc_station_table.txt")

# tropical buoys: daily u/v (TAO/TRITON, PIRATA, RAMA; NOAA PMEL, ERDDAP pmelTaoDyW)
tao_files = sorted(TAO_DIR.glob("tao_*.csv"))
if tao_files:
    BD = pd.concat([pd.read_csv(f, skiprows=[1]) for f in tao_files if f.stat().st_size > 200], ignore_index=True)
    BD = BD[BD.QWS_5401.isin([1, 2, 3]) & BD.QWD_5410.isin([1, 2, 3])].dropna(subset=["WU_422", "WV_423"])
    BD["time"] = pd.to_datetime(BD.time); BD["y"] = BD.time.dt.year; BD["m"] = BD.time.dt.month
    BD["lon"] = ((BD.longitude + 180) % 360) - 180
    TAO = BD.groupby(["array", "station", "y", "m"]).agg(u=("WU_422", "mean"), v=("WV_423", "mean"), n=("WU_422", "size"),
                                                      lat=("latitude", "median"), lon=("lon", "median")).reset_index()
    TAO_ST = TAO.groupby(["array", "station"]).agg(lat=("lat", "median"), lon=("lon", "median")).reset_index()
else:
    TAO, TAO_ST = None, pd.DataFrame(columns=["array", "station", "lat", "lon"])

def cell_index(lat, lon):
    iy = np.clip(np.rint((LAT[0] - np.asarray(lat, float)) / 0.25).astype(int), 0, H - 1)
    ix = np.rint((((np.asarray(lon, float) + 180) % 360) - 180 - LON[0]) / 0.25).astype(int) % W
    return iy, ix

ST_IY, ST_IX = cell_index(STZ["lat"], STZ["lon"])
ND_IDS = [str(s) for s in ndbc_z["ids"]]
ND_LAT = np.array([NDBC_META.lat.get(s, np.nan) for s in ND_IDS]); ND_LON = np.array([NDBC_META.lon.get(s, np.nan) for s in ND_IDS])
ND_IY, ND_IX = cell_index(np.nan_to_num(ND_LAT), np.nan_to_num(ND_LON))
TB_IY, TB_IX = cell_index(TAO_ST.lat.values, TAO_ST.lon.values)
PT_IY = np.r_[ST_IY, ND_IY, TB_IY]; PT_IX = np.r_[ST_IX, ND_IX, TB_IX]
print(f"points: {len(ST_IY)} stations, {len(ND_IY)} NDBC buoys, {len(TB_IY)} tropical buoys")

VARS_AVG = ["ws_mean", "ws_std", "ws_dmax", "ws_p90", "ws_p99", "u_mean", "v_mean", "ws_mean_6h", "ws_p99_6h"]
VARS_CNT = {"hrs_lt3": "f_lt3", "hrs_ge10p8": "f_ge10p8", "hrs_ge17p2": "f_ge17p2", "hrs_ge10p8_6h": "f_ge10p8_6h"}
CVARS = VARS_AVG + list(VARS_CNT.values())
ALL_MONTHS = [(START - 1, 12)] + [(y, m) for y in YEARS for m in range(1, 13) if not (y == END and m == 12)]
MIDX = {ym: i for i, ym in enumerate(ALL_MONTHS)}
OBS_MONTHS = [(1986, 12)] + [(y, m) for y in range(1987, 2027) for m in range(1, 13) if not (y == 2026 and m == 12)]  # observation files
_oi = {ym: i for i, ym in enumerate(OBS_MONTHS)}
OBS_IDX = np.array([_oi.get(ym, -1) for ym in ALL_MONTHS])
def obs_cols(a, fill=np.nan):
    a = np.asarray(a); out = a[:, np.clip(OBS_IDX, 0, None)].astype(float)
    out[:, OBS_IDX < 0] = fill
    return out
missing = [ym for ym in ALL_MONTHS if ym not in AVAIL]
print(f"months needed: {len(ALL_MONTHS)}; missing: {len(missing)} {missing[:6]}")

def season_months(s, y):
    return [(y - 1, 12), (y, 1), (y, 2)] if s == "DJF" else [(y, m) for m in SEASONS[s]]


z = np.load(CACHE / f"seasonal_{START}_{END}.npz")
PT_WS, PT_U, PT_V = z["pt_ws"], z["pt_u"], z["pt_v"]


SWS, SN, SND = obs_cols(STZ["ws"]), obs_cols(STZ["n"], 0), obs_cols(STZ["nd"], 0)
SVALID = (SN >= 60) & (SND >= 20) & np.isfinite(SWS)
NS = len(SWS); E_ST = PT_WS[:NS].astype(float)
ST = pd.DataFrame({"usaf": STZ["usaf"], "name": STZ["name"], "lat": STZ["lat"], "lon": STZ["lon"], "elev": STZ["elev"],
                   "land_cell": LAND[ST_IY, ST_IX]})
months_m = np.array([m for (y, m) in ALL_MONTHS]); years_m = np.array([y if m != 12 else y + 1 for (y, m) in ALL_MONTHS])  # Dec -> next year (Dec-Nov years)

def anomalies(x):
    out = x.copy()
    for m in range(1, 13):
        sel = months_m == m; out[..., sel] = x[..., sel] - np.nanmean(x[..., sel], axis=-1, keepdims=True)
    return out

def annual_matched(o, e, valid, min_months=10):
    yo, ye = [], []
    for y in YEARS:
        sel = (years_m == y) & valid
        ok = sel.sum() >= min_months
        yo.append(np.nanmean(o[sel]) if ok else np.nan); ye.append(np.nanmean(e[sel]) if ok else np.nan)
    return np.array(yo), np.array(ye)

def validate(O, E, VAL, min_months=120, min_years=25):
    rows, ann_o, ann_e = [], [], []
    for i in range(O.shape[0]):
        v = VAL[i] & np.isfinite(E[i])
        o, e = np.where(v, O[i], np.nan), np.where(v, E[i], np.nan)
        r = dict(months=int(v.sum()), corr_monthly=np.nan, corr_anomaly=np.nan, obs_mean=np.nan, era5_mean=np.nan, bias=np.nan,
                 ratio=np.nan, rmse=np.nan, trend_obs=np.nan, p_obs=np.nan, trend_era5=np.nan, p_era5=np.nan)
        if v.sum() >= min_months:
            oa, ea = anomalies(o), anomalies(e)
            r.update(corr_monthly=pearson(o, e), corr_anomaly=pearson(oa, ea), obs_mean=np.nanmean(o), era5_mean=np.nanmean(e),
                     bias=np.nanmean(e - o), ratio=np.nanmean(e) / max(np.nanmean(o), 0.1), rmse=np.sqrt(np.nanmean((e - o) ** 2)))
            yo, ye = annual_matched(o, e, v)
            if np.isfinite(yo).sum() >= min_years:
                r["trend_obs"], r["p_obs"] = ts_1d(yo); r["trend_era5"], r["p_era5"] = ts_1d(ye)
            ann_o.append(yo); ann_e.append(ye)
        else:
            ann_o.append(np.full(NY, np.nan)); ann_e.append(np.full(NY, np.nan))
        rows.append(r)
    cols = ["months", "corr_monthly", "corr_anomaly", "obs_mean", "era5_mean", "bias", "ratio", "rmse", "trend_obs", "p_obs", "trend_era5", "p_era5"]
    return pd.DataFrame(rows, columns=cols), np.array(ann_o).reshape(-1, NY), np.array(ann_e).reshape(-1, NY)

CV, ST_AO, ST_AE = validate(SWS, E_ST, SVALID, min_months=min(120, len(ALL_MONTHS) // 2), min_years=min(25, NY - 1))
CV = pd.concat([ST, CV], axis=1); CV.to_csv(TAB / "C_station_validation.csv", index=False)
cv = CV.dropna(subset=["corr_monthly"])
C_SUM = {"stations": len(cv), "median corr (monthly)": cv.corr_monthly.median(), "median corr (anomalies)": cv.corr_anomaly.median(),
         "median bias ERA5-obs (m/s)": cv.bias.median(), "median ratio ERA5/obs": cv.ratio.median(), "median RMSE (m/s)": cv.rmse.median(),
         "stations with trends": int(cv.trend_obs.notna().sum()),
         "median obs trend (m/s/dec)": cv.trend_obs.median(), "median ERA5 trend (m/s/dec)": cv.trend_era5.median(),
         "trend correlation": pearson(cv.trend_obs.values, cv.trend_era5.values),
         "% same trend sign": 100 * np.mean(np.sign(cv.trend_obs.dropna()) == np.sign(cv.trend_era5[cv.trend_obs.notna()]))}
C_SUM = pd.Series(C_SUM); C_SUM.to_csv(TAB / "C_validation_summary.csv"); display(C_SUM.round(3))
cv = cv.assign(elev_class=pd.cut(cv.elev, [-500, 200, 1000, 9000], labels=["<200 m", "200-1000 m", ">1000 m"]))
GRP = cv.groupby("elev_class").agg(stations=("corr_monthly", "size"), corr=("corr_monthly", "median"), corr_anom=("corr_anomaly", "median"),
                                   bias=("bias", "median"), ratio=("ratio", "median"), trend_obs=("trend_obs", "median"), trend_era5=("trend_era5", "median"))
GRP.to_csv(TAB / "C_validation_by_elevation.csv"); display(GRP.round(3))

FAC4 = np.log(10 / 2e-4) / np.log(4 / 2e-4)
if TAO is not None and len(TAO_ST):
    off = len(ST_IY) + len(ND_IY); rows = []
    TB_O = np.full((len(TAO_ST), len(ALL_MONTHS)), np.nan); TB_V = np.zeros_like(TB_O, bool)
    for j, r in TAO_ST.iterrows():
        sub = TAO[(TAO["array"] == r["array"]) & (TAO["station"] == r["station"]) & (TAO["n"] >= 15)]
        for q in sub.itertuples():
            k = MIDX.get((int(q.y), int(q.m)))
            if k is not None:
                TB_O[j, k] = FAC4 * np.hypot(q.u, q.v); TB_V[j, k] = True
    TB_E = np.hypot(PT_U[off:off + len(TAO_ST)], PT_V[off:off + len(TAO_ST)]).astype(float)
    DV, TB_AO, TB_AE = validate(TB_O, TB_E, TB_V, min_months=min(60, len(ALL_MONTHS) // 2), min_years=min(15, NY - 1))
    DV = pd.concat([TAO_ST.reset_index(drop=True), DV], axis=1); DV.to_csv(TAB / "D_buoy_validation.csv", index=False)
    dv = DV.dropna(subset=["corr_monthly"])
    D_SUM = pd.Series({"buoys": len(dv), "median corr (monthly)": dv.corr_monthly.median(), "median corr (anomalies)": dv.corr_anomaly.median(),
                       "median bias ERA5-obs (m/s)": dv.bias.median(), "median ratio": dv.ratio.median(), "median RMSE": dv.rmse.median(),
                       "buoys with trends": int(dv.trend_obs.notna().sum()), "trend correlation": pearson(dv.trend_obs.values, dv.trend_era5.values),
                       "% same trend sign": 100 * np.mean(np.sign(dv.trend_obs.dropna()) == np.sign(dv.trend_era5[dv.trend_obs.notna()]))})
    D_SUM.to_csv(TAB / "D_buoy_summary.csv"); display(D_SUM.round(3))
    display(dv.groupby("array").agg(buoys=("station", "size"), corr=("corr_monthly", "median"), corr_anom=("corr_anomaly", "median"),
                                    bias=("bias", "median")).round(3))
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    ax = axs[0]; map_axes(ax, labels=False); x, y = equal_earth(dv.lon.values, dv.lat.values)
    sc = ax.scatter(x, y, c=dv.corr_anomaly, cmap="viridis", vmin=0.3, vmax=1, s=18, zorder=9); fig.colorbar(sc, ax=ax, fraction=0.03)
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-0.6, 0.6); ax.set_title("(a) Anomaly correlation")
    axs[1].scatter(dv.obs_mean, dv.era5_mean, s=12, c="k"); axs[1].plot([0, 10], [0, 10], "r-")
    axs[1].set_xlabel("buoy (10 m) mean vector speed (m/s)"); axs[1].set_ylabel("ERA5 (m/s)"); axs[1].set_title("(b) Mean vector speed")
    t_ = dv.dropna(subset=["trend_obs"]); axs[2].scatter(t_.trend_obs, t_.trend_era5, s=12, c="k"); axs[2].plot([-1, 1], [-1, 1], "r-")
    axs[2].set_xlabel("buoy trend (m/s/dec)"); axs[2].set_ylabel("ERA5 trend (m/s/dec)"); axs[2].set_title(f"(c) Trends (r = {D_SUM['trend correlation']:.2f})")
    fig.suptitle(f"D1. ERA5 vs {len(dv)} Tropical Moored Buoys: Monthly Mean Vector Wind Speed", y=1.02)
    fig.tight_layout(); fig.savefig(FIG / "D1_tropical_buoys.png", bbox_inches="tight"); plt.show(); plt.close(fig)
else:
    D_SUM = None; print("no tropical buoy data; Part D skipped")

hts = pd.read_csv(VAL_DIR / "ndbc_anemometer_heights.csv", dtype={"id": str}).set_index("id")["anemometer_height_m"]
NW, NNn, NNd = obs_cols(ndbc_z["ws"]), obs_cols(ndbc_z["n"], 0), obs_cols(ndbc_z["nd"], 0)
NVAL = (NNn >= 240) & (NNd >= 20) & np.isfinite(NW)
MINM = min(120, len(ALL_MONTHS) // 2)
keep = [i for i, s in enumerate(ND_IDS) if np.isfinite(ND_LAT[i]) and abs(ND_LAT[i]) >= 9 and NVAL[i].sum() >= MINM]
hgt = np.array([hts.get(ND_IDS[i], np.nan) for i in keep]); hgt = np.where(np.isfinite(hgt) & (hgt > 1), hgt, 4.1)
fac = np.log(10 / 2e-4) / np.log(hgt / 2e-4)
off = len(ST_IY)
EV, ND_AO, ND_AE = validate(NW[keep] * fac[:, None], PT_WS[off:off + len(ND_IDS)][keep].astype(float), NVAL[keep], min_months=MINM, min_years=min(15, NY - 1))
EV = pd.concat([pd.DataFrame({"id": [ND_IDS[i] for i in keep], "lat": ND_LAT[keep], "lon": ND_LON[keep], "height_m": hgt, "factor": fac}), EV], axis=1)
EV.to_csv(TAB / "E_ndbc_validation.csv", index=False); ev = EV.dropna(subset=["corr_monthly"])
E_SUM = pd.Series({"buoys": len(ev), "median corr (monthly)": ev.corr_monthly.median(), "median corr (anomalies)": ev.corr_anomaly.median(),
                   "median bias ERA5-obs (m/s)": ev.bias.median(), "median ratio": ev.ratio.median(), "median RMSE": ev.rmse.median(),
                   "buoys with trends": int(ev.trend_obs.notna().sum()), "trend correlation": pearson(ev.trend_obs.values, ev.trend_era5.values),
                   "% same trend sign": 100 * np.mean(np.sign(ev.trend_obs.dropna()) == np.sign(ev.trend_era5[ev.trend_obs.notna()]))})
E_SUM.to_csv(TAB / "E_ndbc_summary.csv"); display(E_SUM.round(3))
fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
axs[0].scatter(ev.obs_mean, ev.era5_mean, s=12, c="k"); axs[0].plot([2, 10], [2, 10], "r-"); axs[0].set_xlabel("buoy mean at 10 m (m/s)")
axs[0].set_ylabel("ERA5 mean (m/s)"); axs[0].set_title("(a) Long-term mean")
axs[1].hist(ev.corr_monthly, bins=20, alpha=0.7, label="monthly"); axs[1].hist(ev.corr_anomaly, bins=20, alpha=0.7, label="anomalies"); axs[1].legend()
axs[1].set_title("(b) Correlation")
t_ = ev.dropna(subset=["trend_obs"]); axs[2].scatter(t_.trend_obs, t_.trend_era5, s=12, c="k"); axs[2].plot([-1, 1], [-1, 1], "r-")
axs[2].set_xlabel("buoy trend (m/s/dec)"); axs[2].set_ylabel("ERA5 trend (m/s/dec)"); axs[2].set_title(f"(c) Trends (r = {E_SUM['trend correlation']:.2f})")
fig.suptitle(f"E1. ERA5 10 m Wind Speed vs {len(ev)} NOAA NDBC Buoys (adjusted to 10 m)", y=1.02)
fig.tight_layout(); fig.savefig(FIG / "E1_ndbc_validation.png", bbox_inches="tight"); plt.show(); plt.close(fig)

# ---- save matched series for homogeneity analysis
np.savez_compressed("ms_analysis/matched_series.npz",
    months=np.array(ALL_MONTHS), years_m=years_m, months_m=months_m,
    st_o=SWS, st_e=E_ST, st_v=SVALID,
    nd_o=NW[keep] * fac[:, None], nd_e=PT_WS[off:off + len(ND_IDS)][keep].astype(float), nd_v=NVAL[keep],
    nd_lat=ND_LAT[keep], nd_lon=ND_LON[keep],
    tb_o=TB_O, tb_e=TB_E, tb_v=TB_V, tb_lat=TAO_ST.lat.values, tb_lon=TAO_ST.lon.values,
    st_lat=STZ["lat"], st_lon=STZ["lon"])
print("saved matched series")
