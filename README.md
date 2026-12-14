# Global 10 m wind speed in hourly ERA5, 1987–2026

Code for the article

> Debnath S. *Global 10 m wind speed in hourly ERA5, 1987–2026: the increase is concentrated in a late-1990s tropical Pacific shift that moored buoys show at half the size.* Submitted to *Climate Dynamics*.

The code builds monthly 10 m wind speed statistics from every hour of ERA5 (December 1986 to November 2026), computes climatologies, trends and change points, compares ERA5 with land stations, NOAA NDBC buoys and tropical moored buoys, and makes all figures and tables of the article and its Online Resources.

**Data:** the monthly statistics and the gridded results are archived on Zenodo: https://doi.org/10.5281/zenodo.25181451

## Repository layout

| Folder | Content |
|---|---|
| `code/` | `era5_speed_monthly.py` builds one NetCDF file of monthly statistics per month from hourly ERA5 (ARCO-ERA5); `prepare_validation.py` builds the monthly station and NDBC buoy series; `get_ndbc_heights.py` reads NDBC anemometer heights; `split_for_drive.py` splits the monthly files into archives |
| `notebooks/` | `Wind_Speed_Analysis.ipynb`: the full analysis (data checks, climatology, decadal change, trends, robustness, extremes, EOFs, polar regions, validation) |
| `ms_analysis/` | Scripts for the article: shared style (`jstyle.py`, `jmaps.py`), statistics (`mapstats.py`, `mkcorr.py`), the ERA5-versus-observation analysis (`run_light.py`, `homog.py`, `homog_sites.py`, `decomp.py`, `statedep.py`), sub-period trends (`post2000.py`), speed versus direction change (`sec12_own_uv.py`), main-text figures (`fig_all.py`) and Online Resource 1 (`esm_compute.py`, `esm_figs.py`, `build_esm.py`) |
| `data/` | Input data (not included; see below) |

## Monthly statistics

For each month and 0.25° grid cell, hourly speed is V = √(u² + v²). The monthly files hold the mean, standard deviation and maximum of V, the mean daily maximum, the 90th and 99th percentiles, mean u and v, and the number of hours with V < 3 m s⁻¹, V ≥ 10.8 m s⁻¹ and V ≥ 17.2 m s⁻¹. The mean and 99th percentile and the strong-wind count are also computed from the four synoptic hours (00, 06, 12, 18 UTC).

## How to reproduce

1. **Install** Python 3.10 or later and the packages in `requirements.txt` (`pip install -r requirements.txt`).
2. **Get the data** and place it as follows:
   - `data/era5_monthly/`: the 480 files `era5_ws10_YYYY_MM.nc` (unzip the eight archives from Zenodo), or build them with `python code/era5_speed_monthly.py data/era5_monthly 1986-12 1987-01 ...`
   - `data/validation/`: station and NDBC series made by `code/prepare_validation.py` from NOAA ISD-Lite / GHCNh (https://www.ncei.noaa.gov) and NDBC (https://www.ndbc.noaa.gov) files
   - `data/tao/yr/`: TAO/TRITON, PIRATA and RAMA wind files (https://www.pmel.noaa.gov/gtmba)
   - `data/ne/`: Natural Earth 1:50 m coastline and land GeoJSON files (https://www.naturalearthdata.com)
3. **Run the analysis notebook** `notebooks/Wind_Speed_Analysis.ipynb` from the repository root. It writes figures, tables and the cache `outputs/cache/seasonal_1987_2026.npz`.
4. **Make the article material** from the repository root:
   ```bash
   python ms_analysis/run_light.py      # matched ERA5 and observed series
   python ms_analysis/homog.py
   python ms_analysis/homog_sites.py
   python ms_analysis/decomp.py
   python ms_analysis/statedep.py
   python ms_analysis/post2000.py
   python ms_analysis/sec12_own_uv.py
   python ms_analysis/fig_all.py fig01 fig02 fig03 fig04 fig05 fig06 fig07 fig08 fig09 fig10 figS27
   python ms_analysis/esm_compute.py
   python ms_analysis/esm_figs.py
   python ms_analysis/build_esm.py      # LaTeX source of Online Resource 1
   ```
   Figures are written to `manuscript/figs/` (PDF and 600 dpi TIFF) and `manuscript/esm/`.

## Methods in brief

Trends are Theil–Sen slopes per decade with Mann–Kendall tests and a lag-1 variance correction. Map significance uses Benjamini–Hochberg false discovery rate control at α = 0.10. Field significance uses 300 random orders of the years (random seed 42). Full details are in the article.

## License and citation

Code: MIT License (see `LICENSE`). Please cite the article and the Zenodo data set (https://doi.org/10.5281/zenodo.25181451). ERA5 data: Copernicus Climate Change Service; the derived data contain modified Copernicus Climate Change Service information.

Contact: Shipu Debnath, Department of Geographical Sciences, University of Maryland, College Park (shipu@umd.edu, ORCID 0009-0006-8100-9331).
