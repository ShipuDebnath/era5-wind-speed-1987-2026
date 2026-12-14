"""Build Online Resource 1 (ESM_1.tex) for the Climate Dynamics submission."""
import json
import numpy as np, pandas as pd

T = "outputs/tables/"; O = "manuscript/esm/"
TITLE = ("Global 10 m wind speed in hourly ERA5, 1987--2026: the increase is concentrated in a late-1990s "
         "tropical Pacific shift that moored buoys show at half the size")
TS = r"m\,s$^{-1}$\,decade$^{-1}$"; MS = r"m\,s$^{-1}$"


def esc(v):
    return str(v).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace(">=", r"$\ge$").replace("<", r"$<$")


def tex_table(df, short, caption, label, note="", fmt=None, colfmt=None, size=r"\footnotesize", wide=False):
    cols = list(df.columns); fmt = fmt or {}

    def f(c, v):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return "--"
            if (c.endswith(" p") or c == "MK p" or c.endswith("p ")) and v < 0.001:
                return "$<$0.001"
            s = fmt.get(c, "{:.3f}").format(v)
            return s.replace("-", "$-$") if s.startswith("-") else s
        return esc(v)
    head = " & ".join(esc(c) for c in cols)
    rows = "\n".join(" & ".join(f(c, r[c]) for c in cols) + r" \\" for _, r in df.iterrows())
    cf = colfmt or ("l" + "r" * (len(cols) - 1))
    nt = f"\\footnotetext{{{note}}}\n" if note else ""
    env = "sidewaystable" if wide else "table"
    return (f"\\begin{{{env}}}{'' if wide else '[!htbp]'}\n\\caption[{short}]{{{caption}}}\\label{{{label}}}\n{{{size}\n"
            f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep\\fill}}{cf}}}\n\\toprule\n{head} \\\\\n\\midrule\n{rows}\n\\botrule\n\\end{{tabular*}}}}\n{nt}\\end{{{env}}}\n")


def fig(name, short, cap, label, width=r"\textwidth"):
    cap = cap.rstrip().rstrip(".")   # Springer style: no punctuation at the end of a figure caption
    return (f"\\begin{{figure}}[!htbp]\n\\centering\n\\includegraphics[width={width},height=0.80\\textheight,keepaspectratio]{{{name}}}\n"
            f"\\caption[{short}]{{{cap}}}\\label{{{label}}}\n\\end{{figure}}\n\\clearpage\n")


P = []   # body parts in order
fd = r"Dots mark cells whose trend is significant after false discovery rate control ($\alpha_\mathrm{FDR}=0.10$, applied to all cells of the map)."

# ---------------------------------------------------------------- S1 data
P.append(r"\section{Data, domains and methods}\label{sec:S1}")
inv = pd.read_csv(T + "inventory.csv")
s1 = pd.DataFrame({"Item": ["Monthly files (December 1986 to November 2026)", "Months with every hour present", "Hours used",
                            "Grid", "Grid used for trends and tests"],
                   "Value": [str(len(inv)), str(int(inv.ok.sum())), f"{int(inv.n_hours.sum()):,}".replace(",", r"\,"),
                             r"0.25$^\circ$ (721 $\times$ 1440)", r"0.5$^\circ$ (2 $\times$ 2 blocks, 360 $\times$ 720)"]})
P.append(tex_table(s1, "Completeness of the ERA5 hourly record", "Completeness of the ERA5 hourly 10 m wind record used in the study",
                   "tab:S1", colfmt="ll", size=r"\small"))
REG = json.load(open("ms_analysis/regions.json"))


def bx(defs):
    def ll(lo, ew):
        return f"{abs(lo)}$^\\circ${'E' if lo > 0 else 'W' if lo < 0 else ''}"
    def la(x):
        return f"{abs(x)}$^\\circ${'N' if x > 0 else 'S' if x < 0 else ''}"
    out = []
    for lo0, lo1, la0, la1, kind in defs:
        out.append(f"{la(la0)}--{la(la1)}, {ll(lo0, 0)}--{ll(lo1, 0)}")
    if len(defs) == 2:
        return "35$^\\circ$N--55$^\\circ$N, 150$^\\circ$E--150$^\\circ$W"
    return out[0].replace("180$^\\circ$W--180$^\\circ$E", "all longitudes")


rows = [("Global", "All cells", "--"), ("Land", r"Natural Earth 1:50\,m land mask; a 0.5$^\circ$ cell is land if at least half of its 0.25$^\circ$ cells are land", "--"),
        ("Ocean", "All cells that are not land", "--"), ("Northern land", r"Land, 20$^\circ$N--70$^\circ$N", "land"),
        ("Southern land", r"Land, south of the equator", "land"), ("Tropical land", r"Land, 20$^\circ$S--20$^\circ$N", "land"),
        ("Arctic (polar figures)", r"All cells north of 50$^\circ$N", "all"), ("Antarctic (polar figures)", r"All cells south of 50$^\circ$S", "all")]
for k, (nm, defs) in enumerate(REG.items(), 1):
    rows.append((f"{k}. {nm.split(' (')[0]}", bx(defs), defs[0][4]))
s2 = pd.DataFrame(rows, columns=["Domain or region", "Definition", "Cells"])
P.append(tex_table(s2, "Domains and regions", "Domains and regions used in the figures and tables",
                   "tab:S2", note=(r"Regions 1--12 are shown in Fig.~\ref{fig:S10}a. Region 1 is the Southern Ocean of the main text, and region 2 is its "
                                   r"tropical Pacific (15$^\circ$S--15$^\circ$N, 180--90$^\circ$W). Area means use $\cos(\mathrm{latitude})$ weights."),
                   colfmt="p{0.30\\textwidth}p{0.52\\textwidth}l", size=r"\footnotesize"))
P.append(fig("esm_checks", "Data checks", r"Data checks. \textbf{a} Area-weighted monthly mean 10 m wind speed over the globe, land and ocean, December 1986 to November 2026. "
             r"\textbf{b} Number of hours in each monthly file (blue dots) and in the calendar month (orange marks). All 480 months are complete.", "fig:S1"))

# ---------------------------------------------------------------- S2 climatology
P.append(r"\section{Climatology}\label{sec:S2}")
P.append(fig("esm_clim", "Seasonal mean wind speed", r"Mean 10 m wind speed by season, 1987--2026 (mean of the four decadal means on the 0.25$^\circ$ grid). "
             r"The global area mean is given above each map. DJF includes December of the previous year.", "fig:S2"))
P.append(fig("esm_steady", "Wind steadiness", r"Wind steadiness, 1987--2026: the speed of the mean wind vector divided by the mean speed (0.5$^\circ$ grid, annual means of the "
             r"seasonal values). A value of 1 means that the wind always blows from the same direction; low values mean variable directions.", "fig:S3"))
P.append(fig("esm_dist", "Distribution and variability", r"Distribution and variability of wind speed. \textbf{a}, \textbf{b} Area-weighted distribution of decadal mean "
             r"speed over land and ocean (0.25$^\circ$ cells, 0.25 m\,s$^{-1}$ bins) for the four decades. \textbf{c} Theil--Sen trend of the within-month "
             r"standard deviation of hourly speed, 1987--2026. " + fd, "fig:S4"))

# ---------------------------------------------------------------- S3 decadal change
P.append(r"\section{Decadal changes}\label{sec:S3}")
dm = pd.read_csv(T + "decadal_means.csv").rename(columns={"period": "Season", "decade": "Decade", "global": "Global", "land": "Land", "ocean": "Ocean"})
dm["Season"] = dm["Season"].replace({"ANN": "Year"})
P.append(tex_table(dm, "Decadal mean wind speed", r"Decadal mean 10 m wind speed (m\,s$^{-1}$) by season and domain",
                   "tab:S3", note=r"Area-weighted means of the 0.25$^\circ$ fields. Each decade runs from December to November (for example, 1987--1996 is December 1986 to November 1996). The year is the mean of the four seasons.",
                   fmt={c: "{:.3f}" for c in ["Global", "Land", "Ocean"]}))
P.append(fig("esm_dchg_ann", "Decadal change, whole year", r"Change in decadal mean speed, whole year: \textbf{a}--\textbf{c} between successive decades, "
             r"\textbf{d} from 1987--1996 to 2017--2026. The number above each map is the change in the global area mean.", "fig:S5"))
P.append(fig("esm_dchg_seas", "Decadal change by season", r"Change in decadal mean speed between successive decades for each season "
             r"(rows: DJF, MAM, JJA, SON; columns: the three decade pairs).", "fig:S6"))
P.append(fig("esm_dchg_pct", "Percentage change by season", r"Change in mean speed from 1987--1996 to 2017--2026 for each season, in percent of the 1987--1996 mean. "
             r"The number above each map is the percentage change of the global area mean. Large percentages over land partly reflect the low mean speed there.", "fig:S7"))

# ---------------------------------------------------------------- S4 trends
P.append(r"\section{Trends and their robustness}\label{sec:S4}")
ss = pd.read_csv(T + "series_trends_stilling_seasonal.csv")
ss = ss[["domain", "season", "mean (m/s)", "trend (m/s/dec)", "MK p", "break year", "slope before (m/s/dec)", "slope after (m/s/dec)", "Pettitt year", "Pettitt p"]]
ss.columns = ["Domain", "Season", "Mean", "Trend", "MK p", "Break", "Slope before", "Slope after", "Pettitt", "Pettitt p"]
ss["Domain"] = ss["Domain"].replace({"Northern land (20-70N)": "Northern land"})
P.append(tex_table(ss, "Seasonal domain-mean trends and change points",
                   r"Seasonal area-mean speed, 1987--2026: Theil--Sen trend, two-segment fit and Pettitt change point",
                   "tab:S4", note=(r"Mean in m\,s$^{-1}$; trend and slopes in " + TS + r". MK p: two-sided Mann--Kendall p value with the lag-1 variance correction. "
                                   r"Break: break year of a continuous two-segment least-squares fit, with slopes before and after it. Pettitt: year of the Pettitt change point. "
                                   r"The Pettitt test can place a change point inside a series that only has a trend, so it is used only to describe the series. Northern land: 20--70$^\circ$N."),
                   fmt={"Mean": "{:.2f}", "Break": "{:.0f}", "Pettitt": "{:.0f}", "MK p": "{:.3f}", "Pettitt p": "{:.3f}"}, size=r"\scriptsize"))
b1 = pd.read_csv(T + "B1_field_significance.csv"); b1["period"] = b1["period"].replace({"ANN": "Year"})
b1.columns = ["Season", r"Observed area, p<0.05 (%)", "Permutation mean (%)", "Permutation 95th pct (%)", "Field p"]
P.append(tex_table(b1, "Field significance", "Field significance of the 1987--2026 trend maps (300 permutations of the years)", "tab:S5",
                   note=(r"Share of area (1$^\circ$ blocks, area-weighted) with an ordinary least-squares trend at $p<0.05$, for the observed series and for 300 random "
                         r"orders of the years. Field p $=(1+k)/301$, where $k$ is the number of permutations with a share at least as large as observed. Shuffling removes "
                         r"serial correlation, so the test is generous. Distributions in Fig.~\ref{fig:S11}."),
                   fmt={c: "{:.2f}" for c in b1.columns[1:4]} | {"Field p": "{:.3f}"}))
b3 = pd.read_csv(T + "B3_sensitivity.csv")
b3["window"] = b3["window"].replace({"full": "1987--2026", "drop first 5": "1992--2026", "drop last 5": "1987--2021", "1991-2020": "1991--2020"})
b3["series"] = b3["series"].replace({"Northern land (20-70N)": "Northern land"})
b3.columns = ["Domain", "Period", "Trend (" + TS + ")", "MK p"]
b3.columns = ["Domain", "Period", "Trend", "MK p"]
P.append(tex_table(b3, "Sensitivity to the period", "Sensitivity of the trends of annual area-mean speed to the period", "tab:S6",
                   note=r"Trend: Theil--Sen, " + TS + r"; MK p: Mann--Kendall with the lag-1 correction. Trends to 2026 for every start year from 1996 to 2005 are in Online Resource~2 (file H7).",
                   fmt={"MK p": "{:.3f}"}, colfmt="llrr"))
rg = pd.read_csv(T + "regional_trends.csv"); rg = rg[rg.Season == "ANN"].drop(columns="Season")
rg.insert(0, "No.", range(1, len(rg) + 1)); rg["Region"] = rg["Region"].str.split(" \\(").str[0]
rg.columns = ["No.", "Region", "Mean", "Trend", "MK p", "Trend (%)"]
rg["No."] = rg["No."].astype(str)
order = list(REG.keys()); rgo = pd.read_csv(T + "regional_trends.csv"); rgo = rgo[rgo.Season == "ANN"].set_index("Region").loc[order].reset_index()
rg = pd.DataFrame({"No.": [str(i) for i in range(1, 13)], "Region": [n.split(" (")[0] for n in order], "Mean": rgo["mean (m/s)"],
                   "Trend": rgo["trend (m/s/dec)"], "MK p": rgo["MK p"], "Trend (%)": rgo["trend (%/dec)"]})
P.append(tex_table(rg, "Regional trends", "Trends of annual mean speed in the 12 regions, 1987--2026", "tab:S7",
                   note=r"Mean in m\,s$^{-1}$; trend in " + TS + r" and in percent of the mean per decade. Regions are defined in Table~\ref{tab:S2}. The 12 tests are not corrected for multiple testing.",
                   fmt={"Mean": "{:.2f}", "Trend (%)": "{:.2f}"}, colfmt="clrrrr"))
P.append(fig("esm_series", "Seasonal domain-mean series", r"Seasonal area-mean speed for the globe, ocean, land and northern land (20--70$^\circ$N), 1987--2026. "
             r"Dashed blue: Theil--Sen trend; orange: continuous two-segment fit. Each panel gives the trend (" + TS + r"), its Mann--Kendall p value and the break year (Table~\ref{tab:S4}).", "fig:S8"))
P.append(fig("esm_zonal", "Zonal-mean trends and anomalies", r"\textbf{a} Zonal mean of the cell trends for each season and the year, 1987--2026 (0.5$^\circ$ grid; latitudes poleward of "
             r"85$^\circ$ are omitted). \textbf{b} Zonal-mean annual speed anomaly relative to 1987--2026 (0.25$^\circ$ grid).", "fig:S9"))
P.append(fig("esm_regions", "Regional series", r"Regional annual mean speed. \textbf{a} The 12 regions over the mean speed (grey); ocean regions (blue) include only ocean cells "
             r"and land regions (orange) only land cells (Table~\ref{tab:S2}). \textbf{b}--\textbf{m} Annual mean speed with the Theil--Sen trend, drawn as a solid orange "
             r"line where the Mann--Kendall $p<0.05$ and as a dashed grey line otherwise (Table~\ref{tab:S7}).", "fig:S10"))
P.append(fig("esm_fieldsig", "Field significance", r"Field significance of the 1987--2026 trend maps. Grey: share of area with an ordinary least-squares trend at $p<0.05$ in "
             r"300 random orders of the years; dashed line: 95th percentile of these; orange line: observed share (Table~\ref{tab:S5}).", "fig:S11"))
P.append(fig("esm_rolling", "Rolling 20-year trends", r"Theil--Sen trends of annual mean speed in 20-year windows, plotted against the first year of the window "
             r"(1987--2006 to 2007--2026). \textbf{a} Domains; \textbf{b} land regions (Table~\ref{tab:S2}).", "fig:S12"))
P.append(fig("FigS27" if False else "esm_sub2000", "Seasonal trends, 2000--2026", r"Seasonal trends of mean speed for 2000--2026 (0.5$^\circ$ grid). " + fd +
             r" Numbers: area mean of the cell trends (" + TS + r") and the share of area with a significant trend.", "fig:S13"))

# ---------------------------------------------------------------- S5 EOF
P.append(r"\section{Leading modes of interannual variability}\label{sec:S5}")
es = pd.read_csv(T + "EOF_seasonal_summary.csv")
es.columns = ["Season", "EOF1 variance (%)", "EOF2 variance (%)", "PC1 trend", "MK p", "Corr. with annual PC1"]
P.append(tex_table(es, "Seasonal EOFs", "Leading EOFs of seasonal mean speed anomalies, 1987--2026", "tab:S8",
                   note=(r"EOFs of anomalies on 1$^\circ$ blocks with $\sqrt{\cos(\mathrm{latitude})}$ weights. PC1 trend: Theil--Sen trend of the standardized "
                         r"principal component per decade, with its Mann--Kendall p value. Last column: correlation of the seasonal PC1 with the PC1 of annual means (main text)."),
                   fmt={"EOF1 variance (%)": "{:.1f}", "EOF2 variance (%)": "{:.1f}", "PC1 trend": "{:.2f}", "Corr. with annual PC1": "{:.2f}"}))
P.append(fig("esm_eof", "Seasonal EOFs", r"Leading EOF of seasonal mean speed anomalies, 1987--2026. \textbf{a}--\textbf{d} Patterns, shown as the speed anomaly for one "
             r"standard deviation of the principal component; the sign is chosen so that the area mean of the pattern is positive. \textbf{e} Standardized principal "
             r"components with their Theil--Sen trends and Mann--Kendall p values (Table~\ref{tab:S8}).", "fig:S14"))

# ---------------------------------------------------------------- S6 extremes
P.append(r"\section{High percentiles and wind classes}\label{sec:S6}")
P.append(fig("esm_ext", "Trends of extremes and wind classes", r"Trends of high percentiles and wind classes, whole year, 1987--2026. \textbf{a} 90th percentile, "
             r"\textbf{b} 99th percentile and \textbf{c} mean daily maximum of hourly speed; \textbf{d}--\textbf{f} share of hours with speed of at least 10.8\,m\,s$^{-1}$ "
             r"(strong wind), at least 17.2\,m\,s$^{-1}$ (gale) and below 3\,m\,s$^{-1}$ (light wind), in percentage points per decade. " + fd +
             r" \textbf{g} Trend of the 99th percentile against the trend of the mean for all 0.5$^\circ$ cells (logarithmic density), with the 1:1 line and the least-squares slope. "
             r"\textbf{h} Zonal means of the trends of the mean, the 90th and 99th percentiles and the daily maximum.", "fig:S15"))
P.append(fig("esm_p99seas", "Seasonal trends of the 99th percentile", r"Seasonal trends of the 99th percentile of hourly speed, 1987--2026. " + fd, "fig:S16"))
P.append(fig("esm_f108seas", "Seasonal trends of strong-wind hours", r"Seasonal trends of the share of hours with speed of at least 10.8\,m\,s$^{-1}$, 1987--2026, in percentage points per decade. " + fd, "fig:S17"))

# ---------------------------------------------------------------- S7 validation
P.append(r"\section{Comparison with in situ observations}\label{sec:S7}")
e2 = pd.read_csv(T + "E2_seasonal_validation_trends.csv")
e2["network"] = e2["network"].replace({"Tropical buoys (vector speed)": "Tropical buoys"})
e2.columns = ["Network", "Season", "Sites", "Median obs. trend", "Median ERA5 trend", "Trend corr.", "Same sign (%)"]
P.append(tex_table(e2, "Seasonal site trends", r"Observed and ERA5 site trends by season, 1987--2026", "tab:S9",
                   note=(r"Trends in " + TS + r" at sites with records long enough for a trend; medians over sites. Trend corr.: correlation of observed and ERA5 site trends; "
                         r"same sign: share of sites where both trends have the same sign. Tropical buoys use the speed of the monthly mean wind vector."),
                   fmt={"Same sign (%)": "{:.0f}", "Trend corr.": "{:.2f}"}, size=r"\scriptsize"))
P.append(fig("esm_station", "ERA5 against land stations", r"ERA5 against 628 land stations (NOAA ISD-Lite to 2024, GHCNh for 2025--2026; at least 120 valid months). "
             r"\textbf{a} Correlation of monthly anomalies; \textbf{b} mean bias, ERA5 minus station; \textbf{c} distribution of the correlations of monthly values and anomalies; "
             r"\textbf{d} long-term mean speed; \textbf{e} trends at the 467 stations with records long enough for a trend. Orange lines: 1:1.", "fig:S18"))
P.append(fig("esm_tao", "ERA5 against tropical moored buoys", r"ERA5 against 106 tropical moored buoys (TAO/TRITON, PIRATA, RAMA). Both data sets use the speed of the monthly "
             r"mean wind vector, $\sqrt{\bar u^2+\bar v^2}$; buoy winds are adjusted to 10\,m. \textbf{a} Correlation of monthly anomalies; \textbf{b} long-term mean; "
             r"\textbf{c} trends at the 57 buoys with records long enough for a trend. Orange lines: 1:1.", "fig:S19"))
P.append(fig("esm_ndbc", "ERA5 against NDBC buoys", r"ERA5 against 128 NOAA NDBC buoys, with buoy speeds adjusted to 10\,m (neutral logarithmic profile, roughness length 0.0002\,m). "
             r"\textbf{a} Location and correlation of monthly anomalies; \textbf{b} distribution of the correlations of monthly values and anomalies; \textbf{c} long-term mean; "
             r"\textbf{d} trends at the 79 buoys with records long enough for a trend. Orange lines: 1:1.", "fig:S20"))

# ---------------------------------------------------------------- S8 sampling and direction
P.append(r"\section{Sampling interval and wind direction}\label{sec:S8}")
h6 = pd.read_csv(T + "hourly_vs_6hourly.csv")[["domain", "mean diff (m/s)", "mean trend hourly", "mean trend 6-hourly", "corr of trend maps",
                                              "% area FDR-sig hourly", "% area FDR-sig 6-hourly", "P99 diff (m/s)", "strong-wind share diff (% pts)"]]
h6["domain"] = h6["domain"].str.capitalize()
h6.columns = ["Domain", "Mean diff.", "Trend (1 h)", "Trend (6 h)", "Map r", "FDR area 1 h (%)", "FDR area 6 h (%)", "P99 diff.", "Strong-wind diff."]
P.append(tex_table(h6, "Hourly against 6-hourly sampling", "Effect of using only the four synoptic hours instead of all hours, whole year, 1987--2026", "tab:S10",
                   note=(r"Differences are 6-hourly minus hourly: mean speed and 99th percentile in m\,s$^{-1}$, share of hours $\ge$10.8\,m\,s$^{-1}$ in percentage points. "
                         r"Trends: area mean of the cell trends (" + TS + r"). Map r: correlation of the two trend maps. FDR area: share of area with an FDR-significant trend."),
                   fmt={"Mean diff.": "{:.4f}", "Map r": "{:.4f}", "FDR area 1 h (%)": "{:.1f}", "FDR area 6 h (%)": "{:.1f}", "Strong-wind diff.": "{:.4f}"},
                   size=r"\scriptsize\setlength{\tabcolsep}{1.5pt}"))
P.append(fig("esm_6h", "Hourly against 6-hourly sampling", r"Effect of using only the four synoptic hours (00, 06, 12 and 18 UTC) instead of all hours, whole year, 1987--2026: "
             r"6-hourly minus hourly \textbf{a} mean speed, \textbf{b} trend of the mean speed, \textbf{c} 99th percentile and \textbf{d} share of hours with speed of at least "
             r"10.8\,m\,s$^{-1}$. The number above each map is the global area mean (Table~\ref{tab:S10}).", "fig:S21"))
P.append(fig("esm_dir", "Speed change against direction change",
             r"Change in mean speed from 1987--1996 to 2017--2026, grouped by the size of the change in the direction of the decadal mean wind "
             r"($|\Delta\theta|$, computed from the monthly mean $u$ and $v$ of this data set on the 0.5$^\circ$ grid, for cells where the mean-vector speed is at least 0.5\,m\,s$^{-1}$), "
             r"for each season. Boxes show the 25th--75th percentiles and the median, whiskers 1.5 times the interquartile range; numbers give the share of area in each class "
             r"and $\rho$ the Spearman correlation between $|\Delta\theta|$ and the speed change.", "fig:S22"))

# ---------------------------------------------------------------- S9 polar
P.append(r"\section{Polar regions}\label{sec:S9}")
ps = pd.read_csv(T + "polar_summary.csv"); ps["period"] = ps["period"].replace({"ANN": "Year"})
ps.columns = ["Region", "Season", "Mean", "Mean cell trend", "Faster (%)", "Slower (%)", "1987--96", "1997--06", "2007--16", "2017--26"]
P.append(tex_table(ps, "Polar summary", r"Mean speed, trends and decadal means poleward of 50$^\circ$", "tab:S11",
                   note=(r"Mean and decadal means: area means in m\,s$^{-1}$. Mean cell trend: area-weighted mean of the cell trends, 1987--2026 (" + TS + r"); this differs slightly "
                         r"from the trend of the area-mean series given in the main text. Faster and slower: share of area with an FDR-significant increase or decrease."),
                   fmt={"Mean": "{:.2f}", "Faster (%)": "{:.1f}", "Slower (%)": "{:.1f}", "1987--96": "{:.2f}", "1997--06": "{:.2f}", "2007--16": "{:.2f}", "2017--26": "{:.2f}"},
                   size=r"\scriptsize"))
P.append(fig("esm_polar_mean", "Polar decadal means", r"Decadal mean 10 m wind speed poleward of 50$^\circ$, whole year: \textbf{a}--\textbf{d} Arctic, \textbf{e}--\textbf{h} Antarctic. "
             r"Numbers: area mean poleward of 50$^\circ$.", "fig:S23"))
P.append(fig("esm_polar_chg", "Polar change and trends", r"Change and trends poleward of 50$^\circ$, whole year: change from 1987--1996 to 2017--2026 (\textbf{a}, \textbf{e}); "
             r"Theil--Sen trend of the mean speed (\textbf{b}, \textbf{f}), with dots marking FDR-significant cells; trend of the 99th percentile (\textbf{c}, \textbf{g}); "
             r"trend of the share of hours with speed of at least 17.2\,m\,s$^{-1}$ (\textbf{d}, \textbf{h}).", "fig:S24"))
P.append(fig("esm_polar_trseas", "Polar seasonal trends", r"Seasonal trends of mean speed poleward of 50$^\circ$, 1987--2026. " + fd +
             r" Numbers: area-weighted mean of the cell trends (" + TS + r", Table~\ref{tab:S11}).", "fig:S25"))
P.append(fig("esm_polar_chgseas", "Polar seasonal change", r"Seasonal change in mean speed from 1987--1996 to 2017--2026 poleward of 50$^\circ$. Numbers: change of the area mean.", "fig:S26"))

# ---------------------------------------------------------------- front matter
front = r"""%% Online Resource 1 for the Climate Dynamics submission, in the Springer Nature template (sn-jnl), as the main text.
\documentclass[pdflatex,sn-basic]{sn-jnl}
\usepackage{graphicx,amsmath,amssymb,xcolor,textcomp,manyfoot,booktabs,array}
\geometry{a4paper,text={174mm,240mm},centering}% full journal figure width (174 mm), so figures print at 100%
\raggedbottom
\begin{document}
\title[Online Resource 1: ERA5 10 m wind speed, 1987--2026]{Online Resource 1 for: """ + TITLE + r"""}
\author*[1]{\fnm{Shipu} \sur{Debnath}}\email{shipu@umd.edu}
\affil*[1]{\orgdiv{Department of Geographical Sciences}, \orgname{University of Maryland}, \orgaddress{\city{College Park}, \state{MD}, \postcode{20742}, \country{USA}}. ORCID: 0009-0006-8100-9331}
\abstract{This file is the supplementary material (Online Resource 1) of the article above, submitted to the journal \emph{Climate Dynamics}. It contains 11 supplementary tables (S1--S11) and 26 supplementary figures (S1--S26) in nine sections: S1 data, domains and methods; S2 climatology; S3 decadal changes; S4 trends and their robustness; S5 leading modes of variability; S6 high percentiles and wind classes; S7 comparison with in situ observations; S8 sampling interval and wind direction; and S9 polar regions. All the numbers in the tables are also given as CSV files in Online Resource 2.}
\keywords{Supplementary material, Climate Dynamics, ERA5, 10 m wind speed}
\maketitle
\renewcommand{\thetable}{S\arabic{table}}\renewcommand{\thefigure}{S\arabic{figure}}\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\theHtable}{S\arabic{table}}\renewcommand{\theHfigure}{S\arabic{figure}}\renewcommand{\theHsection}{S\arabic{section}}

\section*{Conventions used in this file}
\textbf{Data.} The figures use the hourly 10\,m wind of ERA5 (ARCO-ERA5 copy, 0.25$^\circ$) from December 1986 to November 2026. Hourly speed is $V=\sqrt{u^2+v^2}$. Monthly statistics are combined into seasonal values (day-weighted means of three months) and annual values (means of the four seasons). DJF includes December of the previous year, and a year runs from December to November. The four decades are 1987--1996, 1997--2006, 2007--2016 and 2017--2026.

\textbf{Statistics.} Trends are Theil--Sen slopes per decade, tested with the two-sided Mann--Kendall test with a lag-1 variance correction. Trend maps use a 0.5$^\circ$ grid of 2\,$\times$\,2 blocks. On maps, dots mark cells that remain significant after Benjamini--Hochberg false discovery rate (FDR) control at $\alpha_\mathrm{FDR}=0.10$ over all cells. Area means use $\cos(\mathrm{latitude})$ weights. Maps use the Equal Earth projection; polar maps use a polar stereographic projection poleward of 50$^\circ$. Domains and regions are defined in Table~\ref{tab:S2}. The full methods are in the main text.

\textbf{Abbreviations.} DJF, MAM, JJA, SON: December--February, March--May, June--August, September--November. EOF: empirical orthogonal function. PC: principal component. FDR: false discovery rate. MK: Mann--Kendall. P99: 99th percentile. NDBC: NOAA National Data Buoy Center. ISD: Integrated Surface Database. GHCNh: Global Historical Climatology Network hourly.

\setcounter{tocdepth}{1}
\begingroup\small
\renewcommand{\contentsname}{Contents}
\tableofcontents
\listoftables
\listoffigures
\endgroup
\clearpage
"""
open(O + "ESM_1.tex", "w").write(front + "\n".join(P) + "\n\\end{document}\n")
print("written")
