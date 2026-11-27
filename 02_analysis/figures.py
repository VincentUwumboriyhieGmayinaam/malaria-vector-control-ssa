"""Manuscript figures for Paper 1 (300 dpi PNG + PDF). Design rules: one accent hue (blue) with grey
context; ordered categories in one hue; no dual axes; hairline solid grids; selective direct labels;
Liberation Sans (Arial-metric)."""
from paths import ROOT, ML, RAW  # noqa: E402
import json
import warnings
warnings.filterwarnings("ignore")
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

BASE = ML
OUT = f"{BASE}/figs"
import os; os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID, AXIS = "#191919", "#5f5f5f", "#e7e7e7", "#bdbdbd"
BLUE, ORANGE, GREY, LGREY = "#1f6fd1", "#d9581a", "#8f8f8f", "#cfcfcf"
BLUES = ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8, "savefig.dpi": 300, "pdf.fonttype": 42,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 8,
})
W1, W2 = 3.46, 7.2   # Lancet single / double column width (inches)
desc = pd.read_pickle(f"{BASE}/results/desc.pkl")
ext = pd.read_pickle(f"{BASE}/results/extra.pkl")


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def panel(ax, letter):
    ax.text(-0.02, 1.06, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="right", color=INK)


# ---------------- Figure 1: map ----------------
def fig_map():
    from shapely.geometry import LineString, Point
    from matplotlib.patches import FancyArrow, Rectangle
    AEA = "+proj=aea +lat_1=20 +lat_2=-23 +lat_0=0 +lon_0=20 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"  # Africa Albers Equal Area Conic
    world = gpd.read_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "geo", "ne_admin0.geojson"))
    africa = world[world["CONTINENT"] == "Africa"].to_crs(AEA)
    sp = pd.read_parquet(f"{ROOT}/final/Spatial_data/cluster_coordinates_and_indicators.parquet")
    sp = sp[(sp["n_rdt_tested"] >= 5) & sp["latitude"].notna() & sp["malaria_rdt_prev"].notna()]
    latest = sp.groupby("country")["survey_year"].transform("max")
    sp = sp[sp["survey_year"] == latest].copy()
    sp["prev"] = sp["malaria_rdt_prev"] * 100
    pts = gpd.GeoDataFrame(sp, geometry=gpd.points_from_xy(sp["longitude"], sp["latitude"]), crs="EPSG:4326").to_crs(AEA)
    alias = {"Congo Democratic Republic": "Democratic Republic of the Congo", "Cote d'Ivoire": "Côte d'Ivoire",
             "Tanzania": "United Republic of Tanzania", "Gambia": "The Gambia"}
    study = set(sp["country"].map(lambda c: alias.get(c, c)))
    in_study = africa["ADMIN"].isin(study) | africa["NAME_LONG"].isin(study) | africa["NAME"].isin(study) | africa["NAME_LONG"].isin(["Gambia", "Tanzania"]) & False
    in_study = in_study | africa["ADMIN"].isin(["Gambia", "Ivory Coast", "United Republic of Tanzania", "Democratic Republic of the Congo"]) & africa["ADMIN"].map(lambda a: any(k in a for k in ["Gambia", "Ivory", "Tanzania", "Democratic Republic"]))
    bounds = [0, 5, 10, 20, 40, 60, 100]
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#fed976", "#feb24c", "#fd8d3c", "#f03b20", "#bd0026", "#800026"])  # ColorBrewer YlOrRd
    norm = BoundaryNorm(bounds, cmap.N)
    fig, ax = plt.subplots(figsize=(W2, 7.0))
    ax.grid(False)
    xmin, xmax, ymin, ymax = -4.35e6, 3.5e6, -3.95e6, 2.75e6
    ax.set_facecolor("#eaf1f8")          # sea
    # graticule
    for lon in range(-20, 61, 10):
        g = gpd.GeoSeries([LineString([(lon, la) for la in np.linspace(-45, 40, 120)])], crs="EPSG:4326").to_crs(AEA)
        g.plot(ax=ax, color="white", lw=0.6, zorder=1)
    for lat in range(-40, 41, 10):
        g = gpd.GeoSeries([LineString([(lo, lat) for lo in np.linspace(-30, 70, 200)])], crs="EPSG:4326").to_crs(AEA)
        g.plot(ax=ax, color="white", lw=0.6, zorder=1)
    africa[~in_study].plot(ax=ax, color="#f4f4f4", edgecolor="#bdbdbd", linewidth=0.4, zorder=2)
    africa[in_study].plot(ax=ax, color="#dedede", edgecolor="white", linewidth=0.6, zorder=2)
    pts = pts.sort_values("prev")
    ax.scatter(pts.geometry.x, pts.geometry.y, c=pts["prev"], cmap=cmap, norm=norm, s=4.2, linewidths=0, alpha=0.95, zorder=3)
    africa[in_study].boundary.plot(ax=ax, color="white", lw=0.5, zorder=4)
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_aspect("equal")
    # graticule labels on the frame
    ax.set_xticks([]); ax.set_yticks([])
    for lon in range(-10, 51, 10):
        x0 = gpd.GeoSeries([Point(lon, la) for la in np.linspace(-45, 40, 800)], crs="EPSG:4326").to_crs(AEA)
        k = np.argmin(np.abs(x0.y.to_numpy() - ymin))
        xv = x0.x.iat[k]
        if xmin < xv < xmax:
            ax.text(xv, ymin - 0.06e6, f"{abs(lon)}°{'E' if lon > 0 else ('W' if lon < 0 else '')}", ha="center", va="top", fontsize=7, color=INK2)
    for lat in range(-30, 31, 10):
        y0 = gpd.GeoSeries([Point(lo, lat) for lo in np.linspace(-40, 70, 800)], crs="EPSG:4326").to_crs(AEA)
        k = np.argmin(np.abs(y0.x.to_numpy() - xmin))
        yv = y0.y.iat[k]
        if ymin < yv < ymax:
            ax.text(xmin - 0.06e6, yv, f"{abs(lat)}°{'N' if lat > 0 else ('S' if lat < 0 else '')}", ha="right", va="center", fontsize=7, color=INK2)
    for sd in ax.spines.values():
        sd.set_visible(True); sd.set_color("#7a7a7a"); sd.set_linewidth(0.8)
    # legend panel (lower left, over the Atlantic)
    lx, ly = xmin + 0.15e6, ymin + 0.18e6
    ax.add_patch(Rectangle((lx, ly), 2.55e6, 1.62e6, facecolor="white", edgecolor="#bdbdbd", lw=0.6, zorder=5))
    ax.text(lx + 0.12e6, ly + 1.47e6, "Malaria RDT positivity, children", fontsize=7.5, fontweight="bold", va="top", color=INK, zorder=6)
    ax.text(lx + 0.12e6, ly + 1.29e6, "6–59 months, by survey cluster (%)", fontsize=7.5, fontweight="bold", va="top", color=INK, zorder=6)
    labs = ["<5", "5–9", "10–19", "20–39", "40–59", "≥60"]
    sw = 0.36e6
    for k2, lab in enumerate(labs):
        x0_ = lx + 0.12e6 + k2 * sw
        ax.add_patch(Rectangle((x0_, ly + 0.78e6), sw - 0.02e6, 0.16e6, facecolor=cmap(k2), edgecolor="none", zorder=6))
        ax.text(x0_ + sw / 2 - 0.01e6, ly + 0.72e6, lab, fontsize=6.3, ha="center", va="top", color=INK2, zorder=6)
    ax.add_patch(Rectangle((lx + 0.12e6, ly + 0.28e6), 0.22e6, 0.14e6, facecolor="#dedede", edgecolor="#bdbdbd", lw=0.4, zorder=6))
    ax.text(lx + 0.42e6, ly + 0.35e6, f"Study country (n={sp['country'].nunique()})", fontsize=6.8, va="center", color=INK, zorder=6)
    ax.add_patch(Rectangle((lx + 0.12e6, ly + 0.06e6), 0.22e6, 0.14e6, facecolor="#f4f4f4", edgecolor="#bdbdbd", lw=0.4, zorder=6))
    ax.text(lx + 0.42e6, ly + 0.13e6, "Not in analysis", fontsize=6.8, va="center", color=INK, zorder=6)
    # scale bar (km) lower right
    sx, sy = xmax - 2.0e6, ymin + 0.32e6
    for k2, c in enumerate(["#333333", "white", "#333333", "white"]):
        ax.add_patch(Rectangle((sx + k2 * 0.25e6, sy), 0.25e6, 0.06e6, facecolor=c, edgecolor="#333333", lw=0.6, zorder=6))
    for k2, v in enumerate([0, 500, 1000]):
        ax.text(sx + k2 * 0.5e6, sy - 0.07e6, f"{v:,}".replace(",", "\u2009"), fontsize=6.5, ha="center", va="top", color=INK, zorder=6)
    ax.text(sx + 1.1e6, sy + 0.03e6, "km", fontsize=6.5, va="center", color=INK, zorder=6)
    # north arrow upper right
    nx, ny = xmax - 0.45e6, ymax - 0.95e6
    ax.add_patch(FancyArrow(nx, ny, 0, 0.5e6, width=0.07e6, head_width=0.22e6, head_length=0.22e6, length_includes_head=True, color="#333333", zorder=6))
    ax.text(nx, ny + 0.58e6, "N", ha="center", va="bottom", fontsize=9, fontweight="bold", color=INK, zorder=6)
    ax.text(xmax - 0.08e6, ymax - 0.08e6, "", zorder=6)
    ax.text(xmin + 0.15e6, ymax - 0.12e6, f"{len(sp):,}".replace(",", "\u2009") + f" clusters, most recent survey per country ({int(sp['survey_year'].min())}–{int(sp['survey_year'].max())})",
            fontsize=7.5, color=INK, va="top", zorder=6, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.text(1.0, -0.045, "Projection: Africa Albers Equal-Area Conic (WGS84). Boundaries: Natural Earth (public domain). Data: DHS/MIS, 2016–2024.",
            transform=ax.transAxes, fontsize=6.3, color=INK2, ha="right", va="top")
    save(fig, "Fig1_map_cluster_prevalence")
    return len(sp), sp["country"].nunique(), sp["survey_year"].min()


# ---------------- Figure 2: country small multiples ----------------
def fig_trends():
    s = ext["surv"].copy()
    s["country"] = s["country"].replace({"Congo Democratic Republic": "DR Congo"})
    last = s.sort_values("year").groupby("country").tail(1).set_index("country")["rdt"].sort_values(ascending=False)
    order = list(last.index)
    nc = 6; nr = int(np.ceil(len(order) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(W2, 1.25 * nr + 0.6), sharex=True, sharey=True)
    for ax, c in zip(axes.flat, order):
        g = s[s["country"] == c].sort_values("year")
        ax.plot(g["year"], g["use"], color=ORANGE, lw=1.3, ls=(0, (3, 1.5)), solid_capstyle="round", zorder=2)
        ax.scatter(g["year"], g["use"], s=10, color=ORANGE, marker="s", zorder=3, linewidths=0.6, edgecolors="white")
        ax.fill_between(g["year"], g["rdt_lo"], g["rdt_hi"], color=BLUE, alpha=0.12, lw=0, zorder=1) if len(g) > 1 else None
        ax.errorbar(g["year"], g["rdt"], yerr=[g["rdt"] - g["rdt_lo"], g["rdt_hi"] - g["rdt"]], fmt="none", ecolor=BLUE, elinewidth=0.6, alpha=0.6, zorder=2)
        ax.plot(g["year"], g["rdt"], color=BLUE, lw=1.6, solid_capstyle="round", zorder=4)
        ax.scatter(g["year"], g["rdt"], s=12, color=BLUE, zorder=5, linewidths=0.8, edgecolors="white")
        ax.set_title(c, fontsize=7.5, pad=2, fontweight="bold")
        ax.set_xlim(2005, 2025); ax.set_ylim(0, 100)
        ax.set_xticks([2008, 2016, 2024]); ax.set_yticks([0, 50, 100])
        ax.tick_params(labelsize=6.5, length=2)
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[len(order):]:
        ax.set_visible(False)
    for k in range(len(order) - nc, len(order)):
        if k >= 0:
            axes.flat[k].tick_params(labelbottom=True)
    fig.supylabel("Weighted percentage (%)", fontsize=8, x=0.005)
    handles = [Line2D([0], [0], color=BLUE, lw=1.6, marker="o", ms=4, mec="white", label="Malaria RDT positivity, children 6–59 months (95% CI)"),
               Line2D([0], [0], color=ORANGE, lw=1.3, ls=(0, (3, 1.5)), marker="s", mfc=ORANGE, ms=4, mec="white", label="Child slept under an ITN last night")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04, 1.035), ncol=2, fontsize=7.5)
    fig.tight_layout(rect=(0.01, 0, 1, 0.985), h_pad=0.6, w_pad=0.4)
    save(fig, "Fig2_country_trends")


# ---------------- Figure 3: gradients ----------------
def fig_gradients():
    dec, age = desc["fig_dec"], desc["fig_age"]
    t4 = desc["t4"]
    wq = t4[t4["variable"] == "Wealth quintile"]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.55), gridspec_kw={"width_ratios": [1.45, 1, 1]})
    ax = axes[0]
    ax.plot(dec["pfpr_mid"], dec["prev"], color=BLUE, lw=1.8, zorder=2)
    ax.scatter(dec["pfpr_mid"], dec["prev"], s=22, color=BLUE, edgecolors="white", linewidths=1, zorder=3)
    ax.plot([0, 80], [0, 80], color=AXIS, lw=0.8, zorder=1)
    ax.text(62, 70, "Line of equality", fontsize=6.5, color=INK2, rotation=33)
    ax.set_xlim(0, 80); ax.set_ylim(0, 80)
    ax.set_xlabel("Baseline transmission: cluster PfPR$_{2-10}$ in 2000 (%)\n(median of each decile)")
    ax.set_ylabel("RDT positivity (%)")
    ax.set_title("Transmission intensity")
    for i in (0, 9):
        r = dec.iloc[i]
        ax.annotate(f"{r['prev']:.1f}%", (r["pfpr_mid"], r["prev"]), xytext=(4, 7) if i == 0 else (-30, 8), textcoords="offset points", fontsize=7, color=INK)
    panel(ax, "A")
    for ax, df, xl, title, letter in [(axes[1], age.assign(lbl=age["level"].str.replace("-", "–")), "Age (months)", "Child age", "B"),
                                      (axes[2], wq.assign(lbl=["Poorest", "Poorer", "Middle", "Richer", "Richest"], lo=np.nan, hi=np.nan), "Household wealth quintile", "Household wealth", "C")]:
        x = np.arange(len(df)); yv = df["prev"].to_numpy()
        ax.bar(x, yv, width=0.55, color=BLUE, zorder=2)
        if letter == "B":
            ax.errorbar(x, yv, yerr=[yv - df["lo"], df["hi"] - yv], fmt="none", ecolor=INK2, elinewidth=0.7, capsize=0, zorder=3)
        for xi, v in zip(x, yv):
            ax.text(xi, v + 1.2, f"{v:.1f}", ha="center", fontsize=6.8, color=INK)
        ax.set_xticks(x); ax.set_xticklabels(df["lbl"], fontsize=7, rotation=0 if letter == "B" else 30, ha="center" if letter == "B" else "right")
        ax.set_ylim(0, 40); ax.set_xlabel(xl); ax.set_title(title); ax.grid(axis="x", visible=False)
        panel(ax, letter)
    axes[1].set_ylabel("RDT positivity (%)")
    fig.tight_layout(w_pad=1.6)
    save(fig, "Fig3_gradients")


# ---------------- Figure 4: coverage over time ----------------
def fig_coverage():
    t3 = desc["t3"]; per = t3[t3["group"] == "Period"].copy()
    prev = desc["fig_period"]
    x = np.arange(len(per)); labels = ["2006–10", "2011–15", "2016–19", "2020–24"]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.7), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    series = [("Household owns ≥1 ITN", BLUES[5], "Household owns ≥1 ITN"), ("Household ITN access (mean %)", BLUES[3], "Population ITN access"),
              ("Child slept under ITN", BLUE, "Child slept under ITN"), ("Dwelling sprayed (IRS), last 12 m", GREY, "IRS, last 12 months")]
    shades = [BLUE, BLUE, ORANGE, GREY]
    lss = ["-", (0, (4, 2)), "-", "-"]
    mks = ["o", "o", "s", "^"]
    ends = {}
    for (col, _, lab), c, ls_, mk in zip(series, shades, lss, mks):
        y = per[col].to_numpy()
        ax.plot(x, y, color=c, lw=1.8, ls=ls_, zorder=2); ax.scatter(x, y, s=22, color=c, marker=mk, edgecolors="white", linewidths=1, zorder=3)
        ends[lab] = (y[-1], c)
    a, u = ends["Population ITN access"][0], ends["Child slept under ITN"][0]
    offs = {"Household owns ≥1 ITN": 0, "Population ITN access": -4 if a < u else 4, "Child slept under ITN": 4 if a < u else -4, "IRS, last 12 months": 0}
    for lab, (yv, c) in ends.items():
        ax.annotate(f"{lab} ({yv:.0f}%)", (3, yv), xytext=(3.18, yv + offs[lab]), fontsize=7, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6, shrinkA=0, shrinkB=3) if offs[lab] else None)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_xlim(-0.2, 3.0 + 1.9); ax.set_ylim(0, 100)
    ax.spines["bottom"].set_bounds(0, 3)
    ax.set_ylabel("Weighted coverage (%)"); ax.set_xlabel("Survey period"); ax.set_title("Coverage of vector control")
    ax.grid(axis="x", visible=False); panel(ax, "A")
    ax = axes[1]
    y = prev["prev"].to_numpy()
    ax.bar(x, y, width=0.55, color=BLUE, zorder=2)
    ax.errorbar(x, y, yerr=[y - prev["lo"], prev["hi"] - y], fmt="none", ecolor=INK2, elinewidth=0.7, zorder=3)
    for xi, v in zip(x, y):
        ax.text(xi, v + 2.2, f"{v:.1f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7); ax.set_ylim(0, 50); ax.set_ylabel("RDT positivity (%)")
    ax.set_xlabel("Survey period"); ax.set_title("Malaria RDT positivity"); ax.grid(axis="x", visible=False); panel(ax, "B")
    fig.tight_layout(w_pad=2)
    save(fig, "Fig4_coverage_period")


# ---------------- Figure 5: ITN within transmission strata ----------------
def fig_stratified():
    itx = desc["itx"].copy(); rng = desc["tert_rng"]
    d0 = desc["t4"]
    over = d0[d0["variable"] == "Child slept under ITN"].set_index("level")["prev"]
    rows = [("All children (crude)", over["No"], over["Yes"], None)]
    for t in ["Low", "Medium", "High"]:
        g = itx[itx["tertile"] == t].set_index("itn")
        lo, hi = rng.loc[t]
        rows.append((f"{t} transmission\n(PfPR 2000 {lo:.0f}–{hi:.0f}%)", g.loc["No ITN"], g.loc["Slept under ITN"], t))
    fig, ax = plt.subplots(figsize=(W2 * 0.78, 2.6))
    ys = np.arange(len(rows))[::-1]
    for yv, (lab, a, b, t) in zip(ys, rows):
        av = a if np.isscalar(a) else a["prev"]; bv = b if np.isscalar(b) else b["prev"]
        ax.plot([av, bv], [yv, yv], color=LGREY, lw=2.2, zorder=1, solid_capstyle="round")
        if not np.isscalar(a):
            ax.errorbar(a["prev"], yv, xerr=[[a["prev"] - a["lo"]], [a["hi"] - a["prev"]]], fmt="none", ecolor=GREY, elinewidth=0.8, zorder=2)
            ax.errorbar(b["prev"], yv, xerr=[[b["prev"] - b["lo"]], [b["hi"] - b["prev"]]], fmt="none", ecolor=BLUE, elinewidth=0.8, zorder=2)
        ax.scatter(av, yv, s=42, color=GREY, edgecolors="white", linewidths=1.2, zorder=3)
        ax.scatter(bv, yv, s=42, color=BLUE, edgecolors="white", linewidths=1.2, zorder=4)
        diff = bv - av
        ax.text(max(av, bv) + 2.2, yv, f"{diff:+.1f} pp".replace("-", "\u2212"), va="center", fontsize=7.2, color=INK)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax.set_xlim(0, 55); ax.set_xlabel("Malaria RDT positivity, children 6–59 months (%)")
    ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="none", mfc=GREY, mec="white", ms=7, label="Did not sleep under an ITN"),
                       Line2D([0], [0], marker="o", ls="none", mfc=BLUE, mec="white", ms=7, label="Slept under an ITN")],
              loc="lower left", fontsize=7.2, bbox_to_anchor=(0.0, 1.0), ncol=2)
    save(fig, "Fig5_itn_by_transmission")


# ---------------- Figure 6: model performance ----------------
def fig_shap():
    import lightgbm as lgb, shap
    meta = json.load(open(f"{BASE}/models/lgbm_full_main.json")); feats = meta["features"]
    booster = lgb.Booster(model_file=f"{BASE}/models/lgbm_full_main.txt")
    d = pd.read_parquet(f"{BASE}/analysis_children_6_59m.parquet").sample(20000, random_state=2026)
    X = d[feats].copy()
    full = pd.read_parquet(f"{BASE}/analysis_children_6_59m.parquet", columns=["country", "survey_type"])
    for c in ("country", "survey_type"):
        X[c] = pd.Categorical(X[c], categories=sorted(full[c].dropna().unique()))
    sv = shap.TreeExplainer(booster).shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.read_csv(f"{BASE}/results/shap_importance.csv").set_index("feature")
    dom = {"Transmission and climate": ["pfpr_2_10_2000", "pfpr_2_10_lag5", "pf_incidence_2000", "rainfall_mm", "rainfall_mm_lag5", "temp_mean_c", "temp_diurnal_range_c", "lst_c", "evi", "aridity_index", "wet_days", "irrigation"],
           "Place (country, altitude, urbanicity)": ["country", "altitude_m", "urban", "nightlights", "pop_density", "human_footprint", "travel_time_city_min"],
           "Household socioeconomic": ["wealth_quintile", "improved_water", "improved_toilet", "electricity", "clean_fuel", "improved_floor", "improved_wall", "improved_roof", "hh_members", "hh_children_u5", "hh_head_male", "hh_head_age"],
           "Child": ["child_age_months", "child_sex_male"], "Maternal": ["mother_age", "mother_education", "mother_parity"],
           "Vector control (ITN, IRS)": ["slept_under_itn", "hh_has_itn", "hh_itn_access", "hh_irs_12m"],
           "Survey timing and type": ["survey_year", "interview_month", "survey_type"]}
    ma = np.abs(sv).mean(0); fidx = {f: i for i, f in enumerate(feats)}
    dshare = pd.Series({k: sum(ma[fidx[f]] for f in v if f in fidx) for k, v in dom.items()}).sort_values()
    dshare = 100 * dshare / dshare.sum()
    top = imp.sort_values("mean_abs_shap", ascending=False).head(15)
    fig = plt.figure(figsize=(W2, 4.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.5, 0.028, 0.95, 0.62], wspace=0.07)
    ax = fig.add_subplot(gs[0])
    rng = np.random.default_rng(1)
    for k, (f, r) in enumerate(top[::-1].iterrows()):
        j = fidx[f]; vals = sv[:, j]
        xv = X[f].cat.codes.to_numpy(float) if hasattr(X[f], "cat") else X[f].to_numpy(float)
        ok = ~np.isnan(xv)
        q = np.full(len(xv), np.nan)
        if ok.sum() > 0:
            lo, hi = np.nanpercentile(xv, 5), np.nanpercentile(xv, 95)
            q[ok] = np.clip((xv[ok] - lo) / (hi - lo + 1e-12), 0, 1)
        sel = rng.choice(len(vals), 2500, replace=False)
        jit = rng.normal(0, 0.12, len(sel))
        colr = np.where(np.isnan(q[sel]), 0.5, q[sel])
        catf = f in ("country", "survey_type")
        ax.scatter(vals[sel], k + jit, c=LGREY if catf else colr, cmap=LinearSegmentedColormap.from_list("shap", ["#008bfb", "#ff0052"]),
                   vmin=0, vmax=1, s=2.2, linewidths=0, alpha=0.75, rasterized=True)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=0)
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top["label"][::-1].str.replace("PfPR 2-10", "PfPR$_{2-10}$"), fontsize=7)
    ax.set_xlabel("SHAP value (contribution to log-odds of RDT positivity)"); ax.grid(axis="y", visible=False)
    ax.set_title("Top 15 predictors"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    cax = fig.add_subplot(gs[1])
    sm_ = plt.cm.ScalarMappable(cmap=LinearSegmentedColormap.from_list("shap", ["#008bfb", "#ff0052"])); sm_.set_array([])
    cb = fig.colorbar(sm_, cax=cax, orientation="vertical", ticks=[0, 1]); cb.ax.set_yticklabels(["Low", "High"]); cb.outline.set_visible(False)
    cax.tick_params(labelsize=6.5, length=0); cax.set_ylabel("Predictor value (grey = categorical)", fontsize=6.5, labelpad=3); cax.yaxis.set_label_position("left")
    panel(ax, "A")
    ax2 = fig.add_subplot(gs[3])
    colors = [BLUE if "Vector" in k else GREY for k in dshare.index]
    ax2.barh(range(len(dshare)), dshare.values, color=colors, height=0.55, zorder=2)
    for i, v in enumerate(dshare.values):
        ax2.text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=7, color=INK)
    ax2.set_yticks(range(len(dshare))); ax2.set_yticklabels(dshare.index, fontsize=7)
    ax2.set_xlim(0, dshare.max() * 1.25); ax2.set_xlabel("Share of total mean |SHAP| (%)")
    ax2.set_title("Contribution by domain"); ax2.grid(axis="y", visible=False); ax2.tick_params(axis="y", length=0); ax2.spines["left"].set_visible(False)
    panel(ax2, "B")
    save(fig, "Fig8_shap")
    return dshare


# ---------------- Figure 8: forest plot of doubly robust estimates ----------------
def fig_forest():
    r = pd.read_csv(f"{BASE}/results/causal_aipw_effects.csv")
    keep = [("overall", "all", "Overall"), ("pfpr2000_tertile", "low", "Low"), ("pfpr2000_tertile", "medium", "Medium"), ("pfpr2000_tertile", "high", "High"),
            ("age_group", "6-23 m", "6–23 months"), ("age_group", "24-59 m", "24–59 months"), ("residence", "rural", "Rural"), ("residence", "urban", "Urban"),
            ("wealth_quintile", "1.0", "Poorest"), ("wealth_quintile", "3.0", "Middle"), ("wealth_quintile", "5.0", "Richest"),
            ("period", "2006-10", "2006–10"), ("period", "2011-15", "2011–15"), ("period", "2016-19", "2016–19"), ("period", "2020-24", "2020–24")]
    heads = {"pfpr2000_tertile": "Baseline transmission", "age_group": "Child age", "residence": "Residence", "wealth_quintile": "Wealth quintile", "period": "Survey period"}
    treats = [("Child slept under ITN", "ITN use"), ("Household owns >=1 ITN", "Household ITN ownership"), ("Dwelling sprayed (IRS) in last 12 m", "IRS (IRS-deployed regions)")]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 5.0), sharey=True)
    ylab, ypos, y = [], [], 0
    rowsY = {}
    prev = None
    for sg, lv, lab in keep:
        if sg != prev and sg != "overall":
            y -= 0.6; ylab.append((y, heads[sg], True)); y -= 1
        rowsY[(sg, lv)] = y; ylab.append((y, lab, sg == "overall")); y -= 1; prev = sg
    for ax, (t, tl) in zip(axes, treats):
        s = r[r["treatment"] == t]
        for (sg, lv), yy in rowsY.items():
            q = s[(s["subgroup"] == sg) & (s["level"].astype(str) == lv)]
            if q.empty: continue
            q = q.iloc[0]
            c = BLUE if sg == "overall" else INK2
            lo, hi = max(q["rr_lo"], 0.35), min(q["rr_hi"], 1.65)
            ax.plot([lo, hi], [yy, yy], color=c, lw=1.1, solid_capstyle="round")
            if q["rr_hi"] > 1.65: ax.annotate("", xy=(1.68, yy), xytext=(1.6, yy), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.8, mutation_scale=6))
            if q["rr_lo"] < 0.35: ax.annotate("", xy=(0.32, yy), xytext=(0.4, yy), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.8, mutation_scale=6))
            ax.scatter(q["rr"], yy, marker="D" if sg == "overall" else "s", s=26 if sg == "overall" else 14, color=c, zorder=3, edgecolors="white", linewidths=0.6)
        ax.axvline(1, color=AXIS, lw=0.9, zorder=0)
        ax.set_xscale("log"); ax.set_xlim(0.32, 1.7)
        ax.set_xticks([0.5, 0.75, 1, 1.5]); ax.set_xticklabels(["0.5", "0.75", "1", "1.5"])
        ax.minorticks_off(); ax.grid(axis="y", visible=False)
        ax.set_title(tl, fontsize=8.5); ax.set_xlabel("Adjusted risk ratio (95% CI)", fontsize=7.5)
    axes[0].set_yticks([p for p, _, _ in ylab]); axes[0].set_yticklabels([l for _, l, _ in ylab], fontsize=7)
    for tick, (_, _, bold) in zip(axes[0].get_yticklabels(), ylab):
        if bold: tick.set_fontweight("bold")
    for ax in axes: ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    fig.text(0.99, 0.005, "← Lower RDT positivity      Higher →", ha="right", fontsize=6.8, color=INK2)
    key = [Line2D([0], [0], marker="D", ls="none", mfc=BLUE, mec="white", ms=6, label="Overall estimate"),
           Line2D([0], [0], marker="s", ls="none", mfc=INK2, mec="white", ms=5, label="Subgroup estimate"),
           Line2D([0], [0], color=INK2, lw=1.1, label="95% CI"),
           Line2D([0], [0], color=AXIS, lw=0.9, label="No association (RR = 1)")]
    fig.legend(handles=key, loc="upper center", ncol=4, fontsize=7, bbox_to_anchor=(0.55, 1.04), frameon=False)
    fig.tight_layout(w_pad=1.2, rect=(0, 0.015, 1, 0.98))
    save(fig, "Fig9_forest_adjusted")


def fig_confusion():
    """Figure 7: 2x2 confusion-matrix heatmaps (held-out 2018–24 test set) for all eight models + metric heatmap."""
    import pickle
    from matplotlib.colors import Normalize
    SD = f"{BASE}/results/suite_final"
    obj = pickle.load(open(f"{SD}/confusion_suite.pkl", "rb")); cm, LAB = obj["cm"], obj["label"]
    mt = pd.read_csv(f"{SD}/metrics_suite.csv").query("design=='temporal'").sort_values("auc", ascending=False)
    order = mt["model"].tolist()
    ramp = LinearSegmentedColormap.from_list("bl", ["#f4f8fd", "#b6d5f8", "#519ced", "#1f6fd1", "#0e3d7e"])
    norm = Normalize(0, 100)
    fig = plt.figure(figsize=(W2, 8.4))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.86, 0.92], hspace=0.3)
    fig.subplots_adjust(top=0.93, bottom=0.04)
    top = outer[0].subgridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.06], hspace=0.62, wspace=0.18)
    short = {"logistic": "Logistic (L2)", "elasticnet": "Elastic net", "rf": "Random forest", "xgboost": "XGBoost", "lightgbm": "LightGBM",
             "catboost": "CatBoost", "mlp": "Neural network", "stack": "Super learner"}
    for i, m in enumerate(order):
        ax = fig.add_subplot(top[i // 4, i % 4]); v = cm[("temporal", m)]
        W, N = v["W"], v["N"]
        M = np.array([[W["tn"], W["fp"]], [W["fn"], W["tp"]]]); Nn = np.array([[N["tn"], N["fp"]], [N["fn"], N["tp"]]])
        R = 100 * M / M.sum(axis=1, keepdims=True)
        ax.imshow(R, cmap=ramp, norm=norm, aspect="equal")
        for r_ in range(2):
            for c_ in range(2):
                col = "white" if R[r_, c_] > 55 else INK
                ax.text(c_, r_ - 0.1, f"{R[r_, c_]:.1f}%", ha="center", va="center", fontsize=7.6, fontweight="bold", color=col)
                ax.text(c_, r_ + 0.24, f"n={Nn[r_, c_]:,}".replace(",", "\u2009"), ha="center", va="center", fontsize=5.0, color=col)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Neg", "Pos"], fontsize=6.2)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["RDT\u2212", "RDT+"] if i % 4 == 0 else ["", ""], fontsize=6.2)
        if i // 4 == 1: ax.set_xlabel("Predicted", fontsize=6.4, labelpad=1)
        if i % 4 == 0: ax.set_ylabel("Observed", fontsize=6.4, labelpad=1)
        ax.tick_params(length=0, pad=1); ax.grid(False)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.axhline(0.5, color="white", lw=1.6); ax.axvline(0.5, color="white", lw=1.6)
        ax.set_title(f"{short[m]}\nAUC {v['auc']:.3f} \u00b7 cut-off {v['threshold']:.2f}".replace(".", "\u00b7"), fontsize=6.6, pad=3,
                     fontweight="bold" if i == 0 else "normal", color=INK)
    cax = fig.add_subplot(top[:, 4])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=ramp), cax=cax, ticks=[0, 25, 50, 75, 100]); cb.outline.set_visible(False)
    cax.tick_params(labelsize=6, length=0); cax.set_ylabel("Percentage of observed class (%)", fontsize=6.2, labelpad=3)
    a0 = fig.axes[0]
    a0.text(-0.42, 1.5, "A", transform=a0.transAxes, fontsize=11, fontweight="bold", color=INK, va="bottom")
    a0.text(0.0, 1.5, "Confusion matrices, held-out test set (surveys 2018\u201324), models ordered by AUC", transform=a0.transAxes, fontsize=7.6, fontweight="bold", va="bottom", color=INK)
    # ---- B: metric heatmap ----
    ax = fig.add_subplot(outer[1])
    mets = [("auc", "AUC", 1), ("pr_auc", "PR-AUC", 1), ("brier", "Brier\u2020", -1), ("cal_slope", "Calib.\nslope\u2021", 0),
            ("sensitivity", "Sensi-\ntivity", 1), ("specificity", "Speci-\nficity", 1), ("ppv", "PPV", 1), ("npv", "NPV", 1), ("f1", "F1", 1)]
    V = mt[[m for m, _, _ in mets]].to_numpy(float); Sc = np.zeros_like(V)
    for j, (_, _, dirn) in enumerate(mets):
        col = V[:, j] if dirn != 0 else -np.abs(V[:, j] - 1)
        col = -col if dirn == -1 else col
        rng_ = col.max() - col.min(); Sc[:, j] = (col - col.min()) / rng_ if rng_ > 0 else 1
    rk = LinearSegmentedColormap.from_list("rk", ["#eef4fc", "#84b9f3", "#1f6fd1"])
    ax.imshow(0.06 + 0.94 * Sc, cmap=rk, vmin=0, vmax=1, aspect="auto")
    for r_ in range(V.shape[0]):
        for c_ in range(V.shape[1]):
            txt = f"{V[r_, c_]:.3f}"
            if mets[c_][0] == "auc":
                txt = f"{V[r_, c_]:.3f}\n({mt['auc_lo'].iat[r_]:.3f}\u2013{mt['auc_hi'].iat[r_]:.3f})"
            ax.text(c_, r_, txt.replace(".", "\u00b7"), ha="center", va="center", fontsize=6.4 if mets[c_][0] != "auc" else 5.8,
                    color="white" if Sc[r_, c_] > 0.7 else INK, fontweight="bold" if Sc[r_, c_] == 1 else "normal")
    ax.set_xticks(range(len(mets))); ax.set_xticklabels([l for _, l, _ in mets], fontsize=6.4); ax.xaxis.tick_top()
    ax.set_yticks(range(len(order))); ax.set_yticklabels([LAB[m] for m in order], fontsize=6.6)
    ax.tick_params(length=0); ax.grid(False)
    for sp in ax.spines.values(): sp.set_visible(False)
    for x in np.arange(-0.5, len(mets), 1): ax.axvline(x, color="white", lw=2)
    for yv in np.arange(-0.5, len(order), 1): ax.axhline(yv, color="white", lw=2)
    ax.set_title("Performance metrics, held-out test set (AUC with cluster-bootstrap 95% CI)", fontsize=7.6, pad=26, loc="left")
    ax.text(-0.02, 1.2, "B", transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="right", color=INK)
    ax.text(0.0, -0.04, "Shading ranks models within each metric (darkest = best). \u2020Lower is better. \u2021Closer to 1 is better.",
            transform=ax.transAxes, fontsize=6, color=INK2, va="top")
    save(fig, "Fig7_confusion_heatmap")


def fig_models():
    """Figure 6: ROC and calibration on the held-out 2018–24 test set, all eight models (best highlighted)."""
    from sklearn.metrics import roc_curve
    SD = f"{BASE}/results/suite_final"
    mt = pd.read_csv(f"{SD}/metrics_suite.csv").query("design=='temporal'").sort_values("auc", ascending=False)
    pr = pd.read_parquet(f"{SD}/test_predictions.parquet")
    y, w = pr["y"].to_numpy(), pr["w"].to_numpy()
    best = mt["model"].iat[0]
    import pickle
    LAB = pickle.load(open(f"{SD}/confusion_suite.pkl", "rb"))["label"]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 3.4))
    def sty(m):
        if m == best: return dict(color=BLUE, lw=1.9, zorder=4)
        if m == "logistic": return dict(color=ORANGE, lw=1.5, ls=(0, (4, 2)), zorder=3)
        return dict(color=LGREY, lw=0.9, zorder=2)
    ax = axes[0]
    for m in mt["model"][::-1]:
        f_, t_, _ = roc_curve(y, pr[m], sample_weight=w); k = np.linspace(0, len(f_) - 1, 400).astype(int)
        ax.plot(f_[k], t_[k], **sty(m))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=0.8, zorder=1)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel("1 \u2212 specificity"); ax.set_ylabel("Sensitivity"); ax.set_title("Discrimination (ROC)"); panel(ax, "A")
    ax = axes[1]
    for m in mt["model"][::-1]:
        q = pd.qcut(pr[m], 10, labels=False, duplicates="drop")
        cal = pd.DataFrame(dict(p=pr[m], y=y, w=w, q=q)).groupby("q").apply(lambda g: pd.Series(dict(p=np.average(g.p, weights=g.w) * 100, o=np.average(g.y, weights=g.w) * 100)))
        st = sty(m); ax.plot(cal.p, cal.o, **st)
        if m in (best, "logistic"): ax.scatter(cal.p, cal.o, s=12, color=st["color"], edgecolors="white", linewidths=0.6, zorder=st["zorder"] + 1)
    ax.plot([0, 80], [0, 80], color=AXIS, lw=0.8, zorder=1)
    ax.set_xlim(0, 80); ax.set_ylim(0, 80); ax.set_aspect("equal")
    ax.set_xlabel("Mean predicted probability (%), by decile"); ax.set_ylabel("Observed RDT positivity (%)"); ax.set_title("Calibration"); panel(ax, "B")
    r = mt.set_index("model")
    h = [Line2D([0], [0], color=BLUE, lw=1.9, label=f"{LAB[best]} (AUC {r.loc[best, 'auc']:.3f})".replace(".", "\u00b7")),
         Line2D([0], [0], color=ORANGE, lw=1.5, ls=(0, (4, 2)), label=f"{LAB['logistic']} (AUC {r.loc['logistic', 'auc']:.3f})".replace(".", "\u00b7")),
         Line2D([0], [0], color=LGREY, lw=1.2, label="Other models (see figure 7)")]
    axes[1].legend(handles=h, loc="lower right", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#d9d9d9", framealpha=1, borderpad=0.6)
    fig.tight_layout(w_pad=2.5)
    save(fig, "Fig6_model_performance")


def fig_overfit():
    """Supplementary figure S1: overfitting diagnostics."""
    OD = f"{BASE}/results/overfit"
    gap = pd.read_csv(f"{OD}/gap.csv"); lc = pd.read_csv(f"{OD}/learning_curve.csv"); bc = pd.read_csv(f"{OD}/boost_curve.csv")
    short = {"logistic": "Logistic (L2)", "elasticnet": "Elastic net", "rf": "Random forest", "xgboost": "XGBoost", "lightgbm": "LightGBM",
             "catboost": "CatBoost", "mlp": "Neural network"}
    fig = plt.figure(figsize=(W2, 6.2)); gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.55, wspace=0.35)
    ax = fig.add_subplot(gs[0, :])
    g = gap.assign(gapv=gap.train_auc - gap.val_auc)
    mods = g.query("version=='tuned'").sort_values("val_auc")["model"].tolist()
    for i, m in enumerate(mods):
        for j, ver in enumerate(["default", "tuned"]):
            r = g[(g.model == m) & (g.version == ver)].iloc[0]; yv = i + (0.17 if ver == "tuned" else -0.17)
            c = BLUE if ver == "tuned" else GREY
            ax.plot([r.val_auc, r.train_auc], [yv, yv], color=c, lw=1.4, alpha=0.6, zorder=2)
            ax.scatter([r.val_auc], [yv], s=26, marker="o", color=c, edgecolors="white", linewidths=0.7, zorder=3)
            ax.scatter([r.train_auc], [yv], s=26, marker="o", facecolors="white", edgecolors=c, linewidths=1.2, zorder=3)
            ax.text(max(r.train_auc, r.val_auc) + 0.004, yv, f"gap {r.gapv:+.3f}".replace(".", "\u00b7").replace("+", "+"), va="center", fontsize=5.8, color=c)
    ax.set_yticks(range(len(mods))); ax.set_yticklabels([short[m] for m in mods], fontsize=6.8)
    ax.set_xlabel("Weighted AUC"); ax.grid(axis="y", visible=False)
    ax.set_title("Training vs validation AUC (cluster-grouped fold 1)"); panel(ax, "A")
    h = [Line2D([0], [0], marker="o", ls="none", mfc=GREY, mec="white", ms=5, label="Default: validation"),
         Line2D([0], [0], marker="o", ls="none", mfc="white", mec=GREY, ms=5, label="Default: training"),
         Line2D([0], [0], marker="o", ls="none", mfc=BLUE, mec="white", ms=5, label="Tuned: validation"),
         Line2D([0], [0], marker="o", ls="none", mfc="white", mec=BLUE, ms=5, label="Tuned: training")]
    ax.legend(handles=h, loc="lower right", ncol=2, fontsize=6, frameon=True, facecolor="white", edgecolor="#d9d9d9")
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(lc.n_train / 1000, lc.train_auc, color=BLUE, lw=1.6, ls=(0, (4, 2)), marker="o", ms=3.5, mfc="white")
    ax.plot(lc.n_train / 1000, lc.val_auc, color=BLUE, lw=1.8, marker="o", ms=3.5)
    ax.text(lc.n_train.iat[-1] / 1000, lc.train_auc.iat[-1] + 0.004, "Training", fontsize=6.2, color=BLUE, ha="right", va="bottom")
    ax.text(lc.n_train.iat[-1] / 1000, lc.val_auc.iat[-1] - 0.004, "Validation", fontsize=6.2, color=BLUE, ha="right", va="top")
    ax.set_xlabel("Training children (thousands)"); ax.set_ylabel("Weighted AUC")
    ax.set_title(f"Learning curve ({short[lc.model.iat[0]]}, tuned)"); panel(ax, "B")
    ax = fig.add_subplot(gs[1, 1])
    for m, c, ls_ in [("lightgbm", BLUE, "-"), ("xgboost", ORANGE, "-")]:
        b = bc[bc.model == m]
        ax.plot(b.iteration, b.train, color=c, lw=1.2, ls=(0, (3, 1.5)))
        ax.plot(b.iteration, b.valid, color=c, lw=1.6)
        ax.axvline(b.chosen.iat[0], color=c, lw=0.8, ls=":")
    hh = [Line2D([0], [0], color=BLUE, lw=1.6, label="LightGBM"), Line2D([0], [0], color=ORANGE, lw=1.6, label="XGBoost"),
          Line2D([0], [0], color=INK2, lw=1.2, ls=(0, (3, 1.5)), label="Training"), Line2D([0], [0], color=INK2, lw=1.6, label="Validation"),
          Line2D([0], [0], color=INK2, lw=0.8, ls=":", label="Trees used")]
    ax.legend(handles=hh, loc="upper right", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#d9d9d9", ncol=1)
    ax.set_xlabel("Number of trees"); ax.set_ylabel("Weighted log-loss"); ax.set_title("Boosting curves (tuned)"); panel(ax, "C")
    save(fig, "FigS1_overfitting")


def fig_dca():
    """Figure S2: decision curves and recalibration (held-out 2018–24 test set)."""
    dca = pd.read_csv(f"{BASE}/results/dca.csv"); dec = pd.read_csv(f"{BASE}/results/recal_deciles.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W2, 3.5))
    ax = axes[0]
    sty = {"stack": dict(color=BLUE, lw=1.9, label="Super learner"), "logistic": dict(color=ORANGE, lw=1.5, ls=(0, (4, 2)), label="Logistic regression (L2)"),
           "treat_all": dict(color=INK2, lw=1.0, ls=(0, (1, 1.5)), label="Test all children"), "treat_none": dict(color=INK, lw=0.9, label="Test none")}
    for m in ["catboost", "xgboost", "lightgbm", "rf", "mlp", "elasticnet"]:
        b = dca[dca.model == m]; ax.plot(b.t * 100, b.nb, color=LGREY, lw=0.8, zorder=1)
    for m, st in sty.items():
        b = dca[dca.model == m]; ax.plot(b.t * 100, b.nb, zorder=3, **st)
    ax.plot([], [], color=LGREY, lw=1.2, label="Other models")
    ax.set_ylim(-0.02, 0.2); ax.set_xlim(5, 60)
    ax.set_xlabel("Risk threshold for a positive classification (%)"); ax.set_ylabel("Net benefit")
    ax.set_title("Decision curves"); panel(ax, "A")
    ax.legend(loc="upper right", fontsize=6, frameon=True, facecolor="white", edgecolor="#d9d9d9")
    ax = axes[1]
    for m, c in [("stack", BLUE), ("logistic", ORANGE)]:
        for ver, ls_, mk in [("original", (0, (3, 1.5)), "o"), ("updated", "-", "s")]:
            b = dec[(dec.model == m) & (dec.version == ver)]
            ax.plot(b.pm * 100, b.om * 100, color=c, lw=1.4, ls=ls_, marker=mk, ms=3.2, mfc="white" if ver == "original" else c, mec=c, zorder=3)
    ax.plot([0, 70], [0, 70], color=AXIS, lw=0.8, zorder=1)
    ax.set_xlim(0, 70); ax.set_ylim(0, 70); ax.set_aspect("equal")
    ax.set_xlabel("Mean predicted probability (%), by decile"); ax.set_ylabel("Observed RDT positivity (%)")
    ax.set_title("Calibration before and after updating"); panel(ax, "B")
    h = [Line2D([0], [0], color=BLUE, lw=1.6, label="Super learner"), Line2D([0], [0], color=ORANGE, lw=1.6, label="Logistic regression (L2)"),
         Line2D([0], [0], color=INK2, lw=1.3, ls=(0, (3, 1.5)), marker="o", mfc="white", ms=3.5, label="As trained (2006\u201317)"),
         Line2D([0], [0], color=INK2, lw=1.3, marker="s", ms=3.5, label="Updated (intercept and slope)")]
    ax.legend(handles=h, loc="lower right", fontsize=6, frameon=True, facecolor="white", edgecolor="#d9d9d9")
    fig.tight_layout(w_pad=2.5)
    save(fig, "FigS2_decision_recalibration")


def fig_sens():
    """Figure S3: robustness of intervention estimates across sensitivity analyses."""
    T = pd.read_csv(f"{BASE}/results/sens_table.csv")
    blocks = [("Child slept under an ITN", "itn_use"), ("Household owns an ITN", "itn_own"), ("Dwelling sprayed (IRS), last 12 months", "irs")]
    order = T.sort_values("order").drop_duplicates("order")[["order", "analysis"]].reset_index(drop=True)
    ypos = {o: len(order) - 1 - i for i, o in enumerate(order["order"])}
    fig, axes = plt.subplots(1, 3, figsize=(W2, 3.8), sharey=True)
    for ax, (title, key) in zip(axes, blocks):
        b = T[T.exposure == key].reset_index(drop=True)
        ys = [ypos[o] for o in b["order"]]
        for yv, (_, r) in zip(ys, b.iterrows()):
            c = BLUE if r.kind == "main" else (GREY if r.kind == "negctl" else INK2)
            ax.plot([r.rr_lo, r.rr_hi], [yv, yv], color=c, lw=1.3, solid_capstyle="round")
            ax.scatter([r.rr], [yv], s=24 if r.kind == "main" else 16, color=c, marker="D" if r.kind == "main" else ("s" if r.kind == "negctl" else "o"), zorder=3, edgecolors="white", linewidths=0.5)
        ax.axvline(1, color=AXIS, lw=0.9, zorder=0)
        main = b[b.kind == "main"]
        if len(main): ax.axvspan(main.rr_lo.iat[0], main.rr_hi.iat[0], color=BLUE, alpha=0.08, lw=0, zorder=0)
        ax.set_xscale("log"); ax.set_title(title, fontsize=7.4)
        ticks = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
        lo, hi = max(0.6, b.rr_lo.min() * 0.95), min(1.4, b.rr_hi.max() * 1.05)
        ax.set_xlim(lo, hi); ax.set_xticks([t for t in ticks if lo <= t <= hi]); ax.set_xticklabels([f"{t:.1f}".replace(".", "\u00b7") for t in ticks if lo <= t <= hi])
        ax.xaxis.set_minor_locator(plt.NullLocator()); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Adjusted risk ratio (log scale)", fontsize=6.6)
    axes[0].set_yticks([ypos[o] for o in order["order"]]); axes[0].set_yticklabels(order["analysis"].tolist(), fontsize=6.4)
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    for i, ax in enumerate(axes): panel(ax, "ABC"[i])
    h = [Line2D([0], [0], marker="D", ls="none", mfc=BLUE, mec="white", ms=5, label="Main analysis (shaded band = 95% CI)"),
         Line2D([0], [0], marker="o", ls="none", mfc=INK2, mec="white", ms=4.5, label="Sensitivity analysis"),
         Line2D([0], [0], marker="s", ls="none", mfc=GREY, mec="white", ms=4.5, label="Negative-control outcome (expected null)")]
    fig.legend(handles=h, loc="upper center", ncol=3, fontsize=6.4, frameon=False, bbox_to_anchor=(0.6, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.2)
    save(fig, "FigS3_sensitivity_forest")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["map", "trends", "grad", "cov", "strat", "models", "conf", "shap", "forest"]
    fns = dict(map=fig_map, trends=fig_trends, grad=fig_gradients, cov=fig_coverage, strat=fig_stratified, models=fig_models, conf=fig_confusion, overfit=fig_overfit, dca=fig_dca, sens=fig_sens, shap=fig_shap, forest=fig_forest)
    for w in which:
        print(w, fns[w]())
