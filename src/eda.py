"""
eda.py
======
Exploratory Data Analysis for the Housing Affordability dataset.

Produces:
    - Distribution plots of housing cost burden by region
    - Time-series plots of affordability trends (2015–2024)
    - Correlation heatmap of economic indicators
    - Choropleth map of affordability by state (folium)
    - Gini coefficient summary and inequality metrics

Usage
-----
    python src/eda.py

Outputs saved to outputs/figures/
"""

import warnings
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FIGURES_DIR = Path("outputs/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Assign synthetic region labels for metro codes (demo purposes)
REGION_MAP = {
    "Northeast": list(range(10001, 10011)),
    "Midwest":   list(range(10011, 10021)),
    "South":     list(range(10021, 10036)),
    "West":      list(range(10036, 10051)),
}

STATE_FIPS = {
    "01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA",
    "08": "CO", "09": "CT", "10": "DE", "12": "FL", "13": "GA",
    "15": "HI", "16": "ID", "17": "IL", "18": "IN", "19": "IA",
    "20": "KS", "21": "KY", "22": "LA", "23": "ME", "24": "MD",
    "25": "MA", "26": "MI", "27": "MN", "28": "MS", "29": "MO",
    "30": "MT", "31": "NE", "32": "NV", "33": "NH", "34": "NJ",
    "35": "NM", "36": "NY", "37": "NC", "38": "ND", "39": "OH",
    "40": "OK", "41": "OR", "42": "PA", "44": "RI", "45": "SC",
    "46": "SD", "47": "TN", "48": "TX", "49": "UT", "50": "VT",
    "51": "VA", "53": "WA", "54": "WV", "55": "WI", "56": "WY",
}


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------


def load_panel() -> pd.DataFrame:
    """Load the merged panel; fall back to synthetic data if not present."""
    panel_path = Path("data/processed/merged_panel.csv")
    if panel_path.exists():
        df = pd.read_csv(panel_path, low_memory=False)
        log.info("Loaded panel from %s (%d rows).", panel_path, len(df))
        return df
    log.warning("Merged panel not found — running data_loader to generate it.")
    from data_loader import build_panel  # noqa: PLC0415
    return build_panel()


def assign_region(df: pd.DataFrame) -> pd.DataFrame:
    """Map cbsa_code to Census region label."""
    code_to_region = {}
    for region, codes in REGION_MAP.items():
        for c in codes:
            code_to_region[str(c).zfill(5)] = region
    df["region"] = df["cbsa_code"].map(code_to_region).fillna("Other")
    return df


# ---------------------------------------------------------------------------
# Plot 1 — Cost-burden distribution by region
# ---------------------------------------------------------------------------


def plot_burden_distribution(df: pd.DataFrame) -> None:
    """Violin + swarm plot of housing cost burden ratio by Census region."""
    if "cost_burden_ratio" not in df.columns:
        log.warning("cost_burden_ratio not in dataset — skipping burden distribution plot.")
        return

    df = assign_region(df)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)

    # Violin
    sns.violinplot(
        data=df, x="region", y="cost_burden_ratio", ax=axes[0],
        palette="Set2", inner="quartile", linewidth=1.2,
        order=["Northeast", "Midwest", "South", "West", "Other"],
    )
    axes[0].axhline(0.30, color="red", linestyle="--", linewidth=1, label="30% threshold")
    axes[0].axhline(0.50, color="darkred", linestyle=":", linewidth=1, label="50% threshold")
    axes[0].set_title("Housing Cost Burden Distribution by Region", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Census Region")
    axes[0].set_ylabel("Cost Burden Ratio (housing costs / income)")
    axes[0].legend(fontsize=9)
    axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))

    # Box + strip by year (latest 3 years)
    recent = df[df["year"].isin([2022, 2023, 2024])].copy()
    if recent.empty:
        recent = df.tail(300).copy()
    sns.boxplot(
        data=recent, x="region", y="cost_burden_ratio", hue="year",
        ax=axes[1], palette="Blues", linewidth=0.9,
        order=["Northeast", "Midwest", "South", "West", "Other"],
    )
    axes[1].axhline(0.30, color="red", linestyle="--", linewidth=1)
    axes[1].set_title("Cost Burden by Region — Recent Years", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Census Region")
    axes[1].set_ylabel("Cost Burden Ratio")
    axes[1].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    axes[1].legend(title="Year", fontsize=9)

    out = FIGURES_DIR / "burden_distribution.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", out)


# ---------------------------------------------------------------------------
# Plot 2 — Affordability trends 2015–2024
# ---------------------------------------------------------------------------


def plot_affordability_trends(df: pd.DataFrame) -> None:
    """Line plots of median affordability index and % rent-burdened over time."""
    df = assign_region(df)
    yearly = (
        df.groupby(["year", "region"])
        .agg(
            affordability_index=("affordability_index", "median"),
            pct_rent_burdened=("pct_rent_burdened", "median"),
            cost_burden_ratio=("cost_burden_ratio", "median"),
        )
        .reset_index()
    )
    yearly = yearly[yearly["year"].between(2015, 2024)]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    palette = sns.color_palette("tab10")
    regions = yearly["region"].unique()

    for i, region in enumerate(regions):
        sub = yearly[yearly["region"] == region].sort_values("year")
        color = palette[i % len(palette)]

        if "affordability_index" in sub.columns:
            axes[0].plot(sub["year"], sub["affordability_index"], marker="o",
                         label=region, color=color, linewidth=2)

        if "pct_rent_burdened" in sub.columns:
            axes[1].plot(sub["year"], sub["pct_rent_burdened"], marker="s",
                         label=region, color=color, linewidth=2)

        if "cost_burden_ratio" in sub.columns:
            axes[2].plot(sub["year"], sub["cost_burden_ratio"], marker="^",
                         label=region, color=color, linewidth=2)

    axes[0].axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Affordable (=1.0)")
    axes[0].set_title("Median Affordability Index\n(>1.0 = affordable)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Affordability Index")
    axes[0].legend(fontsize=8)

    axes[1].set_title("% Renter Households Spending\n>30% on Housing (ACS)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("% Rent-Burdened")
    axes[1].yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    axes[1].legend(fontsize=8)

    axes[2].set_title("Median Housing Cost Burden Ratio\n(housing costs / income)", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Year")
    axes[2].set_ylabel("Cost Burden Ratio")
    axes[2].axhline(0.30, color="red", linestyle=":", linewidth=1)
    axes[2].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    axes[2].legend(fontsize=8)

    out = FIGURES_DIR / "affordability_trends.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", out)


# ---------------------------------------------------------------------------
# Plot 3 — Correlation heatmap
# ---------------------------------------------------------------------------


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Heatmap of Pearson correlations among key economic indicators."""
    numeric_cols = [
        "cost_burden_ratio", "affordability_index", "pct_rent_burdened",
        "gini_index", "unemployment_rate", "median_household_income",
        "median_home_value", "home_value_yoy", "employment_growth_rate",
        "median_annual_wage",
    ]
    available = [c for c in numeric_cols if c in df.columns]
    if len(available) < 4:
        log.warning("Not enough numeric columns for heatmap.")
        return

    corr_df = df[available].dropna().corr()

    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    mask = np.triu(np.ones_like(corr_df, dtype=bool))
    sns.heatmap(
        corr_df, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
        center=0, linewidths=0.5, ax=ax, annot_kws={"size": 8},
        vmin=-1, vmax=1,
    )
    ax.set_title("Pearson Correlation Matrix — Economic & Housing Indicators",
                 fontsize=13, fontweight="bold", pad=12)
    ax.tick_params(axis="x", labelrotation=45, labelsize=9)
    ax.tick_params(axis="y", labelrotation=0, labelsize=9)

    out = FIGURES_DIR / "correlation_heatmap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", out)


# ---------------------------------------------------------------------------
# Plot 4 — Geographic choropleth (folium)
# ---------------------------------------------------------------------------


def plot_choropleth(df: pd.DataFrame) -> None:
    """
    Create a folium choropleth map of median affordability index by state.
    Saves an interactive HTML file.
    """
    try:
        import folium
        import json
        import urllib.request
    except ImportError:
        log.warning("folium not installed — skipping choropleth.")
        return

    if "affordability_index" not in df.columns:
        log.warning("affordability_index not in dataset — skipping choropleth.")
        return

    # Derive state FIPS from first 2 digits of cbsa_code
    df = df.copy()
    df["state_fips"] = df["cbsa_code"].astype(str).str[:2]
    state_agg = (
        df.groupby("state_fips")["affordability_index"]
        .median()
        .reset_index()
        .rename(columns={"affordability_index": "median_affordability"})
    )

    # GeoJSON for US states (public domain from US Census TIGER)
    geojson_url = (
        "https://raw.githubusercontent.com/python-visualization/folium/"
        "main/examples/data/us-states.json"
    )
    geojson_path = Path("outputs/figures/us-states.json")
    if not geojson_path.exists():
        try:
            urllib.request.urlretrieve(geojson_url, geojson_path)
        except Exception as e:
            log.warning("Could not download GeoJSON: %s — skipping choropleth.", e)
            return

    m = folium.Map(location=[38, -96], zoom_start=4, tiles="CartoDB positron")

    folium.Choropleth(
        geo_data=str(geojson_path),
        name="Affordability Index",
        data=state_agg,
        columns=["state_fips", "median_affordability"],
        key_on="feature.id",
        fill_color="RdYlGn",
        fill_opacity=0.75,
        line_opacity=0.4,
        legend_name="Median Affordability Index (>1.0 = Affordable)",
        nan_fill_color="lightgray",
    ).add_to(m)

    folium.LayerControl().add_to(m)

    out = Path("outputs/figures/affordability_choropleth.html")
    m.save(str(out))
    log.info("Saved choropleth to %s", out)


# ---------------------------------------------------------------------------
# Gini coefficient and inequality metrics
# ---------------------------------------------------------------------------


def calculate_gini(values: np.ndarray) -> float:
    """Compute the Gini coefficient for an array of non-negative values."""
    values = np.sort(np.abs(values))
    n = len(values)
    if n == 0 or values.sum() == 0:
        return 0.0
    cumsum = np.cumsum(values)
    return (2 * np.sum(np.arange(1, n + 1) * values) - (n + 1) * cumsum[-1]) / (n * cumsum[-1])


def inequality_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute inequality metrics by region and year.

    Returns a DataFrame with:
        region, year, gini_income (from data), gini_computed (from cost_burden_ratio),
        p90_p10_ratio, median_burden, pct_severely_burdened
    """
    df = assign_region(df)
    records = []
    for (region, year), group in df.groupby(["region", "year"]):
        row = {"region": region, "year": year}

        if "gini_index" in group.columns:
            row["gini_income"] = group["gini_index"].median()

        if "cost_burden_ratio" in group.columns:
            burden = group["cost_burden_ratio"].dropna().values
            if len(burden) >= 10:
                row["gini_computed"] = calculate_gini(burden)
                p90 = np.percentile(burden, 90)
                p10 = np.percentile(burden, 10)
                row["p90_p10_ratio"] = p90 / p10 if p10 > 0 else np.nan
                row["median_burden"] = np.median(burden)
                row["pct_severely_burdened"] = (burden > 0.50).mean() * 100

        records.append(row)

    summary = pd.DataFrame(records).sort_values(["region", "year"])
    out = Path("outputs/figures/inequality_summary.csv")
    summary.to_csv(out, index=False)
    log.info("Inequality summary saved to %s\n%s", out, summary.tail(20).to_string())
    return summary


# ---------------------------------------------------------------------------
# Plot 5 — Gini trends
# ---------------------------------------------------------------------------


def plot_gini_trends(summary: pd.DataFrame) -> None:
    """Line plot of Gini coefficient trends by region over time."""
    if "gini_income" not in summary.columns and "gini_computed" not in summary.columns:
        log.warning("No Gini data available.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    palette = sns.color_palette("Set1")
    regions = summary["region"].unique()

    for i, region in enumerate(regions):
        sub = summary[summary["region"] == region].sort_values("year")
        color = palette[i % len(palette)]
        if "gini_income" in sub.columns:
            axes[0].plot(sub["year"], sub["gini_income"], marker="o",
                         label=region, color=color, linewidth=2)
        if "gini_computed" in sub.columns:
            axes[1].plot(sub["year"], sub["gini_computed"], marker="s",
                         label=region, color=color, linewidth=2)

    axes[0].set_title("Income Gini Coefficient by Region (ACS B19083)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Gini Index")
    axes[0].legend(fontsize=9)

    axes[1].set_title("Housing Cost Burden Gini by Region\n(computed from cost_burden_ratio)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Gini (burden distribution)")
    axes[1].legend(fontsize=9)

    out = FIGURES_DIR / "gini_trends.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", out)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_eda(df: pd.DataFrame | None = None) -> None:
    if df is None:
        df = load_panel()

    log.info("Starting EDA on %d rows × %d columns.", len(df), df.shape[1])

    log.info("Plotting burden distribution …")
    plot_burden_distribution(df)

    log.info("Plotting affordability trends …")
    plot_affordability_trends(df)

    log.info("Plotting correlation heatmap …")
    plot_correlation_heatmap(df)

    log.info("Creating choropleth map …")
    plot_choropleth(df)

    log.info("Computing inequality metrics …")
    summary = inequality_summary(df)

    log.info("Plotting Gini trends …")
    plot_gini_trends(summary)

    log.info("EDA complete. Figures saved to %s", FIGURES_DIR)


if __name__ == "__main__":
    run_eda()
