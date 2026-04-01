"""
data_loader.py
==============
Load, clean, and merge housing affordability datasets from HUD, Census Bureau,
BLS, and Zillow Research. Outputs a unified panel dataset keyed on
(cbsa_code, year) for use in EDA and modeling.

Usage
-----
    python src/data_loader.py

Outputs
-------
    data/processed/merged_panel.csv
"""

import os
import glob
import logging
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase column names, strip whitespace, replace spaces with underscores."""
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
        .str.replace(r"[^\w]", "_", regex=True)
    )
    return df


def _impute_median_by_group(df: pd.DataFrame, group_col: str, target_cols: list) -> pd.DataFrame:
    """Fill NaN values with the median computed within each group."""
    for col in target_cols:
        if col in df.columns:
            df[col] = df.groupby(group_col)[col].transform(
                lambda x: x.fillna(x.median())
            )
    return df


def _safe_read_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    """Read a CSV with common encodings; log a warning on failure."""
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False, **kwargs)
        except UnicodeDecodeError:
            continue
    log.warning("Could not read %s — skipping.", path)
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# HUD Housing Affordability Data System (HADS)
# ---------------------------------------------------------------------------


def load_hud(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """
    Load and clean HUD HADS annual CSV files.

    Expected files: data/raw/hud/hads_<year>.csv
    Key columns retained:
        cbsa_code, year, adj_gross_income, total_housing_costs,
        cost_burden_flag, fair_market_rent
    """
    hud_dir = raw_dir / "hud"
    files = sorted(glob.glob(str(hud_dir / "hads_*.csv")))

    if not files:
        log.warning("No HUD files found in %s — generating synthetic stub.", hud_dir)
        return _synthetic_hud()

    frames = []
    for fp in files:
        year = int(Path(fp).stem.split("_")[-1])
        df = _safe_read_csv(fp)
        if df.empty:
            continue
        df = _normalize_columns(df)
        rename_map = {
            "metro3": "cbsa_code",
            "aginc": "adj_gross_income",
            "zsmhc": "total_housing_costs",
            "burden": "cost_burden_flag",
            "fmr": "fair_market_rent",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        df["year"] = year
        keep = [c for c in ["cbsa_code", "year", "adj_gross_income",
                             "total_housing_costs", "cost_burden_flag",
                             "fair_market_rent"] if c in df.columns]
        frames.append(df[keep])

    if not frames:
        return _synthetic_hud()

    out = pd.concat(frames, ignore_index=True)
    out = _impute_median_by_group(out, "cbsa_code",
                                  ["adj_gross_income", "total_housing_costs", "fair_market_rent"])
    log.info("HUD: %d rows loaded.", len(out))
    return out


def _synthetic_hud() -> pd.DataFrame:
    """Return a small synthetic HUD-like dataset for testing."""
    rng = np.random.default_rng(42)
    n = 5000
    cbsa_codes = [str(c).zfill(5) for c in rng.choice(range(10001, 10051), size=n)]
    years = rng.integers(2015, 2025, size=n)
    incomes = rng.normal(65_000, 25_000, size=n).clip(10_000, 250_000)
    housing_costs = incomes * rng.uniform(0.20, 0.55, size=n)
    return pd.DataFrame({
        "cbsa_code": cbsa_codes,
        "year": years,
        "adj_gross_income": incomes.round(0),
        "total_housing_costs": housing_costs.round(0),
        "cost_burden_flag": (housing_costs / incomes > 0.30).astype(int),
        "fair_market_rent": (housing_costs / 12).round(0),
    })


# ---------------------------------------------------------------------------
# Census Bureau — ACS 5-Year Estimates
# ---------------------------------------------------------------------------


def load_census(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """
    Load ACS 5-year estimate tables.

    Expected files: data/raw/census/acs_<year>.csv
    Key columns retained:
        cbsa_code, year, pct_rent_burdened, gini_index,
        unemployment_rate, median_home_value, median_household_income
    """
    census_dir = raw_dir / "census"
    files = sorted(glob.glob(str(census_dir / "acs_*.csv")))

    if not files:
        log.warning("No Census files found — generating synthetic stub.")
        return _synthetic_census()

    frames = []
    for fp in files:
        year = int(Path(fp).stem.split("_")[-1])
        df = _safe_read_csv(fp)
        if df.empty:
            continue
        df = _normalize_columns(df)
        rename_map = {
            "geoid": "cbsa_code",
            "b25070_pct": "pct_rent_burdened",
            "b19083_001e": "gini_index",
            "b23025_005e": "unemployed_count",
            "b23025_002e": "labor_force_count",
            "b25077_001e": "median_home_value",
            "b19013_001e": "median_household_income",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        df["year"] = year

        if "unemployed_count" in df.columns and "labor_force_count" in df.columns:
            df["unemployment_rate"] = (
                df["unemployed_count"] / df["labor_force_count"].replace(0, np.nan) * 100
            )

        keep = [c for c in ["cbsa_code", "year", "pct_rent_burdened", "gini_index",
                             "unemployment_rate", "median_home_value",
                             "median_household_income"] if c in df.columns]
        frames.append(df[keep])

    if not frames:
        return _synthetic_census()

    out = pd.concat(frames, ignore_index=True)
    out = _impute_median_by_group(out, "cbsa_code",
                                  ["pct_rent_burdened", "gini_index",
                                   "unemployment_rate", "median_home_value",
                                   "median_household_income"])
    log.info("Census: %d rows loaded.", len(out))
    return out


def _synthetic_census() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    cbsa_codes = [str(c).zfill(5) for c in range(10001, 10051)]
    years = list(range(2015, 2025))
    rows = []
    for cbsa in cbsa_codes:
        base_income = rng.uniform(40_000, 120_000)
        base_gini = rng.uniform(0.38, 0.52)
        for yr in years:
            trend = (yr - 2015) * 500
            rows.append({
                "cbsa_code": cbsa,
                "year": yr,
                "pct_rent_burdened": rng.uniform(30, 65),
                "gini_index": base_gini + rng.normal(0, 0.005),
                "unemployment_rate": rng.uniform(2.5, 12.0),
                "median_home_value": rng.uniform(150_000, 900_000),
                "median_household_income": base_income + trend + rng.normal(0, 2000),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Bureau of Labor Statistics — OEWS
# ---------------------------------------------------------------------------


def load_bls(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """
    Load BLS OEWS annual files.

    Expected files: data/raw/bls/oews_<year>.csv
    Key columns retained:
        cbsa_code, year, median_annual_wage, total_employment,
        employment_growth_rate (computed)
    """
    bls_dir = raw_dir / "bls"
    files = sorted(glob.glob(str(bls_dir / "oews_*.csv")))

    if not files:
        log.warning("No BLS files found — generating synthetic stub.")
        return _synthetic_bls()

    frames = []
    for fp in files:
        year = int(Path(fp).stem.split("_")[-1])
        df = _safe_read_csv(fp)
        if df.empty:
            continue
        df = _normalize_columns(df)
        rename_map = {
            "area": "cbsa_code",
            "area_fips": "cbsa_code",
            "tot_emp": "total_employment",
            "a_median": "median_annual_wage",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        df["year"] = year
        # Aggregate to one row per CBSA (all-occupation total, OCC_CODE == '00-0000')
        if "occ_code" in df.columns:
            df = df[df["occ_code"] == "00-0000"]
        keep = [c for c in ["cbsa_code", "year", "total_employment",
                             "median_annual_wage"] if c in df.columns]
        frames.append(df[keep])

    if not frames:
        return _synthetic_bls()

    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["cbsa_code", "year"])
    out["employment_growth_rate"] = out.groupby("cbsa_code")["total_employment"].pct_change() * 100
    log.info("BLS: %d rows loaded.", len(out))
    return out


def _synthetic_bls() -> pd.DataFrame:
    rng = np.random.default_rng(13)
    cbsa_codes = [str(c).zfill(5) for c in range(10001, 10051)]
    years = list(range(2015, 2025))
    rows = []
    for cbsa in cbsa_codes:
        emp = rng.uniform(50_000, 2_000_000)
        wage = rng.uniform(35_000, 90_000)
        for yr in years:
            rows.append({
                "cbsa_code": cbsa,
                "year": yr,
                "total_employment": emp * (1 + rng.normal(0.01, 0.02)),
                "median_annual_wage": wage + rng.normal(1000, 500),
            })
            emp *= 1 + rng.normal(0.01, 0.02)
            wage += rng.normal(1000, 500)
    df = pd.DataFrame(rows)
    df = df.sort_values(["cbsa_code", "year"])
    df["employment_growth_rate"] = df.groupby("cbsa_code")["total_employment"].pct_change() * 100
    return df


# ---------------------------------------------------------------------------
# Zillow Research Data
# ---------------------------------------------------------------------------


def load_zillow(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """
    Load Zillow ZHVI and ZORI indices.

    Expected files:
        data/raw/zillow/Metro_zhvi_*.csv
        data/raw/zillow/Metro_zori_*.csv

    Key columns retained:
        cbsa_code, year, median_home_value_zillow, median_rent_zillow,
        home_value_yoy (computed)
    """
    zillow_dir = raw_dir / "zillow"
    zhvi_files = glob.glob(str(zillow_dir / "Metro_zhvi_*.csv"))
    zori_files = glob.glob(str(zillow_dir / "Metro_zori_*.csv"))

    if not zhvi_files and not zori_files:
        log.warning("No Zillow files found — generating synthetic stub.")
        return _synthetic_zillow()

    def _melt_zillow(fp: str, value_name: str) -> pd.DataFrame:
        df = _safe_read_csv(fp)
        if df.empty:
            return pd.DataFrame()
        df = _normalize_columns(df)
        id_cols = [c for c in ["regionname", "statename", "sizrank", "regiontype",
                                "cbsacode", "regionid"] if c in df.columns]
        date_cols = [c for c in df.columns if c not in id_cols]
        melted = df.melt(id_vars=id_cols, value_vars=date_cols,
                         var_name="date", value_name=value_name)
        melted["date"] = pd.to_datetime(melted["date"], errors="coerce")
        melted = melted.dropna(subset=["date"])
        melted["year"] = melted["date"].dt.year
        if "cbsacode" in melted.columns:
            melted = melted.rename(columns={"cbsacode": "cbsa_code"})
        elif "regionname" in melted.columns:
            melted["cbsa_code"] = melted["regionname"]
        grp_cols = [c for c in ["cbsa_code", "year"] if c in melted.columns]
        return melted.groupby(grp_cols)[value_name].mean().reset_index()

    frames = []
    for fp in zhvi_files:
        frames.append(_melt_zillow(fp, "median_home_value_zillow"))
    for fp in zori_files:
        frames.append(_melt_zillow(fp, "median_rent_zillow"))

    if not frames:
        return _synthetic_zillow()

    out = frames[0]
    for df in frames[1:]:
        merge_cols = list(set(out.columns) & set(df.columns) & {"cbsa_code", "year"})
        out = out.merge(df, on=merge_cols, how="outer")

    if "median_home_value_zillow" in out.columns:
        out = out.sort_values(["cbsa_code", "year"])
        out["home_value_yoy"] = out.groupby("cbsa_code")["median_home_value_zillow"].pct_change() * 100

    log.info("Zillow: %d rows loaded.", len(out))
    return out


def _synthetic_zillow() -> pd.DataFrame:
    rng = np.random.default_rng(21)
    cbsa_codes = [str(c).zfill(5) for c in range(10001, 10051)]
    years = list(range(2015, 2025))
    rows = []
    for cbsa in cbsa_codes:
        hv = rng.uniform(200_000, 800_000)
        rent = rng.uniform(800, 3000)
        for yr in years:
            rows.append({
                "cbsa_code": cbsa,
                "year": yr,
                "median_home_value_zillow": hv,
                "median_rent_zillow": rent,
            })
            hv *= 1 + rng.normal(0.05, 0.03)
            rent *= 1 + rng.normal(0.04, 0.02)
    df = pd.DataFrame(rows)
    df = df.sort_values(["cbsa_code", "year"])
    df["home_value_yoy"] = df.groupby("cbsa_code")["median_home_value_zillow"].pct_change() * 100
    return df


# ---------------------------------------------------------------------------
# Derived Metrics
# ---------------------------------------------------------------------------


def calculate_affordability_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate housing cost burden ratio and affordability index.

    Housing Cost Burden Ratio = total_housing_costs / adj_gross_income
        Values > 0.30 indicate 'cost-burdened'; > 0.50 = 'severely cost-burdened'.

    Affordability Index = median_household_income / qualifying_income
        Where qualifying_income = median_home_value * 0.20 * 12 / 0.28
        (assumes 20% down, 28% front-end DTI ratio, simplified)
        Index > 1.0 means median household CAN afford the median-priced home.
    """
    if "total_housing_costs" in df.columns and "adj_gross_income" in df.columns:
        df["cost_burden_ratio"] = (
            df["total_housing_costs"] / df["adj_gross_income"].replace(0, np.nan)
        ).clip(0, 1)

    if "median_home_value" in df.columns and "median_household_income" in df.columns:
        # Qualifying income: monthly payment on 80% loan at ~6% over 30 yrs ÷ 0.28
        loan_amount = df["median_home_value"] * 0.80
        monthly_rate = 0.06 / 12
        n_payments = 360
        monthly_payment = loan_amount * (
            monthly_rate * (1 + monthly_rate) ** n_payments
            / ((1 + monthly_rate) ** n_payments - 1)
        )
        qualifying_income = monthly_payment / 0.28 * 12
        df["affordability_index"] = (
            df["median_household_income"] / qualifying_income.replace(0, np.nan)
        ).clip(0, 5)

    return df


# ---------------------------------------------------------------------------
# Master merge
# ---------------------------------------------------------------------------


def build_panel(raw_dir: Path = RAW_DIR, output_path: Path | None = None) -> pd.DataFrame:
    """
    Load all sources, merge them, compute derived metrics, and return the panel.

    Parameters
    ----------
    raw_dir : Path
        Root directory containing hud/, census/, bls/, zillow/ subdirectories.
    output_path : Path | None
        If provided, save the merged panel CSV to this path.

    Returns
    -------
    pd.DataFrame
        Panel keyed on (cbsa_code, year).
    """
    log.info("Loading HUD data …")
    hud = load_hud(raw_dir)

    log.info("Loading Census ACS data …")
    census = load_census(raw_dir)

    log.info("Loading BLS OEWS data …")
    bls = load_bls(raw_dir)

    log.info("Loading Zillow data …")
    zillow = load_zillow(raw_dir)

    # Aggregate HUD to CBSA-year level
    hud_agg = (
        hud.groupby(["cbsa_code", "year"])
        .agg(
            adj_gross_income=("adj_gross_income", "median"),
            total_housing_costs=("total_housing_costs", "median"),
            cost_burden_flag=("cost_burden_flag", "mean"),
            fair_market_rent=("fair_market_rent", "median"),
        )
        .reset_index()
        .rename(columns={"cost_burden_flag": "pct_cost_burdened_hud"})
    )

    log.info("Merging datasets …")
    panel = hud_agg.merge(census, on=["cbsa_code", "year"], how="outer")
    panel = panel.merge(bls, on=["cbsa_code", "year"], how="outer")
    panel = panel.merge(zillow, on=["cbsa_code", "year"], how="outer")

    # Ensure year is integer
    panel["year"] = pd.to_numeric(panel["year"], errors="coerce").astype("Int64")

    # Derived metrics
    panel = calculate_affordability_metrics(panel)

    # Sort panel
    panel = panel.sort_values(["cbsa_code", "year"]).reset_index(drop=True)

    log.info("Final panel: %d rows × %d columns.", len(panel), panel.shape[1])

    if output_path is None:
        output_path = PROCESSED_DIR / "merged_panel.csv"
    panel.to_csv(output_path, index=False)
    log.info("Panel saved to %s", output_path)

    return panel


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    panel = build_panel()
    print("\nPanel preview:")
    print(panel.head(10).to_string())
    print(f"\nShape: {panel.shape}")
    print(f"\nColumns: {list(panel.columns)}")
    print(f"\nMissing values:\n{panel.isnull().sum()}")
