# Data Sources

This directory holds raw and processed data files. Raw files are excluded from version control (see `.gitignore`). All datasets used are publicly available at no cost.

---

## 1. HUD Housing Affordability Data System (HADS)

- **Provider:** U.S. Department of Housing and Urban Development (HUD)
- **URL:** https://www.huduser.gov/portal/datasets/hads/hads.html
- **Coverage:** 2013–2021; national sample of housing units from the American Housing Survey
- **Key Variables:** `aginc` (adjusted gross income), `zsmhc` (total housing costs), `burden` (cost burden flag), `fmr` (fair market rent), `metro3` (metro area code)
- **License:** Public domain (U.S. government work)
- **Download:** Navigate to the HADS page and download the annual CSV files. Place them in `data/raw/hud/`.

---

## 2. U.S. Census Bureau — American Community Survey (ACS) 5-Year Estimates

- **Provider:** U.S. Census Bureau
- **URL:** https://www.census.gov/programs-surveys/acs/data/data-via-api.html
- **Coverage:** 2015–2023; 5-year estimate tables at the CBSA and county level
- **Key Tables:**
  - `B25070` — Gross Rent as a Percentage of Household Income
  - `B19083` — Gini Index of Income Inequality
  - `B23025` — Employment Status for the Population 16+ Years
  - `B25077` — Median Value of Owner-Occupied Housing Units
- **License:** Public domain (U.S. government work)
- **Access:** Use the Census Bureau API or download pre-aggregated files from https://data.census.gov. Place files in `data/raw/census/`.

---

## 3. Bureau of Labor Statistics — Occupational Employment and Wage Statistics (OEWS)

- **Provider:** U.S. Bureau of Labor Statistics (BLS)
- **URL:** https://www.bls.gov/oes/tables.htm
- **Coverage:** 2015–2024; annual survey; metro-area-level wage and employment data
- **Key Variables:** `area_title` (metro area name), `area_fips` (FIPS code), `tot_emp` (total employment), `a_median` (median annual wage), `occ_code` (SOC occupation code)
- **License:** Public domain (U.S. government work)
- **Download:** Download the "All data" ZIP archives by year. Place extracted CSVs in `data/raw/bls/`.

---

## 4. Zillow Research Data

- **Provider:** Zillow, Inc.
- **URL:** https://www.zillow.com/research/data/
- **Coverage:** 2015–2024; monthly metro-level indices
- **Key Files:**
  - `Metro_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv` — Zillow Home Value Index (ZHVI), middle tier
  - `Metro_zori_uc_sfrcondomfr_sm_month.csv` — Zillow Observed Rent Index (ZORI)
- **License:** Zillow Research Data is made freely available for research and educational use. See https://www.zillow.com/research/data/ for terms.
- **Download:** Download directly from the Zillow Research page. Place files in `data/raw/zillow/`.

---

## Data Integration

All datasets are merged on **FIPS codes** (5-digit county FIPS or CBSA FIPS) and **year**. The `src/data_loader.py` script handles:

1. Loading each raw source from `data/raw/`
2. Standardizing column names and geographic identifiers
3. Merging on `cbsa_code` and `year`
4. Exporting a clean, merged panel dataset to `data/processed/merged_panel.csv`

---

## Directory Layout

```
data/
├── README.md          ← This file
├── raw/
│   ├── hud/           ← HUD HADS annual CSVs
│   ├── census/        ← ACS 5-year estimate CSVs
│   ├── bls/           ← BLS OEWS annual CSVs
│   └── zillow/        ← Zillow ZHVI and ZORI CSVs
└── processed/         ← Output from data_loader.py (auto-generated)
```
