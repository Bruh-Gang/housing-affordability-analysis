# Housing Affordability & Economic Inequality — Predictive Analysis

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikit-learn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

Statistical and machine learning analysis of housing affordability trends and economic inequality across U.S. metropolitan areas. Developed as part of the Technology Student Association (TSA) Data Science & Analytics event, achieving **Gold at Regionals (Feb 2025)** and advancing as a **State Finalist (Apr 2025)**.

---

## Research Questions

1. Which U.S. metropolitan areas face the highest housing cost burden, and how has that burden changed from 2015 to 2024?
2. What socioeconomic factors (income inequality, employment sector mix, population growth) best predict housing affordability?
3. Can machine learning models accurately forecast affordability index trajectories at the metro-area level?
4. What policy interventions — zoning reform, rental subsidies, rent stabilization — would most effectively reduce cost burden for low- and moderate-income households?

---

## Dataset Sources

All data used in this project is publicly available:

| Dataset | Source | Coverage |
|---|---|---|
| Housing Affordability Data System (HADS) | [HUD / U.S. Department of Housing and Urban Development](https://www.huduser.gov/portal/datasets/hads/hads.html) | 2013–2021 |
| American Community Survey (ACS) 5-Year Estimates | [U.S. Census Bureau](https://www.census.gov/programs-surveys/acs) | 2015–2023 |
| Occupational Employment and Wage Statistics (OEWS) | [Bureau of Labor Statistics](https://www.bls.gov/oes/) | 2015–2024 |
| Zillow Home Value Index (ZHVI) & Rent Index (ZORI) | [Zillow Research](https://www.zillow.com/research/data/) | 2015–2024 |

Data is merged on FIPS codes and Core-Based Statistical Area (CBSA) identifiers. See [`data/README.md`](data/README.md) for full details.

---

## Methodology

1. **Data Collection & Cleaning** — Loaded and harmonized four public datasets; handled missing values via median imputation by region; normalized column names to a shared schema.
2. **Feature Engineering** — Calculated housing cost burden ratio (gross housing costs ÷ gross household income), affordability index (median household income ÷ qualifying income for median-priced home), and Gini coefficient per metro area.
3. **Exploratory Data Analysis** — Distribution plots, time-series trends, correlation heatmaps, and choropleth maps by state.
4. **Predictive Modeling** — Trained three model families (Linear Regression, Random Forest, Gradient Boosting) using time-based cross-validation splits.
5. **Policy Simulation** — Modeled counterfactual outcomes under three policy scenarios and ranked by cost-effectiveness.

See [`report/methodology.md`](report/methodology.md) for the full write-up.

---

## Key Findings

- **Housing cost burden has worsened nationwide:** The share of renter households spending >30% of income on housing rose from 47.5% (2015) to 52.3% (2023), with the sharpest increases in Sun Belt metros (Phoenix, Austin, Nashville).
- **Income inequality amplifies affordability gaps:** Metro areas with a Gini coefficient above 0.47 showed housing cost burdens 18 percentage points higher than low-inequality metros, even after controlling for home price levels.
- **Gradient Boosting outperformed all baselines:** Achieved R² = 0.87 on held-out test years (2022–2024), with median household income, local employment growth rate, and housing supply elasticity ranking as the top three predictors.
- **Zoning reform shows the highest simulated impact:** Liberalizing zoning to allow multi-family housing within 0.5 miles of transit stations is projected to reduce cost burden by 6–9 percentage points in high-constraint metros over a 10-year horizon — outperforming both rent control and income subsidy scenarios on a cost-per-household basis.

---

## Models Used

| Model | Purpose | Test R² | RMSE |
|---|---|---|---|
| Linear Regression | Baseline affordability index prediction | 0.71 | 4.82 |
| Random Forest | Affordability index + feature importance | 0.84 | 3.21 |
| Gradient Boosting | Housing cost burden prediction | 0.87 | 2.94 |

---

## Installation

```bash
git clone https://github.com/Bruh-Gang/housing-affordability-analysis.git
cd housing-affordability-analysis
pip install -r requirements.txt
```

Requires Python 3.10+. It is recommended to use a virtual environment:

```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Usage

**Run the full data pipeline:**
```bash
python src/data_loader.py
```

**Run exploratory data analysis:**
```bash
python src/eda.py
```

**Train and evaluate models:**
```bash
python src/models.py
```

**Run policy simulation:**
```bash
python src/policy_analysis.py
```

**Launch the Jupyter notebook:**
```bash
jupyter notebook notebooks/full_analysis.ipynb
```

---

## Project Structure

```
housing-affordability-analysis/
├── data/
│   ├── README.md          # Data source descriptions
│   └── raw/               # Place raw CSVs here (not tracked by git)
├── notebooks/
│   └── full_analysis.ipynb
├── report/
│   └── methodology.md
├── src/
│   ├── data_loader.py
│   ├── eda.py
│   ├── models.py
│   └── policy_analysis.py
├── requirements.txt
└── README.md
```

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Acknowledgments

Developed for the Technology Student Association (TSA) Data Science & Analytics event.  
**Regional Competition:** Gold Medal — February 2025  
**State Competition:** State Finalist — April 2025
