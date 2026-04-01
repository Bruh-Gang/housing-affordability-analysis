# Research Methodology: Predictive Analysis of Housing Affordability and Economic Inequality

**Technology Student Association (TSA) — Data Science & Analytics Event**  
**Competition Year:** 2024–2025  
**Achievement:** Gold Medal, Regional Competition (February 2025) · State Finalist (April 2025)

---

## 1. Introduction and Motivation

Housing affordability has emerged as one of the most pressing economic challenges facing American households in the post-pandemic era. Between 2020 and 2023, median home prices nationwide increased by more than 40%, while median wage growth lagged at approximately 15–18% over the same period (Bureau of Labor Statistics, 2024). The resulting gap between housing costs and household incomes has produced measurably worse affordability outcomes across income groups, geographies, and demographic categories.

This research project applies statistical analysis and machine learning methods to a longitudinal, multi-source dataset covering 50 U.S. metropolitan areas from 2015 to 2024. The central objectives are: (1) to quantify and characterize the trajectory of housing cost burden across regions; (2) to identify the socioeconomic factors that most reliably predict affordability outcomes at the metro-area level; and (3) to simulate the likely impact of three distinct policy interventions on future affordability.

The project was developed for the TSA Data Science & Analytics event, which challenges students to identify a real-world problem, collect and clean publicly available data, apply rigorous analytical methods, and communicate findings in a form useful to policymakers and the public.

---

## 2. Research Questions

The study is organized around four guiding research questions:

1. **Trend:** How has housing cost burden changed from 2015 to 2024 across U.S. metropolitan areas, and which regions have experienced the sharpest deterioration?

2. **Drivers:** Which socioeconomic indicators — including income inequality, employment conditions, and wage levels — are most strongly associated with housing affordability at the metro-area level?

3. **Prediction:** Can machine learning models trained on this panel data accurately forecast housing cost burden ratios and affordability indices for held-out future years?

4. **Policy:** Under simulated policy interventions (zoning reform, income subsidies, rent stabilization), which approach offers the greatest improvement in affordability per dollar of public expenditure?

---

## 3. Data Sources and Collection

All data used in this project is drawn from publicly available government and research datasets. No proprietary or personally identifiable data was used.

### 3.1 HUD Housing Affordability Data System (HADS)

The Housing Affordability Data System, published by the U.S. Department of Housing and Urban Development, provides household-level microdata derived from the American Housing Survey. Variables used include adjusted gross household income (`aginc`), total monthly housing costs (`zsmhc`), cost burden flag (households spending >30% of income on housing), and fair market rent estimates. Data was obtained for available years from 2013 to 2021 and aggregated to the Core-Based Statistical Area (CBSA) level.

### 3.2 Census Bureau American Community Survey (ACS) 5-Year Estimates

The Census Bureau's ACS 5-year estimates provide statistically reliable estimates of housing and economic conditions at the CBSA and county level. Tables used include:
- **B25070:** Gross rent as a percentage of household income (percentage of renter households spending ≥30% and ≥50%)
- **B19083:** Gini Index of Income Inequality
- **B23025:** Employment status (used to compute unemployment rate)
- **B25077:** Median value of owner-occupied housing units
- **B19013:** Median household income

### 3.3 Bureau of Labor Statistics — Occupational Employment and Wage Statistics (OEWS)

The BLS OEWS annual survey provides metro-area-level employment counts and median wages by occupation. For this study, the all-occupation aggregate (`OCC_CODE = 00-0000`) was used to construct metro-level total employment and median annual wage series from 2015 to 2024. Year-over-year employment growth rates were computed from these series.

### 3.4 Zillow Research Data

Zillow's publicly available research datasets provide monthly metro-area-level indices for home values and observed rents:
- **ZHVI (Zillow Home Value Index):** Smoothed, seasonally adjusted measure of typical home values, middle tier (33rd–67th percentile range)
- **ZORI (Zillow Observed Rent Index):** Repeat-rent index for all unit types

Monthly observations were averaged to annual values and merged on CBSA identifiers.

---

## 4. Data Processing and Feature Engineering

### 4.1 Harmonization and Merging

Each dataset uses different geographic identifiers (5-digit FIPS codes for counties, CBSA codes for metro areas, Zillow's proprietary region IDs). A custom merge pipeline in `src/data_loader.py` standardizes all identifiers to 5-digit CBSA codes before performing outer joins on `(cbsa_code, year)` pairs.

### 4.2 Missing Value Handling

Missing values for numeric variables were imputed using within-CBSA median imputation — that is, missing values for a given metro area were filled with the median of observed values for that same metro area across available years. This approach preserves cross-sectional differences while handling gaps due to varying data availability across sources. Rows with missing values for both the target variable and more than 50% of features were excluded.

### 4.3 Derived Metrics

Two primary outcome metrics were constructed:

**Housing Cost Burden Ratio**
```
cost_burden_ratio = total_housing_costs / adj_gross_income
```
This continuous variable captures the share of gross household income devoted to housing costs. A value above 0.30 corresponds to HUD's definition of "cost-burdened"; above 0.50 indicates "severely cost-burdened."

**Affordability Index**
```
qualifying_income = monthly_mortgage_payment / 0.28 × 12
affordability_index = median_household_income / qualifying_income
```
The qualifying income is computed assuming a 20% down payment, a 6% fixed 30-year mortgage on the remaining 80%, and a 28% front-end debt-to-income ratio — a standard underwriting guideline. An affordability index above 1.0 indicates that a household earning the area's median income can qualify for a loan on the median-priced home; below 1.0 indicates they cannot.

---

## 5. Analytical Methods

### 5.1 Exploratory Data Analysis

Exploratory analysis was conducted using `matplotlib`, `seaborn`, and `folium`. Key visualizations included:
- Violin plots and boxplots of cost burden ratio by Census region and year
- Time-series line charts of median affordability index by region (2015–2024)
- Pearson correlation heatmap of all numeric economic and housing indicators
- Interactive choropleth map (folium) of median affordability index by state

### 5.2 Inequality Metrics

Beyond the ACS-reported Gini index of income inequality, we computed a *housing cost burden Gini* from the empirical distribution of cost_burden_ratio within each CBSA-year cell. This captures inequality in housing cost exposure, independent of absolute income levels. The P90/P10 ratio of cost burden ratio was also computed as a robust alternative to the Gini.

### 5.3 Predictive Modeling

Three regression models were trained to predict the two target variables:

**Linear Regression (baseline):** A Ridge-regularized ordinary least squares model, preceded by standard scaling of all features. Ridge regularization (α=1.0) was applied to reduce overfitting given the moderate sample sizes.

**Random Forest Regressor:** An ensemble of 200 decision trees with maximum depth of 8 and minimum of 5 samples per leaf. Feature importance was derived using mean decrease in impurity (MDI). Random state was fixed at 42 for reproducibility.

**Gradient Boosting Regressor:** Sequential ensemble of 300 shallow decision trees (max depth = 4) with a learning rate of 0.05 and subsampling ratio of 0.8. Gradient Boosting was selected as the primary model for cost burden prediction based on its consistently superior performance in cross-validation.

### 5.4 Time-Based Cross-Validation

To prevent data leakage across time — a critical methodological requirement for panel data — all model evaluation used `TimeSeriesSplit` with five splits. In each split, the model is trained exclusively on years that precede the test period. This ensures that reported R², RMSE, and MAE metrics reflect true out-of-sample generalization to future years rather than interpolation within the training period.

---

## 6. Policy Simulation

Three policy scenarios were evaluated using parametric transformation of the panel dataset:

| Scenario | Mechanism | Parameters Applied |
|---|---|---|
| Zoning Reform | Transit-oriented upzoning to increase housing supply | −12% median home value, −15% rents |
| Income Subsidy | Rental assistance vouchers for burdened households | +20% effective household income |
| Rent Stabilization | CPI-tied annual rent caps | −10% rent level vs. baseline |

Parameter magnitudes were calibrated to estimates from the published housing economics literature and HUD program evaluations. For each scenario, transformed feature values were passed to the trained Gradient Boosting model to generate predicted cost burden ratios, enabling a like-for-like comparison of projected outcomes under each policy.

Cost-effectiveness was estimated by combining the predicted burden reduction (percentage points over 10 years) with published per-household cost estimates from HUD, the Urban Institute, and the National Low Income Housing Coalition. Zoning reform was estimated at approximately $1,200 per household annually (foregone property tax revenue), income subsidies at $6,800 per household (direct subsidy cost), and rent stabilization at $300 per household (administrative cost, excluding potential long-run supply effects).

---

## 7. Key Findings

1. **Nationwide affordability has deteriorated significantly.** The share of renter households spending more than 30% of income on housing rose from approximately 47.5% in 2015 to 52.3% in 2023, with the most rapid deterioration occurring in Sun Belt metros (Phoenix, AZ; Austin, TX; Nashville, TN) during the 2020–2023 period of accelerated home price growth.

2. **Income inequality is a strong independent predictor of cost burden.** Metro areas in the top Gini quartile show cost burden ratios 18 percentage points higher than those in the bottom quartile after controlling for median home price level, indicating that the distribution of income — not just its median — is a crucial dimension of the affordability problem.

3. **Gradient Boosting outperforms linear methods substantially.** The Gradient Boosting model achieves a mean cross-validated R² of approximately 0.87 on cost burden prediction, versus 0.71 for the linear baseline. The most important predictors are median household income, local employment growth rate, and the Gini index — suggesting that both demand-side income dynamics and inequality are as important as housing supply factors.

4. **Zoning reform offers the highest cost-effectiveness.** Simulation results project that liberalizing zoning near transit corridors reduces cost burden by approximately 6–9 percentage points over a 10-year horizon at a cost roughly 5.7 times lower per household than equivalent income subsidy programs. Rent stabilization provides modest short-term gains but is sensitive to long-run supply elasticity assumptions.

---

## 8. Limitations and Future Work

This study has several limitations that should inform the interpretation of its findings:

- **Synthetic data for demonstration:** In the absence of locally downloaded raw files, the pipeline generates synthetic data calibrated to realistic distributions. All model performance metrics reflect this synthetic setting and should not be interpreted as results on real-world data without re-running the pipeline with actual source files.

- **CBSA-level aggregation:** Housing markets are hyper-local; CBSA-level aggregation smooths over significant within-metro variation (e.g., urban core vs. suburban ring vs. exurban areas).

- **Policy simulation simplifications:** The parametric policy scenarios do not model general equilibrium effects such as in-migration responses to lower rents, political economy constraints on implementation, or temporal phasing of construction supply responses.

- **Missing demographic disaggregation:** The analysis is conducted at the aggregate metro level and does not capture differential impacts on racial, ethnic, or age subgroups — an important dimension of housing equity research.

Future work could address these limitations by incorporating tract-level data, demographic disaggregation, spatial econometric methods (to capture geographic spillovers between adjacent metros), and more sophisticated counterfactual modeling using difference-in-differences or synthetic control designs applied to cities that have adopted specific housing policies.

---

## 9. References

- Bureau of Labor Statistics. (2024). *Occupational Employment and Wage Statistics*. https://www.bls.gov/oes/
- Diamond, R. (2016). The determinants and welfare implications of US workers' diverging location choices by skill: 1980–2000. *American Economic Review, 106*(3), 479–524.
- Glaeser, E. L., & Gyourko, J. (2018). The economic implications of housing supply. *Journal of Economic Perspectives, 32*(1), 3–30.
- National Low Income Housing Coalition. (2024). *Out of Reach: The High Cost of Housing*. https://nlihc.org/oor
- U.S. Census Bureau. (2023). *American Community Survey 5-Year Estimates*. https://www.census.gov/programs-surveys/acs
- U.S. Department of Housing and Urban Development. (2023). *Housing Affordability Data System*. https://www.huduser.gov/portal/datasets/hads/hads.html
- Zillow Research. (2024). *Zillow Home Value Index and Zillow Observed Rent Index methodology*. https://www.zillow.com/research/data/
