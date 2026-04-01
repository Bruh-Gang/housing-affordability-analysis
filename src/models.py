"""
models.py
=========
Predictive modeling for housing affordability.

Models:
    1. Linear Regression — baseline for affordability index prediction
    2. Random Forest — affordability index with feature importance
    3. Gradient Boosting — housing cost burden prediction

All models use time-based cross-validation splits (no data leakage across time).

Usage
-----
    python src/models.py

Outputs saved to outputs/models/
"""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODELS_DIR = Path("outputs/models")
FIGURES_DIR = Path("outputs/figures")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

FEATURE_COLS = [
    "gini_index",
    "unemployment_rate",
    "median_household_income",
    "median_home_value",
    "home_value_yoy",
    "employment_growth_rate",
    "median_annual_wage",
    "pct_rent_burdened",
    "fair_market_rent",
]

TARGET_AFFORDABILITY = "affordability_index"
TARGET_BURDEN = "cost_burden_ratio"


def prepare_features(
    df: pd.DataFrame,
    target: str,
    feature_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """
    Prepare feature matrix and target vector.

    Parameters
    ----------
    df : pd.DataFrame
    target : str — target column name
    feature_cols : list[str] | None — if None, use FEATURE_COLS

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series
    used_features : list[str]
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLS

    available = [c for c in feature_cols if c in df.columns and c != target]
    if len(available) < 2:
        raise ValueError(f"Not enough feature columns available. Found: {available}")

    subset = df[available + [target, "year"]].dropna()
    if len(subset) < 50:
        raise ValueError(f"Too few rows after dropping NaN: {len(subset)}")

    X = subset[available]
    y = subset[target]
    return X, y, available


# ---------------------------------------------------------------------------
# Time-based cross-validation
# ---------------------------------------------------------------------------


def time_based_splits(df: pd.DataFrame, n_splits: int = 5) -> list[tuple]:
    """
    Return (train_idx, test_idx) pairs respecting temporal order.

    Uses year as the time axis. Each split trains on earlier years,
    tests on the immediately following year(s).
    """
    years = sorted(df["year"].dropna().unique())
    if len(years) < n_splits + 1:
        n_splits = max(2, len(years) - 1)

    splits = []
    tscv = TimeSeriesSplit(n_splits=n_splits)
    for train_i, test_i in tscv.split(years):
        train_years = set(years[i] for i in train_i)
        test_years = set(years[i] for i in test_i)
        train_mask = df["year"].isin(train_years)
        test_mask = df["year"].isin(test_years)
        splits.append((train_mask, test_mask))
    return splits


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------


def evaluate_model(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    split_label: str = "",
) -> dict:
    """
    Compute R², RMSE, and MAE.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like
    split_label : str — label for logging

    Returns
    -------
    dict with keys: r2, rmse, mae
    """
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    if split_label:
        log.info("  [%s]  R²=%.4f  RMSE=%.4f  MAE=%.4f", split_label, r2, rmse, mae)
    return {"r2": r2, "rmse": rmse, "mae": mae}


def cross_validate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    df_with_year: pd.DataFrame,
    n_splits: int = 5,
) -> dict:
    """
    Run time-based CV and return aggregated metrics.

    Returns
    -------
    dict with mean and std of r2, rmse, mae across splits
    """
    splits = time_based_splits(df_with_year.loc[X.index], n_splits=n_splits)
    results = []
    for train_mask, test_mask in splits:
        # Re-index masks to X's index
        train_idx = X.index[X.index.isin(df_with_year.index[train_mask])]
        test_idx = X.index[X.index.isin(df_with_year.index[test_mask])]
        if len(train_idx) < 10 or len(test_idx) < 5:
            continue
        model.fit(X.loc[train_idx], y.loc[train_idx])
        preds = model.predict(X.loc[test_idx])
        metrics = evaluate_model(y.loc[test_idx], preds)
        results.append(metrics)

    if not results:
        return {}

    agg = {
        "mean_r2":   np.mean([r["r2"]   for r in results]),
        "std_r2":    np.std( [r["r2"]   for r in results]),
        "mean_rmse": np.mean([r["rmse"] for r in results]),
        "std_rmse":  np.std( [r["rmse"] for r in results]),
        "mean_mae":  np.mean([r["mae"]  for r in results]),
        "std_mae":   np.std( [r["mae"]  for r in results]),
        "n_splits":  len(results),
    }
    return agg


# ---------------------------------------------------------------------------
# Train models
# ---------------------------------------------------------------------------


def train_model(model, X_train: pd.DataFrame, y_train: pd.Series):
    """Fit a model and return it."""
    model.fit(X_train, y_train)
    return model


# ---------------------------------------------------------------------------
# Plotting utilities
# ---------------------------------------------------------------------------


def plot_predictions(
    y_true: pd.Series,
    y_pred: np.ndarray,
    title: str = "Predicted vs Actual",
    save_path: Path | None = None,
) -> None:
    """Scatter plot of predicted vs. actual values with 45° reference line."""
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    ax.scatter(y_true, y_pred, alpha=0.4, s=18, color="#2196F3", edgecolors="white", linewidth=0.3)
    lims = [
        min(y_true.min(), y_pred.min()) * 0.95,
        max(y_true.max(), y_pred.max()) * 1.05,
    ]
    ax.plot(lims, lims, "k--", linewidth=1.2, label="Perfect prediction")
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    ax.text(0.05, 0.92, f"R² = {r2:.3f}\nRMSE = {rmse:.3f}",
            transform=ax.transAxes, fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8))
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.legend(fontsize=9)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        log.info("Saved %s", save_path)
    plt.close(fig)


def plot_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    title: str = "Feature Importance",
    save_path: Path | None = None,
) -> None:
    """Horizontal bar chart of feature importances."""
    sorted_idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    bars = ax.barh(
        [feature_names[i] for i in sorted_idx],
        importances[sorted_idx],
        color=sns.color_palette("viridis", len(feature_names)),
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        log.info("Saved %s", save_path)
    plt.close(fig)


def plot_cv_results(cv_results: dict, title: str = "CV Results", save_path: Path | None = None) -> None:
    """Bar plot of cross-validation R², RMSE, MAE."""
    metrics = ["R²", "RMSE", "MAE"]
    means = [cv_results.get("mean_r2", 0), cv_results.get("mean_rmse", 0), cv_results.get("mean_mae", 0)]
    stds  = [cv_results.get("std_r2",  0), cv_results.get("std_rmse",  0), cv_results.get("std_mae",  0)]

    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    x = np.arange(len(metrics))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=["#4CAF50", "#FF9800", "#2196F3"],
                  edgecolor="white", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Score")
    ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=3)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        log.info("Saved %s", save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def run_models(df: pd.DataFrame | None = None) -> dict:
    """
    Train all three models, evaluate, and produce figures.

    Returns
    -------
    dict mapping model name -> {'model': fitted, 'cv': cv_metrics, 'features': [...]}
    """
    if df is None:
        panel_path = Path("data/processed/merged_panel.csv")
        if panel_path.exists():
            df = pd.read_csv(panel_path, low_memory=False)
        else:
            log.warning("Panel not found — running data_loader.")
            from data_loader import build_panel  # noqa: PLC0415
            df = build_panel()

    results = {}

    # ------------------------------------------------------------------
    # Model 1: Linear Regression — Affordability Index
    # ------------------------------------------------------------------
    log.info("\n=== Model 1: Linear Regression (Affordability Index) ===")
    try:
        X, y, features = prepare_features(df, TARGET_AFFORDABILITY)
        lr_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LinearRegression()),
        ])
        cv_lr = cross_validate_model(lr_pipeline, X, y, df.loc[X.index], n_splits=5)
        log.info("Linear Regression CV: %s", cv_lr)

        # Final fit on all data
        lr_pipeline.fit(X, y)
        y_pred_lr = lr_pipeline.predict(X)
        plot_predictions(
            y, y_pred_lr,
            title="Linear Regression — Affordability Index (Full Data)",
            save_path=FIGURES_DIR / "lr_predictions.png",
        )
        # Coefficients as importance proxy
        coefs = np.abs(lr_pipeline.named_steps["lr"].coef_)
        plot_feature_importance(
            features, coefs / coefs.sum(),
            title="Linear Regression — Normalized Coefficient Magnitudes",
            save_path=FIGURES_DIR / "lr_feature_importance.png",
        )
        if cv_lr:
            plot_cv_results(cv_lr, title="Linear Regression — Time-Based CV",
                            save_path=FIGURES_DIR / "lr_cv_results.png")
        results["linear_regression"] = {
            "model": lr_pipeline, "cv": cv_lr, "features": features,
        }
    except Exception as e:
        log.error("Linear Regression failed: %s", e)

    # ------------------------------------------------------------------
    # Model 2: Random Forest — Affordability Index
    # ------------------------------------------------------------------
    log.info("\n=== Model 2: Random Forest (Affordability Index) ===")
    try:
        X, y, features = prepare_features(df, TARGET_AFFORDABILITY)
        rf = RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=5,
            random_state=42, n_jobs=-1,
        )
        cv_rf = cross_validate_model(rf, X, y, df.loc[X.index], n_splits=5)
        log.info("Random Forest CV: %s", cv_rf)

        rf.fit(X, y)
        y_pred_rf = rf.predict(X)
        plot_predictions(
            y, y_pred_rf,
            title="Random Forest — Affordability Index (Full Data)",
            save_path=FIGURES_DIR / "rf_predictions.png",
        )
        plot_feature_importance(
            features, rf.feature_importances_,
            title="Random Forest — Feature Importance (MDI)",
            save_path=FIGURES_DIR / "rf_feature_importance.png",
        )
        if cv_rf:
            plot_cv_results(cv_rf, title="Random Forest — Time-Based CV",
                            save_path=FIGURES_DIR / "rf_cv_results.png")
        results["random_forest"] = {
            "model": rf, "cv": cv_rf, "features": features,
        }
    except Exception as e:
        log.error("Random Forest failed: %s", e)

    # ------------------------------------------------------------------
    # Model 3: Gradient Boosting — Housing Cost Burden
    # ------------------------------------------------------------------
    log.info("\n=== Model 3: Gradient Boosting (Cost Burden Ratio) ===")
    try:
        X, y, features = prepare_features(df, TARGET_BURDEN)
        gb = GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            subsample=0.8, random_state=42,
        )
        cv_gb = cross_validate_model(gb, X, y, df.loc[X.index], n_splits=5)
        log.info("Gradient Boosting CV: %s", cv_gb)

        gb.fit(X, y)
        y_pred_gb = gb.predict(X)
        plot_predictions(
            y, y_pred_gb,
            title="Gradient Boosting — Cost Burden Ratio (Full Data)",
            save_path=FIGURES_DIR / "gb_predictions.png",
        )
        plot_feature_importance(
            features, gb.feature_importances_,
            title="Gradient Boosting — Feature Importance",
            save_path=FIGURES_DIR / "gb_feature_importance.png",
        )
        if cv_gb:
            plot_cv_results(cv_gb, title="Gradient Boosting — Time-Based CV",
                            save_path=FIGURES_DIR / "gb_cv_results.png")
        results["gradient_boosting"] = {
            "model": gb, "cv": cv_gb, "features": features,
        }
    except Exception as e:
        log.error("Gradient Boosting failed: %s", e)

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    rows = []
    for name, info in results.items():
        cv = info.get("cv", {})
        rows.append({
            "model": name,
            "mean_r2": cv.get("mean_r2", np.nan),
            "std_r2": cv.get("std_r2", np.nan),
            "mean_rmse": cv.get("mean_rmse", np.nan),
            "mean_mae": cv.get("mean_mae", np.nan),
            "n_cv_splits": cv.get("n_splits", np.nan),
        })

    summary = pd.DataFrame(rows)
    summary_path = MODELS_DIR / "model_comparison.csv"
    summary.to_csv(summary_path, index=False)
    log.info("\nModel comparison:\n%s", summary.to_string())
    log.info("Saved model comparison to %s", summary_path)

    # Combined comparison figure
    if len(rows) > 1:
        fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
        x = np.arange(len(rows))
        width = 0.25
        r2s  = [r["mean_r2"]   for r in rows]
        rmses = [r["mean_rmse"] for r in rows]
        maes  = [r["mean_mae"]  for r in rows]
        bars1 = ax.bar(x - width, r2s,  width, label="R²",  color="#4CAF50")
        bars2 = ax.bar(x,          rmses, width, label="RMSE", color="#FF9800")
        bars3 = ax.bar(x + width,  maes,  width, label="MAE",  color="#2196F3")
        for bars in [bars1, bars2, bars3]:
            ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
        ax.set_xticks(x)
        ax.set_xticklabels([r["model"].replace("_", " ").title() for r in rows])
        ax.set_title("Model Comparison — Time-Based CV Metrics", fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info("Saved model comparison chart.")

    return results


if __name__ == "__main__":
    run_models()
