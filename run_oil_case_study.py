import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")


# Helpers
def find_date_and_price_cols(df: pd.DataFrame):
    """Infer date and price column names."""
    cols_lower = [c.lower().strip() for c in df.columns]

    date_candidates = ["date", "datetime", "time"]
    price_candidates = ["price", "oil_price", "value", "close", "settle", "spot", "price (dollars)"]

    date_col = None
    price_col = None

    for cand in date_candidates:
        if cand in cols_lower:
            date_col = df.columns[cols_lower.index(cand)]
            break

    for cand in price_candidates:
        if cand in cols_lower:
            price_col = df.columns[cols_lower.index(cand)]
            break

    # Fallbacks: first column as date, second as price
    if date_col is None:
        date_col = df.columns[0]
    if price_col is None:
        price_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]

    return date_col, price_col


def adf_test(series: pd.Series, name: str):
    """Run ADF test and print results."""
    series = series.dropna()
    stat, pval, usedlag, nobs, crit, icbest = adfuller(series, autolag="AIC")

    print(f"\nADF test: {name}")
    print(f"  ADF Statistic: {stat:.4f}")
    print(f"  p-value:       {pval:.6f}")
    for k, v in crit.items():
        print(f"  Crit {k}:       {v:.4f}")

    return pval


def ensure_stationary(series: pd.Series, max_d: int = 2):
    """
    Difference series until ADF p<0.05 or max_d reached.
    Returns (stationary_series, d_used).
    """
    d_used = 0
    current = series.copy()

    pval = adf_test(current, f"original (d={d_used})")
    while pval > 0.05 and d_used < max_d:
        d_used += 1
        current = current.diff().dropna()
        pval = adf_test(current, f"differenced (d={d_used})")

    return current, d_used


def train_test_split_time(df: pd.DataFrame, y_col: str, test_days: int = 90):
    """Split last `test_days` into test set."""
    cutoff = df.index.max() - pd.Timedelta(days=test_days)
    train = df[df.index <= cutoff]
    test = df[df.index > cutoff]
    return train[y_col], test[y_col]


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# Main
def main():
    input_csv = "oil_prices_2426.csv"
    out_dir = "outputs"
    os.makedirs(out_dir, exist_ok=True)

    # Load data
    df = pd.read_csv(input_csv)
    date_col, price_col = find_date_and_price_cols(df)

    # Parse dates + set index
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df = df.sort_values(date_col).set_index(date_col)

    # Parse numeric
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
    df = df.dropna(subset=[price_col])

    # Print overview
    print("Columns:", list(df.columns))
    print("Using date_col =", date_col, "| price_col =", price_col)
    print("\nHead:\n", df.head())

    # EDA plot
    plt.figure(figsize=(11, 5))
    plt.plot(df.index, df[price_col])
    plt.title("Oil Price Time Series")
    plt.xlabel("Date")
    plt.ylabel(price_col)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "01_eda_timeseries.png"), dpi=200)
    plt.close()

    # Stationarity check
    stationary_series, d_suggest = ensure_stationary(df[price_col], max_d=2)
    print(f"\nSuggested differencing d = {d_suggest} based on ADF (p<0.05).")

    # ACF after differencing
    plt.figure(figsize=(10, 4))
    plot_acf(stationary_series, lags=40)
    plt.title(f"ACF (after differencing d={d_suggest})")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "02_acf_after_diff.png"), dpi=200)
    plt.close()

    # Train/test split
    y_train, y_test = train_test_split_time(df, price_col, test_days=90)

    # Grid search over all combos as required, but choose best ONLY for d = d_suggest
    results = []
    best = {"aic": np.inf, "order": None, "model": None}

    print("\nStarting grid search over p=[0..8], d=[0..2], q=[0..8] ...")
    for p in range(0, 9):
        for d in range(0, 3):
            for q in range(0, 9):
                try:
                    model = ARIMA(y_train, order=(p, d, q))
                    fitted = model.fit()
                    aic = float(fitted.aic)
                    results.append((p, d, q, aic))

                    if d == d_suggest and aic < best["aic"]:
                        best.update({"aic": aic, "order": (p, d, q), "model": fitted})
                        print(f"  New best (d={d_suggest}): order={best['order']} AIC={best['aic']:.2f}")

                except Exception:
                    continue

    results_df = pd.DataFrame(results, columns=["p", "d", "q", "AIC"]).sort_values("AIC")
    results_df.to_csv(os.path.join(out_dir, "03_gridsearch_aic_results.csv"), index=False)

    if best["model"] is None:
        raise RuntimeError(f"No valid model found with d={d_suggest}. Check your data or try different split.")

    print("\nSelected model (restricted to stationary d):", best["order"], "AIC:", best["aic"])
    fitted_best = best["model"]

    # Residual diagnostics
    resid = fitted_best.resid.dropna()

    plt.figure(figsize=(10, 4))
    plot_acf(resid, lags=40)
    plt.title("Residual ACF (best model)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "04_residual_acf.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(9, 4))
    plt.hist(resid, bins=30)
    plt.title("Residual Distribution (best model)")
    plt.xlabel("Residual")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "05_residual_hist.png"), dpi=200)
    plt.close()

    # Test RMSE (predict next len(test) points after training cutoff)
    pred_test = fitted_best.get_forecast(steps=len(y_test)).predicted_mean
    test_rmse = rmse(y_test.values, pred_test.values)
    print(f"\nTest RMSE (last 90 days): {test_rmse:.4f}")

    # 24 months forecast (daily ~ 730)
    steps = 730
    fc = fitted_best.get_forecast(steps=steps)
    fc_mean = fc.predicted_mean
    fc_ci = fc.conf_int(alpha=0.05)

    # Forecast index
    last_date = df.index.max()
    fc_index = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=steps, freq="D")

    forecast_df = pd.DataFrame({
        "forecast": fc_mean.values,
        "lower": fc_ci.iloc[:, 0].values,
        "upper": fc_ci.iloc[:, 1].values
    }, index=fc_index)

    forecast_df.to_csv(os.path.join(out_dir, "06_forecast_24_months.csv"))

    # Plot observed + forecast
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df[price_col], label="Observed")
    plt.plot(forecast_df.index, forecast_df["forecast"], label="Forecast")
    plt.fill_between(forecast_df.index, forecast_df["lower"], forecast_df["upper"], alpha=0.2)
    plt.title(f"Selected ARIMA{best['order']} Forecast (24 months) + 95% CI")
    plt.xlabel("Date")
    plt.ylabel(price_col)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "07_forecast_plot.png"), dpi=200)
    plt.close()

    # Save a short summary for report
    with open(os.path.join(out_dir, "08_summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"Suggested differencing (ADF): d = {d_suggest}\n")
        f.write(f"Selected model (restricted to d={d_suggest}): ARIMA{best['order']}\n")
        f.write(f"AIC: {best['aic']:.4f}\n")
        f.write(f"Test RMSE (last 90 days): {test_rmse:.6f}\n")

    print("\nDone Outputs saved in:", out_dir)
    print("Key files:")
    print("  01_eda_timeseries.png")
    print("  02_acf_after_diff.png")
    print("  03_gridsearch_aic_results.csv")
    print("  04_residual_acf.png")
    print("  05_residual_hist.png")
    print("  07_forecast_plot.png")
    print("  06_forecast_24_months.csv")
    print("  08_summary.txt")


if __name__ == "__main__":
    main()
