from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.ensemble import HistGradientBoostingRegressor


FEATURE_COLS: list[str] = [
    "hour_of_day",
    "day_of_week",
    "is_weekend_int",
    "is_promo_int",
    "is_chronic_short_int",
    "corridor_code",
    "capacity",
    "base_capacity",
    "lag_24h",
    "lag_168h",
    "roll_mean_24h",
    "roll_std_24h",
    "roll_mean_168h",
]


@dataclass(frozen=True)
class ForecastConfig:
    target_col: str = "forecast_demand"
    test_days: int = 14
    random_state: int = 42
    max_iter: int = 250
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 40


def build_forecast_features(lanes_hourly: pd.DataFrame, target_col: str = "forecast_demand") -> pd.DataFrame:
    """Build leakage-free lag, rolling, calendar, and corridor features per lane."""
    required = {"lane_id", "ts_utc", "capacity", "base_capacity", target_col}
    missing = required - set(lanes_hourly.columns)
    if missing:
        raise ValueError(f"Missing required columns in lanes_hourly: {sorted(missing)}")

    df = lanes_hourly.copy()
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df = df.sort_values(["lane_id", "ts_utc"]).reset_index(drop=True)

    g = df.groupby("lane_id", sort=False)
    target = pd.to_numeric(df[target_col], errors="coerce")

    df["lag_24h"] = g[target_col].shift(24)
    df["lag_168h"] = g[target_col].shift(168)

    shifted_target = g[target_col].shift(1)
    df["roll_mean_24h"] = (
        shifted_target.groupby(df["lane_id"]).rolling(24, min_periods=6).mean().reset_index(level=0, drop=True)
    )
    df["roll_std_24h"] = (
        shifted_target.groupby(df["lane_id"]).rolling(24, min_periods=6).std().reset_index(level=0, drop=True)
    )
    df["roll_mean_168h"] = (
        shifted_target.groupby(df["lane_id"]).rolling(168, min_periods=24).mean().reset_index(level=0, drop=True)
    )

    df["seasonal_naive_168h"] = df["lag_168h"].fillna(df["lag_24h"]).fillna(df["roll_mean_24h"]).fillna(df["base_capacity"])

    df["is_weekend_int"] = df.get("is_weekend", pd.Series(False, index=df.index)).astype(int)
    df["is_promo_int"] = df.get("is_promo", pd.Series(False, index=df.index)).astype(int)
    df["is_chronic_short_int"] = df.get("is_chronic_short", pd.Series(False, index=df.index)).astype(int)

    corridor_series = df.get("corridor_type", pd.Series("uae_spoke", index=df.index)).astype(str)
    df["corridor_code"] = (corridor_series == "gcc_cross_border").astype(int)

    df[target_col] = target.astype(np.float64)
    return df


def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 1e-9
    if not np.any(mask):
        return 0.0
    return float(np.mean(200.0 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]))


def train_and_evaluate_forecasts(
    featured_df: pd.DataFrame,
    cfg: ForecastConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, HistGradientBoostingRegressor]:
    """Train HistGradientBoostingRegressor on a strict time-ordered split and score vs. seasonal naive."""
    if cfg is None:
        cfg = ForecastConfig()

    df = featured_df.copy()
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)

    max_ts = df["ts_utc"].max()
    cutoff_ts = max_ts - pd.Timedelta(days=cfg.test_days)

    train_mask = (df["ts_utc"] <= cutoff_ts) & np.isfinite(df[cfg.target_col].to_numpy(dtype=np.float64))
    test_mask = (df["ts_utc"] > cutoff_ts) & np.isfinite(df[cfg.target_col].to_numpy(dtype=np.float64))

    if int(train_mask.sum()) == 0 or int(test_mask.sum()) == 0:
        raise ValueError("Time-ordered split produced an empty train or test set; check horizon_days vs test_days.")

    X_train = df.loc[train_mask, FEATURE_COLS].to_numpy(dtype=np.float32)
    y_train = df.loc[train_mask, cfg.target_col].to_numpy(dtype=np.float32)

    model = HistGradientBoostingRegressor(
        max_iter=cfg.max_iter,
        learning_rate=cfg.learning_rate,
        max_leaf_nodes=cfg.max_leaf_nodes,
        min_samples_leaf=cfg.min_samples_leaf,
        random_state=cfg.random_state,
    )
    model.fit(X_train, y_train)

    valid_all = np.isfinite(df[cfg.target_col].to_numpy(dtype=np.float64))
    df["forecast_ml"] = np.nan
    X_all = df.loc[valid_all, FEATURE_COLS].to_numpy(dtype=np.float32)
    df.loc[valid_all, "forecast_ml"] = np.clip(model.predict(X_all), 0.0, None)

    df["gap_naive"] = df["seasonal_naive_168h"] - df["capacity"]
    df["gap_ml"] = df["forecast_ml"] - df["capacity"]

    test_df = df.loc[test_mask].copy()
    y_true = test_df[cfg.target_col].to_numpy(dtype=np.float64)
    y_naive = test_df["seasonal_naive_168h"].to_numpy(dtype=np.float64)
    y_ml = test_df["forecast_ml"].to_numpy(dtype=np.float64)

    naive_mae = float(mean_absolute_error(y_true, y_naive))
    ml_mae = float(mean_absolute_error(y_true, y_ml))
    naive_rmse = float(root_mean_squared_error(y_true, y_naive))
    ml_rmse = float(root_mean_squared_error(y_true, y_ml))

    metrics_rows = [
        {
            "model": "seasonal_naive_168h",
            "split": f"last_{cfg.test_days}d",
            "rows": int(len(test_df)),
            "mae": round(naive_mae, 3),
            "rmse": round(naive_rmse, 3),
            "smape_pct": round(_smape(y_true, y_naive), 3),
            "fva_mae_vs_naive": 0.0,
        },
        {
            "model": "hist_gradient_boosting",
            "split": f"last_{cfg.test_days}d",
            "rows": int(len(test_df)),
            "mae": round(ml_mae, 3),
            "rmse": round(ml_rmse, 3),
            "smape_pct": round(_smape(y_true, y_ml), 3),
            "fva_mae_vs_naive": round((naive_mae - ml_mae) / max(naive_mae, 1e-9), 4),
        },
    ]

    # Segment check on chronic-short lanes for operational visibility
    short_test = test_df[test_df["is_chronic_short_int"] == 1]
    if not short_test.empty:
        sy = short_test[cfg.target_col].to_numpy(dtype=np.float64)
        sn = short_test["seasonal_naive_168h"].to_numpy(dtype=np.float64)
        sm = short_test["forecast_ml"].to_numpy(dtype=np.float64)
        s_naive_mae = float(mean_absolute_error(sy, sn))
        s_ml_mae = float(mean_absolute_error(sy, sm))
        metrics_rows.extend(
            [
                {
                    "model": "seasonal_naive_168h",
                    "split": "chronic_short_test",
                    "rows": int(len(short_test)),
                    "mae": round(s_naive_mae, 3),
                    "rmse": round(float(root_mean_squared_error(sy, sn)), 3),
                    "smape_pct": round(_smape(sy, sn), 3),
                    "fva_mae_vs_naive": 0.0,
                },
                {
                    "model": "hist_gradient_boosting",
                    "split": "chronic_short_test",
                    "rows": int(len(short_test)),
                    "mae": round(s_ml_mae, 3),
                    "rmse": round(float(root_mean_squared_error(sy, sm)), 3),
                    "smape_pct": round(_smape(sy, sm), 3),
                    "fva_mae_vs_naive": round((s_naive_mae - s_ml_mae) / max(s_naive_mae, 1e-9), 4),
                },
            ]
        )

    return df, pd.DataFrame(metrics_rows), model


def run_forecasting(raw_path: Path, out_dir: Path, test_days: int = 14) -> dict[str, Path]:
    lanes_hourly = pd.read_parquet(raw_path)
    featured = build_forecast_features(lanes_hourly)
    scored, metrics, _ = train_and_evaluate_forecasts(featured, ForecastConfig(test_days=test_days))

    out_dir.mkdir(parents=True, exist_ok=True)
    forecasts_path = out_dir / "lanes_forecasts.parquet"
    metrics_path = out_dir / "forecast_metrics.parquet"

    scored.to_parquet(forecasts_path, index=False)
    metrics.to_parquet(metrics_path, index=False)
    return {"lanes_forecasts": forecasts_path, "forecast_metrics": metrics_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train demand forecast baseline and ML model.")
    parser.add_argument("--raw-lanes", type=Path, default=Path("data/raw/lanes_hourly.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--test-days", type=int, default=14)
    args = parser.parse_args()

    outputs = run_forecasting(args.raw_lanes, args.out_dir, test_days=args.test_days)
    for name, path in outputs.items():
        print(f"[OK] {name}: {path}")


if __name__ == "__main__":
    main()