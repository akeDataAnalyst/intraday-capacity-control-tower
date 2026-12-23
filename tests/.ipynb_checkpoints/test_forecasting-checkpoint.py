import numpy as np
import pandas as pd

from src.forecasting import (
    ForecastConfig,
    build_forecast_features,
    train_and_evaluate_forecasts,
)


def _synthetic_lanes_hourly(days: int = 24, n_lanes: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    ts = pd.date_range("2026-09-01 00:00:00", periods=days * 24, freq="h", tz="UTC")
    frames = []
    for i in range(n_lanes):
        base = 50.0 + i * 5.0
        daily = 8.0 * np.sin(2 * np.pi * ts.hour / 24.0)
        weekly = 6.0 * (ts.dayofweek.isin([4, 5]).astype(float))
        demand = np.maximum(5.0, base + daily + weekly + rng.normal(0, 1.5, size=len(ts)))
        frames.append(
            pd.DataFrame(
                {
                    "lane_id": f"DXB-TEST-{i:02d}",
                    "corridor_type": "uae_spoke" if i % 2 == 0 else "gcc_cross_border",
                    "is_chronic_short": i == 0,
                    "ts_utc": ts,
                    "hour_of_day": ts.hour,
                    "day_of_week": ts.dayofweek,
                    "is_weekend": ts.dayofweek.isin([4, 5]),
                    "is_promo": False,
                    "base_capacity": base,
                    "capacity": np.full(len(ts), base + 4.0),
                    "forecast_demand": np.round(demand, 2),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_forecast_features_and_positive_fva() -> None:
    lanes = _synthetic_lanes_hourly(days=24, n_lanes=4)
    feat = build_forecast_features(lanes)
    scored, metrics, _ = train_and_evaluate_forecasts(feat, ForecastConfig(test_days=5, max_iter=80))

    assert len(scored) == len(lanes)
    assert int(scored["forecast_ml"].isna().sum()) == 0

    overall_ml = metrics[
        (metrics["model"] == "hist_gradient_boosting") & (metrics["split"] == "last_5d")
    ].iloc[0]
    assert float(overall_ml["fva_mae_vs_naive"]) > 0.0
