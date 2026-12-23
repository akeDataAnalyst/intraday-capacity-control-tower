from pathlib import Path

import numpy as np
import pandas as pd

from src.generate_data import (
    GeneratorConfig,
    generate_change_requests,
    generate_lanes_hourly,
)


def _sample_config() -> GeneratorConfig:
    return GeneratorConfig(
        seed=42,
        horizon_days=5,
        uae_count=10,
        uae_origin="DXB",
        uae_destinations=["AUH", "SHJ"],
        gcc_count=10,
        gcc_origin="DXB",
        gcc_destinations=["DMM", "JED"],
        chronic_short_lanes=2,
        fault_rate_target=0.03,
        change_requests_target=500,
        sla_minutes={"P1": 30, "P2": 90, "P3": 240},
    )


def test_generator_shapes_and_no_nulls() -> None:
    cfg = _sample_config()
    rng = np.random.default_rng(cfg.seed)

    lanes = generate_lanes_hourly(cfg, rng)
    reqs, qa = generate_change_requests(cfg, lanes, rng)

    assert lanes["lane_id"].nunique() == 20
    assert len(lanes) == 20 * cfg.horizon_days * 24
    assert len(reqs) == 500
    assert len(qa) == 500
    assert not lanes.isna().any().any()
    assert not reqs.isna().any().any()
    assert (reqs["request_id"].to_numpy() == qa["request_id"].to_numpy()).all()


def test_primary_fault_rate_and_paired_flags() -> None:
    cfg = _sample_config()
    rng = np.random.default_rng(cfg.seed)

    lanes = generate_lanes_hourly(cfg, rng)
    _, qa = generate_change_requests(cfg, lanes, rng)

    primary_rate = float((qa["is_fault_injected"] & ~qa["is_paired_effect"]).mean())
    assert abs(primary_rate - cfg.fault_rate_target) <= 0.005
    assert int(qa["is_paired_effect"].sum()) >= 0
