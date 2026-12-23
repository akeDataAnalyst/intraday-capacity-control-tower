import numpy as np
import pandas as pd

from src.validator import ValidatorConfig, summarize_against_qa, validate_requests


def _fixture_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ts = pd.date_range("2026-09-01 00:00:00", periods=48, freq="h", tz="UTC")
    lanes = pd.DataFrame(
        {
            "lane_id": ["DXB-SHJ-01"] * len(ts),
            "ts_utc": ts,
            "capacity": [60.0] * len(ts),
            "max_capacity": [120.0] * len(ts),
        }
    )

    base_sub = pd.Timestamp("2026-09-01 06:00:00", tz="UTC")
    target = pd.Timestamp("2026-09-01 12:00:00", tz="UTC")
    reqs = pd.DataFrame(
        {
            "request_id": ["CR-1", "CR-2", "CR-3", "CR-4"],
            "submitted_ts": [
                base_sub,
                base_sub + pd.Timedelta(minutes=5),
                base_sub + pd.Timedelta(minutes=30),
                base_sub + pd.Timedelta(minutes=60),
            ],
            "lane_id": ["DXB-SHJ-01"] * 4,
            "target_hour_ts": [target] * 4,
            "requester_team": ["FC_OPS", "FC_OPS", "PROMO_DESK", "LINEHAUL_TRIG"],
            "change_type": ["ADD", "ADD", "CANCEL", "RESIZE"],
            "requested_delta": [5.0, 5.0, -999.0, 4.0],
            "priority": ["P2", "P2", "P1", "P3"],
            "sla_minutes": [90, 90, 30, 240],
            "sla_deadline_ts": [
                base_sub + pd.Timedelta(minutes=90),
                base_sub + pd.Timedelta(minutes=95),
                base_sub + pd.Timedelta(minutes=60),
                base_sub + pd.Timedelta(minutes=300),
            ],
            "handling_minutes_est": [4.0, 4.0, 6.0, 3.0],
        }
    )
    qa = pd.DataFrame(
        {
            "request_id": ["CR-1", "CR-2", "CR-3", "CR-4"],
            "is_fault_injected": [False, True, True, False],
            "is_paired_effect": [False, True, False, False],
        }
    )
    return reqs, lanes, qa


def test_validator_flags_and_auto_approve_invariant() -> None:
    reqs, lanes, qa = _fixture_data()
    scored = validate_requests(reqs, lanes, ValidatorConfig())

    by_id = scored.set_index("request_id")
    assert bool(by_id.loc["CR-2", "is_flagged"]) is True
    assert bool(by_id.loc["CR-3", "is_flagged"]) is True

    auto_rows = scored[scored["validation_status"] == "AUTO_APPROVE_ELIGIBLE"]
    assert int(auto_rows["is_flagged"].sum()) == 0

    metrics = summarize_against_qa(scored, qa, primary_only=False)
    assert metrics["tp"] >= 1.0
