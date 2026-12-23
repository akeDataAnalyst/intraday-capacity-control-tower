from pathlib import Path

import pandas as pd

from src.simulator import SimConfig, run_simulation


def test_simulator_heap_dispatch_no_starvation(tmp_path: Path) -> None:
    base = pd.Timestamp("2026-09-01 00:00:00", tz="UTC")
    rows = []
    for i in range(600):
        sub = base + pd.Timedelta(minutes=i * 10)
        prio = "P1" if i % 5 == 0 else ("P2" if i % 2 == 0 else "P3")
        status = (
            "AUTO_APPROVE_ELIGIBLE"
            if (prio == "P3" and i % 3 == 0)
            else ("HOLD_REVIEW" if i % 15 == 0 else "PASS")
        )
        sla_min = 30 if prio == "P1" else (90 if prio == "P2" else 240)
        rows.append(
            {
                "request_id": f"CR-{i:04d}",
                "submitted_ts": sub,
                "sla_deadline_ts": sub + pd.Timedelta(minutes=sla_min),
                "lane_id": "DXB-DMM-31",
                "requester_team": "FC_OPS",
                "priority": prio,
                "validation_status": status,
                "is_flagged": status == "HOLD_REVIEW",
                "handling_minutes_est": 4.0,
            }
        )

    validated_path = tmp_path / "validated_requests.parquet"
    pd.DataFrame(rows).to_parquet(validated_path, index=False)

    outputs = run_simulation(validated_path, tmp_path, SimConfig(num_planners=4, batch_window_minutes=15))
    summary = pd.read_parquet(outputs["sim_summary"]).set_index("policy")

    fifo_med = float(summary.loc["manual_fifo", "median_deploy_min"])
    batch_med = float(summary.loc["validated_batched", "median_deploy_min"])
    assert batch_med < fifo_med * 3.0
    assert float(summary.loc["validated_batched", "sla_attainment_pct"]) >= 80.0
    assert float(summary.loc["validated_batched", "rework_rate_pct"]) < float(
        summary.loc["manual_fifo", "rework_rate_pct"]
    )
    assert float(summary.loc["validated_batched", "error_rate_pct"]) < float(
        summary.loc["manual_fifo", "error_rate_pct"]
    )
