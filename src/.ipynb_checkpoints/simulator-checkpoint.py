from __future__ import annotations

import argparse
import heapq
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SimConfig:
    num_planners: int = 4
    efficiency_factor: float = 0.85
    batch_window_minutes: int = 15
    auto_approve_qa_sample_rate: float = 0.05
    manual_rework_rate_flagged: float = 0.45
    manual_rework_rate_clean: float = 0.04
    batched_rework_rate_flagged: float = 0.12
    batched_rework_rate_clean: float = 0.015
    manual_error_rate_flagged: float = 0.22
    manual_error_rate_clean: float = 0.02
    batched_error_rate_flagged: float = 0.03
    batched_error_rate_clean: float = 0.005
    seed: int = 42


def _priority_rank(priority: str) -> int:
    return {"P1": 0, "P2": 1, "P3": 2}.get(str(priority), 3)


def _simulate_policy(
    scored_df: pd.DataFrame,
    policy: str,
    cfg: SimConfig,
) -> tuple[pd.DataFrame, dict[str, float]]:
    rng = np.random.default_rng(cfg.seed if policy == "manual_fifo" else cfg.seed + 101)
    df = scored_df.copy()
    df["submitted_ts"] = pd.to_datetime(df["submitted_ts"], utc=True)
    df["sla_deadline_ts"] = pd.to_datetime(df["sla_deadline_ts"], utc=True)

    n = len(df)
    start_epoch = df["submitted_ts"].min()
    sub_min = ((df["submitted_ts"] - start_epoch).dt.total_seconds() / 60.0).to_numpy(dtype=np.float64)
    sla_min = ((df["sla_deadline_ts"] - start_epoch).dt.total_seconds() / 60.0).to_numpy(dtype=np.float64)

    est_handle = pd.to_numeric(df["handling_minutes_est"], errors="coerce").fillna(5.0).to_numpy(dtype=np.float64)
    is_flagged = df["is_flagged"].to_numpy(dtype=bool)
    status = df["validation_status"].astype(str).to_numpy()
    prio_ranks = np.array([_priority_rank(p) for p in df["priority"].astype(str)], dtype=int)

    if policy == "manual_fifo":
        effective_handle = est_handle * 1.15
        bypass_mask = np.zeros(n, dtype=bool)
        release_min = sub_min.copy()
        heap_ranks = np.zeros(n, dtype=int)  # pure FIFO among released items
        rework_probs = np.where(is_flagged, cfg.manual_rework_rate_flagged, cfg.manual_rework_rate_clean)
        error_probs = np.where(is_flagged, cfg.manual_error_rate_flagged, cfg.manual_error_rate_clean)
    elif policy == "validated_batched":
        is_auto = status == "AUTO_APPROVE_ELIGIBLE"
        qa_sample = rng.random(n) < cfg.auto_approve_qa_sample_rate
        bypass_mask = is_auto & (~qa_sample)
        effective_handle = np.where(
            bypass_mask,
            0.25,
            np.where(is_flagged, est_handle * 1.25, est_handle * 0.85),
        )
        win = float(max(1, cfg.batch_window_minutes))
        batched_release = np.ceil(sub_min / win) * win
        release_min = np.where(prio_ranks == 0, sub_min, batched_release)
        heap_ranks = prio_ranks
        rework_probs = np.where(is_flagged, cfg.batched_rework_rate_flagged, cfg.batched_rework_rate_clean)
        error_probs = np.where(is_flagged, cfg.batched_error_rate_flagged, cfg.batched_error_rate_clean)
    else:
        raise ValueError(f"Unknown simulation policy: {policy}")

    # Event-driven heap dispatch (no cross-horizon starvation)
    arrival_order = np.argsort(release_min, kind="mergesort")
    server_free = np.full(max(1, cfg.num_planners), float(release_min[arrival_order[0]]) if n > 0 else 0.0, dtype=np.float64)
    server_speed = max(0.1, cfg.efficiency_factor)

    start_times = np.zeros(n, dtype=np.float64)
    finish_times = np.zeros(n, dtype=np.float64)
    wait_minutes = np.zeros(n, dtype=np.float64)
    deploy_minutes = np.zeros(n, dtype=np.float64)

    ready_heap: list[tuple[int, float, int]] = []
    ptr = 0

    while ptr < n or ready_heap:
        srv_idx = int(np.argmin(server_free))
        clock = float(server_free[srv_idx])

        if not ready_heap and ptr < n and float(release_min[arrival_order[ptr]]) > clock:
            clock = float(release_min[arrival_order[ptr]])

        while ptr < n:
            idx = int(arrival_order[ptr])
            arr = float(release_min[idx])
            if arr <= clock:
                heapq.heappush(ready_heap, (int(heap_ranks[idx]), arr, idx))
                ptr += 1
            else:
                break

        _, arr, idx = heapq.heappop(ready_heap)
        svc_start = max(arr, clock)
        svc_dur = float(effective_handle[idx]) / server_speed
        svc_end = svc_start + svc_dur

        server_free[srv_idx] = svc_end
        start_times[idx] = svc_start
        finish_times[idx] = svc_end
        wait_minutes[idx] = max(0.0, svc_start - sub_min[idx])
        deploy_minutes[idx] = max(0.0, svc_end - sub_min[idx])

    rework_flag = rng.random(n) < rework_probs
    error_flag = rng.random(n) < error_probs
    sla_met = finish_times <= sla_min

    events = pd.DataFrame(
        {
            "request_id": df["request_id"].to_numpy(),
            "policy": policy,
            "lane_id": df["lane_id"].to_numpy(),
            "priority": df["priority"].to_numpy(),
            "requester_team": df["requester_team"].to_numpy(),
            "validation_status": status,
            "is_flagged": is_flagged,
            "bypassed_manual": bypass_mask,
            "wait_minutes": np.round(wait_minutes, 2),
            "deploy_minutes": np.round(deploy_minutes, 2),
            "sla_met": sla_met,
            "rework_flag": rework_flag,
            "error_flag": error_flag,
        }
    )

    sub_hr = df["submitted_ts"].dt.floor("h")
    backlog_series = (
        pd.DataFrame({"hr": sub_hr, "wait_min": wait_minutes})
        .groupby("hr", as_index=False)
        .agg(queued_reqs=("wait_min", "count"), mean_wait=("wait_min", "mean"))
    )
    peak_queued_hr = int(backlog_series["queued_reqs"].max()) if not backlog_series.empty else 0

    p1_mask = df["priority"].to_numpy() == "P1"
    summary = {
        "policy": policy,
        "requests": float(n),
        "sla_attainment_pct": round(float(sla_met.mean() * 100.0), 2),
        "p1_sla_attainment_pct": round(float(sla_met[p1_mask].mean() * 100.0), 2) if p1_mask.any() else 0.0,
        "median_deploy_min": round(float(np.median(deploy_minutes)), 2),
        "p95_deploy_min": round(float(np.percentile(deploy_minutes, 95)), 2),
        "rework_rate_pct": round(float(rework_flag.mean() * 100.0), 2),
        "error_rate_pct": round(float(error_flag.mean() * 100.0), 2),
        "bypass_share_pct": round(float(bypass_mask.mean() * 100.0), 2),
        "peak_hourly_queued": float(peak_queued_hr),
    }
    return events, summary


def run_simulation(
    validated_path: Path,
    out_dir: Path,
    cfg: SimConfig | None = None,
) -> dict[str, Path]:
    if cfg is None:
        cfg = SimConfig()

    scored_df = pd.read_parquet(validated_path)
    fifo_events, fifo_sum = _simulate_policy(scored_df, "manual_fifo", cfg)
    batch_events, batch_sum = _simulate_policy(scored_df, "validated_batched", cfg)

    events_all = pd.concat([fifo_events, batch_events], ignore_index=True)
    summary_df = pd.DataFrame([fifo_sum, batch_sum])

    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "sim_events.parquet"
    summary_path = out_dir / "sim_summary.parquet"

    events_all.to_parquet(events_path, index=False)
    summary_df.to_parquet(summary_path, index=False)
    return {"sim_events": events_path, "sim_summary": summary_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate manual FIFO vs validated batched ROC processing.")
    parser.add_argument("--validated", type=Path, default=Path("data/processed/validated_requests.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--planners", type=int, default=4)
    parser.add_argument("--batch-window-min", type=int, default=15)
    args = parser.parse_args()

    cfg = SimConfig(num_planners=args.planners, batch_window_minutes=args.batch_window_min)
    outputs = run_simulation(args.validated, args.out_dir, cfg)
    for name, path in outputs.items():
        print(f"[OK] {name}: {path}")


if __name__ == "__main__":
    main()