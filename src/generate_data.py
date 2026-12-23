from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int
    horizon_days: int
    uae_count: int
    uae_origin: str
    uae_destinations: list[str]
    gcc_count: int
    gcc_origin: str
    gcc_destinations: list[str]
    chronic_short_lanes: int
    fault_rate_target: float
    change_requests_target: int
    sla_minutes: dict[str, int]
    start_ts_utc: str = "2026-09-01 00:00:00"

    @classmethod
    def from_yaml(cls, path: Path) -> "GeneratorConfig":
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
        lanes = raw["lanes"]
        uae = lanes["uae_spokes"]
        gcc = lanes["gcc_cross_border"]
        return cls(
            seed=int(raw["seed"]),
            horizon_days=int(raw["horizon_days"]),
            uae_count=int(uae["count"]),
            uae_origin=str(uae["origin"]),
            uae_destinations=[str(x) for x in uae["destinations"]],
            gcc_count=int(gcc["count"]),
            gcc_origin=str(gcc["origin"]),
            gcc_destinations=[str(x) for x in gcc["destinations"]],
            chronic_short_lanes=int(raw["chronic_short_lanes"]),
            fault_rate_target=float(raw["fault_rate_target"]),
            change_requests_target=int(raw["change_requests_target"]),
            sla_minutes={k: int(v) for k, v in raw["sla_minutes"].items()},
            start_ts_utc=str(raw.get("start_ts_utc", "2026-09-01 00:00:00")),
        )


def build_lane_catalog(cfg: GeneratorConfig, rng: np.random.Generator) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for i in range(1, cfg.uae_count + 1):
        dest = cfg.uae_destinations[(i - 1) % len(cfg.uae_destinations)]
        base_cap = float(rng.integers(45, 95))
        rows.append(
            {
                "lane_id": f"{cfg.uae_origin}-{dest}-{i:02d}",
                "origin": cfg.uae_origin,
                "destination": dest,
                "corridor_type": "uae_spoke",
                "base_capacity": base_cap,
                "max_capacity": round(base_cap * 1.8, 1),
            }
        )

    for i in range(1, cfg.gcc_count + 1):
        dest = cfg.gcc_destinations[(i - 1) % len(cfg.gcc_destinations)]
        base_cap = float(rng.integers(25, 65))
        rows.append(
            {
                "lane_id": f"{cfg.gcc_origin}-{dest}-{i:02d}",
                "origin": cfg.gcc_origin,
                "destination": dest,
                "corridor_type": "gcc_cross_border",
                "base_capacity": base_cap,
                "max_capacity": round(base_cap * 1.7, 1),
            }
        )

    lanes_df = pd.DataFrame(rows)
    short_idx = rng.choice(lanes_df.index, size=min(cfg.chronic_short_lanes, len(lanes_df)), replace=False)
    lanes_df["is_chronic_short"] = False
    lanes_df.loc[short_idx, "is_chronic_short"] = True
    return lanes_df


def generate_lanes_hourly(cfg: GeneratorConfig, rng: np.random.Generator) -> pd.DataFrame:
    lanes_df = build_lane_catalog(cfg, rng)
    n_hours = cfg.horizon_days * 24
    ts_index = pd.date_range(cfg.start_ts_utc, periods=n_hours, freq="h", tz="UTC")

    promo_starts = [240, 960, 1680]
    promo_hours = np.zeros(n_hours, dtype=bool)
    for start in promo_starts:
        promo_hours[start : min(n_hours, start + 72)] = True

    hourly_curve = 0.82 + 0.28 * np.sin((np.arange(24) - 6) * np.pi / 12.0)
    hourly_curve = np.clip(hourly_curve, 0.65, 1.25)

    frames: list[pd.DataFrame] = []
    for lane in lanes_df.itertuples(index=False):
        tod_mult = np.tile(hourly_curve, cfg.horizon_days)
        dow = ts_index.dayofweek.to_numpy()
        weekend_mult = np.where((dow == 4) | (dow == 5), 1.16, 1.0)
        promo_mult = np.where(promo_hours, 1.22, 1.0)
        short_mult = 1.28 if lane.is_chronic_short else 1.0

        capacity = np.round(
            lane.base_capacity * (0.95 + 0.08 * np.sin(np.arange(n_hours) / 48.0 + lane.base_capacity))
        )
        capacity = np.clip(capacity, 10.0, lane.max_capacity)

        noise = rng.normal(loc=1.0, scale=0.09, size=n_hours)
        forecast_demand = np.maximum(
            1.0,
            np.round(lane.base_capacity * tod_mult * weekend_mult * promo_mult * short_mult * noise, 1),
        )
        booked_noise = rng.normal(loc=0.96, scale=0.07, size=n_hours)
        booked_volume = np.maximum(0.0, np.round(forecast_demand * booked_noise, 1))

        frames.append(
            pd.DataFrame(
                {
                    "lane_id": lane.lane_id,
                    "origin": lane.origin,
                    "destination": lane.destination,
                    "corridor_type": lane.corridor_type,
                    "max_capacity": lane.max_capacity,
                    "is_chronic_short": lane.is_chronic_short,
                    "ts_utc": ts_index,
                    "hour_of_day": ts_index.hour,
                    "day_of_week": dow,
                    "is_weekend": (dow == 4) | (dow == 5),
                    "is_promo": promo_hours,
                    "base_capacity": lane.base_capacity,
                    "capacity": capacity,
                    "forecast_demand": forecast_demand,
                    "booked_volume": booked_volume,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def generate_change_requests(
    cfg: GeneratorConfig,
    lanes_hourly: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_req = cfg.change_requests_target
    teams = ["FC_OPS", "SORT_CENTER", "LINEHAUL_TRIG", "CARRIER_MGMT", "PROMO_DESK"]
    change_types = ["ADD", "CANCEL", "REROUTE", "RESIZE"]
    priorities = ["P1", "P2", "P3"]
    prio_probs = [0.18, 0.42, 0.40]

    hour_weights = np.ones(24, dtype=float)
    hour_weights[[22, 23, 0, 1, 2, 3, 4]] = 2.1
    hour_weights /= hour_weights.sum()

    unique_ts = lanes_hourly["ts_utc"].drop_duplicates().sort_values().reset_index(drop=True)
    ts_weights = hour_weights[unique_ts.dt.hour.to_numpy()].astype(float)
    ts_weights /= ts_weights.sum()

    lane_ids = lanes_hourly["lane_id"].unique()
    short_arr = np.array(sorted(lanes_hourly.loc[lanes_hourly["is_chronic_short"], "lane_id"].unique()))

    chosen_lane = rng.choice(lane_ids, size=n_req)
    short_mask = rng.random(n_req) < 0.25
    if len(short_arr) > 0:
        chosen_lane[short_mask] = rng.choice(short_arr, size=int(short_mask.sum()))

    target_hour_ts = pd.to_datetime(rng.choice(unique_ts.to_numpy(), size=n_req, p=ts_weights), utc=True)
    lead_hours = rng.integers(1, 13, size=n_req)
    submitted_ts = (
        target_hour_ts
        - pd.to_timedelta(lead_hours, unit="h")
        + pd.to_timedelta(rng.integers(0, 55, size=n_req), unit="m")
    )

    chosen_type = rng.choice(change_types, size=n_req, p=[0.42, 0.16, 0.18, 0.24])
    chosen_prio = rng.choice(priorities, size=n_req, p=prio_probs)
    chosen_team = rng.choice(teams, size=n_req)

    base_delta = rng.normal(loc=4.0, scale=6.0, size=n_req)
    requested_delta = np.where(
        chosen_type == "CANCEL",
        -np.abs(np.round(base_delta, 1)),
        np.round(np.maximum(1.0, np.abs(base_delta)), 1),
    )

    sla_minutes = np.array([cfg.sla_minutes[p] for p in chosen_prio], dtype=int)
    sla_deadline_ts = submitted_ts + pd.to_timedelta(sla_minutes, unit="m")

    req_df = pd.DataFrame(
        {
            "request_id": [f"CR-{i:06d}" for i in range(1, n_req + 1)],
            "submitted_ts": submitted_ts,
            "lane_id": chosen_lane,
            "target_hour_ts": target_hour_ts,
            "requester_team": chosen_team,
            "change_type": chosen_type,
            "requested_delta": requested_delta,
            "priority": chosen_prio,
            "sla_minutes": sla_minutes,
            "sla_deadline_ts": sla_deadline_ts,
            "handling_minutes_est": np.round(rng.uniform(2.5, 11.0, size=n_req), 2),
        }
    )

    n_faults = max(1, int(round(n_req * cfg.fault_rate_target)))
    fault_indices = rng.choice(req_df.index, size=n_faults, replace=False)
    fault_types = ["OUT_OF_BOUNDS", "DUPLICATE_BURST", "CONFLICTING_EDIT", "SUDDEN_JUMP"]
    assigned_faults = rng.choice(fault_types, size=n_faults)

    labels = np.array(["CLEAN"] * n_req, dtype=object)
    paired_mask = np.zeros(n_req, dtype=bool)

    for idx, ftype in zip(fault_indices, assigned_faults):
        labels[idx] = ftype
        if ftype == "OUT_OF_BOUNDS":
            req_df.at[idx, "requested_delta"] = -999.0 if rng.random() < 0.5 else 5000.0
        elif ftype == "SUDDEN_JUMP":
            req_df.at[idx, "requested_delta"] = float(req_df.at[idx, "requested_delta"]) * 12.0
        elif ftype == "DUPLICATE_BURST" and idx + 1 < n_req:
            req_df.at[idx + 1, "lane_id"] = req_df.at[idx, "lane_id"]
            req_df.at[idx + 1, "target_hour_ts"] = req_df.at[idx, "target_hour_ts"]
            req_df.at[idx + 1, "requester_team"] = req_df.at[idx, "requester_team"]
            req_df.at[idx + 1, "change_type"] = req_df.at[idx, "change_type"]
            req_df.at[idx + 1, "requested_delta"] = req_df.at[idx, "requested_delta"]
            req_df.at[idx + 1, "submitted_ts"] = req_df.at[idx, "submitted_ts"] + pd.Timedelta(minutes=5)
            req_df.at[idx + 1, "sla_deadline_ts"] = req_df.at[idx + 1, "submitted_ts"] + pd.to_timedelta(
                int(req_df.at[idx + 1, "sla_minutes"]), unit="m"
            )
            if labels[idx + 1] == "CLEAN":
                labels[idx + 1] = "DUPLICATE_BURST"
                paired_mask[idx + 1] = True
        elif ftype == "CONFLICTING_EDIT" and idx + 1 < n_req:
            req_df.at[idx + 1, "lane_id"] = req_df.at[idx, "lane_id"]
            req_df.at[idx + 1, "target_hour_ts"] = req_df.at[idx, "target_hour_ts"]
            req_df.at[idx + 1, "submitted_ts"] = req_df.at[idx, "submitted_ts"] + pd.Timedelta(minutes=8)
            req_df.at[idx + 1, "sla_deadline_ts"] = req_df.at[idx + 1, "submitted_ts"] + pd.to_timedelta(
                int(req_df.at[idx + 1, "sla_minutes"]), unit="m"
            )
            req_df.at[idx + 1, "change_type"] = "CANCEL" if req_df.at[idx, "change_type"] != "CANCEL" else "ADD"
            req_df.at[idx + 1, "requested_delta"] = -abs(float(req_df.at[idx, "requested_delta"]))
            if labels[idx + 1] == "CLEAN":
                labels[idx + 1] = "CONFLICTING_EDIT"
                paired_mask[idx + 1] = True

    qa_df = pd.DataFrame(
        {
            "request_id": req_df["request_id"],
            "is_fault_injected": labels != "CLEAN",
            "is_paired_effect": paired_mask,
            "injected_fault_type": labels,
        }
    )

    req_df = req_df.sort_values("submitted_ts").reset_index(drop=True)
    qa_df = qa_df.set_index("request_id").loc[req_df["request_id"]].reset_index()
    return req_df, qa_df


def run_generation(config_path: Path, raw_dir: Path) -> dict[str, Path]:
    cfg = GeneratorConfig.from_yaml(config_path)
    rng = np.random.default_rng(cfg.seed)

    raw_dir.mkdir(parents=True, exist_ok=True)
    lanes_hourly = generate_lanes_hourly(cfg, rng)
    requests_df, qa_df = generate_change_requests(cfg, lanes_hourly, rng)

    lanes_path = raw_dir / "lanes_hourly.parquet"
    requests_path = raw_dir / "change_requests.parquet"
    qa_path = raw_dir / "fault_labels_qa.parquet"

    lanes_hourly.to_parquet(lanes_path, index=False)
    requests_df.to_parquet(requests_path, index=False)
    qa_df.to_parquet(qa_path, index=False)

    return {
        "lanes_hourly": lanes_path,
        "change_requests": requests_path,
        "fault_labels_qa": qa_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate seeded synthetic GCC capacity data.")
    parser.add_argument("--config", type=Path, default=Path("config/lanes_gcc.yml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    outputs = run_generation(args.config, args.out_dir)
    for name, path in outputs.items():
        print(f"[OK] {name}: {path}")


if __name__ == "__main__":
    main()
