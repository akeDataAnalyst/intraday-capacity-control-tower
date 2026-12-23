from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class ValidatorConfig:
    dedup_window_minutes: int = 30
    conflict_window_minutes: int = 15
    sudden_jump_pct_threshold: float = 0.85
    auto_approve_p3_max_delta_pct: float = 0.15
    require_cross_team_conflict: bool = False
    rule_weights: dict[str, float] = None  

    def __post_init__(self) -> None:
        if self.rule_weights is None:
            object.__setattr__(
                self,
                "rule_weights",
                {
                    "OUT_OF_BOUNDS": 0.45,
                    "CONFLICTING_EDIT": 0.30,
                    "DUPLICATE_BURST": 0.25,
                    "SUDDEN_JUMP": 0.25,
                },
            )

    @classmethod
    def from_yaml(cls, path: Path) -> "ValidatorConfig":
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
        val = raw.get("validation", {})
        dedup_win = int(val.get("dedup_window_minutes", 30))
        return cls(
            dedup_window_minutes=dedup_win,
            conflict_window_minutes=int(val.get("conflict_window_minutes", 15)),
            sudden_jump_pct_threshold=float(val.get("sudden_jump_pct_threshold", 0.85)),
            auto_approve_p3_max_delta_pct=float(val.get("auto_approve_p3_max_delta_pct", 0.15)),
            require_cross_team_conflict=bool(val.get("require_cross_team_conflict", False)),
        )


def _attach_lane_context(requests_df: pd.DataFrame, lanes_hourly: pd.DataFrame) -> pd.DataFrame:
    lane_ctx = (
        lanes_hourly[["lane_id", "ts_utc", "capacity", "max_capacity"]]
        .drop_duplicates(subset=["lane_id", "ts_utc"])
        .rename(columns={"ts_utc": "target_hour_ts", "capacity": "lane_capacity"})
    )
    req = requests_df.copy()
    req["submitted_ts"] = pd.to_datetime(req["submitted_ts"], utc=True)
    req["target_hour_ts"] = pd.to_datetime(req["target_hour_ts"], utc=True)

    merged = req.merge(lane_ctx, on=["lane_id", "target_hour_ts"], how="left")
    if merged["max_capacity"].isna().any():
        fallback_max = (
            lanes_hourly.groupby("lane_id", as_index=False)["max_capacity"]
            .max()
            .rename(columns={"max_capacity": "fallback_max_cap"})
        )
        merged = merged.merge(fallback_max, on="lane_id", how="left")
        merged["max_capacity"] = merged["max_capacity"].fillna(merged["fallback_max_cap"]).fillna(200.0)
        merged = merged.drop(columns=["fallback_max_cap"])

    merged["lane_capacity"] = merged["lane_capacity"].fillna(merged["max_capacity"] * 0.5)
    return merged


def _check_bounds(df: pd.DataFrame) -> pd.Series:
    delta = pd.to_numeric(df["requested_delta"], errors="coerce")
    delta_arr = delta.to_numpy(dtype=np.float64)
    cap_arr = df["lane_capacity"].to_numpy(dtype=np.float64)
    max_cap_arr = df["max_capacity"].to_numpy(dtype=np.float64)

    non_finite = ~np.isfinite(delta_arr)
    projected = cap_arr + np.nan_to_num(delta_arr, nan=0.0)
    below_zero = projected < 0.0
    above_max = projected > max_cap_arr
    extreme_delta = np.abs(np.nan_to_num(delta_arr, nan=0.0)) > (max_cap_arr * 2.0)
    return pd.Series(non_finite | below_zero | above_max | extreme_delta, index=df.index)


def _check_duplicates(df: pd.DataFrame, window_minutes: int) -> pd.Series:
    work = df[
        ["lane_id", "target_hour_ts", "requester_team", "change_type", "requested_delta", "submitted_ts"]
    ].copy()
    work["delta_rounded"] = pd.to_numeric(work["requested_delta"], errors="coerce").round(1)
    work = work.sort_values("submitted_ts")

    grp_cols = ["lane_id", "target_hour_ts", "requester_team", "change_type", "delta_rounded"]
    prev_ts = work.groupby(grp_cols, dropna=False)["submitted_ts"].shift(1)
    delta_min = (work["submitted_ts"] - prev_ts).dt.total_seconds() / 60.0
    dup_flags = ((delta_min >= 0.0) & (delta_min <= float(window_minutes))).fillna(False)
    return pd.Series(dup_flags.to_numpy(dtype=bool), index=work.index).reindex(df.index, fill_value=False)


def _check_conflicts(
    df: pd.DataFrame,
    window_minutes: int = 15,
    require_cross_team: bool = False,
) -> pd.Series:
    work = df[
        ["lane_id", "target_hour_ts", "submitted_ts", "requester_team", "change_type", "requested_delta"]
    ].copy()
    delta = pd.to_numeric(work["requested_delta"], errors="coerce").fillna(0.0)
    work["direction"] = np.where(
        (work["change_type"] == "CANCEL") | (delta < 0),
        -1,
        np.where(delta > 0, 1, 0),
    )
    work = work[work["direction"] != 0].sort_values("submitted_ts")
    if work.empty:
        return pd.Series(False, index=df.index)

    flagged = pd.Series(False, index=df.index)
    for (_, _), grp in work.groupby(["lane_id", "target_hour_ts"], sort=False):
        if grp["direction"].nunique() < 2:
            continue
        ts = grp["submitted_ts"].to_numpy()
        dirs = grp["direction"].to_numpy()
        teams = grp["requester_team"].astype(str).to_numpy()

        diff_min = np.abs((ts[:, None] - ts[None, :]) / np.timedelta64(1, "m"))
        opp_dir = dirs[:, None] != dirs[None, :]
        pair_mask = opp_dir & (diff_min <= float(window_minutes))
        if require_cross_team:
            pair_mask = pair_mask & (teams[:, None] != teams[None, :])

        conflict_mask = pair_mask.any(axis=1)
        flagged.loc[grp.index[conflict_mask]] = True

    return flagged


def _check_sudden_jump(df: pd.DataFrame, threshold_pct: float) -> pd.Series:
    delta_abs = pd.to_numeric(df["requested_delta"], errors="coerce").abs().to_numpy(dtype=np.float64)
    denom = np.maximum(df["lane_capacity"].to_numpy(dtype=np.float64), 1.0)
    jump_ratio = np.nan_to_num(delta_abs, nan=0.0) / denom
    return pd.Series(jump_ratio > float(threshold_pct), index=df.index)


def validate_requests(
    requests_df: pd.DataFrame,
    lanes_hourly: pd.DataFrame,
    cfg: ValidatorConfig | None = None,
) -> pd.DataFrame:
    if cfg is None:
        cfg = ValidatorConfig()

    scored = _attach_lane_context(requests_df, lanes_hourly)

    bounds_flag = _check_bounds(scored)
    dup_flag = _check_duplicates(scored, cfg.dedup_window_minutes)
    conflict_flag = _check_conflicts(
        scored,
        window_minutes=cfg.conflict_window_minutes,
        require_cross_team=cfg.require_cross_team_conflict,
    )
    jump_flag = _check_sudden_jump(scored, cfg.sudden_jump_pct_threshold)

    flag_matrix = pd.DataFrame(
        {
            "OUT_OF_BOUNDS": bounds_flag,
            "CONFLICTING_EDIT": conflict_flag,
            "DUPLICATE_BURST": dup_flag,
            "SUDDEN_JUMP": jump_flag,
        },
        index=scored.index,
    )

    risk_scores = np.zeros(len(scored), dtype=np.float64)
    for rule_name, weight in cfg.rule_weights.items():
        if rule_name in flag_matrix.columns:
            mask = flag_matrix[rule_name].to_numpy(dtype=bool)
            risk_scores += np.where(mask, float(weight), 0.0)

    rule_lists: list[list[str]] = [
        [col for col, hit in zip(flag_matrix.columns, row) if hit]
        for row in flag_matrix.itertuples(index=False)
    ]

    scored["rule_flags"] = ["|".join(r) if r else "NONE" for r in rule_lists]
    scored["flag_count"] = [len(r) for r in rule_lists]
    scored["is_flagged"] = scored["flag_count"] > 0
    scored["risk_score"] = np.round(np.clip(risk_scores, 0.0, 1.0), 3)

    delta_num = pd.to_numeric(scored["requested_delta"], errors="coerce").fillna(0.0)
    scored["proposed_capacity_after"] = np.round(scored["lane_capacity"] + delta_num, 2)

    delta_pct = delta_num.abs() / np.maximum(scored["lane_capacity"], 1.0)
    auto_ok = (
        (~scored["is_flagged"])
        & (scored["priority"] == "P3")
        & (delta_pct <= cfg.auto_approve_p3_max_delta_pct)
    )

    scored["validation_status"] = np.where(
        scored["is_flagged"],
        "HOLD_REVIEW",
        np.where(auto_ok, "AUTO_APPROVE_ELIGIBLE", "PASS"),
    )
    return scored


def summarize_against_qa(
    scored_df: pd.DataFrame,
    qa_df: pd.DataFrame,
    primary_only: bool = False,
) -> dict[str, float]:
    cols = ["request_id", "is_fault_injected"]
    if "is_paired_effect" in qa_df.columns:
        cols.append("is_paired_effect")

    joined = scored_df[["request_id", "is_flagged"]].merge(qa_df[cols], on="request_id", how="inner")
    y_true = joined["is_fault_injected"].to_numpy(dtype=bool)
    if primary_only and "is_paired_effect" in joined.columns:
        y_true = y_true & (~joined["is_paired_effect"].to_numpy(dtype=bool))

    y_pred = joined["is_flagged"].to_numpy(dtype=bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def run_validation(
    requests_path: Path,
    lanes_path: Path,
    config_path: Path,
    out_dir: Path,
) -> Path:
    req_df = pd.read_parquet(requests_path)
    lanes_df = pd.read_parquet(lanes_path)
    cfg = ValidatorConfig.from_yaml(config_path)

    scored = validate_requests(req_df, lanes_df, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "validated_requests.parquet"
    scored.to_parquet(out_path, index=False)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate change requests against capacity rules.")
    parser.add_argument("--requests", type=Path, default=Path("data/raw/change_requests.parquet"))
    parser.add_argument("--lanes", type=Path, default=Path("data/raw/lanes_hourly.parquet"))
    parser.add_argument("--config", type=Path, default=Path("config/lanes_gcc.yml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    out_path = run_validation(args.requests, args.lanes, args.config, args.out_dir)
    print(f"[OK] validated_requests: {out_path}")


if __name__ == "__main__":
    main()