# **Intra-Day Transportation Capacity Control Tower**
[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-brightgreen)](https://intraday-capacity-control-tower-byqfscqu5jmdtxkwmucyts.streamlit.app/)

---

## **Problem**

Middle-mile linehaul capacity management across GCC and UAE corridors (`60` lanes, `129,600` lane-hours, `20,000` change requests) faces three operational bottlenecks aligned with high-velocity transportation planning:
* **Reactive demand visibility:** Baseline seasonal heuristics lag intra-day and promo-driven volume shifts, particularly on chronic-short lanes (`DXB-DMM-31`, `DXB-JED-16`, `DXB-KWI-25`, `DXB-SHJ-22`).
* **Unvalidated change-request intake:** Manual review of all incoming edits consumes planner bandwidth while allowing bounds violations, duplicate bursts, conflicting edits, and sudden jumps to degrade execution accuracy.
* **Suboptimal queue dispatch:** First-in-first-out manual processing drives elevated rework (`5.44%`) and error (`2.83%`) rates, whereas naive global priority sorting starves `P2`/`P3` requests across long horizons.


---    
## **Solution**

An end-to-end **Intra-Day Transportation Capacity Control Tower** integrating leakage-free demand forecasting, deterministic rule-engine validation, event-driven min-heap simulation, and a Streamlit operations dashboard:
* **Demand & Capacity Forecasting (`src/forecasting.py`):** Trains `HistGradientBoostingRegressor` with lag/rolling features against `seasonal_naive_168h`, persisting `data/processed/lanes_forecasts.parquet` (`129,600 x 28`, `0` nulls) and `data/processed/forecast_metrics.parquet` (`0.4037` overall 14d FVA; `0.4109` FVA on chronic-short lanes).
* **Deterministic Rule-Engine Triage (`src/validator.py`):** Screens all `20,000` change requests across bounds, duplicate bursts, conflict windows, and sudden jumps—classifying `13,948` `PASS`, `5,335` `AUTO_APPROVE_ELIGIBLE` (`0` flagged rows), and `717` `HOLD_REVIEW` (`0.8968` precision / `0.8063` F1 on `ALL_TAGGED`; `0.5847` F1 on `PRIMARY_ONLY`).
* **Event-Driven Queue Simulation (`src/simulator.py`):** Benchmarks `manual_fifo` vs. `validated_batched` (`4` planners, `15`-min batch window) using `heapq` dispatch with immediate `P1` routing and batched `P2`/`P3` release windows, exporting `data/processed/sim_summary.parquet` and `data/processed/sim_events.parquet`.
* **Verification & Control Tower UI (`tests/`, `app.py`):** Validates data invariants, FVA gains, rule-engine accuracy, and non-starvation via `pytest` (`test_forecasting.py`, `test_generator.py`, `test_simulator.py`, `test_validator.py`) and serves interactive views for capacity gaps, `HOLD_REVIEW` queues, and policy trade-offs.

---

## **Tech Stack Used**

* **Languages & Data:** `Python`, `pandas`, `numpy`, `pyarrow` (`Parquet`), `PyYAML`
* **Modeling & Simulation:** `scikit-learn` (`HistGradientBoostingRegressor`), deterministic rule engine, `heapq` discrete-event queue simulation
* **Visualization & App:** `Streamlit`, `Plotly`
* **Testing & Tooling:** `pytest`, `Jupyter` notebooks, `Git`

---

## **Recommendations**

* **Deploy gated batching with auto-approval:** Route `AUTO_APPROVE_ELIGIBLE` traffic (`25.24%` overall manual bypass; `94.62%` within eligible volume) with a `5%` QA sample while keeping `P1` dispatch immediate (`6.80` min median deploy), reducing rework from `5.44%` to `1.86%` (`-3.58` pts) and errors from `2.83%` to `0.56%` (`-2.27` pts) while preserving `100.00%` SLA attainment.
* **Prioritize chronic-short corridor monitoring:** Track `gap_ml` and `HOLD_REVIEW` queues on `DXB-DMM-31`, `DXB-JED-16`, `DXB-KWI-25`, and `DXB-SHJ-22`, where `HistGradientBoosting` cuts 14d `MAE` from `6.973` to `4.107` (`0.4109` FVA) and validated batching lowers error rates below `0.90%`.
* **Close remaining rule-engine blind spots:** Refine duplicate-burst windows and conflict thresholds to capture missed primary faults (`0.5847` `PRIMARY_ONLY` F1 vs. `0.8063` `ALL_TAGGED` F1) without inflating `HOLD_REVIEW` false positives.
* **Extend with stressed-capacity & SQL shift-handoff views:** Add `2–3` planner / promo-burst stress presets in `src/simulator.py` to quantify SLA protection under night-shift or peak constraints alongside the `+1.42` min median (`9.28` -> `10.70` min) and `+6.42` min p95 (`14.50` -> `20.92` min) batching trade-off, and expose SQL/CSV shift-handoff summaries from `data/processed/*.parquet`.
* **Maintain fast local CI checks:** Run `python -m pytest --import-mode=importlib` with scoped `testpaths` (`tests/test_validator.py`, `tests/test_simulator.py`, `tests/test_forecasting.py`, `tests/test_generator.py`) to prevent cold-collection overhead.

--- 

### **Developed by Aklilu Abera Dana | Supply Chain Data Analyst** 
