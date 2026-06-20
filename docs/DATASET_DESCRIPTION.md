# Green Data Center VPP Benchmark Dataset (2019, 15-minute)

## Purpose

This package builds a research-ready benchmark for the thesis topic **Green Data Center based Virtual Power Plant Construction and Operation Methods using Reinforcement Learning**. It is designed for RL/Safe-SAC, rule-based, MPC, and ablation experiments involving data-center load, cooling flexibility, battery storage, local PV, German grid price/load signals, carbon-aware operation, and VPP demand-response events.

## Dataset status

This is a **hybrid real/simulated benchmark**, not a measured single-site VPP dataset. It combines real or dataset-provided time-series layers with transparent generated variables where public VPP dispatch data are unavailable.

## Main output

- `data/green_dc_vpp_2019_15min.csv` — full 2019 dataset at 15-minute resolution.
- `data/green_dc_vpp_2019_15min.csv.gz` — compressed copy.
- `data/green_dc_vpp_sample_7days.csv` — small sample for quick testing.
- `docs/data_dictionary.csv` — column definitions.
- `docs/source_provenance.csv` — source table.
- `docs/data_quality_summary.csv` — missingness/statistics summary.
- `docs/battery_and_system_assumptions.json` — battery/PV/system assumptions.
- `scripts/build_green_dc_vpp_dataset.py` — generation script copied for reproducibility.

## Basic statistics

| Item | Value |
|---|---:|
| Rows | 35,040 |
| Resolution | 15 minutes |
| Start | 2019-01-01 00:00:00 |
| End | 2019-12-31 23:45:00 |
| Mean total data-center load | 506.89 kW |
| Max total data-center load | 1024.06 kW |
| Mean local PV | 96.44 kW |
| Max local PV | 610.50 kW |
| Mean market price | 37.67 EUR/MWh |
| DR intervals | 416 intervals |
| DR duration | 104.0 hours |
| Grid import contract limit | 703.28 kW |

## Existing data used

1. **NLR GenAI whole-facility profile** from `data.zip`  
   Used file: `03_whole-facility_profiles/inference/simulated_data/inference_1MW_283nodes_40u_power.csv`.  
   Used for `P_IT_kW` and `ai_utilization` after 1-minute to 15-minute resampling.

2. **OPSD Germany grid/market data** from `time_series_60min_singleindex.csv`  
   Used Germany 2019 columns for grid load, load forecast, solar generation/profile, wind generation, and day-ahead price.  
   Used for `grid_load_MW`, `Ppv_kW`, `price_*`, renewable share, and carbon proxy.

3. **Cold-source control dataset** from `archive.zip`  
   Used file: `cold_source_control_dataset.csv`.  
   Used for cooling/thermal patterns: ambient temperature, inlet/outlet temperatures, cooling action labels, chiller/AHU usage, and modeled cooling ratio.

4. **Static data-center country table** from `archive (1).zip`  
   Used for background/context only, not row-level time-series construction.

5. **Auxiliary mixed dataset** from `dataset.zip`  
   Contains weather, mixed dispatch, generation-by-fuel, and NASA battery data. These are not directly merged into the row-level benchmark because their timestamps do not align with the main 2019 benchmark. They are recommended for later weather/COP and battery degradation model extensions.

## Built/generated variables

The following variables are generated because public measured VPP dispatch events are not included in the uploaded data:

- `P_cooling_kW`: modeled from NLR IT load and cold-source cooling/ambient patterns.
- `P_other_kW`: modeled as 5% of IT load.
- `Ppv_kW`: OPSD German solar profile scaled to a 1000 kWp local PV plant.
- `carbon_gCO2_per_kWh_proxy`: generated from German wind+solar share; this is a carbon proxy, not measured carbon intensity.
- `Pgrid_ref_kW`: generated VPP reference from trailing smoothed no-battery grid import and contract cap.
- `DR_active`: generated on high-price/high-grid-load days from 16:00 to 18:00 UTC.
- `DR_import_limit_kW`: generated feasible DR import limit based on baseline import and battery power capability.
- forecast columns: generated with bounded noise for RL/MPC observation testing.

## Recommended research focus

Use this dataset for the specific research area:

> Reinforcement-learning-based operation of a green data-center VPP with cooling flexibility, UPS/BESS battery storage, PV integration, carbon-aware grid import, and demand-response service participation.

This aligns with the proposal's need for integrated data-center energy modeling, RL task formulation, battery degradation awareness, carbon-aware decision-making, and standardized multi-objective metrics.

## Recommended model inputs

Minimum state vector:

```text
SOC, P_total_dc_kW, Pdc_forecast_kW, Ppv_kW, Ppv_forecast_kW,
price_buy_EUR_per_kWh, carbon_gCO2_per_kWh_proxy,
ambient_temp_C, inlet_temp_C, temperature_deviation_C,
Pgrid_ref_kW, DR_active, DR_import_limit_for_model_kW,
hour_of_day, day_of_week
```

Recommended actions:

```text
battery_power_kW, cooling_adjustment_or_mode
```

Initial version can use battery-only control while treating cooling as exogenous. The stronger thesis version should add cooling setpoint/mode adjustment.

## Limitations

- This is not a single measured physical VPP site.
- NLR load, OPSD grid data, and cold-source cooling data are aligned by construction.
- Carbon intensity is a proxy derived from renewable share, not a measured carbon feed.
- DR/VPP events are generated reproducibly, not actual market dispatch instructions.
- Battery degradation is not measured in this row-level dataset; use the supplied assumptions or later calibrate with `dataset.zip` NASA battery data.
