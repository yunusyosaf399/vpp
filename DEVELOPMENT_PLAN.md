# Development Plan: Safe-SAC Green Data-Center VPP

## 1. Project Goal

Build a Python research project for the thesis topic **"Green Data Center based Virtual Power Plant Construction and Operation Methods using Reinforcement Learning"**.

The project must model a green data center as a virtual power plant, not as a generic microgrid. The controller should coordinate IT/data-center demand, cooling/thermal behavior, on-site PV, UPS/BESS storage, electricity price, carbon intensity, demand-response events, and a VPP tracking reference while respecting operational safety constraints.

The target contribution is a **Safe-SAC based green data-center VPP controller** trained and evaluated on the existing hybrid real-data benchmark in this repository, with fair comparison against deterministic and heuristic baselines.

## 2. Current Repository Inspection

The repository currently contains a prepared dataset and documentation scaffold:

- `data/green_dc_vpp_2019_15min.csv`: full 2019 benchmark at 15-minute resolution.
- `data/green_dc_vpp_2019_15min.csv.gz`: compressed full dataset.
- `data/green_dc_vpp_sample_7days.csv`: quick-test sample.
- `docs/DATASET_DESCRIPTION.md`: dataset purpose, sources, assumptions, and limitations.
- `docs/data_dictionary.csv`: column-level definitions.
- `docs/data_quality_summary.csv`: missingness and summary statistics.
- `docs/source_provenance.csv`: source-data provenance.
- `docs/battery_and_system_assumptions.json`: battery, PV, grid-cap, and dispatch assumptions.
- `scripts/build_green_dc_vpp_dataset.py`: reproducible dataset builder.
- `figures/`: initial dataset preview figures.

There is not yet an RL environment, Safe-SAC implementation, baseline controller package, training script, or evaluation pipeline.

## 3. Data Required

Use the existing benchmark as the first official project dataset:

- AI/data-center IT load: `P_IT_kW`, `ai_utilization`.
- Cooling/thermal load: `P_cooling_kW`, `PUE_model`, `ambient_temp_C`, `inlet_temp_C`, `outlet_temp_C`, `temperature_deviation_C`, `chiller_usage_pct`, `ahu_usage_pct`, `cooling_action_id`.
- Total facility demand: `P_total_dc_kW`.
- On-site PV: `Ppv_kW`, `Ppv_forecast_kW`.
- Price: `price_buy_EUR_per_kWh`, `price_sell_EUR_per_kWh`, `price_forecast_EUR_per_kWh`.
- Carbon signal: `carbon_gCO2_per_kWh_proxy`, `renewable_share_proxy`.
- VPP service signals: `Pgrid_ref_kW`, `DR_active`, `DR_import_limit_kW`, `DR_import_limit_for_model_kW`, `DR_required_reduction_kW`.
- Grid and peak constraints: `grid_import_contract_limit_kW`.
- Forecasts and calendar features: `Pdc_forecast_kW`, `hour_of_day`, `day_of_week`, `month`, `split`.

Use `docs/battery_and_system_assumptions.json` for battery capacity, power limit, SOC limits, reserve SOC, efficiency, ramp limit, degradation cost, PV capacity, and dispatch resolution.

Later extensions may add measured carbon intensity, richer weather/COP modeling, workload shifting, and battery degradation calibration, but the first implementation should be fully reproducible from the current repository.

## 4. Environment Design

Create a Gymnasium-compatible environment representing a green data-center VPP dispatch problem at 15-minute intervals.

Core state dynamics:

- Data-center net demand before battery:
  `P_net_without_battery_kW = P_total_dc_kW - Ppv_kW`.
- Battery SOC update with charge/discharge efficiency.
- Grid import/export calculation after battery action.
- Optional grid-import-only mode where export is clipped or penalized.
- Cooling adjustment model in the stronger version:
  cooling action affects `P_cooling_kW`, thermal deviation, and safety risk.
- Episode structure:
  train on January-June, validate on July-September, test on October-December using the dataset `split` column.
- Step length:
  15 minutes.

Start with a battery-only environment where cooling is exogenous, then extend to integrated battery-plus-cooling control once the basic RL and baseline pipeline is stable.

## 5. Action Space

Version 1 action space:

- Continuous battery power command in normalized range `[-1, 1]`.
- Map to physical `P_batt_kW`, where positive means discharge to reduce grid import and negative means charge.

Version 2 action space:

- Continuous battery power command.
- Cooling adjustment command or cooling mode command:
  - continuous setpoint offset, or
  - discrete/relaxed cooling mode based on `cooling_action_id`.

The environment should expose clear physical values in the logged trajectory: battery power, charge/discharge power, SOC, adjusted cooling load, grid import, grid export, and curtailed/exported PV.

## 6. Observation Space

Recommended normalized observation vector:

- Battery state:
  `SOC`, previous battery power, previous grid import.
- Data-center demand:
  `P_total_dc_kW`, `P_IT_kW`, `P_cooling_kW`, `Pdc_forecast_kW`, `ai_utilization`.
- PV:
  `Ppv_kW`, `Ppv_forecast_kW`.
- Price and carbon:
  `price_buy_EUR_per_kWh`, `price_forecast_EUR_per_kWh`, `carbon_gCO2_per_kWh_proxy`, `renewable_share_proxy`.
- Thermal/cooling state:
  `ambient_temp_C`, `inlet_temp_C`, `outlet_temp_C`, `temperature_deviation_C`, `chiller_usage_pct`, `ahu_usage_pct`.
- VPP and DR:
  `Pgrid_ref_kW`, `DR_active`, `DR_import_limit_for_model_kW`, `DR_required_reduction_kW`, `grid_import_contract_limit_kW`.
- Time features:
  sine/cosine hour of day, sine/cosine day of week, month or seasonal encoding.

All continuous inputs should be normalized using train-split statistics only to avoid test leakage.

## 7. Reward Function

Use a multi-objective reward that directly reflects green data-center VPP operation:

- VPP tracking penalty:
  penalize squared or absolute error between actual grid power and `Pgrid_ref_kW`.
- Energy cost:
  penalize grid import cost and optionally reward export revenue if export mode is enabled.
- Carbon cost:
  penalize grid import during high `carbon_gCO2_per_kWh_proxy` intervals.
- Peak import penalty:
  penalize exceeding `grid_import_contract_limit_kW`.
- DR penalty:
  strongly penalize import above `DR_import_limit_kW` during `DR_active == 1`.
- SOC safety penalty:
  penalize violations of `SOC_min`, `SOC_max`, and reserve SOC where applicable.
- Battery wear:
  penalize battery throughput using `degradation_cost_EUR_per_kWh_throughput`.
- Battery ramp penalty:
  penalize changes above `ramp_limit_kW_per_15min`.
- Thermal safety penalty:
  penalize high `temperature_deviation_C`, inlet temperature violations, or unsafe modeled cooling reductions.
- Terminal SOC fairness:
  penalize large difference between final SOC and initial/target SOC at the end of each episode.

The reward should be configurable through weights so ablation studies can show the effect of VPP tracking, carbon awareness, DR compliance, and safety terms.

## 8. Safety Layer

Implement a safety layer between the RL policy and the physical environment.

Required safety checks:

- Clip battery power to `P_batt_max_kW`.
- Enforce SOC bounds before applying the action.
- Enforce SOC reserve where the experiment requires backup availability.
- Enforce battery ramp limit.
- Prevent simultaneous charge/discharge.
- Handle grid import contract limit through either action projection, penalty, or both.
- During DR events, project battery discharge/charging behavior to reduce risk of violating `DR_import_limit_kW`.
- In cooling-control version, reject or project cooling actions that would create thermal safety violations.

The project should log both raw policy actions and safe projected actions. This is important for thesis evidence because Safe-SAC must show not only reward improvement but also constraint-respecting behavior.

## 9. Baselines

Implement baselines before making final Safe-SAC claims:

- No battery:
  data center uses PV directly, no storage control.
- Rule-based controller:
  charge from PV surplus or low-price periods, discharge during high-price, high-carbon, peak, or DR periods.
- Greedy VPP tracking:
  choose battery action each step to minimize immediate error to `Pgrid_ref_kW` subject to battery constraints.
- TOU/self-consumption:
  charge when PV surplus or low price is available, discharge during high-price periods and peak import.
- Carbon-aware heuristic:
  charge during low-carbon periods and discharge during high-carbon/DR/peak periods.
- MPC if feasible:
  finite-horizon optimization using forecasts for load, PV, price, carbon, and VPP reference.

Every baseline must use the same battery assumptions, splits, constraints, and evaluation metrics as Safe-SAC.

## 10. Training Plan

Recommended implementation sequence for training:

1. Build dataset loading and normalization utilities.
2. Build the Gymnasium environment with battery-only actions.
3. Implement safety projection and trajectory logging.
4. Implement no-battery, rule-based, greedy tracking, and TOU baselines.
5. Train SAC using Stable-Baselines3 or a clean PyTorch implementation.
6. Add safety-aware action projection to create the first Safe-SAC variant.
7. Validate reward weights on the validation split.
8. Evaluate once on the held-out test split.
9. Add integrated cooling action after the battery-only version is stable.
10. Run ablations:
    - without carbon term,
    - without DR term,
    - without terminal SOC term,
    - without safety projection,
    - battery-only versus battery-plus-cooling.
11. Run multi-seed experiments for thesis-ready confidence intervals.

Use fixed random seeds and save trained models, configs, metrics, and trajectory CSV files for reproducibility.

## 11. Evaluation Metrics

Primary VPP metrics:

- VPP tracking RMSE, MAE, and maximum error.
- DR compliance rate.
- DR violation energy in kWh.
- Peak grid import and peak reduction.
- Grid import contract violation count and violation energy.

Data-center safety metrics:

- Minimum, maximum, and final SOC.
- SOC violation count.
- Reserve SOC violation count.
- Battery ramp violation count.
- Terminal SOC error.
- Thermal violation count and maximum temperature deviation.

Green operation metrics:

- Total energy cost.
- Total carbon emissions proxy.
- Renewable self-consumption ratio.
- PV curtailment/export energy.
- Grid import energy and export energy.

Battery aging metrics:

- Battery throughput.
- Equivalent full cycles.
- Degradation cost proxy.

RL/reporting metrics:

- Episode reward.
- Constraint penalty components.
- Raw action versus safe action correction magnitude.
- Training curve across seeds.
- Test-set performance versus all baselines.

## 12. Expected Thesis Figures and Tables

Expected figures:

- Dataset overview week: IT load, cooling load, PV, price, carbon, DR, and VPP reference.
- Green data-center VPP architecture diagram.
- Environment and Safe-SAC control loop diagram.
- Training reward curve with validation performance.
- Test-set grid import versus VPP reference.
- SOC trajectory with safety bounds.
- DR event zoom-in showing import limit compliance.
- Price/carbon-aware dispatch example.
- Peak shaving comparison across controllers.
- Battery throughput and degradation comparison.
- Thermal/cooling response plot for the integrated cooling version.
- Pareto-style tradeoff plot: VPP tracking, cost, carbon, and battery wear.

Expected tables:

- Dataset source and provenance table.
- Environment state/action/reward definition table.
- Battery and system assumptions table.
- Baseline controller definitions.
- Main test-set performance comparison.
- Constraint violation summary.
- Ablation study results.
- Multi-seed Safe-SAC statistics.
- Limitations and dataset-validity table.

## 13. Implementation Order

1. Create Python package structure:
   `src/green_dc_vpp/`, `configs/`, `experiments/`, `results/`, and `tests/`.
2. Add dataset loader and split-aware normalization.
3. Add environment configuration dataclasses.
4. Implement battery-only Gymnasium environment.
5. Implement safety projection and physical constraint checks.
6. Implement trajectory logger and metric calculator.
7. Implement no-battery, rule-based, greedy tracking, TOU, and carbon-aware baselines.
8. Add baseline evaluation script and generate first comparison table.
9. Add SAC training script.
10. Add Safe-SAC action projection and constraint-aware reward terms.
11. Add validation tuning and held-out test evaluation.
12. Add plotting scripts for thesis figures.
13. Add integrated cooling-control environment extension.
14. Add MPC baseline only if the dependency and formulation remain manageable.
15. Add ablations, multi-seed experiments, and final thesis-ready result exports.

The first code milestone should be a reproducible battery-only environment plus baseline evaluation. Safe-SAC should only be judged after the baselines and metrics are in place.
