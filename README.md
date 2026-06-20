# Safe-SAC Green Data-Center VPP

## Project Goal

This repository supports the master thesis topic **"Green Data Center based Virtual Power Plant Construction and Operation Methods using Reinforcement Learning"**.

The project is not a generic microgrid study. It is designed around a green data center acting as a virtual power plant, with AI/data-center IT load, cooling/thermal load, on-site PV, UPS/BESS storage, grid import/export or import-only operation, electricity price, carbon intensity, demand-response events, a VPP tracking reference, and a future Safe-SAC controller.

## Current Milestone

The repository now includes the package scaffold, dataset preparation tools, the battery-only VPP Gymnasium environment, deterministic baselines, and SAC/Safe-SAC training and evaluation scripts.

Implemented now:

- Python virtual environment location: `.venv/`
- Package scaffold under `src/green_dc_vpp/`
- Default configuration in `configs/default.yaml`
- Dataset and assumption loading utilities
- Dataset audit CLI
- RL-ready dataset preparation CLI
- Basic data-loader smoke tests
- Results folders for tables, figures, logs, and models
- Battery-only `BatteryVPPEnv`
- Physics safety layer for battery action projection
- Deterministic baseline controllers
- Trajectory metrics and baseline plots
- Stable-Baselines3 SAC training script
- Safe-SAC evaluation through the existing physics safety layer
- Main controller comparison and thesis plotting scripts

The next milestone should focus on reward tuning, multi-seed training, and thesis-quality analysis of Safe-SAC versus deterministic baselines.

## Dataset Files

Existing dataset and documentation assets:

- `data/green_dc_vpp_2019_15min.csv`
- `data/green_dc_vpp_2019_15min.csv.gz`
- `data/green_dc_vpp_sample_7days.csv`
- `docs/DATASET_DESCRIPTION.md`
- `docs/data_dictionary.csv`
- `docs/data_quality_summary.csv`
- `docs/source_provenance.csv`
- `docs/battery_and_system_assumptions.json`
- `scripts/build_green_dc_vpp_dataset.py`
- `figures/`

The dataset is a hybrid real/simulated benchmark at 15-minute resolution for 2019. It combines NLR AI/data-center load, cooling/thermal patterns, OPSD German grid/market signals, local PV, carbon proxy, demand-response flags, and a generated VPP tracking reference.

## Setup

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If you are not using the created virtual environment, install requirements in your active Python environment:

```powershell
pip install -r requirements.txt
```

## Commands

Audit the full benchmark dataset:

```powershell
python scripts/00_check_dataset.py --data data/green_dc_vpp_2019_15min.csv
```

Prepare the RL-ready dataset:

```powershell
python scripts/01_prepare_rl_dataset.py --data data/green_dc_vpp_2019_15min.csv --out data/processed/green_dc_vpp_rl_2019_15min.parquet
```

Run tests:

```powershell
pytest
```

## Milestone 2: Battery-only VPP Gymnasium Environment

This milestone implements a one-day, 96-step battery-only green data-center VPP environment at 15-minute resolution. The action is one continuous battery command where positive power discharges the UPS/BESS and negative power charges it. The safety layer enforces battery power, SOC, ramp, DR, and grid-contract support constraints before the environment computes grid import/export and rewards.

Smoke test the environment with random actions:

```powershell
python scripts/02_smoke_test_env.py --config configs/default.yaml --split validation
```

Evaluate deterministic baselines on the test split:

```powershell
python scripts/03_evaluate_baselines.py --config configs/default.yaml --split test --days 30
```

Run all tests:

```powershell
pytest
```

## Milestone 3: SAC and Safe-SAC Training

Train a SAC controller on the training split:

```powershell
python scripts/04_train_sac.py --config configs/default.yaml --timesteps 100000 --seed 42 --no-progress-bar
```

Evaluate the trained model as Safe-SAC on the test split:

```powershell
python scripts/05_evaluate_sac.py --config configs/default.yaml --split test --days 30
```

Compare Safe-SAC against deterministic baselines:

```powershell
python scripts/06_compare_sac_vs_baselines.py --config configs/default.yaml --split test --days 30
```

Generate thesis-ready figures:

```powershell
python scripts/07_plot_sac_results.py --config configs/default.yaml
```

## Safe-SAC Stabilization V2

Before longer training, run fixed-action diagnostics to confirm the action sign and battery physics:

```powershell
python scripts/08_debug_policy_actions.py --config configs/default.yaml --split validation --days 1
```

Recommended stabilization training run:

```powershell
python scripts/04_train_sac.py --config configs/default.yaml --timesteps 50000 --seed 42 --eval-freq 5000 --save-best --no-progress-bar
```

Evaluate the best validation model:

```powershell
python scripts/05_evaluate_sac.py --config configs/default.yaml --model results/models/sac_green_dc_vpp_best.zip --split validation --days 30
```

Compare the best model on the test split:

```powershell
python scripts/06_compare_sac_vs_baselines.py --config configs/default.yaml --model results/models/sac_green_dc_vpp_best.zip --split test --days 30
```

## Residual Safe-SAC V3

Residual Safe-SAC trains SAC to make a bounded correction around a greedy VPP-tracking prior:

```text
P_batt_raw_kW = P_batt_greedy_kW + P_batt_residual_kW
```

Run baseline validation:

```powershell
python scripts/03_evaluate_baselines.py --config configs/default.yaml --split validation --days 30
```

Train residual Safe-SAC:

```powershell
python scripts/09_train_residual_sac.py --config configs/residual_safesac.yaml --timesteps 100000 --seed 42 --eval-freq 10000 --save-best --no-progress-bar
```

Evaluate residual Safe-SAC:

```powershell
python scripts/10_evaluate_residual_sac.py --config configs/residual_safesac.yaml --model results/models/residual_safesac_best.zip --split validation --days 30
```

Final comparison:

```powershell
python scripts/11_compare_residual_sac_vs_baselines.py --config configs/residual_safesac.yaml --model results/models/residual_safesac_best.zip --split test --days 30
```

## Residual Safe-SAC V2 Tuning

Residual Safe-SAC v2 keeps the greedy prior but adds residual-action regularization, stronger degradation/throughput pressure, lower carbon weight, and a terminal SOC recovery schedule.

Train v2:

```powershell
python scripts/12_train_residual_sac_v2.py --config configs/residual_safesac_v2.yaml --timesteps 100000 --seed 42 --eval-freq 10000 --save-best --no-progress-bar
```

Train v2 without overwriting previous seeds:

```powershell
python scripts/12_train_residual_sac_v2.py --config configs/residual_safesac_v2.yaml --timesteps 100000 --seed 1 --eval-freq 10000 --save-best --no-progress-bar --run-name residual_safesac_v2_seed1
```

Evaluate v2:

```powershell
python scripts/13_evaluate_residual_sac_v2.py --config configs/residual_safesac_v2.yaml --model results/models/residual_safesac_v2_best.zip --split validation --days 30
```

Compare v2 with prior controllers:

```powershell
python scripts/14_compare_v2.py --config configs/residual_safesac_v2.yaml --model results/models/residual_safesac_v2_best.zip --split test --days 30
```

Run multi-seed v2 experiments:

```powershell
python scripts/15_multiseed_residual_v2.py --config configs/residual_safesac_v2.yaml --seeds 1 2 3 4 5 --timesteps 100000 --eval-freq 10000 --no-progress-bar
python scripts/16_compare_multiseed_vs_baselines.py
```

Full reproducible command sequence:

```powershell
python scripts/00_check_dataset.py --data data/green_dc_vpp_2019_15min.csv
python scripts/01_prepare_rl_dataset.py --data data/green_dc_vpp_2019_15min.csv --out data/processed/green_dc_vpp_rl_2019_15min.parquet
python scripts/03_evaluate_baselines.py --config configs/default.yaml --split test --days 30
python scripts/04_train_sac.py --config configs/default.yaml --timesteps 100000 --seed 42 --no-progress-bar
python scripts/05_evaluate_sac.py --config configs/default.yaml --split test --days 30
python scripts/06_compare_sac_vs_baselines.py --config configs/default.yaml --split test --days 30
python scripts/07_plot_sac_results.py --config configs/default.yaml
python scripts/08_debug_policy_actions.py --config configs/default.yaml --split validation --days 1
pytest
```

## Generated Outputs

The audit script saves:

- `results/tables/dataset_audit.csv`
- `results/tables/dataset_column_summary.csv`

The RL preparation script saves:

- `data/processed/green_dc_vpp_rl_2019_15min.parquet`
- `data/processed/green_dc_vpp_rl_2019_15min.csv`
- `results/tables/rl_dataset_columns.csv`

The environment smoke test saves:

- `results/trajectories/smoke_test_random_policy.csv`
- `results/tables/smoke_test_metrics.csv`

The baseline evaluation script saves:

- `results/tables/baseline_episode_metrics.csv`
- `results/tables/baseline_summary_metrics.csv`
- `results/trajectories/baseline_<name>_example.csv`
- `results/figures/baseline_grid_tracking_example.png`
- `results/figures/baseline_soc_example.png`
- `results/figures/baseline_summary.png`

The SAC training and evaluation scripts save:

- `results/models/sac_green_dc_vpp.zip`
- `results/tables/sac_training_log.csv`
- `results/logs/sac_train_monitor.monitor.csv`
- `results/trajectories/sac_test_trajectory.csv`
- `results/tables/sac_test_metrics.csv`
- `results/tables/sac_test_episode_metrics.csv`
- `results/tables/main_controller_comparison.csv`
- `results/tables/main_controller_comparison.md`
- `results/figures/sac_training_curve.png`
- `results/figures/sac_grid_import_vs_ref.png`
- `results/figures/sac_tracking_error.png`
- `results/figures/sac_soc_trajectory.png`
- `results/figures/sac_raw_vs_safe_action.png`
- `results/figures/sac_objective_decomposition.png`
- `results/figures/controller_comparison_bars.png`
- `results/tables/action_sign_sanity_check.csv`
- `results/tables/debug_policy_actions.csv`
- `results/models/residual_safesac_latest.zip`
- `results/models/residual_safesac_best.zip`
- `results/tables/residual_safesac_training_log.csv`
- `results/tables/residual_safesac_test_metrics.csv`
- `results/trajectories/residual_safesac_test_trajectory.csv`
- `results/tables/final_controller_comparison.csv`
- `results/figures/final_controller_comparison_bars.png`
- `results/figures/residual_safesac_grid_import_vs_ref.png`
- `results/figures/residual_safesac_action_decomposition.png`
- `results/figures/residual_safesac_soc.png`
- `results/figures/residual_safesac_objective_decomposition.png`
- `results/models/residual_safesac_v2_latest.zip`
- `results/models/residual_safesac_v2_best.zip`
- `results/tables/residual_safesac_v2_training_log.csv`
- `results/tables/residual_safesac_v2_test_metrics.csv`
- `results/trajectories/residual_safesac_v2_test_trajectory.csv`
- `results/figures/residual_v2_grid_import_vs_ref.png`
- `results/figures/residual_v2_soc.png`
- `results/figures/residual_v2_action_decomposition.png`
- `results/figures/residual_v2_objective_decomposition.png`
- `results/figures/residual_v2_tracking_error.png`
- `results/models/residual_safesac_v2_seed<seed>_latest.zip`
- `results/models/residual_safesac_v2_seed<seed>_best.zip`
- `results/tables/residual_safesac_v2_seed<seed>_training_log.csv`
- `results/logs/residual_safesac_v2_seed<seed>_train_monitor.monitor.csv`
- `results/tables/residual_v2_multiseed_test_metrics.csv`
- `results/tables/residual_v2_multiseed_summary.csv`
- `results/tables/final_multiseed_controller_comparison.csv`
- `results/tables/final_multiseed_controller_comparison.md`
- `results/tables/final_thesis_controller_comparison.csv`
- `results/tables/final_thesis_controller_comparison.md`
- `results/tables/final_thesis_controller_comparison.tex`
- `results/tables/controller_rankings.csv`
- `results/tables/controller_rankings.md`
- `results/tables/final_consistent_controller_comparison.csv`
- `results/tables/final_consistent_controller_comparison.md`
- `results/tables/final_consistent_controller_comparison.tex`
- `results/tables/final_consistent_controller_rankings.csv`
- `results/tables/final_consistent_controller_rankings.md`
- `results/tables/final_consistent_residual_v2_per_seed.csv`
- `results/tables/reward_sensitivity_study.csv`
- `results/tables/reward_sensitivity_study.md`
- `results/trajectories/residual_v2_dr_event_zoom_trajectory.csv`
- `results/trajectories/final_consistent/`
- `results/figures/final_consistent_cost_carbon.png`
- `results/figures/final_consistent_vpp_dr.png`
- `results/figures/final_consistent_battery_soc.png`
- `results/figures/final_consistent_ranking.png`
- `results/figures/reward_sensitivity_objective.png`
- `results/figures/reward_sensitivity_vpp_rmse.png`
- `results/figures/residual_v2_dr_event_zoom.png`
- `results/figures/residual_v2_dr_event_zoom.pdf`

## Final Thesis Result Generation

After the baseline, SAC, and residual multi-seed models are available, generate the thesis-valid reporting tables and figures from one consistent horizon:

```bash
python scripts/21_make_consistent_final_results.py --config configs/residual_safesac_v2.yaml --split test --days 92
python scripts/18_run_ablation_study.py --config configs/residual_safesac_v2.yaml --model results/models/residual_safesac_v2_seed1_best.zip --split test --days 92
python scripts/19_make_dr_event_zoom_plot.py --config configs/residual_safesac_v2.yaml --model results/models/residual_safesac_v2_seed1_best.zip --split test
python scripts/20_make_all_final_figures.py
python scripts/22_train_true_ablation_policies.py
```

`21_make_consistent_final_results.py` evaluates all available controllers from scratch on the same split, same days, same timestamps, same data window, same battery assumptions, and same metric formulas. Residual Safe-SAC v2 is reported as multi-seed when consecutive seed-specific models such as `seed1`, `seed2`, and `seed3` are present; otherwise it falls back to a clearly labeled single-seed model. `18_run_ablation_study.py` is a fixed-policy reward sensitivity study, not a retrained policy ablation. Use `22_train_true_ablation_policies.py` to print the commands for true retrained ablation policies.

## Package Layout

```text
configs/default.yaml
requirements.txt
src/green_dc_vpp/
  __init__.py
  config.py
  data_loader.py
  baselines.py
  safety.py
  envs/
    __init__.py
    battery_vpp_env.py
  preprocessing.py
  metrics.py
  plotting.py
  utils.py
scripts/
  00_check_dataset.py
  01_prepare_rl_dataset.py
  02_smoke_test_env.py
  03_evaluate_baselines.py
  04_train_sac.py
  05_evaluate_sac.py
  06_compare_sac_vs_baselines.py
  07_plot_sac_results.py
  08_debug_policy_actions.py
  09_train_residual_sac.py
  10_evaluate_residual_sac.py
  11_compare_residual_sac_vs_baselines.py
  12_train_residual_sac_v2.py
  13_evaluate_residual_sac_v2.py
  14_compare_v2.py
  15_multiseed_residual_v2.py
  16_compare_multiseed_vs_baselines.py
  17_make_final_thesis_results.py
  18_run_ablation_study.py
  19_make_dr_event_zoom_plot.py
  20_make_all_final_figures.py
  21_make_consistent_final_results.py
  22_train_true_ablation_policies.py
tests/
  test_data_loader.py
  test_env_smoke.py
  test_safety_layer.py
  test_baselines.py
  test_sac_pipeline.py
  test_residual_safesac.py
results/
  figures/
  tables/
  trajectories/
  logs/
  models/
```
