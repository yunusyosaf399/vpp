from __future__ import annotations

import sys
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from green_dc_vpp.config import load_config
from green_dc_vpp.envs import BatteryVPPEnv
from green_dc_vpp.safety import project_battery_action


def _load_df() -> pd.DataFrame:
    parquet = ROOT / "data" / "processed" / "green_dc_vpp_rl_2019_15min.parquet"
    if parquet.exists():
        return pd.read_parquet(parquet)
    return pd.read_csv(ROOT / "data" / "green_dc_vpp_sample_7days.csv", parse_dates=["timestamp_utc"])


def _import_script(script_name: str):
    path = ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_residual_safesac_config_loads() -> None:
    cfg = load_config(ROOT / "configs" / "residual_safesac.yaml")
    assert cfg.control.mode == "residual_sac"
    assert cfg.control.greedy_prior_enabled is True


def test_residual_environment_observation_shape_is_correct() -> None:
    cfg = load_config(ROOT / "configs" / "residual_safesac.yaml")
    env = BatteryVPPEnv(_load_df(), config=cfg, split="all", sequential=True)
    obs, _ = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape
    assert env.observation_space.shape[0] == 28


def test_residual_zero_equals_greedy_prior_after_safety_projection() -> None:
    cfg = load_config(ROOT / "configs" / "residual_safesac.yaml")
    env = BatteryVPPEnv(_load_df(), config=cfg, split="all", sequential=True)
    env.reset(options={"day_index": 0})
    row = env._current_row()
    p_net = float(row["P_net_without_battery_kW"])
    greedy = p_net - float(row["Pgrid_ref_kW"])
    expected = project_battery_action(greedy, env.SOC_initial, 0.0, row, cfg, env.dt_h)["P_batt_safe_kW"]
    _, _, _, _, info = env.step(np.asarray([0.0], dtype=np.float32))
    assert np.isclose(info["P_batt_greedy_kW"], greedy)
    assert np.isclose(info["P_batt_residual_kW"], 0.0)
    assert np.isclose(info["P_batt_safe_kW"], expected)


def test_residual_action_is_bounded_by_limit() -> None:
    cfg = load_config(ROOT / "configs" / "residual_safesac.yaml")
    env = BatteryVPPEnv(_load_df(), config=cfg, split="all", sequential=True)
    env.reset(options={"day_index": 0})
    _, _, _, _, info = env.step(np.asarray([1.0], dtype=np.float32))
    assert np.isclose(info["P_batt_residual_kW"], env.residual_power_limit_kW)
    assert abs(info["P_batt_residual_kW"]) <= env.residual_power_limit_kW + 1e-9


def test_residual_trajectory_contains_decomposition_columns() -> None:
    cfg = load_config(ROOT / "configs" / "residual_safesac.yaml")
    env = BatteryVPPEnv(_load_df(), config=cfg, split="all", sequential=True)
    env.reset(seed=1)
    env.step(np.asarray([0.0], dtype=np.float32))
    traj = env.trajectory_dataframe()
    assert {"P_batt_greedy_kW", "P_batt_residual_kW", "P_batt_safe_kW"}.issubset(traj.columns)


def test_residual_v2_config_loads() -> None:
    cfg = load_config(ROOT / "configs" / "residual_safesac_v2.yaml")
    assert cfg.control.mode == "residual_sac"
    assert cfg.control.residual_power_limit_fraction == 0.20
    assert cfg.terminal_recovery.enabled is True


def test_residual_penalty_zero_when_residual_zero() -> None:
    cfg = load_config(ROOT / "configs" / "residual_safesac_v2.yaml")
    env = BatteryVPPEnv(_load_df(), config=cfg, split="all", sequential=True)
    env.reset(seed=1)
    env.step(np.asarray([0.0], dtype=np.float32))
    info = env.trajectory_dataframe().iloc[0]
    assert info["P_batt_residual_kW"] == 0.0
    assert info["residual_penalty"] == 0.0


def test_terminal_recovery_multiplier_increases_near_episode_end() -> None:
    cfg = load_config(ROOT / "configs" / "residual_safesac_v2.yaml")
    env = BatteryVPPEnv(_load_df(), config=cfg, split="all", sequential=True)
    assert env._terminal_recovery_multiplier(95) == 1.0
    assert env._terminal_recovery_multiplier(0) > env._terminal_recovery_multiplier(12)
    assert env._terminal_recovery_multiplier(12) > env._terminal_recovery_multiplier(24)


def test_greedy_blend_alpha_affects_raw_power() -> None:
    cfg = load_config(ROOT / "configs" / "residual_safesac_v2.yaml")
    cfg["control"]["greedy_blend_alpha"] = 0.5
    env = BatteryVPPEnv(_load_df(), config=cfg, split="all", sequential=True)
    env.reset(options={"day_index": 0})
    row = env._current_row()
    greedy = float(row["P_net_without_battery_kW"] - row["Pgrid_ref_kW"])
    _, _, _, _, info = env.step(np.asarray([0.0], dtype=np.float32))
    assert np.isclose(info["greedy_blend_alpha"], 0.5)
    assert np.isclose(info["P_batt_raw_kW"], 0.5 * greedy)


def test_seed_specific_model_paths_are_generated() -> None:
    module = _import_script("12_train_residual_sac_v2.py")
    paths = module.make_run_paths("residual_safesac_v2_seed7")
    assert paths["best_model"].name == "residual_safesac_v2_seed7_best.zip"
    assert paths["latest_model"].name == "residual_safesac_v2_seed7_latest.zip"
    assert paths["training_log"].name == "residual_safesac_v2_seed7_training_log.csv"
    assert paths["monitor_log_base"].name == "residual_safesac_v2_seed7_train_monitor"


def test_multiseed_summary_contains_mean_and_std_columns() -> None:
    module = _import_script("15_multiseed_residual_v2.py")
    per_seed = pd.DataFrame(
        {
            "seed": [1, 2],
            "daily_cost_EUR": [100.0, 120.0],
            "VPP_tracking_RMSE_kW": [80.0, 100.0],
        }
    )
    summary = module.summarize_multiseed(per_seed)
    assert "daily_cost_EUR_mean" in summary.columns
    assert "daily_cost_EUR_std" in summary.columns
    assert "VPP_tracking_RMSE_kW_mean" in summary.columns
    assert "VPP_tracking_RMSE_kW_std" in summary.columns


def test_existing_single_seed_workflow_defaults_to_seed_run_name() -> None:
    module = _import_script("12_train_residual_sac_v2.py")
    assert module.default_run_name(42) == "residual_safesac_v2_seed42"
    paths = module.make_run_paths(module.default_run_name(42))
    assert paths["best_model"].name == "residual_safesac_v2_seed42_best.zip"


def test_carbon_emissions_metric_exists() -> None:
    from green_dc_vpp.metrics import compute_trajectory_metrics

    traj = pd.DataFrame(
        {
            "timestamp_utc": pd.date_range("2019-01-01", periods=2, freq="15min"),
            "P_import_kW": [100.0, 200.0],
            "P_export_kW": [0.0, 0.0],
            "P_batt_safe_kW": [0.0, 0.0],
            "P_grid_kW": [100.0, 200.0],
            "Pgrid_ref_kW": [90.0, 180.0],
            "grid_import_contract_limit_kW": [500.0, 500.0],
            "SOC": [0.55, 0.55],
            "reward": [-1.0, -1.0],
            "cost_EUR": [1.0, 2.0],
            "carbon_kg_proxy": [12.5, 25.0],
            "hard_clip": [False, False],
            "soft_coach": [False, False],
        }
    )
    metrics = compute_trajectory_metrics(traj)
    assert "carbon_emissions_kgCO2" in metrics
    assert metrics["carbon_emissions_kgCO2"] == 37.5


def test_final_thesis_v17_contains_required_columns_and_pm_format() -> None:
    module = _import_script("17_make_final_thesis_results.py")
    baseline = pd.DataFrame(
        {
            "controller": ["no_battery"],
            "daily_cost_EUR": [1.0],
            "objective_value": [2.0],
            "carbon_emissions_kgCO2": [3.0],
            "carbon_intensity_avg_gCO2_per_kWh": [3.5],
            "imported_energy_kWh": [4.0],
            "exported_energy_kWh": [0.0],
            "pv_generation_kWh": [8.0],
            "renewable_self_consumption_ratio_pct": [90.0],
            "max_grid_import_kW": [5.0],
            "VPP_tracking_RMSE_kW": [6.0],
            "VPP_tracking_MAE_kW": [6.5],
            "DR_success_rate_pct": [7.0],
            "DR_violation_energy_kWh": [8.0],
            "battery_throughput_kWh": [9.0],
            "equivalent_full_cycles": [10.0],
            "terminal_SOC_error": [11.0],
            "hard_clip_fraction_pct": [0.0],
            "soft_coach_fraction_pct": [0.0],
        }
    )
    summary_data = {"controller": ["Residual Safe-SAC v2"]}
    for i, col in enumerate(module.REQUIRED_COLUMNS[1:], start=1):
        summary_data[f"{col}_mean"] = [float(i)]
        summary_data[f"{col}_std"] = [0.1]
    summary = pd.DataFrame(summary_data)
    numeric = module.build_numeric_table(baseline, pd.DataFrame(), summary)
    final = module.build_formatted_table(numeric, summary)
    assert list(final.columns) == module.REQUIRED_COLUMNS
    residual_row = final[final["controller"] == "Residual Safe-SAC v2"].iloc[0]
    assert "±" in residual_row["daily_cost_EUR"]


def test_ranking_table_has_average_rank() -> None:
    module = _import_script("17_make_final_thesis_results.py")
    numeric = pd.DataFrame(
        {
            "controller": ["a", "b"],
            "daily_cost_EUR": [1.0, 2.0],
            "objective_value": [1.0, 2.0],
            "carbon_emissions_kgCO2": [1.0, 2.0],
            "VPP_tracking_RMSE_kW": [1.0, 2.0],
            "DR_success_rate_pct": [90.0, 100.0],
            "battery_throughput_kWh": [1.0, 2.0],
            "terminal_SOC_error": [0.1, 0.2],
        }
    )
    rankings = module.build_rankings(numeric)
    assert "average_rank" in rankings.columns


def test_dr_zoom_day_finder_finds_dr_day_and_reports_missing() -> None:
    module = _import_script("19_make_dr_event_zoom_plot.py")
    df = pd.DataFrame(
        {
            "timestamp_utc": pd.date_range("2019-01-01", periods=192, freq="15min"),
            "DR_active": [0] * 120 + [1] + [0] * 71,
        }
    )
    assert module.find_dr_day_index(df, episode_length=96) == 1
    df["DR_active"] = 0
    try:
        module.find_dr_day_index(df, episode_length=96)
    except ValueError as exc:
        assert "No complete DR-active day" in str(exc)
    else:
        raise AssertionError("Expected missing DR day to raise ValueError")


def test_ablation_script_imports() -> None:
    module = _import_script("18_run_ablation_study.py")
    assert "residual_v2_full" in module.ABLATION_CASES


def test_final_thesis_table_contains_required_columns_and_pm_format() -> None:
    module = _import_script("16_compare_multiseed_vs_baselines.py")
    baseline = pd.DataFrame(
        {
            "controller": ["no_battery"],
            "daily_cost_EUR": [1.0],
            "objective_value": [2.0],
            "carbon_emissions_kgCO2": [3.0],
            "imported_energy_kWh": [4.0],
            "max_grid_import_kW": [5.0],
            "VPP_tracking_RMSE_kW": [6.0],
            "DR_success_rate_pct": [7.0],
            "DR_violation_energy_kWh": [8.0],
            "battery_throughput_kWh": [9.0],
            "equivalent_full_cycles": [10.0],
            "terminal_SOC_error": [11.0],
        }
    )
    summary = pd.DataFrame(
        {
            "daily_cost_EUR_mean": [1.0],
            "daily_cost_EUR_std": [0.1],
            "objective_value_mean": [2.0],
            "objective_value_std": [0.2],
            "carbon_emissions_kgCO2_mean": [3.0],
            "carbon_emissions_kgCO2_std": [0.3],
            "imported_energy_kWh_mean": [4.0],
            "imported_energy_kWh_std": [0.4],
            "max_grid_import_kW_mean": [5.0],
            "max_grid_import_kW_std": [0.5],
            "VPP_tracking_RMSE_kW_mean": [6.0],
            "VPP_tracking_RMSE_kW_std": [0.6],
            "DR_success_rate_pct_mean": [7.0],
            "DR_success_rate_pct_std": [0.7],
            "DR_violation_energy_kWh_mean": [8.0],
            "DR_violation_energy_kWh_std": [0.8],
            "battery_throughput_kWh_mean": [9.0],
            "battery_throughput_kWh_std": [0.9],
            "equivalent_full_cycles_mean": [10.0],
            "equivalent_full_cycles_std": [1.0],
            "terminal_SOC_error_mean": [11.0],
            "terminal_SOC_error_std": [1.1],
        }
    )
    final = module.build_final_table(baseline, summary)
    required = ["controller", *module.DISPLAY_METRICS]
    assert list(final.columns) == required
    residual_row = final[final["controller"] == "Residual Safe-SAC v2"].iloc[0]
    assert "±" in residual_row["daily_cost_EUR"]
def _consistent_mock_traj(pv_value: float = 10.0, start: str = "2019-01-01") -> pd.DataFrame:
    periods = 4
    return pd.DataFrame(
        {
            "timestamp_utc": pd.date_range(start, periods=periods, freq="15min"),
            "P_grid_kW": [100.0] * periods,
            "P_import_kW": [100.0] * periods,
            "P_export_kW": [0.0] * periods,
            "Pgrid_ref_kW": [90.0] * periods,
            "DR_active": [0, 1, 0, 0],
            "DR_import_limit_kW": [500.0] * periods,
            "P_batt_safe_kW": [0.0] * periods,
            "SOC": [0.55] * periods,
            "Ppv_kW": [pv_value] * periods,
            "P_total_dc_kW": [120.0] * periods,
            "carbon_gCO2_per_kWh_proxy": [500.0] * periods,
            "price_buy_EUR_per_kWh": [0.05] * periods,
        }
    )


def test_final_consistency_validator_catches_mismatched_pv() -> None:
    module = _import_script("21_make_consistent_final_results.py")
    trajectories = {"a": _consistent_mock_traj(10.0), "b": _consistent_mock_traj(11.0)}
    try:
        module.validate_consistent_trajectories(trajectories)
    except ValueError as exc:
        assert "PV generation mismatch" in str(exc)
    else:
        raise AssertionError("Expected PV mismatch to raise ValueError")


def test_final_consistency_validator_catches_timestamp_range() -> None:
    module = _import_script("21_make_consistent_final_results.py")
    trajectories = {"a": _consistent_mock_traj(10.0), "b": _consistent_mock_traj(10.0, start="2019-01-02")}
    try:
        module.validate_consistent_trajectories(trajectories)
    except ValueError as exc:
        assert "Timestamp range mismatch" in str(exc)
    else:
        raise AssertionError("Expected timestamp mismatch to raise ValueError")


def test_final_consistent_comparison_contains_required_columns() -> None:
    module = _import_script("21_make_consistent_final_results.py")
    row = {col: 1.0 for col in module.FINAL_COLUMNS}
    row.update(
        {
            "controller": "no_battery",
            "evaluation_split": "test",
            "evaluation_days": 1,
            "start_timestamp": "2019-01-01",
            "end_timestamp": "2019-01-01 00:45:00",
        }
    )
    formatted = module.build_formatted_table(pd.DataFrame([row]), None)
    assert list(formatted.columns) == module.FINAL_COLUMNS


def test_consistent_ranking_excludes_no_battery_from_best_tradeoff() -> None:
    module = _import_script("21_make_consistent_final_results.py")
    rows = []
    for controller, cost in [("no_battery", 1.0), ("greedy_tracking", 2.0), ("Residual Safe-SAC v2", 3.0)]:
        row = {col: 1.0 for col in module.FINAL_COLUMNS}
        row.update(
            {
                "controller": controller,
                "daily_cost_EUR": cost,
                "objective_value": cost,
                "carbon_emissions_kgCO2": cost,
                "VPP_tracking_RMSE_kW": cost,
                "DR_success_rate_pct": 100.0 - cost,
                "DR_violation_energy_kWh": cost,
                "terminal_SOC_error": cost,
            }
        )
        rows.append(row)
    rankings = module.build_rankings(pd.DataFrame(rows))
    no_battery_flag = rankings.loc[rankings["controller"] == "no_battery", "best_tradeoff_flag"].iloc[0]
    assert bool(no_battery_flag) is False
    assert rankings["best_tradeoff_flag"].sum() == 1


def test_reward_sensitivity_is_labeled_fixed_policy() -> None:
    module = _import_script("18_run_ablation_study.py")
    assert "fixed trained policy" in module.FIXED_POLICY_NOTE
    assert "not retrained policy ablation" in module.FIXED_POLICY_NOTE
