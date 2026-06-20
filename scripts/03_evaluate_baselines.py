from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from green_dc_vpp.baselines import build_baseline_controllers
from green_dc_vpp.config import load_config
from green_dc_vpp.envs import BatteryVPPEnv
from green_dc_vpp.metrics import compute_trajectory_metrics
from green_dc_vpp.plotting import plot_baseline_summary, plot_grid_tracking, plot_soc_trajectory
from green_dc_vpp.utils import ensure_dir


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_processed_dataset(cfg) -> pd.DataFrame:
    path = resolve_path(cfg.paths.get("processed_parquet", "data/processed/green_dc_vpp_rl_2019_15min.parquet"))
    if not path.exists():
        raise FileNotFoundError(f"Processed RL dataset not found: {path}")
    return pd.read_parquet(path)


def run_controller(env: BatteryVPPEnv, controller, day_index: int) -> pd.DataFrame:
    obs, info = env.reset(options={"day_index": day_index})
    done = False
    while not done:
        action = controller.act(obs, env.get_action_context())
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return env.trajectory_dataframe()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate deterministic baselines on the battery-only VPP environment.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", default="test")
    parser.add_argument("--days", type=int, default=30)
    args = parser.parse_args()

    cfg = load_config(resolve_path(args.config))
    df = load_processed_dataset(cfg)
    probe_env = BatteryVPPEnv(df, config=cfg, split=args.split, sequential=True)
    days = min(args.days, len(probe_env.daily_start_indices))
    controllers = build_baseline_controllers(probe_env.df, P_batt_max_kW=probe_env.P_batt_max_kW)

    trajectories_dir = ensure_dir(ROOT / "results" / "trajectories")
    tables_dir = ensure_dir(ROOT / "results" / "tables")
    figures_dir = ensure_dir(ROOT / "results" / "figures")

    rows: list[dict] = []
    example_by_name: dict[str, pd.DataFrame] = {}
    for controller in controllers:
        disable_battery = controller.name == "no_battery"
        controller_cfg = cfg
        if controller.name == "residual_zero":
            controller_cfg = dict(cfg)
            controller_cfg["control"] = {"mode": "residual_sac", "residual_power_limit_fraction": 0.25, "greedy_prior_enabled": True}
        env = BatteryVPPEnv(df, config=controller_cfg, split=args.split, sequential=True, disable_battery=disable_battery)
        for day_index in range(days):
            traj = run_controller(env, controller, day_index)
            metrics = compute_trajectory_metrics(traj)
            metrics.update({"controller": controller.name, "episode": day_index})
            rows.append(metrics)
            if day_index == 0:
                example_by_name[controller.name] = traj.copy()
                traj.to_csv(trajectories_dir / f"baseline_{controller.name}_example.csv", index=False)

    episode_df = pd.DataFrame(rows)
    metric_cols = [col for col in episode_df.columns if col not in {"controller", "episode"}]
    summary = episode_df.groupby("controller", as_index=False)[metric_cols].mean(numeric_only=True)

    episode_path = tables_dir / "baseline_episode_metrics.csv"
    summary_path = tables_dir / "baseline_summary_metrics.csv"
    episode_df.to_csv(episode_path, index=False)
    summary.to_csv(summary_path, index=False)

    plot_baseline_summary(summary, figures_dir / "baseline_summary.png")
    if "greedy_tracking" in example_by_name:
        example = example_by_name["greedy_tracking"]
    else:
        example = next(iter(example_by_name.values()))
    plot_grid_tracking(example, figures_dir / "baseline_grid_tracking_example.png")
    plot_soc_trajectory(example, figures_dir / "baseline_soc_example.png")

    display_cols = [
        "controller",
        "daily_cost_EUR",
        "VPP_tracking_RMSE_kW",
        "DR_success_rate_pct",
        "max_grid_import_kW",
        "battery_throughput_kWh",
        "final_SOC",
    ]
    print(summary[display_cols].sort_values("VPP_tracking_RMSE_kW").to_string(index=False))
    print(f"Saved episode metrics: {episode_path}")
    print(f"Saved summary metrics: {summary_path}")


if __name__ == "__main__":
    main()
