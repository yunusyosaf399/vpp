from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from stable_baselines3 import SAC

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from green_dc_vpp.config import load_config
from green_dc_vpp.envs import BatteryVPPEnv
from green_dc_vpp.metrics import compute_trajectory_metrics
from green_dc_vpp.utils import ensure_dir


METRIC_COLUMNS = [
    "controller",
    "daily_cost_EUR",
    "objective_value",
    "imported_energy_kWh",
    "exported_energy_kWh",
    "battery_throughput_kWh",
    "equivalent_full_cycles",
    "max_grid_import_kW",
    "peak_contract_violation_count",
    "peak_contract_violation_energy_kWh",
    "VPP_tracking_RMSE_kW",
    "VPP_tracking_MAE_kW",
    "DR_success_rate_pct",
    "feasible_DR_success_pct",
    "DR_violation_energy_kWh",
    "min_SOC",
    "max_SOC",
    "final_SOC",
    "terminal_SOC_error",
    "hard_clip_fraction_pct",
    "soft_coach_fraction_pct",
    "mean_reward",
]


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_processed_dataset(cfg) -> pd.DataFrame:
    return pd.read_parquet(resolve_path(cfg.paths.get("processed_parquet", "data/processed/green_dc_vpp_rl_2019_15min.parquet")))


def evaluate_sac(model: SAC, df: pd.DataFrame, cfg, split: str, days: int, deterministic: bool = True):
    env = BatteryVPPEnv(df, config=cfg, split=split, sequential=True)
    days = min(days, len(env.daily_start_indices))
    metrics_rows: list[dict] = []
    traj_rows: list[pd.DataFrame] = []
    for day in range(days):
        obs, _ = env.reset(options={"day_index": day})
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        traj = env.trajectory_dataframe()
        traj["episode"] = day
        traj_rows.append(traj)
        metrics = compute_trajectory_metrics(traj)
        metrics["controller"] = "Safe-SAC"
        metrics["episode"] = day
        metrics_rows.append(metrics)
    episode_metrics = pd.DataFrame(metrics_rows)
    summary = episode_metrics.drop(columns=["episode"]).groupby("controller", as_index=False).mean(numeric_only=True)
    return pd.concat(traj_rows, ignore_index=True), episode_metrics, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Safe-SAC on the VPP environment.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", default="test")
    parser.add_argument("--days", type=int, default=None)
    parser.add_argument("--model", default="results/models/sac_green_dc_vpp.zip")
    parser.add_argument("--stochastic", action="store_true")
    args = parser.parse_args()

    cfg = load_config(resolve_path(args.config))
    days = int(args.days or cfg.get("evaluation", {}).get("test_days", 30))
    deterministic = bool(cfg.get("evaluation", {}).get("deterministic", True)) and not args.stochastic
    df = load_processed_dataset(cfg)
    model_path = resolve_path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"SAC model not found: {model_path}. Run scripts/04_train_sac.py first.")
    model = SAC.load(model_path)

    traj, episode_metrics, summary = evaluate_sac(model, df, cfg, args.split, days, deterministic=deterministic)
    trajectories_dir = ensure_dir(ROOT / "results" / "trajectories")
    tables_dir = ensure_dir(ROOT / "results" / "tables")
    traj.to_csv(trajectories_dir / "sac_test_trajectory.csv", index=False)
    summary[METRIC_COLUMNS].to_csv(tables_dir / "sac_test_metrics.csv", index=False)
    episode_metrics.to_csv(tables_dir / "sac_test_episode_metrics.csv", index=False)

    print(summary[METRIC_COLUMNS].to_string(index=False))
    print(f"Saved trajectory: {trajectories_dir / 'sac_test_trajectory.csv'}")
    print(f"Saved metrics: {tables_dir / 'sac_test_metrics.csv'}")


if __name__ == "__main__":
    main()
