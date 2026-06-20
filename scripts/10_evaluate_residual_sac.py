from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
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


PRINT_COLS = [
    "controller",
    "daily_cost_EUR",
    "objective_value",
    "VPP_tracking_RMSE_kW",
    "VPP_tracking_MAE_kW",
    "DR_success_rate_pct",
    "feasible_DR_success_pct",
    "max_grid_import_kW",
    "battery_throughput_kWh",
    "equivalent_full_cycles",
    "min_SOC",
    "max_SOC",
    "final_SOC",
    "terminal_SOC_error",
    "hard_clip_fraction_pct",
    "soft_coach_fraction_pct",
]


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_processed_dataset(cfg) -> pd.DataFrame:
    return pd.read_parquet(resolve_path(cfg.paths.get("processed_parquet", "data/processed/green_dc_vpp_rl_2019_15min.parquet")))


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=170, bbox_inches="tight")
    plt.close()


def plot_residual_outputs(traj: pd.DataFrame, cfg, figures_dir: Path) -> None:
    example = traj[traj["episode"] == traj["episode"].min()].copy() if "episode" in traj else traj.copy()
    ts = pd.to_datetime(example["timestamp_utc"])
    battery = cfg.get("battery", {})

    plt.figure(figsize=(11, 4))
    plt.plot(ts, example["P_grid_kW"], label="P_grid_kW")
    plt.plot(ts, example["Pgrid_ref_kW"], label="Pgrid_ref_kW")
    if "DR_active" in example and example["DR_active"].astype(bool).any():
        active = example["DR_active"].astype(bool)
        plt.fill_between(ts, example["P_grid_kW"].min(), example["P_grid_kW"].max(), where=active, alpha=0.15, label="DR active")
        if "DR_import_limit_kW" in example:
            plt.plot(ts, example["DR_import_limit_kW"], linestyle=":", label="DR import limit")
    plt.ylabel("kW")
    plt.legend()
    plt.title("Residual Safe-SAC Grid Import vs Reference")
    savefig(figures_dir / "residual_safesac_grid_import_vs_ref.png")

    plt.figure(figsize=(11, 4))
    plt.plot(ts, example["P_batt_greedy_kW"], label="Greedy prior")
    plt.plot(ts, example["P_batt_residual_kW"], label="Residual")
    plt.plot(ts, example["P_batt_safe_kW"], label="Safe applied")
    plt.plot(ts, example["safe_upper_kW"], linestyle="--", linewidth=0.9, label="safe upper")
    plt.plot(ts, example["safe_lower_kW"], linestyle="--", linewidth=0.9, label="safe lower")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("kW")
    plt.legend()
    plt.title("Residual Safe-SAC Action Decomposition")
    savefig(figures_dir / "residual_safesac_action_decomposition.png")

    plt.figure(figsize=(11, 3.5))
    plt.plot(ts, example["SOC"], label="SOC")
    plt.axhline(float(battery.get("SOC_min", 0.2)), linestyle="--", label="SOC min")
    plt.axhline(float(battery.get("SOC_reserve", 0.3)), linestyle=":", label="reserve SOC")
    plt.axhline(float(battery.get("SOC_max", 0.9)), linestyle="--", label="SOC max")
    plt.axhline(float(battery.get("SOC_initial", 0.55)), linestyle="-.", label="target SOC")
    plt.ylim(0, 1)
    plt.ylabel("SOC")
    plt.legend()
    plt.title("Residual Safe-SAC SOC")
    savefig(figures_dir / "residual_safesac_soc.png")

    penalty_cols = [c for c in example.columns if c.endswith("_penalty")]
    if penalty_cols:
        vals = example[penalty_cols].mean(numeric_only=True).sort_values(ascending=False)
        plt.figure(figsize=(10, 4))
        plt.bar(vals.index, vals.values)
        plt.xticks(rotation=35, ha="right")
        plt.ylabel("Mean penalty")
        plt.title("Residual Safe-SAC Objective Decomposition")
        savefig(figures_dir / "residual_safesac_objective_decomposition.png")


def evaluate(model: SAC, df: pd.DataFrame, cfg, split: str, days: int):
    env = BatteryVPPEnv(df, config=cfg, split=split, sequential=True)
    days = min(days, len(env.daily_start_indices))
    metrics_rows = []
    trajectories = []
    for day in range(days):
        obs, _ = env.reset(options={"day_index": day})
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        traj = env.trajectory_dataframe()
        traj["episode"] = day
        trajectories.append(traj)
        metrics = compute_trajectory_metrics(traj)
        metrics["controller"] = "Residual Safe-SAC"
        metrics["episode"] = day
        metrics_rows.append(metrics)
    episodes = pd.DataFrame(metrics_rows)
    summary = episodes.drop(columns=["episode"]).groupby("controller", as_index=False).mean(numeric_only=True)
    return pd.concat(trajectories, ignore_index=True), episodes, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate residual Safe-SAC.")
    parser.add_argument("--config", default="configs/residual_safesac.yaml")
    parser.add_argument("--model", default="results/models/residual_safesac_best.zip")
    parser.add_argument("--split", default="test")
    parser.add_argument("--days", type=int, default=30)
    args = parser.parse_args()
    cfg = load_config(resolve_path(args.config))
    model_path = resolve_path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Residual Safe-SAC model not found: {model_path}")
    model = SAC.load(model_path)
    df = load_processed_dataset(cfg)
    traj, episodes, summary = evaluate(model, df, cfg, args.split, args.days)
    tables_dir = ensure_dir(ROOT / "results" / "tables")
    trajectories_dir = ensure_dir(ROOT / "results" / "trajectories")
    figures_dir = ensure_dir(ROOT / "results" / "figures")
    traj.to_csv(trajectories_dir / "residual_safesac_test_trajectory.csv", index=False)
    episodes.to_csv(tables_dir / "residual_safesac_test_episode_metrics.csv", index=False)
    summary[PRINT_COLS].to_csv(tables_dir / "residual_safesac_test_metrics.csv", index=False)
    plot_residual_outputs(traj, cfg, figures_dir)
    print(summary[PRINT_COLS].to_string(index=False))


if __name__ == "__main__":
    main()
