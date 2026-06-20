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

from green_dc_vpp.baselines import build_baseline_controllers
from green_dc_vpp.config import load_config
from green_dc_vpp.envs import BatteryVPPEnv
from green_dc_vpp.metrics import compute_trajectory_metrics
from green_dc_vpp.utils import ensure_dir


ORDER = ["no_battery", "rule_based", "tou_self_consumption", "carbon_aware", "greedy_tracking", "Safe-SAC"]


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_processed_dataset(cfg) -> pd.DataFrame:
    return pd.read_parquet(resolve_path(cfg.paths.get("processed_parquet", "data/processed/green_dc_vpp_rl_2019_15min.parquet")))


def run_env_policy(env: BatteryVPPEnv, policy, day: int, is_sac: bool = False, deterministic: bool = True) -> pd.DataFrame:
    obs, _ = env.reset(options={"day_index": day})
    done = False
    while not done:
        if is_sac:
            action, _ = policy.predict(obs, deterministic=deterministic)
        else:
            action = policy.act(obs, env.get_action_context())
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    return env.trajectory_dataframe()


def summarize_controller(name: str, metrics_rows: list[dict]) -> dict:
    df = pd.DataFrame(metrics_rows)
    summary = df.mean(numeric_only=True).to_dict()
    summary["controller"] = name
    return summary


def write_markdown_table(df: pd.DataFrame, path: Path) -> None:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        values = []
        for col in cols:
            value = row[col]
            values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Safe-SAC against deterministic baselines.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", default="test")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--model", default="results/models/sac_green_dc_vpp.zip")
    args = parser.parse_args()

    cfg = load_config(resolve_path(args.config))
    df = load_processed_dataset(cfg)
    probe_env = BatteryVPPEnv(df, config=cfg, split=args.split, sequential=True)
    days = min(args.days, len(probe_env.daily_start_indices))
    controllers = build_baseline_controllers(probe_env.df, P_batt_max_kW=probe_env.P_batt_max_kW)
    controller_map = {controller.name: controller for controller in controllers}

    rows: list[dict] = []
    for name in ORDER:
        metrics_rows: list[dict] = []
        if name == "Safe-SAC":
            model_path = resolve_path(args.model)
            if not model_path.exists():
                raise FileNotFoundError(f"SAC model not found: {model_path}. Run scripts/04_train_sac.py first.")
            model = SAC.load(model_path)
            env = BatteryVPPEnv(df, config=cfg, split=args.split, sequential=True)
            for day in range(days):
                traj = run_env_policy(env, model, day, is_sac=True, deterministic=True)
                metrics_rows.append(compute_trajectory_metrics(traj))
        else:
            controller = controller_map[name]
            env = BatteryVPPEnv(df, config=cfg, split=args.split, sequential=True, disable_battery=(name == "no_battery"))
            for day in range(days):
                traj = run_env_policy(env, controller, day)
                metrics_rows.append(compute_trajectory_metrics(traj))
        rows.append(summarize_controller(name, metrics_rows))

    comparison = pd.DataFrame(rows)
    comparison["controller"] = pd.Categorical(comparison["controller"], categories=ORDER, ordered=True)
    comparison = comparison.sort_values("controller").reset_index(drop=True)

    tables_dir = ensure_dir(ROOT / "results" / "tables")
    csv_path = tables_dir / "main_controller_comparison.csv"
    md_path = tables_dir / "main_controller_comparison.md"
    comparison.to_csv(csv_path, index=False)
    write_markdown_table(comparison, md_path)

    display_cols = [
        "controller",
        "daily_cost_EUR",
        "VPP_tracking_RMSE_kW",
        "DR_success_rate_pct",
        "max_grid_import_kW",
        "battery_throughput_kWh",
        "terminal_SOC_error",
    ]
    print(comparison[display_cols].to_string(index=False))
    print(f"Saved comparison: {csv_path}")
    print(f"Saved markdown: {md_path}")


if __name__ == "__main__":
    main()
