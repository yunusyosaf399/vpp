from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


ORDER = ["no_battery", "greedy_tracking", "direct Safe-SAC", "residual Safe-SAC", "residual Safe-SAC v2"]


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_processed_dataset(cfg) -> pd.DataFrame:
    return pd.read_parquet(resolve_path(cfg.paths.get("processed_parquet", "data/processed/green_dc_vpp_rl_2019_15min.parquet")))


def run_controller(env: BatteryVPPEnv, controller, day: int) -> pd.DataFrame:
    obs, _ = env.reset(options={"day_index": day})
    done = False
    while not done:
        action = controller.act(obs, env.get_action_context())
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    return env.trajectory_dataframe()


def run_model(env: BatteryVPPEnv, model: SAC, day: int) -> pd.DataFrame:
    obs, _ = env.reset(options={"day_index": day})
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    return env.trajectory_dataframe()


def summarize(name: str, metric_rows: list[dict]) -> dict:
    out = pd.DataFrame(metric_rows).mean(numeric_only=True).to_dict()
    out["controller"] = name
    return out


def plot(df: pd.DataFrame, out_path: Path) -> None:
    metrics = [
        ("daily_cost_EUR", "Cost"),
        ("VPP_tracking_RMSE_kW", "VPP RMSE"),
        ("DR_success_rate_pct", "DR success"),
        ("battery_throughput_kWh", "Throughput"),
        ("terminal_SOC_error", "Terminal SOC error"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.8 * len(metrics), 4))
    for ax, (col, title) in zip(axes, metrics):
        ax.bar(df["controller"], df[col])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare residual Safe-SAC v2 against prior controllers.")
    parser.add_argument("--config", default="configs/residual_safesac_v2.yaml")
    parser.add_argument("--model", default="results/models/residual_safesac_v2_best.zip")
    parser.add_argument("--split", default="test")
    parser.add_argument("--days", type=int, default=30)
    args = parser.parse_args()
    v2_cfg = load_config(resolve_path(args.config))
    v1_cfg = load_config(ROOT / "configs" / "residual_safesac.yaml")
    direct_cfg = load_config(ROOT / "configs" / "default.yaml")
    df = load_processed_dataset(v2_cfg)
    probe = BatteryVPPEnv(df, config=v2_cfg, split=args.split, sequential=True)
    days = min(args.days, len(probe.daily_start_indices))
    controllers = {c.name: c for c in build_baseline_controllers(probe.df, P_batt_max_kW=probe.P_batt_max_kW)}

    rows = []
    env = BatteryVPPEnv(df, config=direct_cfg, split=args.split, sequential=True, disable_battery=True)
    rows.append(summarize("no_battery", [compute_trajectory_metrics(run_controller(env, controllers["no_battery"], d)) for d in range(days)]))
    env = BatteryVPPEnv(df, config=v2_cfg, split=args.split, sequential=True)
    rows.append(summarize("greedy_tracking", [compute_trajectory_metrics(run_controller(env, controllers["greedy_tracking"], d)) for d in range(days)]))

    optional_models = [
        ("direct Safe-SAC", ROOT / "results" / "models" / "sac_green_dc_vpp_best.zip", direct_cfg),
        ("residual Safe-SAC", ROOT / "results" / "models" / "residual_safesac_best.zip", v1_cfg),
        ("residual Safe-SAC v2", resolve_path(args.model), v2_cfg),
    ]
    for name, model_path, cfg in optional_models:
        if not model_path.exists():
            continue
        model = SAC.load(model_path)
        env = BatteryVPPEnv(df, config=cfg, split=args.split, sequential=True)
        rows.append(summarize(name, [compute_trajectory_metrics(run_model(env, model, d)) for d in range(days)]))

    comparison = pd.DataFrame(rows)
    comparison["controller"] = pd.Categorical(comparison["controller"], categories=ORDER, ordered=True)
    comparison = comparison.sort_values("controller").reset_index(drop=True)
    tables_dir = ensure_dir(ROOT / "results" / "tables")
    figures_dir = ensure_dir(ROOT / "results" / "figures")
    out_csv = tables_dir / "residual_v2_controller_comparison.csv"
    comparison.to_csv(out_csv, index=False)
    plot(comparison, figures_dir / "residual_v2_controller_comparison_bars.png")
    cols = ["controller", "daily_cost_EUR", "VPP_tracking_RMSE_kW", "DR_success_rate_pct", "battery_throughput_kWh", "terminal_SOC_error"]
    print(comparison[cols].to_string(index=False))
    print(f"Saved comparison: {out_csv}")


if __name__ == "__main__":
    main()
