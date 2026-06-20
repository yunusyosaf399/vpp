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

from green_dc_vpp.baselines import build_baseline_controllers
from green_dc_vpp.config import load_config
from green_dc_vpp.envs import BatteryVPPEnv
from green_dc_vpp.metrics import compute_trajectory_metrics
from green_dc_vpp.utils import ensure_dir


ORDER = ["no_battery", "rule_based", "tou_self_consumption", "carbon_aware", "greedy_tracking", "direct Safe-SAC", "residual Safe-SAC"]
LABELS = {
    "no_battery": "No battery",
    "rule_based": "Rule-based",
    "tou_self_consumption": "TOU/self-consumption",
    "carbon_aware": "Carbon-aware",
    "greedy_tracking": "Greedy tracking",
    "direct Safe-SAC": "Direct Safe-SAC",
    "residual Safe-SAC": "Residual Safe-SAC",
}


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


def summarize(name: str, rows: list[dict]) -> dict:
    out = pd.DataFrame(rows).mean(numeric_only=True).to_dict()
    out["controller"] = name
    return out


def plot_summary(df: pd.DataFrame, out_path: Path) -> None:
    metrics = [
        ("daily_cost_EUR", "Cost"),
        ("VPP_tracking_RMSE_kW", "VPP RMSE"),
        ("DR_success_rate_pct", "DR success"),
        ("max_grid_import_kW", "Peak import"),
        ("battery_throughput_kWh", "Battery throughput"),
        ("terminal_SOC_error", "Terminal SOC error"),
    ]
    controller_names = df["controller"].astype(str)
    labels = controller_names.map(LABELS).fillna(controller_names)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (metric, title) in zip(axes.ravel(), metrics):
        ax.bar(labels, df[metric])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare residual Safe-SAC against baselines and direct Safe-SAC.")
    parser.add_argument("--config", default="configs/residual_safesac.yaml")
    parser.add_argument("--model", default="results/models/residual_safesac_best.zip")
    parser.add_argument("--direct-model", default="results/models/sac_green_dc_vpp_best.zip")
    parser.add_argument("--split", default="test")
    parser.add_argument("--days", type=int, default=30)
    args = parser.parse_args()

    residual_cfg = load_config(resolve_path(args.config))
    direct_cfg = load_config(ROOT / "configs" / "default.yaml")
    df = load_processed_dataset(residual_cfg)
    probe_env = BatteryVPPEnv(df, config=residual_cfg, split=args.split, sequential=True)
    days = min(args.days, len(probe_env.daily_start_indices))
    controllers = {c.name: c for c in build_baseline_controllers(probe_env.df, P_batt_max_kW=probe_env.P_batt_max_kW)}

    rows: list[dict] = []
    for name in ["no_battery", "rule_based", "tou_self_consumption", "carbon_aware", "greedy_tracking"]:
        env_cfg = residual_cfg
        disable_battery = name == "no_battery"
        if name != "greedy_tracking":
            env_cfg = direct_cfg
        env = BatteryVPPEnv(df, config=env_cfg, split=args.split, sequential=True, disable_battery=disable_battery)
        metric_rows = [compute_trajectory_metrics(run_controller(env, controllers[name], day)) for day in range(days)]
        rows.append(summarize(name, metric_rows))

    direct_model_path = resolve_path(args.direct_model)
    if direct_model_path.exists():
        direct_model = SAC.load(direct_model_path)
        env = BatteryVPPEnv(df, config=direct_cfg, split=args.split, sequential=True)
        rows.append(summarize("direct Safe-SAC", [compute_trajectory_metrics(run_model(env, direct_model, day)) for day in range(days)]))

    residual_model_path = resolve_path(args.model)
    if not residual_model_path.exists():
        raise FileNotFoundError(f"Residual Safe-SAC model not found: {residual_model_path}")
    residual_model = SAC.load(residual_model_path)
    env = BatteryVPPEnv(df, config=residual_cfg, split=args.split, sequential=True)
    rows.append(summarize("residual Safe-SAC", [compute_trajectory_metrics(run_model(env, residual_model, day)) for day in range(days)]))

    comparison = pd.DataFrame(rows)
    comparison["controller"] = pd.Categorical(comparison["controller"], categories=ORDER, ordered=True)
    comparison = comparison.sort_values("controller").reset_index(drop=True)
    tables_dir = ensure_dir(ROOT / "results" / "tables")
    figures_dir = ensure_dir(ROOT / "results" / "figures")
    out_csv = tables_dir / "final_controller_comparison.csv"
    comparison.to_csv(out_csv, index=False)
    plot_summary(comparison, figures_dir / "final_controller_comparison_bars.png")
    cols = ["controller", "daily_cost_EUR", "VPP_tracking_RMSE_kW", "DR_success_rate_pct", "battery_throughput_kWh", "terminal_SOC_error"]
    print(comparison[cols].to_string(index=False))
    print(f"Saved comparison: {out_csv}")


if __name__ == "__main__":
    main()
