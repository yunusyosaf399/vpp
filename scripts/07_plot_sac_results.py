from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "no_battery": "No battery",
    "rule_based": "Rule-based",
    "tou_self_consumption": "TOU/self-consumption",
    "carbon_aware": "Carbon-aware",
    "greedy_tracking": "Greedy tracking",
    "Safe-SAC": "Safe-SAC",
}


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def save(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=170, bbox_inches="tight")
    plt.close()


def plot_training_curve(figures_dir: Path) -> None:
    path = ROOT / "results" / "tables" / "sac_training_log.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    if "timesteps" not in df.columns:
        return
    y = "mean_reward" if "mean_reward" in df.columns else "objective_value"
    plt.figure(figsize=(8, 4))
    plt.plot(df["timesteps"], df[y], marker="o")
    plt.xlabel("Training timesteps")
    plt.ylabel(y)
    plt.title("Safe-SAC Validation Curve")
    save(figures_dir / "sac_training_curve.png")


def plot_sac_trajectory(figures_dir: Path, cfg: dict) -> None:
    path = ROOT / "results" / "trajectories" / "sac_test_trajectory.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    if "episode" in df.columns:
        df = df[df["episode"] == df["episode"].min()].copy()
    ts = pd.to_datetime(df["timestamp_utc"])

    plt.figure(figsize=(11, 4))
    plt.plot(ts, df["P_import_kW"], label="Grid import")
    plt.plot(ts, df["Pgrid_ref_kW"], label="VPP reference")
    if "DR_active" in df and df["DR_active"].astype(bool).any():
        active = df["DR_active"].astype(bool)
        plt.fill_between(ts, df["P_import_kW"].min(), df["P_import_kW"].max(), where=active, alpha=0.15, label="DR active")
    plt.ylabel("kW")
    plt.xlabel("Time")
    plt.legend()
    plt.title("Safe-SAC Grid Import vs VPP Reference")
    save(figures_dir / "sac_grid_import_vs_ref.png")

    plt.figure(figsize=(11, 3.5))
    plt.plot(ts, df["tracking_error_kW"], color="tab:red")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("kW")
    plt.xlabel("Time")
    plt.title("Safe-SAC Tracking Error")
    save(figures_dir / "sac_tracking_error.png")

    battery = cfg.get("battery", {})
    plt.figure(figsize=(11, 3.5))
    plt.plot(ts, df["SOC"], label="SOC", color="tab:green")
    plt.axhline(float(battery.get("SOC_min", 0.2)), color="tab:red", linestyle="--", label="SOC min")
    plt.axhline(float(battery.get("SOC_max", 0.9)), color="tab:orange", linestyle="--", label="SOC max")
    plt.axhline(float(battery.get("SOC_reserve", 0.3)), color="tab:purple", linestyle=":", label="SOC reserve")
    plt.axhline(float(battery.get("SOC_initial", 0.55)), color="black", linestyle="-.", label="target")
    plt.ylim(0, 1)
    plt.ylabel("SOC")
    plt.xlabel("Time")
    plt.legend()
    plt.title("Safe-SAC Battery SOC")
    save(figures_dir / "sac_soc_trajectory.png")

    plt.figure(figsize=(11, 4))
    plt.plot(ts, df["P_batt_raw_kW"], label="Raw SAC action")
    plt.plot(ts, df["P_batt_safe_kW"], label="Safe applied action")
    if "safe_upper_kW" in df:
        plt.plot(ts, df["safe_upper_kW"], linestyle="--", linewidth=0.9, label="safe upper")
    if "safe_lower_kW" in df:
        plt.plot(ts, df["safe_lower_kW"], linestyle="--", linewidth=0.9, label="safe lower")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("kW")
    plt.xlabel("Time")
    plt.legend()
    plt.title("Safe-SAC Raw vs Safe Battery Action")
    save(figures_dir / "sac_raw_vs_safe_action.png")

    penalty_cols = [c for c in df.columns if c.endswith("_penalty")]
    if penalty_cols:
        values = df[penalty_cols].mean(numeric_only=True).sort_values(ascending=False)
        plt.figure(figsize=(9, 4))
        plt.bar(values.index, values.values)
        plt.xticks(rotation=35, ha="right")
        plt.ylabel("Mean penalty")
        plt.title("Safe-SAC Objective Decomposition")
        save(figures_dir / "sac_objective_decomposition.png")


def plot_comparison(figures_dir: Path) -> None:
    path = ROOT / "results" / "tables" / "main_controller_comparison.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    labels = df["controller"].map(LABELS).fillna(df["controller"])
    metrics = [
        ("daily_cost_EUR", "Cost"),
        ("VPP_tracking_RMSE_kW", "VPP RMSE"),
        ("DR_success_rate_pct", "DR success"),
        ("max_grid_import_kW", "Peak import"),
        ("battery_throughput_kWh", "Battery throughput"),
        ("terminal_SOC_error", "Terminal SOC error"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (metric, title) in zip(axes.ravel(), metrics):
        if metric not in df:
            ax.axis("off")
            continue
        ax.bar(labels, df[metric])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35)
    save(figures_dir / "controller_comparison_bars.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Safe-SAC thesis result plots.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    with resolve_path(args.config).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    figures_dir = ROOT / "results" / "figures"
    plot_training_curve(figures_dir)
    plot_sac_trajectory(figures_dir, cfg)
    plot_comparison(figures_dir)
    print(f"Saved available SAC result figures to: {figures_dir}")


if __name__ == "__main__":
    main()
