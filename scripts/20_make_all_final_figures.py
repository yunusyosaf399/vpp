from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _import_script(script_name: str):
    path = ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def numeric_value(value: object) -> float:
    text = str(value).replace("$\\pm$", "\u00b1")
    if "\u00b1" in text:
        text = text.split("\u00b1", 1)[0].strip()
    return float(pd.to_numeric(pd.Series([text]), errors="coerce").iloc[0])


def savefig(base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(base.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()


def load_or_create_final_table() -> pd.DataFrame:
    path = ROOT / "results" / "tables" / "final_consistent_controller_comparison.csv"
    if not path.exists():
        module = _import_script("21_make_consistent_final_results.py")
        module.make_consistent_final_results(ROOT / "configs" / "residual_safesac_v2.yaml", "test", 92)
    return pd.read_csv(path)


def plot_cost_carbon(df: pd.DataFrame, out_base: Path) -> None:
    x = range(len(df))
    cost = [numeric_value(v) for v in df["daily_cost_EUR"]]
    carbon = [numeric_value(v) for v in df["carbon_emissions_kgCO2"]]
    fig, ax1 = plt.subplots(figsize=(11, 4.5))
    ax1.bar(x, cost, color="tab:blue", alpha=0.75)
    ax1.set_ylabel("EUR")
    ax2 = ax1.twinx()
    ax2.plot(x, carbon, color="tab:green", marker="o")
    ax2.set_ylabel("kgCO2")
    ax1.set_xticks(list(x), df["controller"], rotation=30, ha="right")
    ax1.set_title("Consistent Controller Cost and Carbon Performance")
    savefig(out_base)


def plot_vpp_dr(df: pd.DataFrame, out_base: Path) -> None:
    x = range(len(df))
    rmse = [numeric_value(v) for v in df["VPP_tracking_RMSE_kW"]]
    dr = [numeric_value(v) for v in df["DR_success_rate_pct"]]
    fig, ax1 = plt.subplots(figsize=(11, 4.5))
    ax1.bar(x, rmse, color="tab:orange", alpha=0.8)
    ax1.set_ylabel("kW")
    ax2 = ax1.twinx()
    ax2.plot(x, dr, color="tab:red", marker="o")
    ax2.set_ylabel("%")
    ax1.set_xticks(list(x), df["controller"], rotation=30, ha="right")
    ax1.set_title("Consistent Controller VPP Tracking and DR Compliance")
    savefig(out_base)


def plot_battery_soc(df: pd.DataFrame, out_base: Path) -> None:
    x = range(len(df))
    throughput = [numeric_value(v) for v in df["battery_throughput_kWh"]]
    soc = [numeric_value(v) for v in df["terminal_SOC_error"]]
    fig, ax1 = plt.subplots(figsize=(11, 4.5))
    ax1.bar(x, throughput, color="tab:purple", alpha=0.75)
    ax1.set_ylabel("kWh")
    ax2 = ax1.twinx()
    ax2.plot(x, soc, color="tab:blue", marker="o")
    ax2.set_ylabel("SOC fraction")
    ax1.set_xticks(list(x), df["controller"], rotation=30, ha="right")
    ax1.set_title("Consistent Battery Use and Terminal SOC Fairness")
    savefig(out_base)


def plot_ranking(out_base: Path) -> None:
    ranking_path = ROOT / "results" / "tables" / "final_consistent_controller_rankings.csv"
    if not ranking_path.exists():
        _import_script("21_make_consistent_final_results.py").make_consistent_final_results(
            ROOT / "configs" / "residual_safesac_v2.yaml", "test", 92
        )
    rankings = pd.read_csv(ranking_path)
    plt.figure(figsize=(9, 4.2))
    colors = ["tab:green" if bool(flag) else "tab:cyan" for flag in rankings["best_tradeoff_flag"]]
    plt.bar(rankings["controller"], rankings["average_rank"], color=colors, alpha=0.8)
    plt.ylabel("Average rank")
    plt.xticks(rotation=30, ha="right")
    plt.title("Consistent Controller Ranking Across Thesis Metrics")
    savefig(out_base)


def make_all_final_figures(config_path: Path, model_path: Path | None, split: str) -> None:
    figures_dir = ROOT / "results" / "figures"
    df = load_or_create_final_table()
    plot_cost_carbon(df, figures_dir / "final_consistent_cost_carbon")
    plot_vpp_dr(df, figures_dir / "final_consistent_vpp_dr")
    plot_battery_soc(df, figures_dir / "final_consistent_battery_soc")
    plot_ranking(figures_dir / "final_consistent_ranking")

    zoom = _import_script("19_make_dr_event_zoom_plot.py")
    try:
        zoom.make_dr_event_zoom(config_path, model_path, split)
    except ValueError as exc:
        print(f"Skipped DR zoom: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create final consistent thesis figures.")
    parser.add_argument("--config", default="configs/residual_safesac_v2.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    make_all_final_figures(resolve_path(args.config), resolve_path(args.model) if args.model else None, args.split)
    print(f"Saved final consistent figures under {ROOT / 'results' / 'figures'}")


if __name__ == "__main__":
    main()
