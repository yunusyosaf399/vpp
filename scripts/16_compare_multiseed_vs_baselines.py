from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DISPLAY_METRICS = [
    "daily_cost_EUR",
    "objective_value",
    "carbon_emissions_kgCO2",
    "imported_energy_kWh",
    "max_grid_import_kW",
    "VPP_tracking_RMSE_kW",
    "DR_success_rate_pct",
    "DR_violation_energy_kWh",
    "battery_throughput_kWh",
    "equivalent_full_cycles",
    "terminal_SOC_error",
]

RANK_METRICS = {
    "cost_rank": ("daily_cost_EUR", True),
    "carbon_rank": ("carbon_emissions_kgCO2", True),
    "VPP_RMSE_rank": ("VPP_tracking_RMSE_kW", True),
    "DR_success_rank": ("DR_success_rate_pct", False),
    "throughput_rank": ("battery_throughput_kWh", True),
    "terminal_SOC_rank": ("terminal_SOC_error", True),
}


def fmt(value: float) -> str:
    return f"{float(value):.3f}"


def fmt_pm(mean: float, std: float) -> str:
    return f"{float(mean):.3f} ± {float(std):.3f}"


def build_numeric_comparison(baseline_df: pd.DataFrame, multiseed_summary: pd.DataFrame) -> pd.DataFrame:
    baseline = baseline_df.copy()
    baseline = baseline[baseline["controller"].astype(str) != "residual Safe-SAC v2"].copy()
    rows = []
    for _, row in baseline.iterrows():
        out = {"controller": row["controller"]}
        for metric in DISPLAY_METRICS:
            out[metric] = float(row[metric]) if metric in row and pd.notna(row[metric]) else pd.NA
        rows.append(out)

    summary = multiseed_summary.iloc[0]
    out = {"controller": "Residual Safe-SAC v2"}
    for metric in DISPLAY_METRICS:
        out[metric] = float(summary[f"{metric}_mean"]) if f"{metric}_mean" in summary else pd.NA
    rows.append(out)
    return pd.DataFrame(rows)


def build_final_table(baseline_df: pd.DataFrame, multiseed_summary: pd.DataFrame) -> pd.DataFrame:
    numeric = build_numeric_comparison(baseline_df, multiseed_summary)
    final = numeric.copy().astype(object)
    for idx, row in final.iterrows():
        is_residual_v2 = str(row["controller"]) == "Residual Safe-SAC v2"
        for metric in DISPLAY_METRICS:
            value = numeric.loc[idx, metric]
            if pd.isna(value):
                final.loc[idx, metric] = ""
            elif is_residual_v2 and f"{metric}_std" in multiseed_summary.columns:
                summary = multiseed_summary.iloc[0]
                final.loc[idx, metric] = fmt_pm(summary[f"{metric}_mean"], summary[f"{metric}_std"])
            else:
                final.loc[idx, metric] = fmt(value)
    return final


def build_rankings(numeric_df: pd.DataFrame) -> pd.DataFrame:
    rankings = numeric_df[["controller"]].copy()
    for rank_col, (metric, ascending) in RANK_METRICS.items():
        if metric in numeric_df.columns:
            rankings[rank_col] = pd.to_numeric(numeric_df[metric], errors="coerce").rank(
                method="min", ascending=ascending
            )
        else:
            rankings[rank_col] = pd.NA
    rank_cols = list(RANK_METRICS.keys())
    rankings["average_rank"] = rankings[rank_cols].mean(axis=1, skipna=True)
    return rankings.sort_values("average_rank").reset_index(drop=True)


def write_markdown(df: pd.DataFrame, path: Path) -> None:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in cols) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create final multi-seed controller comparison table.")
    parser.add_argument("--baseline", default="results/tables/residual_v2_controller_comparison.csv")
    parser.add_argument("--summary", default="results/tables/residual_v2_multiseed_summary.csv")
    args = parser.parse_args()

    baseline_path = ROOT / args.baseline
    summary_path = ROOT / args.summary
    baseline_df = pd.read_csv(baseline_path)
    summary_df = pd.read_csv(summary_path)
    numeric = build_numeric_comparison(baseline_df, summary_df)
    final = build_final_table(baseline_df, summary_df)
    rankings = build_rankings(numeric)

    out_csv = ROOT / "results" / "tables" / "final_thesis_controller_comparison.csv"
    out_md = ROOT / "results" / "tables" / "final_thesis_controller_comparison.md"
    rankings_csv = ROOT / "results" / "tables" / "controller_rankings.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(out_csv, index=False)
    write_markdown(final, out_md)
    rankings.to_csv(rankings_csv, index=False)
    # Backward-compatible filenames for existing notes/scripts.
    final.to_csv(ROOT / "results" / "tables" / "final_multiseed_controller_comparison.csv", index=False)
    write_markdown(final, ROOT / "results" / "tables" / "final_multiseed_controller_comparison.md")
    print(final.to_string(index=False))
    print(f"Saved CSV: {out_csv}")
    print(f"Saved Markdown: {out_md}")
    print(f"Saved rankings: {rankings_csv}")


if __name__ == "__main__":
    main()
