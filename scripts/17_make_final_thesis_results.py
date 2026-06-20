from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


REQUIRED_COLUMNS = [
    "controller",
    "daily_cost_EUR",
    "objective_value",
    "carbon_emissions_kgCO2",
    "carbon_intensity_avg_gCO2_per_kWh",
    "imported_energy_kWh",
    "exported_energy_kWh",
    "pv_generation_kWh",
    "renewable_self_consumption_ratio_pct",
    "max_grid_import_kW",
    "VPP_tracking_RMSE_kW",
    "VPP_tracking_MAE_kW",
    "DR_success_rate_pct",
    "DR_violation_energy_kWh",
    "battery_throughput_kWh",
    "equivalent_full_cycles",
    "terminal_SOC_error",
    "hard_clip_fraction_pct",
    "soft_coach_fraction_pct",
]

CONTROLLER_ORDER = [
    "no_battery",
    "rule_based",
    "tou_self_consumption",
    "carbon_aware",
    "greedy_tracking",
    "direct Safe-SAC",
    "residual Safe-SAC",
    "Residual Safe-SAC v2",
]

RANK_SPECS = {
    "cost_rank": ("daily_cost_EUR", True),
    "objective_rank": ("objective_value", True),
    "carbon_rank": ("carbon_emissions_kgCO2", True),
    "VPP_RMSE_rank": ("VPP_tracking_RMSE_kW", True),
    "DR_success_rank": ("DR_success_rate_pct", False),
    "throughput_rank": ("battery_throughput_kWh", True),
    "terminal_SOC_rank": ("terminal_SOC_error", True),
}


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def normalize_controller_name(name: str) -> str:
    mapping = {
        "sac": "direct Safe-SAC",
        "safe_sac": "direct Safe-SAC",
        "direct_safesac": "direct Safe-SAC",
        "residual_safesac": "residual Safe-SAC",
        "residual Safe-SAC v2": "Residual Safe-SAC v2",
        "residual_safesac_v2": "Residual Safe-SAC v2",
    }
    return mapping.get(str(name), str(name))


def read_optional_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def coerce_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "controller" not in df.columns:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    out = df.copy()
    out["controller"] = out["controller"].map(normalize_controller_name)
    for col in REQUIRED_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    return out[REQUIRED_COLUMNS]


def combine_baselines(*frames: pd.DataFrame) -> pd.DataFrame:
    rows = []
    seen: set[str] = set()
    for frame in frames:
        clean = coerce_rows(frame)
        for _, row in clean.iterrows():
            controller = str(row["controller"])
            if controller in seen or controller == "Residual Safe-SAC v2":
                continue
            seen.add(controller)
            rows.append(row.to_dict())
    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def multiseed_numeric_row(summary: pd.DataFrame) -> dict[str, object]:
    row: dict[str, object] = {"controller": "Residual Safe-SAC v2"}
    if summary.empty:
        for col in REQUIRED_COLUMNS[1:]:
            row[col] = pd.NA
        return row
    source = summary.iloc[0]
    for col in REQUIRED_COLUMNS[1:]:
        mean_col = f"{col}_mean"
        row[col] = source[mean_col] if mean_col in summary.columns else pd.NA
    return row


def build_numeric_table(
    comparison_df: pd.DataFrame,
    baseline_summary_df: pd.DataFrame,
    multiseed_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    baseline = combine_baselines(comparison_df, baseline_summary_df)
    rows = baseline.to_dict("records")
    rows.append(multiseed_numeric_row(multiseed_summary_df))
    numeric = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
    numeric = numeric[numeric["controller"].isin(CONTROLLER_ORDER)].copy()
    numeric["controller"] = pd.Categorical(numeric["controller"], CONTROLLER_ORDER, ordered=True)
    numeric = numeric.sort_values("controller", na_position="last").reset_index(drop=True)
    numeric["controller"] = numeric["controller"].astype(str)
    return numeric


def _fmt_number(value: object) -> str:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return "NA"
    return f"{float(numeric):.3f}"


def _fmt_pm(mean: object, std: object, latex: bool = False) -> str:
    mean_num = pd.to_numeric(pd.Series([mean]), errors="coerce").iloc[0]
    std_num = pd.to_numeric(pd.Series([std]), errors="coerce").iloc[0]
    if pd.isna(mean_num):
        return "NA"
    if pd.isna(std_num):
        return f"{float(mean_num):.3f}"
    symbol = r" $\pm$ " if latex else " \u00b1 "
    return f"{float(mean_num):.3f}{symbol}{float(std_num):.3f}"


def build_formatted_table(
    numeric_df: pd.DataFrame,
    multiseed_summary_df: pd.DataFrame,
    latex: bool = False,
) -> pd.DataFrame:
    formatted = numeric_df.copy().astype(object)
    summary = multiseed_summary_df.iloc[0] if not multiseed_summary_df.empty else pd.Series(dtype=float)
    for idx, row in numeric_df.iterrows():
        is_v2 = str(row["controller"]) == "Residual Safe-SAC v2"
        for col in REQUIRED_COLUMNS[1:]:
            if is_v2 and f"{col}_mean" in summary.index:
                formatted.loc[idx, col] = _fmt_pm(summary.get(f"{col}_mean"), summary.get(f"{col}_std"), latex=latex)
            else:
                formatted.loc[idx, col] = _fmt_number(row[col])
    return formatted


def build_rankings(numeric_df: pd.DataFrame) -> pd.DataFrame:
    rankings = numeric_df[["controller"]].copy()
    for rank_col, (metric, ascending) in RANK_SPECS.items():
        values = pd.to_numeric(numeric_df.get(metric), errors="coerce")
        rankings[rank_col] = values.rank(method="min", ascending=ascending)
    rank_cols = list(RANK_SPECS)
    rankings["average_rank"] = rankings[rank_cols].mean(axis=1, skipna=True)
    return rankings.sort_values("average_rank", na_position="last").reset_index(drop=True)


def write_markdown(df: pd.DataFrame, path: Path, note: str | None = None) -> None:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in cols) + " |")
    if note:
        lines.extend(["", note])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex(df: pd.DataFrame, path: Path) -> None:
    safe = df.copy()
    safe.columns = [c.replace("_", r"\_") for c in safe.columns]
    lines = ["\\begin{tabular}{l" + "r" * (len(safe.columns) - 1) + "}", "\\hline"]
    lines.append(" & ".join(safe.columns) + r" \\")
    lines.append("\\hline")
    for _, row in safe.iterrows():
        values = [str(v).replace("_", r"\_") for v in row.tolist()]
        lines.append(" & ".join(values) + r" \\")
    lines.extend(["\\hline", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_final_thesis_results(
    comparison_path: Path,
    baseline_summary_path: Path,
    multiseed_summary_path: Path,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparison = read_optional_csv(comparison_path)
    baseline_summary = read_optional_csv(baseline_summary_path)
    multiseed_summary = read_optional_csv(multiseed_summary_path)
    numeric = build_numeric_table(comparison, baseline_summary, multiseed_summary)
    formatted = build_formatted_table(numeric, multiseed_summary)
    latex_formatted = build_formatted_table(numeric, multiseed_summary, latex=True)
    rankings = build_rankings(numeric)

    out_dir.mkdir(parents=True, exist_ok=True)
    formatted.to_csv(out_dir / "final_thesis_controller_comparison.csv", index=False)
    write_markdown(formatted, out_dir / "final_thesis_controller_comparison.md")
    write_latex(latex_formatted, out_dir / "final_thesis_controller_comparison.tex")
    rankings.to_csv(out_dir / "controller_rankings.csv", index=False)
    write_markdown(
        rankings,
        out_dir / "controller_rankings.md",
        note="Note: no_battery has zero throughput because it has no active storage device.",
    )
    return formatted, rankings


def main() -> None:
    parser = argparse.ArgumentParser(description="Create final thesis-ready controller tables and rankings.")
    parser.add_argument("--comparison", default="results/tables/residual_v2_controller_comparison.csv")
    parser.add_argument("--baseline-summary", default="results/tables/baseline_summary_metrics.csv")
    parser.add_argument("--multiseed-summary", default="results/tables/residual_v2_multiseed_summary.csv")
    parser.add_argument("--out-dir", default="results/tables")
    args = parser.parse_args()

    final, rankings = make_final_thesis_results(
        resolve_path(args.comparison),
        resolve_path(args.baseline_summary),
        resolve_path(args.multiseed_summary),
        resolve_path(args.out_dir),
    )
    print(final.to_string(index=False))
    print()
    print(rankings.to_string(index=False))


if __name__ == "__main__":
    main()
