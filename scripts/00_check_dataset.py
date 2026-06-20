from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from green_dc_vpp.data_loader import TIMESTAMP_COLUMN, load_dataset
from green_dc_vpp.metrics import missing_value_summary, numeric_summary
from green_dc_vpp.utils import ensure_dir


KEY_COLUMNS = [
    "P_IT_kW",
    "P_cooling_kW",
    "P_total_dc_kW",
    "Ppv_kW",
    "price_buy_EUR_per_kWh",
    "carbon_gCO2_per_kWh_proxy",
    "Pgrid_ref_kW",
    "DR_active",
]


def infer_sampling_interval(df: pd.DataFrame) -> str:
    diffs = df[TIMESTAMP_COLUMN].sort_values().diff().dropna()
    if diffs.empty:
        return "unknown"
    mode = diffs.mode()
    return str(mode.iloc[0] if not mode.empty else diffs.iloc[0])


def build_column_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = missing_value_summary(df)
    numeric = numeric_summary(df).reset_index().rename(columns={"index": "column"})
    return summary.merge(numeric, on="column", how="left")


def print_key_stats(df: pd.DataFrame) -> None:
    dr_limit_col = "DR_import_limit_kW" if "DR_import_limit_kW" in df.columns else "DR_import_limit_for_model_kW"
    key_cols = [col for col in KEY_COLUMNS + [dr_limit_col] if col in df.columns]
    print("\nKey min/max/mean:")
    for col in key_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        print(f"  {col}: min={series.min():.6g}, max={series.max():.6g}, mean={series.mean():.6g}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the green data-center VPP benchmark dataset.")
    parser.add_argument("--data", required=True, help="Path to CSV or CSV.GZ dataset")
    args = parser.parse_args()

    df = load_dataset(args.data)
    tables_dir = ensure_dir(ROOT / "results" / "tables")

    print(f"Dataset: {args.data}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Timestamp range: {df[TIMESTAMP_COLUMN].min()} -> {df[TIMESTAMP_COLUMN].max()}")
    print(f"Sampling interval: {infer_sampling_interval(df)}")

    print("\nColumns:")
    for col in df.columns:
        print(f"  - {col}")

    missing = df.isna().sum()
    print("\nMissing values:")
    for col, count in missing.items():
        if count:
            print(f"  {col}: {count}")
    if int(missing.sum()) == 0:
        print("  No missing values.")

    print("\nNumeric summary:")
    print(numeric_summary(df).to_string())

    print("\nSplit counts:")
    print(df["split"].value_counts(dropna=False).to_string())
    print_key_stats(df)

    audit = pd.DataFrame(
        [
            {"metric": "rows", "value": len(df)},
            {"metric": "columns", "value": len(df.columns)},
            {"metric": "timestamp_start", "value": df[TIMESTAMP_COLUMN].min()},
            {"metric": "timestamp_end", "value": df[TIMESTAMP_COLUMN].max()},
            {"metric": "sampling_interval", "value": infer_sampling_interval(df)},
            {"metric": "missing_values_total", "value": int(missing.sum())},
        ]
    )
    for split_name, count in df["split"].value_counts(dropna=False).items():
        audit.loc[len(audit)] = {"metric": f"split_{split_name}_rows", "value": int(count)}

    audit.to_csv(tables_dir / "dataset_audit.csv", index=False)
    build_column_summary(df).to_csv(tables_dir / "dataset_column_summary.csv", index=False)
    print(f"\nSaved: {tables_dir / 'dataset_audit.csv'}")
    print(f"Saved: {tables_dir / 'dataset_column_summary.csv'}")


if __name__ == "__main__":
    main()
