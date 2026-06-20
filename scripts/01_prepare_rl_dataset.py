from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from green_dc_vpp.data_loader import load_dataset
from green_dc_vpp.preprocessing import add_time_features, ensure_forecast_columns
from green_dc_vpp.utils import ensure_dir


def build_columns_table(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(dtype) for dtype in df.dtypes],
            "missing_count": [int(df[col].isna().sum()) for col in df.columns],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare an RL-ready green data-center VPP dataset.")
    parser.add_argument("--data", required=True, help="Path to source CSV or CSV.GZ dataset")
    parser.add_argument("--out", required=True, help="Output parquet path")
    args = parser.parse_args()

    df = load_dataset(args.data)
    df = add_time_features(df)
    df = ensure_forecast_columns(df)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    ensure_dir(out_path.parent)

    csv_path = out_path.with_suffix(".csv")
    df.to_parquet(out_path, index=False)
    df.to_csv(csv_path, index=False)

    tables_dir = ensure_dir(ROOT / "results" / "tables")
    columns_path = tables_dir / "rl_dataset_columns.csv"
    build_columns_table(df).to_csv(columns_path, index=False)

    print(f"Loaded rows: {len(df)}")
    print(f"Saved parquet: {out_path}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved columns table: {columns_path}")


if __name__ == "__main__":
    main()
