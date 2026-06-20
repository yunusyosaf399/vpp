from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from green_dc_vpp.baselines import GreedyTrackingController
from green_dc_vpp.config import load_config
from green_dc_vpp.envs import BatteryVPPEnv
from green_dc_vpp.metrics import compute_trajectory_metrics
from green_dc_vpp.utils import ensure_dir


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_processed_dataset(cfg) -> pd.DataFrame:
    return pd.read_parquet(resolve_path(cfg.paths.get("processed_parquet", "data/processed/green_dc_vpp_rl_2019_15min.parquet")))


def run_fixed_policy(env: BatteryVPPEnv, policy_name: str, day: int) -> pd.DataFrame:
    obs, _ = env.reset(options={"day_index": day})
    greedy = GreedyTrackingController(P_batt_max_kW=env.P_batt_max_kW)
    done = False
    rng = np.random.default_rng(42 + day)
    while not done:
        if policy_name == "always_discharge":
            action = np.asarray([1.0], dtype=np.float32)
        elif policy_name == "always_charge":
            action = np.asarray([-1.0], dtype=np.float32)
        elif policy_name == "zero_action":
            action = np.asarray([0.0], dtype=np.float32)
        elif policy_name == "random_action":
            action = np.asarray([rng.uniform(-1.0, 1.0)], dtype=np.float32)
        elif policy_name == "greedy_tracking":
            action = greedy.act(obs, env.get_action_context())
        else:
            raise ValueError(policy_name)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    return env.trajectory_dataframe()


def action_sign_sanity(df: pd.DataFrame, cfg, split: str) -> pd.DataFrame:
    rows: list[dict] = []
    for label, action in [("discharge_plus_one", 1.0), ("charge_minus_one", -1.0), ("zero", 0.0)]:
        env = BatteryVPPEnv(df, config=cfg, split=split, sequential=True)
        env.reset(options={"day_index": 0})
        _, _, _, _, info = env.step(np.asarray([action], dtype=np.float32))
        rows.append(
            {
                "case": label,
                "action": action,
                "P_batt_raw_kW": info["P_batt_raw_kW"],
                "P_batt_safe_kW": info["P_batt_safe_kW"],
                "P_import_kW": info["P_import_kW"],
                "SOC": info["SOC"],
                "grid_import_contract_limit_kW": info["grid_import_contract_limit_kW"],
            }
        )
    out = pd.DataFrame(rows)
    zero_import = float(out.loc[out["case"] == "zero", "P_import_kW"].iloc[0])
    zero_soc = float(out.loc[out["case"] == "zero", "SOC"].iloc[0])
    out["reduces_grid_import_vs_zero"] = out["P_import_kW"] < zero_import
    out["increases_grid_import_vs_zero"] = out["P_import_kW"] > zero_import
    out["soc_decreases_vs_zero"] = out["SOC"] < zero_soc
    out["soc_increases_vs_zero"] = out["SOC"] > zero_soc
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug fixed battery action policies and action sign conventions.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--days", type=int, default=1)
    args = parser.parse_args()

    cfg = load_config(resolve_path(args.config))
    df = load_processed_dataset(cfg)
    tables_dir = ensure_dir(ROOT / "results" / "tables")

    sign_df = action_sign_sanity(df, cfg, args.split)
    sign_path = tables_dir / "action_sign_sanity_check.csv"
    sign_df.to_csv(sign_path, index=False)

    policy_names = ["always_discharge", "always_charge", "zero_action", "random_action", "greedy_tracking"]
    rows: list[dict] = []
    probe_env = BatteryVPPEnv(df, config=cfg, split=args.split, sequential=True)
    days = min(args.days, len(probe_env.daily_start_indices))
    for policy_name in policy_names:
        metrics_rows: list[dict] = []
        env = BatteryVPPEnv(df, config=cfg, split=args.split, sequential=True)
        for day in range(days):
            traj = run_fixed_policy(env, policy_name, day)
            metrics_rows.append(compute_trajectory_metrics(traj))
        metrics = pd.DataFrame(metrics_rows).mean(numeric_only=True).to_dict()
        metrics["policy"] = policy_name
        rows.append(metrics)
    debug_df = pd.DataFrame(rows)
    cols = [
        "policy",
        "daily_cost_EUR",
        "VPP_tracking_RMSE_kW",
        "final_SOC",
        "terminal_SOC_error",
        "hard_clip_fraction_pct",
        "battery_throughput_kWh",
        "max_grid_import_kW",
    ]
    debug_path = tables_dir / "debug_policy_actions.csv"
    debug_df[cols].to_csv(debug_path, index=False)

    print(f"Saved action sign sanity check: {sign_path}")
    print(sign_df.to_string(index=False))
    print(f"Saved debug policy table: {debug_path}")
    print(debug_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
