from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from green_dc_vpp.config import load_config
from green_dc_vpp.envs import BatteryVPPEnv
from green_dc_vpp.metrics import compute_trajectory_metrics
from green_dc_vpp.utils import ensure_dir


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_processed_dataset(cfg) -> pd.DataFrame:
    path = resolve_path(cfg.paths.get("processed_parquet", "data/processed/green_dc_vpp_rl_2019_15min.parquet"))
    if not path.exists():
        raise FileNotFoundError(f"Processed RL dataset not found: {path}")
    return pd.read_parquet(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test the battery-only VPP Gymnasium environment.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", default="validation")
    args = parser.parse_args()

    cfg = load_config(resolve_path(args.config))
    df = load_processed_dataset(cfg)
    env = BatteryVPPEnv(df, config=cfg, split=args.split, sequential=True)
    obs, info = env.reset(seed=42)

    first_reward = None
    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if first_reward is None:
            first_reward = reward
        done = terminated or truncated

    traj = env.trajectory_dataframe()
    metrics = compute_trajectory_metrics(traj)

    trajectories_dir = ensure_dir(ROOT / "results" / "trajectories")
    tables_dir = ensure_dir(ROOT / "results" / "tables")
    traj_path = trajectories_dir / "smoke_test_random_policy.csv"
    metrics_path = tables_dir / "smoke_test_metrics.csv"
    traj.to_csv(traj_path, index=False)
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

    print(f"Observation shape: {env.observation_space.shape}")
    print(f"Action space: {env.action_space}")
    print(f"First reward: {first_reward:.6f}")
    print(pd.DataFrame([metrics]).to_string(index=False))
    print(f"Saved trajectory: {traj_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
