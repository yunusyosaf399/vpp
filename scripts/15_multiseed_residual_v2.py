from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd
from stable_baselines3 import SAC

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from green_dc_vpp.config import load_config
from green_dc_vpp.envs import BatteryVPPEnv
from green_dc_vpp.metrics import compute_trajectory_metrics
from green_dc_vpp.utils import ensure_dir


def _load_train_module():
    path = ROOT / "scripts" / "12_train_residual_sac_v2.py"
    spec = importlib.util.spec_from_file_location("train_residual_sac_v2", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load training module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_processed_dataset(cfg) -> pd.DataFrame:
    return pd.read_parquet(resolve_path(cfg.paths.get("processed_parquet", "data/processed/green_dc_vpp_rl_2019_15min.parquet")))


def evaluate_model(model_path: Path, cfg, df: pd.DataFrame, split: str = "test") -> dict:
    model = SAC.load(model_path)
    env = BatteryVPPEnv(df, config=cfg, split=split, sequential=True)
    rows = []
    for day in range(len(env.daily_start_indices)):
        obs, _ = env.reset(options={"day_index": day})
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        rows.append(compute_trajectory_metrics(env.trajectory_dataframe()))
    return pd.DataFrame(rows).mean(numeric_only=True).to_dict()


def summarize_multiseed(per_seed_df: pd.DataFrame) -> pd.DataFrame:
    numeric = per_seed_df.select_dtypes(include="number").drop(columns=["seed"], errors="ignore")
    summary: dict[str, float | str] = {"controller": "Residual Safe-SAC v2"}
    for col in numeric.columns:
        summary[f"{col}_mean"] = float(numeric[col].mean())
        summary[f"{col}_std"] = float(numeric[col].std(ddof=1)) if len(numeric) > 1 else 0.0
    return pd.DataFrame([summary])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate residual Safe-SAC v2 across multiple seeds.")
    parser.add_argument("--config", default="configs/residual_safesac_v2.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--timesteps", type=int, default=100000)
    parser.add_argument("--eval-freq", type=int, default=10000)
    parser.add_argument("--split", default="test")
    parser.add_argument("--no-progress-bar", action="store_true")
    parser.add_argument(
        "--evaluate-existing-only",
        action="store_true",
        help="Skip training and evaluate existing seed-specific best models.",
    )
    args = parser.parse_args()

    train_module = _load_train_module()
    cfg = load_config(resolve_path(args.config))
    df = load_processed_dataset(cfg)
    tables_dir = ensure_dir(ROOT / "results" / "tables")

    metric_rows = []
    for seed in args.seeds:
        run_name = train_module.default_run_name(seed)
        if args.evaluate_existing_only:
            paths = train_module.make_run_paths(run_name)
            if not paths["best_model"].exists():
                raise FileNotFoundError(f"Missing existing seed model: {paths['best_model']}")
        else:
            paths = train_module.train_residual_safesac_v2(
                config_path=args.config,
                timesteps=args.timesteps,
                seed=seed,
                eval_freq=args.eval_freq,
                save_best=True,
                no_progress_bar=args.no_progress_bar,
                run_name=run_name,
            )
        metrics = evaluate_model(paths["best_model"], cfg, df, split=args.split)
        metrics["seed"] = seed
        metrics["run_name"] = run_name
        metrics["model_path"] = str(paths["best_model"])
        metric_rows.append(metrics)
        print(f"Finished seed {seed}: RMSE={metrics.get('VPP_tracking_RMSE_kW', float('nan')):.3f}")

    per_seed = pd.DataFrame(metric_rows)
    summary = summarize_multiseed(per_seed)
    per_seed_path = tables_dir / "residual_v2_multiseed_test_metrics.csv"
    summary_path = tables_dir / "residual_v2_multiseed_summary.csv"
    per_seed.to_csv(per_seed_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(f"Saved per-seed metrics: {per_seed_path}")
    print(f"Saved multi-seed summary: {summary_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
