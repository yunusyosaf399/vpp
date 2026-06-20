from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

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


def evaluate_model(model: SAC, df: pd.DataFrame, cfg, split: str, days: int = 3) -> dict[str, float]:
    env = BatteryVPPEnv(df, config=cfg, split=split, sequential=True)
    days = min(days, len(env.daily_start_indices))
    rows: list[dict[str, float]] = []
    for day in range(days):
        obs, _ = env.reset(options={"day_index": day})
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        rows.append(compute_trajectory_metrics(env.trajectory_dataframe()))
    return pd.DataFrame(rows).mean(numeric_only=True).to_dict()


def validation_score(metrics: dict[str, float]) -> float:
    """Lower is better; favors tracking, terminal SOC recovery, low clipping, and DR success."""

    dr_success = float(metrics.get("DR_success_rate_pct", 100.0))
    return (
        float(metrics.get("VPP_tracking_RMSE_kW", 1e6))
        + 250.0 * float(metrics.get("terminal_SOC_error", 1.0))
        + 2.0 * float(metrics.get("hard_clip_fraction_pct", 100.0))
        + 5.0 * max(0.0, 100.0 - dr_success)
    )


class ValidationCallback(BaseCallback):
    def __init__(self, df: pd.DataFrame, cfg, eval_freq: int, models_dir: Path, save_best: bool, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.df = df
        self.cfg = cfg
        self.eval_freq = max(1, int(eval_freq))
        self.models_dir = models_dir
        self.save_best = save_best
        self.rows: list[dict] = []
        self.best_score = float("inf")

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq == 0:
            metrics = evaluate_model(self.model, self.df, self.cfg, split="validation", days=3)
            metrics["timesteps"] = self.num_timesteps
            metrics["validation_score"] = validation_score(metrics)
            self.rows.append(metrics)
            if self.save_best and metrics["validation_score"] < self.best_score:
                self.best_score = float(metrics["validation_score"])
                self.model.save(self.models_dir / "sac_green_dc_vpp_best.zip")
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SAC for the green data-center VPP environment.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--eval-freq", type=int, default=None)
    parser.add_argument("--save-best", action="store_true")
    parser.add_argument("--no-progress-bar", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(resolve_path(args.config))
    train_cfg = cfg.get("training", {})
    total_timesteps = int(args.timesteps or train_cfg.get("total_timesteps", 100000))
    seed = int(args.seed if args.seed is not None else train_cfg.get("seed", 42))
    device = args.device or train_cfg.get("device", "auto")
    progress_bar = bool(train_cfg.get("progress_bar", False)) and not args.no_progress_bar

    set_random_seed(seed)
    df = load_processed_dataset(cfg)

    logs_dir = ensure_dir(ROOT / "results" / "logs")
    models_dir = ensure_dir(ROOT / "results" / "models")
    tables_dir = ensure_dir(ROOT / "results" / "tables")

    env = Monitor(BatteryVPPEnv(df, config=cfg, split="train", seed=seed), filename=str(logs_dir / "sac_train_monitor"))
    eval_freq = int(args.eval_freq or max(96, min(5000, max(1, total_timesteps // 5))))
    callback = ValidationCallback(df, cfg, eval_freq=eval_freq, models_dir=models_dir, save_best=args.save_best)

    learning_starts = min(int(train_cfg.get("learning_starts", 5000)), max(1, total_timesteps // 5))
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=float(train_cfg.get("learning_rate", 3e-4)),
        buffer_size=int(train_cfg.get("buffer_size", 300000)),
        batch_size=int(train_cfg.get("batch_size", 256)),
        gamma=float(train_cfg.get("gamma", 0.99)),
        tau=float(train_cfg.get("tau", 0.005)),
        train_freq=int(train_cfg.get("train_freq", 1)),
        gradient_steps=int(train_cfg.get("gradient_steps", 1)),
        learning_starts=learning_starts,
        ent_coef=train_cfg.get("ent_coef", "auto"),
        seed=seed,
        device=device,
        verbose=0,
    )
    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=progress_bar)

    latest_path = models_dir / "sac_green_dc_vpp_latest.zip"
    compat_path = models_dir / "sac_green_dc_vpp.zip"
    model.save(latest_path)
    model.save(compat_path)

    if not callback.rows:
        metrics = evaluate_model(model, df, cfg, split="validation", days=3)
        metrics["timesteps"] = total_timesteps
        metrics["validation_score"] = validation_score(metrics)
        callback.rows.append(metrics)
    if args.save_best and not (models_dir / "sac_green_dc_vpp_best.zip").exists():
        model.save(models_dir / "sac_green_dc_vpp_best.zip")
    log_df = pd.DataFrame(callback.rows)
    log_df.to_csv(tables_dir / "sac_training_log.csv", index=False)

    print(f"Saved latest model: {latest_path}")
    print(f"Saved compatibility model: {compat_path}")
    if (models_dir / "sac_green_dc_vpp_best.zip").exists():
        print(f"Saved best model: {models_dir / 'sac_green_dc_vpp_best.zip'}")
    print(f"Saved training log: {tables_dir / 'sac_training_log.csv'}")
    print(log_df.tail(1).to_string(index=False))


if __name__ == "__main__":
    main()
