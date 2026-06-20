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
    return pd.read_parquet(resolve_path(cfg.paths.get("processed_parquet", "data/processed/green_dc_vpp_rl_2019_15min.parquet")))


def default_run_name(seed: int) -> str:
    return f"residual_safesac_v2_seed{seed}"


def make_run_paths(run_name: str) -> dict[str, Path]:
    return {
        "latest_model": ROOT / "results" / "models" / f"{run_name}_latest.zip",
        "best_model": ROOT / "results" / "models" / f"{run_name}_best.zip",
        "training_log": ROOT / "results" / "tables" / f"{run_name}_training_log.csv",
        "monitor_log_base": ROOT / "results" / "logs" / f"{run_name}_train_monitor",
    }


def validation_score(metrics: dict[str, float]) -> float:
    return (
        float(metrics.get("VPP_tracking_RMSE_kW", 1e6))
        + 300.0 * float(metrics.get("terminal_SOC_error", 1.0))
        + 0.02 * float(metrics.get("battery_throughput_kWh", 0.0))
        + 2.0 * float(metrics.get("hard_clip_fraction_pct", 100.0))
        + 5.0 * max(0.0, 100.0 - float(metrics.get("DR_success_rate_pct", 100.0)))
    )


def evaluate_model(model: SAC, df: pd.DataFrame, cfg, split: str, days: int = 3) -> dict[str, float]:
    env = BatteryVPPEnv(df, config=cfg, split=split, sequential=True)
    rows = []
    for day in range(min(days, len(env.daily_start_indices))):
        obs, _ = env.reset(options={"day_index": day})
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        rows.append(compute_trajectory_metrics(env.trajectory_dataframe()))
    return pd.DataFrame(rows).mean(numeric_only=True).to_dict()


class V2Callback(BaseCallback):
    def __init__(self, df: pd.DataFrame, cfg, eval_freq: int, best_model_path: Path, save_best: bool) -> None:
        super().__init__(0)
        self.df = df
        self.cfg = cfg
        self.eval_freq = max(1, int(eval_freq))
        self.best_model_path = best_model_path
        self.save_best = save_best
        self.best_score = float("inf")
        self.rows: list[dict] = []

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq == 0:
            metrics = evaluate_model(self.model, self.df, self.cfg, "validation", days=3)
            metrics["timesteps"] = self.num_timesteps
            metrics["validation_score"] = validation_score(metrics)
            self.rows.append(metrics)
            if self.save_best and metrics["validation_score"] < self.best_score:
                self.best_score = metrics["validation_score"]
                self.model.save(self.best_model_path)
        return True


def train_residual_safesac_v2(
    config_path: str | Path = "configs/residual_safesac_v2.yaml",
    timesteps: int | None = None,
    seed: int | None = None,
    eval_freq: int | None = None,
    save_best: bool = False,
    no_progress_bar: bool = True,
    device: str | None = None,
    run_name: str | None = None,
) -> dict[str, Path]:
    cfg = load_config(resolve_path(config_path))
    train_cfg = cfg.get("training", {})
    total_timesteps = int(timesteps or train_cfg.get("total_timesteps", 100000))
    seed_value = int(seed if seed is not None else train_cfg.get("seed", 42))
    device_value = device or train_cfg.get("device", "auto")
    progress_bar = bool(train_cfg.get("progress_bar", False)) and not no_progress_bar
    run_name = run_name or default_run_name(seed_value)
    paths = make_run_paths(run_name)

    set_random_seed(seed_value)
    df = load_processed_dataset(cfg)
    ensure_dir(ROOT / "results" / "logs")
    ensure_dir(ROOT / "results" / "models")
    ensure_dir(ROOT / "results" / "tables")
    env = Monitor(
        BatteryVPPEnv(df, config=cfg, split="train", seed=seed_value),
        filename=str(paths["monitor_log_base"]),
    )
    eval_freq_value = int(eval_freq or max(96, min(10000, max(1, total_timesteps // 5))))
    callback = V2Callback(df, cfg, eval_freq_value, paths["best_model"], save_best)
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
        seed=seed_value,
        device=device_value,
        verbose=0,
    )
    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=progress_bar)
    model.save(paths["latest_model"])
    if save_best and not paths["best_model"].exists():
        model.save(paths["best_model"])
    if not callback.rows:
        metrics = evaluate_model(model, df, cfg, "validation", days=3)
        metrics["timesteps"] = total_timesteps
        metrics["validation_score"] = validation_score(metrics)
        callback.rows.append(metrics)
    pd.DataFrame(callback.rows).to_csv(paths["training_log"], index=False)

    # Compatibility copy for the historical single-run command.
    if run_name == default_run_name(seed_value):
        compat_latest = ROOT / "results" / "models" / "residual_safesac_v2_latest.zip"
        model.save(compat_latest)
        if paths["best_model"].exists():
            compat_best = ROOT / "results" / "models" / "residual_safesac_v2_best.zip"
            compat_best.write_bytes(paths["best_model"].read_bytes())
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Train residual Safe-SAC v2.")
    parser.add_argument("--config", default="configs/residual_safesac_v2.yaml")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--eval-freq", type=int, default=None)
    parser.add_argument("--save-best", action="store_true")
    parser.add_argument("--no-progress-bar", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()
    seed_value = int(args.seed if args.seed is not None else load_config(resolve_path(args.config)).get("training", {}).get("seed", 42))
    run_name = args.run_name or default_run_name(seed_value)
    paths = train_residual_safesac_v2(
        config_path=args.config,
        timesteps=args.timesteps,
        seed=args.seed,
        eval_freq=args.eval_freq,
        save_best=args.save_best,
        no_progress_bar=args.no_progress_bar,
        device=args.device,
        run_name=args.run_name,
    )
    print(f"Run name: {run_name}")
    print(f"Saved latest model: {paths['latest_model']}")
    if paths["best_model"].exists():
        print(f"Saved best model: {paths['best_model']}")
    print(f"Saved training log: {paths['training_log']}")
    print(pd.read_csv(paths["training_log"]).tail(1).to_string(index=False))


if __name__ == "__main__":
    main()
