from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from green_dc_vpp.config import load_config
from green_dc_vpp.envs import BatteryVPPEnv
from green_dc_vpp.utils import ensure_dir


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def find_residual_v2_model(preferred: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if preferred:
        candidates.append(resolve_path(preferred))
    candidates.extend(
        [
            ROOT / "results" / "models" / "residual_safesac_v2_seed1_best.zip",
            ROOT / "results" / "models" / "residual_safesac_v2_best.zip",
        ]
    )
    candidates.extend(sorted((ROOT / "results" / "models").glob("residual_safesac_v2_seed*_best.zip")))
    candidates.extend(sorted((ROOT / "results" / "models").glob("residual_safesac_v2_*_best.zip")))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No residual Safe-SAC v2 best model found in results/models.")


def load_processed_dataset(cfg) -> pd.DataFrame:
    return pd.read_parquet(resolve_path(cfg.paths.get("processed_parquet", "data/processed/green_dc_vpp_rl_2019_15min.parquet")))


def find_dr_day_index(df: pd.DataFrame, episode_length: int = 96) -> int:
    if "DR_active" not in df.columns:
        raise ValueError("Cannot find DR day because DR_active column is missing.")
    ts = pd.to_datetime(df["timestamp_utc"], errors="coerce")
    for day_number, (_, idx) in enumerate(ts.groupby(ts.dt.date).groups.items()):
        positions = np.asarray(idx, dtype=int)
        if len(positions) < episode_length:
            continue
        episode = df.iloc[positions[:episode_length]]
        if pd.to_numeric(episode["DR_active"], errors="coerce").fillna(0.0).gt(0.5).any():
            return day_number
    raise ValueError("No complete DR-active day found for the selected split.")


def evaluate_day(model: SAC, df: pd.DataFrame, cfg, split: str, day_index: int) -> pd.DataFrame:
    env = BatteryVPPEnv(df, config=cfg, split=split, sequential=True)
    obs, _ = env.reset(options={"day_index": day_index})
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    return env.trajectory_dataframe()


def shade_dr(ax, ts: pd.Series, active: pd.Series, ymin: float, ymax: float) -> None:
    ax.fill_between(ts, ymin, ymax, where=active.to_numpy(dtype=bool), color="tab:red", alpha=0.12, label="DR active")


def plot_dr_zoom(traj: pd.DataFrame, cfg, out_png: Path, out_pdf: Path) -> None:
    ts = pd.to_datetime(traj["timestamp_utc"])
    dr_active = pd.to_numeric(traj.get("DR_active", 0), errors="coerce").fillna(0).astype(bool)
    battery = cfg.get("battery", {})

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    ax = axes[0]
    ax.plot(ts, traj["P_import_kW"], label="Grid import", color="tab:blue")
    ax.plot(ts, traj["Pgrid_ref_kW"], label="VPP reference", color="tab:orange")
    if "DR_import_limit_kW" in traj:
        ax.plot(ts, traj["DR_import_limit_kW"], label="DR import limit", color="tab:red", linestyle="--")
    shade_dr(ax, ts, dr_active, float(traj["P_import_kW"].min()), float(max(traj["P_import_kW"].max(), traj["Pgrid_ref_kW"].max())))
    ax.set_ylabel("kW")
    ax.legend(loc="upper right")
    ax.set_title("Residual Safe-SAC v2 DR Event Zoom")

    ax = axes[1]
    ax.plot(ts, traj.get("P_batt_safe_kW", 0.0), label="Safe applied", color="tab:green")
    ax.plot(ts, traj.get("P_batt_greedy_kW", 0.0), label="Greedy prior", color="tab:purple", alpha=0.8)
    ax.plot(ts, traj.get("P_batt_residual_kW", 0.0), label="Residual action", color="tab:brown", alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Battery kW")
    ax.legend(loc="upper right")

    ax = axes[2]
    ax.plot(ts, traj["SOC"], label="SOC", color="tab:blue")
    ax.axhline(float(battery.get("SOC_min", 0.2)), linestyle="--", color="tab:red", label="SOC min")
    ax.axhline(float(battery.get("SOC_reserve", 0.3)), linestyle=":", color="tab:orange", label="reserve")
    ax.axhline(float(battery.get("SOC_initial", 0.55)), linestyle="-.", color="tab:green", label="target")
    ax.axhline(float(battery.get("SOC_max", 0.9)), linestyle="--", color="tab:red", label="SOC max")
    ax.set_ylabel("SOC")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def make_dr_event_zoom(config_path: Path, model_path: Path | None, split: str) -> tuple[Path, Path, Path]:
    cfg = load_config(config_path)
    df = load_processed_dataset(cfg)
    env_probe = BatteryVPPEnv(df, config=cfg, split=split, sequential=True)
    day_index = find_dr_day_index(env_probe.df, episode_length=env_probe.episode_length)
    model = SAC.load(find_residual_v2_model(model_path))
    traj = evaluate_day(model, df, cfg, split, day_index)

    trajectories_dir = ensure_dir(ROOT / "results" / "trajectories")
    figures_dir = ensure_dir(ROOT / "results" / "figures")
    traj_path = trajectories_dir / "residual_v2_dr_event_zoom_trajectory.csv"
    png_path = figures_dir / "residual_v2_dr_event_zoom.png"
    pdf_path = figures_dir / "residual_v2_dr_event_zoom.pdf"
    traj.to_csv(traj_path, index=False)
    plot_dr_zoom(traj, cfg, png_path, pdf_path)
    return traj_path, png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create DR event zoom plot for residual Safe-SAC v2.")
    parser.add_argument("--config", default="configs/residual_safesac_v2.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    try:
        traj_path, png_path, pdf_path = make_dr_event_zoom(
            resolve_path(args.config),
            resolve_path(args.model) if args.model else None,
            args.split,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Saved trajectory: {traj_path}")
    print(f"Saved figure: {png_path}")
    print(f"Saved figure: {pdf_path}")


if __name__ == "__main__":
    main()
