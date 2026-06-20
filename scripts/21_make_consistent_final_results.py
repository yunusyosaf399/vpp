from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Callable

import pandas as pd
from stable_baselines3 import SAC

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from green_dc_vpp.baselines import build_baseline_controllers
from green_dc_vpp.config import load_config
from green_dc_vpp.envs import BatteryVPPEnv
from green_dc_vpp.metrics import compute_trajectory_metrics
from green_dc_vpp.utils import ensure_dir


REQUIRED_TRAJECTORY_COLUMNS = [
    "timestamp_utc",
    "P_grid_kW",
    "P_import_kW",
    "P_export_kW",
    "Pgrid_ref_kW",
    "DR_active",
    "DR_import_limit_kW",
    "P_batt_safe_kW",
    "SOC",
    "Ppv_kW",
    "P_total_dc_kW",
    "carbon_gCO2_per_kWh_proxy",
    "price_buy_EUR_per_kWh",
]

FINAL_COLUMNS = [
    "controller",
    "evaluation_split",
    "evaluation_days",
    "start_timestamp",
    "end_timestamp",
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

RANK_SPECS = {
    "cost_rank": ("daily_cost_EUR", True),
    "objective_rank": ("objective_value", True),
    "carbon_rank": ("carbon_emissions_kgCO2", True),
    "VPP_RMSE_rank": ("VPP_tracking_RMSE_kW", True),
    "DR_success_rank": ("DR_success_rate_pct", False),
    "DR_violation_rank": ("DR_violation_energy_kWh", True),
    "terminal_SOC_rank": ("terminal_SOC_error", True),
}

ORDER = [
    "no_battery",
    "rule_based",
    "tou_self_consumption",
    "carbon_aware",
    "greedy_tracking",
    "direct Safe-SAC",
    "residual Safe-SAC",
    "Residual Safe-SAC v2",
]


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def safe_name(name: str) -> str:
    return (
        name.lower()
        .replace("safe-sac", "safesac")
        .replace(" ", "_")
        .replace("-", "_")
        .replace("__", "_")
    )


def load_processed_dataset(cfg) -> pd.DataFrame:
    path = resolve_path(cfg.paths.get("processed_parquet", "data/processed/green_dc_vpp_rl_2019_15min.parquet"))
    return pd.read_parquet(path)


def seed_from_model_path(path: Path) -> int | None:
    match = re.search(r"_seed(\d+)_best\.zip$", path.name)
    return int(match.group(1)) if match else None


def find_residual_v2_models(model_dir: Path | None = None) -> tuple[str, list[Path]]:
    model_dir = model_dir or ROOT / "results" / "models"
    discovered = sorted(model_dir.glob("residual_safesac_v2_seed*_best.zip"), key=lambda p: seed_from_model_path(p) or 0)
    by_seed = {seed_from_model_path(path): path for path in discovered if seed_from_model_path(path) is not None}
    official_seeds: list[Path] = []
    next_seed = 1
    while next_seed in by_seed:
        official_seeds.append(by_seed[next_seed])
        next_seed += 1
    seed_models = official_seeds or discovered
    if seed_models:
        return "multi-seed", seed_models
    single = model_dir / "residual_safesac_v2_best.zip"
    if single.exists():
        return "single-seed", [single]
    return "missing", []


def model_obs_dim(model: SAC) -> int | None:
    shape = getattr(model.observation_space, "shape", None)
    if not shape:
        return None
    return int(shape[0])


def make_env(df: pd.DataFrame, cfg, split: str, disable_battery: bool = False) -> BatteryVPPEnv:
    return BatteryVPPEnv(df, config=cfg, split=split, sequential=True, disable_battery=disable_battery)


def run_env_days(
    env: BatteryVPPEnv,
    days: int,
    act_fn: Callable[[object, BatteryVPPEnv], object],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    day_count = min(days, len(env.daily_start_indices))
    trajectories: list[pd.DataFrame] = []
    metric_rows: list[dict] = []
    for day_index in range(day_count):
        obs, _ = env.reset(options={"day_index": day_index})
        done = False
        while not done:
            action = act_fn(obs, env)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        traj = env.trajectory_dataframe().copy()
        traj["episode"] = day_index
        trajectories.append(traj)
        metrics = compute_trajectory_metrics(traj)
        metrics["episode"] = day_index
        metric_rows.append(metrics)
    return pd.concat(trajectories, ignore_index=True), pd.DataFrame(metric_rows)


def ensure_trajectory_columns(traj: pd.DataFrame, controller: str) -> None:
    missing = [col for col in REQUIRED_TRAJECTORY_COLUMNS if col not in traj.columns]
    if missing:
        raise ValueError(f"{controller} trajectory is missing required columns: {missing}")


def summarize_episode_metrics(
    controller: str,
    split: str,
    days: int,
    traj: pd.DataFrame,
    episode_metrics: pd.DataFrame,
) -> dict:
    numeric = episode_metrics.drop(columns=["episode"], errors="ignore").mean(numeric_only=True).to_dict()
    row = {
        "controller": controller,
        "evaluation_split": split,
        "evaluation_days": days,
        "start_timestamp": str(pd.to_datetime(traj["timestamp_utc"]).min()),
        "end_timestamp": str(pd.to_datetime(traj["timestamp_utc"]).max()),
    }
    row.update(numeric)
    return {col: row.get(col, pd.NA) for col in FINAL_COLUMNS}


def save_controller_trajectory(traj: pd.DataFrame, name: str, split: str, days: int, out_dir: Path) -> Path:
    ensure_trajectory_columns(traj, name)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{safe_name(name)}_{split}_{days}d.csv"
    traj.to_csv(path, index=False)
    return path


def evaluate_controller(
    controller_name: str,
    df: pd.DataFrame,
    cfg,
    split: str,
    days: int,
    trajectory_dir: Path,
) -> tuple[dict, pd.DataFrame]:
    probe_env = make_env(df, cfg, split, disable_battery=(controller_name == "no_battery"))
    controllers = {c.name: c for c in build_baseline_controllers(probe_env.df, P_batt_max_kW=probe_env.P_batt_max_kW)}
    controller = controllers[controller_name]
    env = make_env(df, cfg, split, disable_battery=(controller_name == "no_battery"))
    traj, episodes = run_env_days(env, days, lambda obs, active_env: controller.act(obs, active_env.get_action_context()))
    save_controller_trajectory(traj, controller_name, split, days, trajectory_dir)
    return summarize_episode_metrics(controller_name, split, min(days, len(env.daily_start_indices)), traj, episodes), traj


def evaluate_model(
    controller_name: str,
    model_path: Path,
    df: pd.DataFrame,
    cfg,
    split: str,
    days: int,
    trajectory_dir: Path,
    fallback_cfg=None,
    filename_name: str | None = None,
) -> tuple[dict, pd.DataFrame, str]:
    model = SAC.load(model_path)
    env = make_env(df, cfg, split)
    note = ""
    if model_obs_dim(model) is not None and model_obs_dim(model) != env.observation_space.shape[0]:
        if fallback_cfg is None:
            raise ValueError(
                f"{controller_name} model observation shape {model_obs_dim(model)} is incompatible with "
                f"{env.observation_space.shape[0]}-dimensional env observations."
            )
        env = make_env(df, fallback_cfg, split)
        note = f"used fallback config for model observation shape {model_obs_dim(model)}"
    traj, episodes = run_env_days(env, days, lambda obs, active_env: model.predict(obs, deterministic=True)[0])
    save_controller_trajectory(traj, filename_name or controller_name, split, days, trajectory_dir)
    row = summarize_episode_metrics(controller_name, split, min(days, len(env.daily_start_indices)), traj, episodes)
    return row, traj, note


def trajectory_signature(traj: pd.DataFrame) -> dict[str, object]:
    ts = pd.to_datetime(traj["timestamp_utc"])
    return {
        "rows": int(len(traj)),
        "start": ts.min(),
        "end": ts.max(),
        "pv_generation_kWh": float((pd.to_numeric(traj["Ppv_kW"], errors="coerce").fillna(0.0) * 0.25).sum()),
        "dr_active_count": int(pd.to_numeric(traj["DR_active"], errors="coerce").fillna(0.0).gt(0.5).sum()),
        "carbon_signal_count": int(pd.to_numeric(traj["carbon_gCO2_per_kWh_proxy"], errors="coerce").notna().sum()),
    }


def validate_consistent_trajectories(trajectories: dict[str, pd.DataFrame], pv_tol_kWh: float = 1e-6) -> None:
    if len(trajectories) < 2:
        return
    signatures = {name: trajectory_signature(traj) for name, traj in trajectories.items()}
    ref_name, ref = next(iter(signatures.items()))
    for name, sig in signatures.items():
        if sig["rows"] != ref["rows"]:
            raise ValueError(f"Trajectory length mismatch: {name} has {sig['rows']} rows, {ref_name} has {ref['rows']}.")
        if sig["start"] != ref["start"] or sig["end"] != ref["end"]:
            raise ValueError(
                f"Timestamp range mismatch: {name} has {sig['start']} to {sig['end']}, "
                f"{ref_name} has {ref['start']} to {ref['end']}."
            )
        if abs(float(sig["pv_generation_kWh"]) - float(ref["pv_generation_kWh"])) > pv_tol_kWh:
            raise ValueError(
                f"PV generation mismatch: {name} has {sig['pv_generation_kWh']:.9f} kWh, "
                f"{ref_name} has {ref['pv_generation_kWh']:.9f} kWh."
            )
        if sig["dr_active_count"] != ref["dr_active_count"]:
            raise ValueError(
                f"DR interval count mismatch: {name} has {sig['dr_active_count']}, "
                f"{ref_name} has {ref['dr_active_count']}."
            )
        if sig["carbon_signal_count"] != ref["carbon_signal_count"]:
            raise ValueError(
                f"Carbon signal count mismatch: {name} has {sig['carbon_signal_count']}, "
                f"{ref_name} has {ref['carbon_signal_count']}."
            )


def mean_std_rows(seed_rows: pd.DataFrame, split: str, days: int) -> dict:
    row = {
        "controller": "Residual Safe-SAC v2",
        "evaluation_split": split,
        "evaluation_days": days,
        "start_timestamp": seed_rows["start_timestamp"].iloc[0],
        "end_timestamp": seed_rows["end_timestamp"].iloc[0],
    }
    for col in FINAL_COLUMNS:
        if col in row or col in {"controller", "evaluation_split", "evaluation_days", "start_timestamp", "end_timestamp"}:
            continue
        values = pd.to_numeric(seed_rows[col], errors="coerce") if col in seed_rows else pd.Series(dtype=float)
        row[col] = float(values.mean()) if not values.empty else pd.NA
        row[f"{col}_std"] = float(values.std(ddof=1)) if len(values.dropna()) > 1 else 0.0
    return row


def format_number(value: object) -> str:
    value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(value):
        return "NA"
    return f"{float(value):.3f}"


def format_pm(mean: object, std: object, latex: bool = False) -> str:
    mean_num = pd.to_numeric(pd.Series([mean]), errors="coerce").iloc[0]
    std_num = pd.to_numeric(pd.Series([std]), errors="coerce").iloc[0]
    if pd.isna(mean_num):
        return "NA"
    if pd.isna(std_num):
        return f"{float(mean_num):.3f}"
    symbol = r" $\pm$ " if latex else " \u00b1 "
    return f"{float(mean_num):.3f}{symbol}{float(std_num):.3f}"


def build_formatted_table(numeric_df: pd.DataFrame, v2_stats: dict | None, latex: bool = False) -> pd.DataFrame:
    formatted = numeric_df[FINAL_COLUMNS].copy().astype(object)
    for idx, row in formatted.iterrows():
        is_v2 = str(row["controller"]) == "Residual Safe-SAC v2" and v2_stats is not None
        for col in FINAL_COLUMNS:
            if col in {"controller", "evaluation_split", "evaluation_days", "start_timestamp", "end_timestamp"}:
                continue
            if is_v2 and f"{col}_std" in v2_stats:
                formatted.loc[idx, col] = format_pm(v2_stats.get(col), v2_stats.get(f"{col}_std"), latex=latex)
            else:
                formatted.loc[idx, col] = format_number(row[col])
    return formatted


def write_markdown(df: pd.DataFrame, path: Path, note: str | None = None) -> None:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in cols) + " |")
    if note:
        lines.extend(["", note])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex(df: pd.DataFrame, path: Path) -> None:
    safe_cols = [col.replace("_", r"\_") for col in df.columns]
    lines = ["\\begin{tabular}{l" + "r" * (len(df.columns) - 1) + "}", "\\hline"]
    lines.append(" & ".join(safe_cols) + r" \\")
    lines.append("\\hline")
    for _, row in df.iterrows():
        values = [str(v).replace("_", r"\_") for v in row.tolist()]
        lines.append(" & ".join(values) + r" \\")
    lines.extend(["\\hline", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_rankings(numeric_df: pd.DataFrame) -> pd.DataFrame:
    rankings = numeric_df[["controller"]].copy()
    for rank_col, (metric, ascending) in RANK_SPECS.items():
        rankings[rank_col] = pd.to_numeric(numeric_df[metric], errors="coerce").rank(method="min", ascending=ascending)
    rank_cols = list(RANK_SPECS)
    rankings["average_rank"] = rankings[rank_cols].mean(axis=1, skipna=True)
    active = rankings["controller"] != "no_battery"
    best_index = rankings.loc[active, "average_rank"].idxmin() if active.any() else None
    rankings["best_tradeoff_flag"] = False
    if best_index is not None:
        rankings.loc[best_index, "best_tradeoff_flag"] = True
    return rankings.sort_values("average_rank", na_position="last").reset_index(drop=True)


def make_consistent_final_results(config_path: Path, split: str, days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_config(config_path)
    direct_cfg = load_config(ROOT / "configs" / "default.yaml")
    residual_cfg = load_config(ROOT / "configs" / "residual_safesac.yaml")
    df = load_processed_dataset(cfg)
    tables_dir = ensure_dir(ROOT / "results" / "tables")
    trajectory_dir = ensure_dir(ROOT / "results" / "trajectories" / "final_consistent")

    rows: list[dict] = []
    trajectories: dict[str, pd.DataFrame] = {}
    notes: list[str] = []
    for controller_name in ["no_battery", "rule_based", "tou_self_consumption", "carbon_aware", "greedy_tracking"]:
        row, traj = evaluate_controller(controller_name, df, cfg, split, days, trajectory_dir)
        rows.append(row)
        trajectories[controller_name] = traj

    optional_models = [
        ("direct Safe-SAC", ROOT / "results" / "models" / "sac_green_dc_vpp_best.zip", direct_cfg, "direct_safesac"),
        ("residual Safe-SAC", ROOT / "results" / "models" / "residual_safesac_best.zip", residual_cfg, "residual_safesac"),
    ]
    for name, model_path, fallback_cfg, file_name in optional_models:
        if not model_path.exists():
            notes.append(f"Skipped {name}: model not found at {model_path}.")
            continue
        row, traj, note = evaluate_model(name, model_path, df, cfg, split, days, trajectory_dir, fallback_cfg, file_name)
        if note:
            notes.append(f"{name}: {note}.")
        rows.append(row)
        trajectories[name] = traj

    v2_mode, v2_models = find_residual_v2_models()
    v2_stats = None
    if not v2_models:
        notes.append("Skipped Residual Safe-SAC v2: no v2 model found.")
    else:
        per_seed_rows = []
        seed_trajectories: dict[str, pd.DataFrame] = {}
        for model_path in v2_models:
            seed = seed_from_model_path(model_path)
            label = f"residual_safesac_v2_seed{seed}" if seed is not None else "residual_safesac_v2_single"
            row, traj, note = evaluate_model(
                "Residual Safe-SAC v2",
                model_path,
                df,
                cfg,
                split,
                days,
                trajectory_dir,
                None,
                label,
            )
            row["seed"] = seed if seed is not None else pd.NA
            row["model_path"] = str(model_path)
            row["v2_evaluation_mode"] = v2_mode
            per_seed_rows.append(row)
            seed_trajectories[label] = traj
            if note:
                notes.append(f"Residual Safe-SAC v2 {label}: {note}.")
        validate_consistent_trajectories(seed_trajectories)
        per_seed_df = pd.DataFrame(per_seed_rows)
        per_seed_df.to_csv(tables_dir / "final_consistent_residual_v2_per_seed.csv", index=False)
        v2_stats = mean_std_rows(per_seed_df, split, int(per_seed_df["evaluation_days"].iloc[0]))
        rows.append({col: v2_stats.get(col, pd.NA) for col in FINAL_COLUMNS})
        trajectories["Residual Safe-SAC v2"] = next(iter(seed_trajectories.values()))
        notes.append(f"Residual Safe-SAC v2 reported as {v2_mode} using {len(v2_models)} model(s).")

    validate_consistent_trajectories(trajectories)
    numeric = pd.DataFrame(rows)
    numeric = numeric[FINAL_COLUMNS]
    numeric["controller"] = pd.Categorical(numeric["controller"], ORDER, ordered=True)
    numeric = numeric.sort_values("controller").reset_index(drop=True)
    numeric["controller"] = numeric["controller"].astype(str)
    rankings = build_rankings(numeric)

    numeric.to_csv(tables_dir / "final_consistent_controller_comparison.csv", index=False)
    formatted = build_formatted_table(numeric, v2_stats)
    formatted_latex = build_formatted_table(numeric, v2_stats, latex=True)
    note_text = "Notes: " + " ".join(notes) if notes else None
    write_markdown(formatted, tables_dir / "final_consistent_controller_comparison.md", note_text)
    write_latex(formatted_latex, tables_dir / "final_consistent_controller_comparison.tex")
    rankings.to_csv(tables_dir / "final_consistent_controller_rankings.csv", index=False)
    write_markdown(
        rankings,
        tables_dir / "final_consistent_controller_rankings.md",
        "Note: no_battery is excluded from best_tradeoff_flag selection because it has no controllable VPP flexibility.",
    )
    return numeric, rankings


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate every final controller on one consistent thesis horizon.")
    parser.add_argument("--config", default="configs/residual_safesac_v2.yaml")
    parser.add_argument("--split", default="test")
    parser.add_argument("--days", type=int, default=92)
    args = parser.parse_args()
    numeric, rankings = make_consistent_final_results(resolve_path(args.config), args.split, args.days)
    print(numeric.to_string(index=False))
    print()
    print(rankings.to_string(index=False))
    print(f"Saved consistent final results under {ROOT / 'results' / 'tables'}")


if __name__ == "__main__":
    main()
