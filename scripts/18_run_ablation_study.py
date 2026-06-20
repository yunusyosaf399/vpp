from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


ABLATION_CASES = [
    "residual_v2_full",
    "no_carbon_reward",
    "no_terminal_soc_reward",
    "no_degradation_reward",
    "no_residual_penalty",
    "no_safety_layer",
    "greedy_tracking",
    "direct_safe_sac",
]

FIXED_POLICY_NOTE = "This is objective/reward sensitivity using a fixed trained policy, not retrained policy ablation."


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


def set_reward_weight(cfg, key: str, value: float):
    tuned = copy.deepcopy(cfg)
    tuned.setdefault("reward", {})
    tuned["reward"][key] = value
    return tuned


def evaluate_model(model: SAC, df: pd.DataFrame, cfg, split: str, days: int) -> dict:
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


def evaluate_controller(controller_name: str, df: pd.DataFrame, cfg, split: str, days: int) -> dict:
    env = BatteryVPPEnv(df, config=cfg, split=split, sequential=True)
    controllers = {c.name: c for c in build_baseline_controllers(env.df, P_batt_max_kW=env.P_batt_max_kW)}
    controller = controllers[controller_name]
    rows = []
    for day in range(min(days, len(env.daily_start_indices))):
        obs, _ = env.reset(options={"day_index": day})
        done = False
        while not done:
            action = controller.act(obs, env.get_action_context())
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        rows.append(compute_trajectory_metrics(env.trajectory_dataframe()))
    return pd.DataFrame(rows).mean(numeric_only=True).to_dict()


def maybe_evaluate_direct(df: pd.DataFrame, split: str, days: int) -> dict | None:
    model_path = ROOT / "results" / "models" / "sac_green_dc_vpp_best.zip"
    if not model_path.exists():
        return None
    direct_cfg = load_config(ROOT / "configs" / "default.yaml")
    return evaluate_model(SAC.load(model_path), df, direct_cfg, split, days)


def write_markdown(df: pd.DataFrame, path: Path) -> None:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in cols) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_metric(df: pd.DataFrame, metric: str, filename: str, ylabel: str) -> None:
    figures_dir = ensure_dir(ROOT / "results" / "figures")
    values = pd.to_numeric(df[metric], errors="coerce")
    plt.figure(figsize=(10, 4))
    plt.bar(df["case"], values)
    plt.ylabel(ylabel)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(figures_dir / filename, dpi=170, bbox_inches="tight")
    plt.close()


def run_ablation_study(config_path: Path, model_path: Path | None, split: str, days: int) -> pd.DataFrame:
    cfg = load_config(config_path)
    df = load_processed_dataset(cfg)
    residual_model = SAC.load(find_residual_v2_model(model_path))
    rows: list[dict] = []
    case_configs = {
        "residual_v2_full": cfg,
        "no_carbon_reward": set_reward_weight(cfg, "carbon_weight", 0.0),
        "no_terminal_soc_reward": set_reward_weight(cfg, "terminal_soc_weight", 0.0),
        "no_degradation_reward": set_reward_weight(cfg, "degradation_weight", 0.0),
        "no_residual_penalty": set_reward_weight(cfg, "residual_action_weight", 0.0),
        "no_safety_layer": cfg,
    }
    notes = {
        "no_safety_layer": "safety disable skipped; existing physics projection retained for valid SOC/grid trajectories",
    }
    for case, case_cfg in case_configs.items():
        metrics = evaluate_model(residual_model, df, case_cfg, split, days)
        metrics["case"] = case
        metrics["controller"] = "Residual Safe-SAC v2"
        metrics["note"] = notes.get(case, "")
        metrics["study_type"] = "fixed_policy_reward_sensitivity"
        metrics["fixed_policy_sensitivity_note"] = FIXED_POLICY_NOTE
        rows.append(metrics)

    greedy = evaluate_controller("greedy_tracking", df, cfg, split, days)
    greedy.update({"case": "greedy_tracking", "controller": "greedy_tracking", "note": "deterministic baseline"})
    greedy["study_type"] = "fixed_policy_reward_sensitivity"
    greedy["fixed_policy_sensitivity_note"] = FIXED_POLICY_NOTE
    rows.append(greedy)

    direct = maybe_evaluate_direct(df, split, days)
    if direct is not None:
        direct.update({"case": "direct_safe_sac", "controller": "direct Safe-SAC", "note": "existing direct SAC model"})
        direct["study_type"] = "fixed_policy_reward_sensitivity"
        direct["fixed_policy_sensitivity_note"] = FIXED_POLICY_NOTE
        rows.append(direct)

    result = pd.DataFrame(rows)
    result["case"] = pd.Categorical(result["case"], ABLATION_CASES, ordered=True)
    result = result.sort_values("case").reset_index(drop=True)
    result["case"] = result["case"].astype(str)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fixed-policy reward/objective sensitivity without retraining.")
    parser.add_argument("--config", default="configs/residual_safesac_v2.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--days", type=int, default=92)
    args = parser.parse_args()

    result = run_ablation_study(resolve_path(args.config), resolve_path(args.model) if args.model else None, args.split, args.days)
    tables_dir = ensure_dir(ROOT / "results" / "tables")
    out_csv = tables_dir / "reward_sensitivity_study.csv"
    out_md = tables_dir / "reward_sensitivity_study.md"
    result.to_csv(out_csv, index=False)
    write_markdown(result, out_md)
    plot_metric(result, "objective_value", "reward_sensitivity_objective.png", "Objective value")
    plot_metric(result, "VPP_tracking_RMSE_kW", "reward_sensitivity_vpp_rmse.png", "VPP RMSE (kW)")
    print(result[["case", "daily_cost_EUR", "carbon_emissions_kgCO2", "VPP_tracking_RMSE_kW", "DR_success_rate_pct", "battery_throughput_kWh", "terminal_SOC_error", "hard_clip_fraction_pct"]].to_string(index=False))
    print(FIXED_POLICY_NOTE)
    print(f"Saved reward sensitivity study: {out_csv}")


if __name__ == "__main__":
    main()
