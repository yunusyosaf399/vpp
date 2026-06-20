from __future__ import annotations

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

ABLATIONS = {
    "full": {},
    "no_carbon_reward": {"reward.carbon_weight": 0.0},
    "no_terminal_soc_reward": {"reward.terminal_soc_weight": 0.0},
    "no_degradation_reward": {"reward.degradation_weight": 0.0},
    "no_residual_penalty": {"reward.residual_action_weight": 0.0},
}


def command_for(case: str, seed: int, timesteps: int, eval_freq: int) -> str:
    config_path = "configs/residual_safesac_v2.yaml"
    run_name = f"true_ablation_{case}_seed{seed}"
    return (
        "python scripts/12_train_residual_sac_v2.py "
        f"--config {config_path} "
        f"--timesteps {timesteps} "
        f"--seed {seed} "
        f"--eval-freq {eval_freq} "
        f"--run-name {run_name}"
    )


def print_ablation_plan(seeds: list[int], timesteps: int, eval_freq: int) -> None:
    print("True policy ablation training plan")
    print("These commands retrain separate policies; they are not fixed-policy reward sensitivity.")
    print()
    for case, overrides in ABLATIONS.items():
        print(f"[{case}]")
        if overrides:
            print("Config overrides needed before training:")
            for key, value in overrides.items():
                print(f"  {key}: {value}")
            print("Create a case-specific YAML config with the override above, then replace --config accordingly.")
        else:
            print("Uses configs/residual_safesac_v2.yaml unchanged.")
        for seed in seeds:
            print("  " + command_for(case, seed, timesteps, eval_freq))
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Print commands for true retrained residual Safe-SAC v2 ablations.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--timesteps", type=int, default=100000)
    parser.add_argument("--eval-freq", type=int, default=10000)
    args = parser.parse_args()
    print_ablation_plan(args.seeds, args.timesteps, args.eval_freq)


if __name__ == "__main__":
    main()
