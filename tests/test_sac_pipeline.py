from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3.common.env_checker import check_env

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from green_dc_vpp.config import load_config
from green_dc_vpp.envs import BatteryVPPEnv


def _load_df() -> pd.DataFrame:
    parquet = ROOT / "data" / "processed" / "green_dc_vpp_rl_2019_15min.parquet"
    if parquet.exists():
        return pd.read_parquet(parquet)
    return pd.read_csv(ROOT / "data" / "green_dc_vpp_sample_7days.csv", parse_dates=["timestamp_utc"])


def _import_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sac_env_sb3_check_env() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    env = BatteryVPPEnv(_load_df(), config=cfg, split="all", sequential=True)
    check_env(env, warn=True, skip_render_check=True)


def test_train_script_imports() -> None:
    module = _import_script("04_train_sac.py")
    assert hasattr(module, "main")


def test_eval_script_imports() -> None:
    module = _import_script("05_evaluate_sac.py")
    assert hasattr(module, "main")


def test_debug_policy_script_imports() -> None:
    module = _import_script("08_debug_policy_actions.py")
    assert hasattr(module, "action_sign_sanity")


def test_sac_model_path_optional() -> None:
    module = _import_script("05_evaluate_sac.py")
    assert hasattr(module, "evaluate_sac")
    assert isinstance(ROOT / "results" / "models" / "sac_green_dc_vpp.zip", Path)


def test_no_nan_observations() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    env = BatteryVPPEnv(_load_df(), config=cfg, split="all", sequential=True)
    obs, _ = env.reset(seed=1)
    assert np.isfinite(obs).all()
    for _ in range(5):
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        assert np.isfinite(obs).all()
        if terminated or truncated:
            break


def test_reward_is_finite() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    env = BatteryVPPEnv(_load_df(), config=cfg, split="all", sequential=True)
    env.reset(seed=1)
    _, reward, _, _, info = env.step(np.asarray([0.0], dtype=np.float32))
    assert np.isfinite(reward)
    for key, value in info.items():
        if key.endswith("_penalty"):
            assert np.isfinite(value)


def test_action_sign_sanity() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    df = _load_df()

    env_zero = BatteryVPPEnv(df, config=cfg, split="all", sequential=True)
    env_zero.reset(options={"day_index": 0})
    _, _, _, _, zero = env_zero.step(np.asarray([0.0], dtype=np.float32))

    env_discharge = BatteryVPPEnv(df, config=cfg, split="all", sequential=True)
    env_discharge.reset(options={"day_index": 0})
    _, _, _, _, discharge = env_discharge.step(np.asarray([1.0], dtype=np.float32))

    env_charge = BatteryVPPEnv(df, config=cfg, split="all", sequential=True)
    env_charge.reset(options={"day_index": 0})
    _, _, _, _, charge = env_charge.step(np.asarray([-1.0], dtype=np.float32))

    assert discharge["P_batt_raw_kW"] > 0
    assert charge["P_batt_raw_kW"] < 0
    assert discharge["P_grid_kW"] < zero["P_grid_kW"]
    assert charge["P_grid_kW"] > zero["P_grid_kW"]
    assert discharge["SOC"] < zero["SOC"]
    assert charge["SOC"] > zero["SOC"]


def test_soc_soft_penalty_increases_when_soc_is_low() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    env = BatteryVPPEnv(_load_df(), config=cfg, split="all", sequential=True)
    env.reset(seed=1)
    row = env._current_row()
    _, high_components = env._compute_reward(row, 0.0, 0.0, 0.0, 400.0, 400.0, 0.0, 0.55, False, 95)
    _, low_components = env._compute_reward(row, 0.0, 0.0, 0.0, 400.0, 400.0, 0.0, 0.22, False, 95)
    low_total = low_components["reserve_soc_penalty"] + low_components["soc_low_soft_penalty"] + low_components["soc_target_penalty"]
    high_total = high_components["reserve_soc_penalty"] + high_components["soc_low_soft_penalty"] + high_components["soc_target_penalty"]
    assert low_total > high_total


def test_terminal_soc_penalty_increases_with_terminal_error() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    env = BatteryVPPEnv(_load_df(), config=cfg, split="all", sequential=True)
    env.reset(seed=1)
    row = env._current_row()
    _, target_components = env._compute_reward(row, 0.0, 0.0, 0.0, 400.0, 400.0, 0.0, env.SOC_initial, True, 0)
    _, low_components = env._compute_reward(row, 0.0, 0.0, 0.0, 400.0, 400.0, 0.0, env.SOC_min, True, 0)
    assert low_components["terminal_soc_penalty"] > target_components["terminal_soc_penalty"]
