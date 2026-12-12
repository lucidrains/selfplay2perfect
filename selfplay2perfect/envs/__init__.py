"""Authentic real-MuJoCo 29-DoF Play2Perfect dexterous manipulation environments.

Exports are lazily loaded so importing `selfplay2perfect` does not require MuJoCo
or trigger model compilation until an environment is actually constructed.
"""

from __future__ import annotations

import importlib

_LAZY_EXPORTS = {
    'DIM_ACTION': ('selfplay2perfect.envs.play2perfect_dex', 'DIM_ACTION'),
    'DIM_CRITIC_FEAT': ('selfplay2perfect.envs.play2perfect_dex', 'DIM_CRITIC_FEAT'),
    'DIM_GOAL': ('selfplay2perfect.envs.play2perfect_dex', 'DIM_GOAL'),
    'DIM_OBS': ('selfplay2perfect.envs.play2perfect_dex', 'DIM_OBS'),
    'DIM_PHYS': ('selfplay2perfect.envs.play2perfect_dex', 'DIM_PHYS'),
    'DIM_STATE': ('selfplay2perfect.envs.play2perfect_dex', 'DIM_STATE'),
    'DIM_TOOL': ('selfplay2perfect.envs.play2perfect_dex', 'DIM_TOOL'),
    'ZONE_NAMES': ('selfplay2perfect.envs.play2perfect_dex', 'ZONE_NAMES'),
    'GoalPoseRelabeler': ('selfplay2perfect.envs.play2perfect_dex', 'GoalPoseRelabeler'),
    'Play2PerfectDexEnv': ('selfplay2perfect.envs.play2perfect_dex', 'Play2PerfectDexEnv'),
    'Play2PerfectReward': ('selfplay2perfect.envs.play2perfect_dex', 'Play2PerfectReward'),
    'get_play2perfect_model_assets': ('selfplay2perfect.envs.play2perfect_dex', 'get_play2perfect_model_assets'),
    'get_reachable_goal_bank': ('selfplay2perfect.envs.play2perfect_dex', 'get_reachable_goal_bank'),
    'get_tool_pools': ('selfplay2perfect.envs.play2perfect_dex', 'get_tool_pools'),
    'play_state_to_critic_feat': ('selfplay2perfect.envs.play2perfect_dex', 'play_state_to_critic_feat'),
    'play_state_to_obs': ('selfplay2perfect.envs.play2perfect_dex', 'play_state_to_obs'),
    'play_termination_fn': ('selfplay2perfect.envs.play2perfect_dex', 'play_termination_fn'),
    'DEFAULT_PICK_XY_RANGE': ('selfplay2perfect.envs.pick_and_place_dex', 'DEFAULT_PICK_XY_RANGE'),
    'DEFAULT_PLACE_XY_RANGE': ('selfplay2perfect.envs.pick_and_place_dex', 'DEFAULT_PLACE_XY_RANGE'),
    'PickPlaceDexEnv': ('selfplay2perfect.envs.pick_and_place_dex', 'PickPlaceDexEnv'),
    'PickPlaceGoalRelabeler': ('selfplay2perfect.envs.pick_and_place_dex', 'PickPlaceGoalRelabeler'),
    'PickPlaceReward': ('selfplay2perfect.envs.pick_and_place_dex', 'PickPlaceReward'),
    'get_pick_place_model_assets': ('selfplay2perfect.envs.pick_and_place_dex', 'get_pick_place_model_assets'),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr_name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
