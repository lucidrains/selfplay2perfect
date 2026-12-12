from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import copy
import math
import os
from typing import Sequence

from einops import rearrange
import mujoco
import numpy as np
import torch
from torch import Tensor
from torch.nn import Module

from play2perfect_core import Sim2Real
from play2perfect_env import Tool, bake_tool_to_mjm
from selfplay2perfect.envs.play2perfect_dex import (
    DIM_ACTION,
    DIM_ARM,
    DIM_GOAL,
    DIM_HAND,
    DIM_OBS,
    DIM_PHYS,
    DIM_STATE,
    DIM_TOOL,
    NUM_FINGERS,
    Play2PerfectDexEnv,
    Q_ARM_READY,
    SL_CONTACTS,
    SL_DQ_ARM,
    SL_FT_POS,
    SL_GOAL,
    SL_GOAL_POS,
    SL_OBJ_POS,
    SL_OBJ_VEL,
    SL_PALM_POS,
    TABLE_NATURAL_YAW,
    TABLE_TOP_Z,
    build_dex_model_assets,
    encode_tool_features,
    exists,
    get_tool_pools,
    safe_norm,
    tool_rest_half_height,
)

# constants

DEFAULT_PICK_XY_RANGE = ((-0.140, -0.055), (0.020, 0.105))
DEFAULT_PLACE_XY_RANGE = ((0.060, 0.145), (-0.065, 0.065))

def target_pad_goal_xml() -> str:
    pad_z = TABLE_TOP_Z + 0.002
    return (
        f'<body name="goal" mocap="true" pos="0.10 0.00 {pad_z:.5f}">'
        '<geom name="target_pad_outer" type="cylinder" size="0.052 0.0022" rgba="0.08 0.85 0.62 1.0" contype="0" conaffinity="0" group="2"/>'
        '<geom name="target_pad_ring" type="cylinder" size="0.032 0.0027" rgba="0.96 0.98 1.00 1.0" contype="0" conaffinity="0" group="2"/>'
        '<geom name="target_pad_center" type="cylinder" size="0.015 0.0032" rgba="0.04 0.62 0.92 1.0" contype="0" conaffinity="0" group="2"/>'
        '</body>'
    )

def get_pick_place_model_assets() -> dict:
    return build_dex_model_assets(goal_xml = target_pad_goal_xml(), init_family = 'mallet')

# differentiable parabolic-arc pick-and-place reward

class PickPlaceReward(Module):
    # tracks smooth 3d clearance waypoint (goal_x, goal_y, rest_z + arc_height * tanh(xy_dist / arc_xy_scale))
    # lifts cleanly over the pick zone, cruises above table, and descends linearly onto the target pad

    def __init__(
        self,
        reach_weight: float = 2.0,
        grasp_weight: float = 1.6,
        lift_weight: float = 1.8,
        transport_weight: float = 8.5,
        place_weight: float = 12.0,
        anti_bat_weight: float = 1.2,
        vel_weight: float = 0.02,
        action_weight: float = 0.01,
        arc_height: float = 0.085,
        arc_xy_scale: float = 0.055,
        place_xy_coarse: float = 0.055,
        place_xy_fine: float = 0.032,
        reward_scale: float = 0.20,
    ):
        super().__init__()
        self.reach_weight = float(reach_weight)
        self.grasp_weight = float(grasp_weight)
        self.lift_weight = float(lift_weight)
        self.transport_weight = float(transport_weight)
        self.place_weight = float(place_weight)
        self.anti_bat_weight = float(anti_bat_weight)
        self.vel_weight = float(vel_weight)
        self.action_weight = float(action_weight)
        self.arc_height = float(arc_height)
        self.arc_xy_scale = float(arc_xy_scale)
        self.place_xy_coarse = float(place_xy_coarse)
        self.place_xy_fine = float(place_xy_fine)
        self.reward_scale = float(reward_scale)

    def forward(
        self,
        next_states: Tensor,
        references = None,
        *,
        actions: Tensor | None = None,
        past_actions: Tensor | None = None,
        **_,
    ) -> Tensor:
        arm_vel = next_states[..., SL_DQ_ARM]
        palm_pos = next_states[..., SL_PALM_POS]
        fingertip_pos = rearrange(next_states[..., SL_FT_POS], '... (f c) -> ... f c', f = NUM_FINGERS)
        obj_pos = next_states[..., SL_OBJ_POS]
        obj_linvel = next_states[..., SL_OBJ_VEL.start : SL_OBJ_VEL.start + 3]
        contacts = next_states[..., SL_CONTACTS].clamp(0., 1.)
        goal_pos = next_states[..., SL_GOAL_POS]

        # reach

        palm_dist = safe_norm(palm_pos - obj_pos)
        fingertip_dists = safe_norm(fingertip_pos - rearrange(obj_pos, '... c -> ... 1 c'))
        mean_fingertip_dist = fingertip_dists.mean(dim = -1)

        reach_reward = self.reach_weight * (
            0.35 * torch.exp(-7. * palm_dist)
            + 0.30 * torch.exp(-9. * fingertip_dists[..., 0])
            + 0.35 * torch.exp(-9. * fingertip_dists[..., 1:].mean(dim = -1))
            - 0.65 * palm_dist.clamp(max = 0.6)
        )

        # opposing multi-finger grasp gate

        near_hand = torch.sigmoid((0.095 - mean_fingertip_dist) * 35.)
        thumb_contact = contacts[..., 0]
        other_contacts = contacts[..., 1:].sum(dim = -1).clamp(0., 1.2) / 1.2
        any_contact = contacts.sum(dim = -1).clamp(0., 2.) / 2.

        grasp_gate = near_hand * (0.20 * any_contact + 0.80 * thumb_contact * other_contacts)
        grasp_reward = self.grasp_weight * grasp_gate

        # 3d parabolic clearance waypoint

        xy_dist = safe_norm(obj_pos[..., :2] - goal_pos[..., :2])
        rest_z = goal_pos[..., 2].clamp(0.010, 0.055)
        target_z = rest_z + self.arc_height * torch.tanh(xy_dist / self.arc_xy_scale)
        arc_waypoint = torch.stack((goal_pos[..., 0], goal_pos[..., 1], target_z), dim = -1)
        arc_dist = safe_norm(obj_pos - arc_waypoint)

        lift_frac = ((obj_pos[..., 2] - (rest_z + 0.006)).clamp(min = 0.) / 0.055).clamp(0., 1.)
        far_from_pad = torch.sigmoid((xy_dist - 0.060) * 50.)
        transit_gate = (1. - far_from_pad) + far_from_pad * (0.15 + 0.85 * lift_frac)

        lift_reward = self.lift_weight * grasp_gate * far_from_pad * lift_frac
        transport_reward = self.transport_weight * grasp_gate * transit_gate * (
            0.35 * (1. - (arc_dist / 0.22).clamp(max = 2.))
            + 0.30 * torch.exp(-7. * arc_dist)
            + 0.35 * torch.exp(-18. * arc_dist)
        )

        # tabletop placement & dwell onto pad

        near_pad = torch.sigmoid((0.065 - xy_dist) * 55.)
        pad_z_error = (obj_pos[..., 2] - rest_z).abs()
        within_pad_xy = (
            0.40 * torch.sigmoid((self.place_xy_coarse - xy_dist) * 65.)
            + 0.60 * torch.sigmoid((self.place_xy_fine - xy_dist) * 90.)
        )
        on_pad_height = 0.45 * torch.exp(-9. * pad_z_error) + 0.55 * torch.exp(-28. * pad_z_error)

        obj_speed_sq = obj_linvel.square().sum(dim = -1).clamp(max = 4.)
        stillness = torch.exp(-1.5 * obj_speed_sq)

        place_reward = (
            self.place_weight * (0.35 + 0.65 * grasp_gate) * on_pad_height * stillness * within_pad_xy
            - 3.5 * grasp_gate * near_pad * pad_z_error.clamp(max = 0.25)
        )

        # anti-batting, workspace ceiling, smoothness & drop

        anti_bat_penalty = -self.anti_bat_weight * ((1. - grasp_gate) + 0.5 * far_from_pad * (1. - lift_frac)) * obj_speed_sq
        ceiling_penalty = -6. * (obj_pos[..., 2] - 0.17).clamp(min = 0.)

        reg_penalty = -self.vel_weight * arm_vel.square().mean(dim = -1)
        if exists(actions):
            reg_penalty = reg_penalty - self.action_weight * actions.square().mean(dim = -1)

        fall_penalty = -2.5 * torch.sigmoid((-0.10 - obj_pos[..., 2]) * 25.)

        total_reward = (
            reach_reward
            + grasp_reward
            + lift_reward
            + transport_reward
            + place_reward
            + anti_bat_penalty
            + ceiling_penalty
            + reg_penalty
            + fall_penalty
        )

        return (total_reward * self.reward_scale).clamp(min = -1.)

# tabletop target relabeler

class PickPlaceGoalRelabeler:
    def __init__(
        self,
        place_xy_range: tuple[tuple[float, float], tuple[float, float]] = DEFAULT_PLACE_XY_RANGE,
        device: torch.device | str = 'cpu',
    ):
        self.place_xy_range = place_xy_range
        self.device = torch.device(device)

    def to(self, device: torch.device | str):
        self.device = torch.device(device)
        return self

    def relabel(self, states: Tensor, relabel_prob: float = 0.50) -> Tensor:
        if relabel_prob <= 0.:
            return states

        batch_size = states.shape[0]
        device = states.device
        (x_min, x_max), (y_min, y_max) = self.place_xy_range

        base_goals = states[:, -1, SL_GOAL] if states.ndim == 3 else states[:, SL_GOAL]
        resampled_goals = base_goals.clone()
        resampled_goals[:, 0].uniform_(x_min, x_max)
        resampled_goals[:, 1].uniform_(y_min, y_max)

        mask_shape = (batch_size, *(1 for _ in range(states.ndim - 1)))
        relabel_mask = torch.rand(mask_shape, device = device) < relabel_prob

        if states.ndim == 3:
            resampled_goals = resampled_goals.unsqueeze(1).expand(-1, states.shape[1], -1)

        relabeled = states.clone()
        relabeled[..., SL_GOAL] = torch.where(relabel_mask, resampled_goals, states[..., SL_GOAL])
        return relabeled

# vectorized 29-dof mujoco pick-and-place env (shares 99-d state layout & helpers with Play2PerfectDexEnv)

class PickPlaceDexEnv(Play2PerfectDexEnv):
    DIM_STATE = DIM_STATE
    DIM_PHYS = DIM_PHYS
    DIM_GOAL = DIM_GOAL
    DIM_TOOL = DIM_TOOL
    DIM_OBS = DIM_OBS
    DIM_ACTION = DIM_ACTION
    NUM_CONTACTS = NUM_FINGERS

    def __init__(
        self,
        num_envs: int = 16,
        *,
        families: Sequence[str] = ('mallet',),
        train_per_family: int = 1,
        test_per_family: int = 1,
        train_tool_seed: int = 42,
        test_tool_seed: int = 42,
        split: str = 'train',
        use_sim2real: bool = False,
        max_steps: int = 100,
        nstep: int = 5,
        arm_step_scale: float = 0.065,
        hand_step_scale: float = 0.45,
        pick_xy_range: tuple[tuple[float, float], tuple[float, float]] = DEFAULT_PICK_XY_RANGE,
        place_xy_range: tuple[tuple[float, float], tuple[float, float]] = DEFAULT_PLACE_XY_RANGE,
        start_yaw_jitter: float = 0.30,
        arm_init_jitter: float = 0.025,
        lift_height_req: float = 0.045,
        place_xy_tolerance: float = 0.045,
        place_z_tolerance: float = 0.035,
        place_max_speed: float = 0.35,
        dwell_steps: int = 4,
        in_hand_frac: float = 0.0,
        balanced_eval: bool = False,
        num_workers: int | None = None,
        seed: int = 0,
    ):
        self.num_envs = int(num_envs)
        self.families = tuple(families)
        self.split = str(split)
        self.use_sim2real = bool(use_sim2real)
        self.max_steps = int(max_steps)
        self.nstep = int(nstep)

        self.arm_step_scale = float(arm_step_scale)
        self.hand_step_scale = float(hand_step_scale)
        self.action_scale = np.concatenate((
            np.full(DIM_ARM, self.arm_step_scale, dtype = np.float32),
            np.full(DIM_HAND, self.hand_step_scale, dtype = np.float32),
        ))

        self.pick_xy_range = pick_xy_range
        self.place_xy_range = place_xy_range
        self.start_yaw_jitter = float(start_yaw_jitter)
        self.arm_init_jitter = float(arm_init_jitter)
        self.lift_height_req = float(lift_height_req)
        self.place_xy_tolerance = float(place_xy_tolerance)
        self.place_z_tolerance = float(place_z_tolerance)
        self.place_max_speed = float(place_max_speed)
        self.dwell_steps = int(dwell_steps)

        self.balanced_eval = bool(balanced_eval)
        self.in_hand_frac = 0. if self.balanced_eval else float(np.clip(in_hand_frac, 0., 1.))
        self.rng = np.random.default_rng(seed)
        self.sim2real = Sim2Real()

        proto = get_pick_place_model_assets()
        self.proto = proto
        for key in (
            'obj_bid', 'goal_bid', 'goal_mocap_id', 'link7_bid', 'obj_free', 'obj_dof',
            'qadr', 'dofadr', 'joint_lo', 'joint_hi', 'ft_bids', 'obj_vis_gids',
            'body_to_finger', 'pre_hand_q', 'ft_offset', 'base_friction', 'orig_mesh_pos',
        ):
            setattr(self, key, proto[key])

        self.joint_mid = 0.5 * (self.joint_lo + self.joint_hi)
        self.joint_half = np.maximum(0.5 * (self.joint_hi - self.joint_lo), 1e-4)

        cos_yaw = math.cos(TABLE_NATURAL_YAW)
        sin_yaw = math.sin(TABLE_NATURAL_YAW)
        self.canonical_goal_rot = np.array([cos_yaw, sin_yaw, 0., -sin_yaw, cos_yaw, 0.], dtype = np.float32)

        train_pool, test_pool = get_tool_pools(
            train_per_family = train_per_family,
            test_per_family = test_per_family,
            train_seed = train_tool_seed,
            test_seed = test_tool_seed,
            families = self.families,
        )
        raw_pool = test_pool if split == 'test' else train_pool
        self.tool_pool = {family: raw_pool[family] for family in self.families}
        self.single_tool_visual = len(self.families) == 1 and len(self.tool_pool[self.families[0]]) == 1

        self.mjms = [copy(proto['mjm']) for _ in range(self.num_envs)]
        self.mjds = [mujoco.MjData(mj_model) for mj_model in self.mjms]

        default_workers = min(4, max(1, (os.cpu_count() or 1) // 2)) if self.num_envs >= 8 else 1
        requested_workers = max(1, int(num_workers)) if exists(num_workers) else default_workers
        self.num_workers = min(requested_workers, self.num_envs)
        self._pool = ThreadPoolExecutor(max_workers = self.num_workers) if self.num_workers > 1 else None
        self._step_chunks = [chunk for chunk in np.array_split(np.arange(self.num_envs), self.num_workers) if len(chunk) > 0]

        self.q_ctrl = np.zeros((self.num_envs, DIM_ACTION), dtype = np.float32)
        self.goal_pos = np.zeros((self.num_envs, 3), dtype = np.float32)
        self.goal_rot = np.tile(self.canonical_goal_rot[None, :], (self.num_envs, 1))
        self.rest_z = np.full(self.num_envs, 0.025, dtype = np.float32)
        self.tool_feats = np.zeros((self.num_envs, DIM_TOOL), dtype = np.float32)
        self.slot_family = [self.families[0]] * self.num_envs
        self.slot_tools: list[Tool | None] = [None] * self.num_envs

        self.states = np.zeros((self.num_envs, DIM_STATE), dtype = np.float32)
        self.contacts = np.zeros((self.num_envs, NUM_FINGERS), dtype = np.float32)
        self.steps = np.zeros(self.num_envs, dtype = np.int32)
        self.dwell = np.zeros(self.num_envs, dtype = np.int32)
        self.lifted_ever = np.zeros(self.num_envs, dtype = bool)
        self.grasped_ever = np.zeros(self.num_envs, dtype = bool)
        self.peak_lift_z = np.zeros(self.num_envs, dtype = np.float32)
        self.placed_ever = np.zeros(self.num_envs, dtype = bool)

        self.reset_all()

    def _sync_goal_mocap(self, slot_idx: int):
        mj_data = self.mjds[slot_idx]
        mj_data.mocap_pos[self.goal_mocap_id] = [
            float(self.goal_pos[slot_idx, 0]),
            float(self.goal_pos[slot_idx, 1]),
            TABLE_TOP_Z + 0.002,
        ]
        mj_data.mocap_quat[self.goal_mocap_id] = [1., 0., 0., 0.]

    def _sample_place_target(self, slot_idx: int, *, clean: bool = False):
        (x_min, x_max), (y_min, y_max) = self.place_xy_range

        if clean:
            grid_size = max(1, int(math.ceil(math.sqrt(self.num_envs))))
            goal_x = x_min + ((slot_idx % grid_size) + 0.5) / grid_size * (x_max - x_min)
            goal_y = y_min + (((slot_idx // grid_size) % grid_size) + 0.5) / grid_size * (y_max - y_min)
        else:
            goal_x = float(self.rng.uniform(x_min, x_max))
            goal_y = float(self.rng.uniform(y_min, y_max))

        self.goal_pos[slot_idx] = np.array([goal_x, goal_y, float(self.rest_z[slot_idx])], dtype = np.float32)
        self.goal_rot[slot_idx] = self.canonical_goal_rot
        self._sync_goal_mocap(slot_idx)

    def reset_slots(self, indices: np.ndarray | Sequence[int], *, clean: bool = False):
        for slot in np.asarray(indices, dtype = np.int64):
            slot_idx = int(slot)

            if self.balanced_eval:
                family = self.families[slot_idx % len(self.families)]
                pool = self.tool_pool[family]
                tool = pool[(slot_idx // len(self.families)) % len(pool)]
            else:
                family = self.families[int(self.rng.integers(0, len(self.families)))]
                pool = self.tool_pool[family]
                tool = pool[int(self.rng.integers(0, len(pool)))]

            self.slot_family[slot_idx] = family
            self.slot_tools[slot_idx] = tool

            mj_model = self.mjms[slot_idx]
            mj_data = self.mjds[slot_idx]
            bake_tool_to_mjm(mj_model, tool, orig_mesh_pos = self.orig_mesh_pos)

            if self.use_sim2real and not clean:
                friction_scale, mass_scale = self.sim2real.apply_mjm(
                    mj_model,
                    self.base_friction,
                    float(tool.mass),
                    self.obj_bid,
                    self.rng,
                )
            else:
                mj_model.geom_friction[:] = self.base_friction
                mj_model.body_mass[self.obj_bid] = float(tool.mass)
                mj_model.body_subtreemass[self.obj_bid] = float(tool.mass)
                friction_scale = 1.
                mass_scale = 1.

            self.tool_feats[slot_idx] = encode_tool_features(tool, mass_scale = mass_scale, friction_scale = friction_scale)
            rest_z = tool_rest_half_height(tool)
            self.rest_z[slot_idx] = float(rest_z)

            use_in_hand = (
                (not clean)
                and (not self.balanced_eval)
                and (self.in_hand_frac > 0.)
                and (float(self.rng.random()) < self.in_hand_frac)
            )
            in_hand_ok = self._settle_in_hand_reset(slot_idx) if use_in_hand else False

            if not in_hand_ok:
                (pick_x_min, pick_x_max), (pick_y_min, pick_y_max) = self.pick_xy_range

                if clean:
                    grid_size = max(1, int(math.ceil(math.sqrt(self.num_envs))))
                    obj_x = pick_x_min + (((slot_idx + grid_size // 2) % grid_size) + 0.5) / grid_size * (pick_x_max - pick_x_min)
                    obj_y = pick_y_min + ((((slot_idx // grid_size) + slot_idx) % grid_size) + 0.5) / grid_size * (pick_y_max - pick_y_min)
                    obj_yaw = TABLE_NATURAL_YAW + (((slot_idx % 5) - 2) / 2.) * (self.start_yaw_jitter * 0.7)
                    q_arm = Q_ARM_READY.copy()
                else:
                    obj_x = float(self.rng.uniform(pick_x_min, pick_x_max))
                    obj_y = float(self.rng.uniform(pick_y_min, pick_y_max))
                    obj_yaw = TABLE_NATURAL_YAW + float(self.rng.uniform(-self.start_yaw_jitter, self.start_yaw_jitter))
                    arm_jitter = self.rng.uniform(-self.arm_init_jitter, self.arm_init_jitter, size = DIM_ARM).astype(np.float32)
                    q_arm = np.clip(Q_ARM_READY + arm_jitter, self.joint_lo[:DIM_ARM], self.joint_hi[:DIM_ARM])

                mj_data.qpos[:] = 0.
                mj_data.qvel[:] = 0.
                q_init = np.concatenate((q_arm, self.pre_hand_q), axis = 0)
                mj_data.qpos[self.qadr] = q_init
                mj_data.ctrl[:DIM_ACTION] = q_init
                self.q_ctrl[slot_idx] = q_init

                mj_data.qpos[self.obj_free : self.obj_free + 3] = [obj_x, obj_y, TABLE_TOP_Z + rest_z + 0.004]
                mj_data.qpos[self.obj_free + 3 : self.obj_free + 7] = [math.cos(0.5 * obj_yaw), 0., 0., math.sin(0.5 * obj_yaw)]
                mujoco.mj_forward(mj_model, mj_data)

                for _ in range(4):
                    mujoco.mj_step(mj_model, mj_data, nstep = 4)

                mj_data.qvel[:] = 0.
                self.rest_z[slot_idx] = float(max(0.012, mj_data.qpos[self.obj_free + 2] - TABLE_TOP_Z))

            self._sample_place_target(slot_idx, clean = clean)
            mujoco.mj_forward(mj_model, mj_data)

            self.steps[slot_idx] = 0
            self.dwell[slot_idx] = 0
            self.lifted_ever[slot_idx] = bool(in_hand_ok)
            self.grasped_ever[slot_idx] = bool(in_hand_ok)
            self.peak_lift_z[slot_idx] = float(max(0., mj_data.qpos[self.obj_free + 2] - TABLE_TOP_Z))
            self.placed_ever[slot_idx] = False
            self._extract_slot_state(slot_idx)

    def step(
        self,
        actions: np.ndarray | Tensor,
        *,
        auto_reset: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        actions_np = actions.detach().cpu().numpy() if isinstance(actions, Tensor) else np.asarray(actions, dtype = np.float32)
        actions_np = np.clip(actions_np, -1., 1.).astype(np.float32)

        if actions_np.ndim == 1:
            actions_np = actions_np[None, :]

        nan_mask = np.zeros(self.num_envs, dtype = bool)

        def step_chunk(chunk_indices: np.ndarray):
            for idx in chunk_indices:
                slot_idx = int(idx)
                mj_model = self.mjms[slot_idx]
                mj_data = self.mjds[slot_idx]

                curr_qpos = mj_data.qpos[self.qadr].astype(np.float32)
                self.q_ctrl[slot_idx] = np.clip(curr_qpos + self.action_scale * actions_np[slot_idx], self.joint_lo, self.joint_hi)
                mj_data.ctrl[:DIM_ACTION] = self.q_ctrl[slot_idx]
                mujoco.mj_step(mj_model, mj_data, nstep = self.nstep)

                if not (np.isfinite(mj_data.qpos).all() and np.isfinite(mj_data.qvel).all()):
                    nan_mask[slot_idx] = True
                else:
                    self._extract_slot_state(slot_idx)

        if exists(self._pool):
            list(self._pool.map(step_chunk, self._step_chunks))
        else:
            step_chunk(np.arange(self.num_envs))

        self.steps += 1

        obj_pos = self.states[:, SL_OBJ_POS]
        obj_speed = np.linalg.norm(self.states[:, SL_OBJ_VEL.start : SL_OBJ_VEL.start + 3], axis = -1)
        xy_error = np.linalg.norm(obj_pos[:, :2] - self.goal_pos[:, :2], axis = -1)
        pos_error = np.linalg.norm(obj_pos - self.goal_pos, axis = -1)
        num_contacts = self.contacts.sum(axis = -1)

        lifted_now = obj_pos[:, 2] >= self.lift_height_req
        grasped_now = (num_contacts >= 2.) & (self.contacts[:, 0] > 0.5)
        self.lifted_ever |= lifted_now
        self.grasped_ever |= grasped_now
        self.peak_lift_z = np.maximum(self.peak_lift_z, obj_pos[:, 2])

        on_pad = (
            (xy_error <= self.place_xy_tolerance)
            & (obj_pos[:, 2] <= self.rest_z + self.place_z_tolerance)
            & (obj_pos[:, 2] >= -0.02)
            & (obj_speed <= self.place_max_speed)
            & self.lifted_ever
        )
        self.dwell = np.where(on_pad, self.dwell + 1, 0)
        place_hit = self.dwell >= self.dwell_steps
        self.placed_ever |= place_hit

        next_states = self.states.copy()
        next_contacts = self.contacts.copy()
        fell = (obj_pos[:, 2] < -0.22) | nan_mask
        timeout = (self.steps >= self.max_steps) & (~fell)

        info = dict(
            contacts = next_contacts,
            xy_error = xy_error.astype(np.float32),
            pos_error = pos_error.astype(np.float32),
            n_contacts = num_contacts.astype(np.float32),
            grasped = grasped_now,
            lifted = lifted_now,
            lifted_ever = self.lifted_ever.copy(),
            peak_lift_z = self.peak_lift_z.copy(),
            on_pad = on_pad,
            place_hit = place_hit,
            placed_ever = self.placed_ever.copy(),
        )

        if auto_reset and (fell | timeout).any():
            self.reset_slots(np.flatnonzero(fell | timeout))

        return next_states, next_contacts, fell, timeout, info
