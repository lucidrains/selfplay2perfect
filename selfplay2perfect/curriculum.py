from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Callable, Sequence

import numpy as np
import torch
from torch import Tensor

from torch_einops_utils import cast_tensor

from env_ssl_wrapper import (
    SGSSampler,
    SuccessGuidedSamplingWrapper,
    build_difficulty_bank,
    group_ladder_score_fn,
    ladder_frontier_index,
    ladder_score_fn,
    sgs_score_fn
)

from selfplay2perfect.meta_sgs import (
    SelfPlayMetaCriteria,
    SelfPlayMetaMeasure
)
from selfplay2perfect.metrics import (
    curriculum_stats
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else (d() if callable(d) else d)

def wrap_angle(theta: float | np.ndarray) -> float | np.ndarray:
    return np.arctan2(np.sin(theta), np.cos(theta))

def lerp(a, b, t: float):
    return (1. - t) * np.asarray(a, dtype = np.float32) + t * np.asarray(b, dtype = np.float32)

def lerp_angle(a: float, b: float, t: float) -> float:
    return float(wrap_angle(float(a) + t * float(wrap_angle(float(b) - float(a)))))

# monotone contiguous-window frontier tracker
#
# MonotoneFrontierTracker wraps env-ssl-wrapper's `ladder_frontier_index` and `ladder_score_fn` with:
#   1. contiguous window support - a rung k only clears the frontier if the local window [k - w + 1, k]
#      has at least `min_count` attempts per rung and smoothed success >= `threshold`
#   2. rate-limited advance - k* can advance by at most `max_step_advance` rungs per update
#      (and retreat smoothly if the frontier degrades), preventing fluke teleportation

class MonotoneFrontierTracker:
    def __init__(
        self,
        num_configs: int,
        *,
        threshold: float = 0.28,
        min_count: int = 4,
        window_kernel: int = 3,
        max_step_advance: int = 4,
        max_step_retreat: int = 2,
        init_frontier: int = 4,
        probe_offset: float = 3.0,
        probe_width: float = 5.0,
        probe_gain: float = 0.65,
        envelope_span: float = 12.0,
        envelope_width: float = 6.0,
        retain_weight: float = 0.25,
        target: float = 0.45,
        kappa: float = 4.0,
        eps: float = 1e-3,
        unvisited_weight: float = 0.25,
        group_ids: Sequence[int] | np.ndarray | None = None
    ):
        assert num_configs >= 1, 'num_configs must be positive'
        assert window_kernel >= 1 and window_kernel % 2 == 1, 'window_kernel must be a positive odd integer'
        assert max_step_advance >= 1, 'max_step_advance must be at least 1'

        self.num_configs = num_configs
        self.threshold = threshold
        self.min_count = min_count
        self.window_kernel = window_kernel
        self.max_step_advance = max_step_advance
        self.max_step_retreat = max_step_retreat
        self.init_frontier = min(max(int(init_frontier), 0), num_configs - 1)

        self.probe_offset = probe_offset
        self.probe_width = probe_width
        self.probe_gain = probe_gain
        self.envelope_span = envelope_span
        self.envelope_width = envelope_width
        self.retain_weight = retain_weight

        self.target = target
        self.kappa = kappa
        self.eps = eps
        self.unvisited_weight = unvisited_weight
        self.group_ids = None if not exists(group_ids) else np.asarray(group_ids, dtype = int)

        self.k_star = self.init_frontier

    def compute_raw_frontier(self, p: Tensor, counts: Tensor) -> int:
        p = torch.as_tensor(p, dtype = torch.float32).reshape(-1)
        counts = torch.as_tensor(counts, dtype = torch.float32, device = p.device).reshape(-1)
        n = p.numel()

        if n == 0:
            return 0

        max_allowed = min(n, self.k_star + self.max_step_advance + 1)
        p_slice = p[:max_allowed]
        c_slice = counts[:max_allowed]

        raw_k = ladder_frontier_index(
            p_slice,
            c_slice,
            threshold = self.threshold,
            min_count = self.min_count,
            kernel = min(self.window_kernel, max(1, (max_allowed // 2) * 2 - 1)),
            fallback = min(self.init_frontier, max_allowed - 1)
        )
        return int(raw_k)

    def update_frontier(self, p: Tensor, counts: Tensor) -> int:
        raw_k = self.compute_raw_frontier(p, counts)
        lo = max(self.init_frontier, self.k_star - self.max_step_retreat)
        hi = min(self.num_configs - 1, self.k_star + self.max_step_advance)
        self.k_star = int(np.clip(raw_k, lo, hi))
        return self.k_star

    def __call__(self, p: Tensor, counts: Tensor) -> Tensor:
        p = torch.as_tensor(p, dtype = torch.float32).reshape(-1)
        counts = torch.as_tensor(counts, dtype = torch.float32, device = p.device).reshape(-1)

        k_star = float(self.update_frontier(p, counts))
        idx = torch.arange(p.numel(), device = p.device, dtype = p.dtype)

        if exists(self.group_ids) and len(self.group_ids) == p.numel():
            base = group_ladder_score_fn(
                p,
                counts,
                group_ids = self.group_ids,
                target = self.target,
                kappa = self.kappa,
                eps = self.eps,
                unvisited_weight = self.unvisited_weight,
                kernel = self.window_kernel,
                threshold = self.threshold,
                min_count = self.min_count,
                probe_offset = 1.5,
                probe_width = 2.5,
                probe_gain = self.probe_gain,
                retain_weight = self.retain_weight,
                envelope_span = 4.0,
                envelope_width = 2.5,
                fallback = 0
            )
        else:
            base = ladder_score_fn(
                p,
                counts,
                target = self.target,
                kappa = self.kappa,
                eps = self.eps,
                unvisited_weight = self.unvisited_weight,
                kernel = self.window_kernel,
                threshold = self.threshold,
                min_count = self.min_count,
                probe_offset = self.probe_offset,
                probe_width = self.probe_width,
                probe_gain = self.probe_gain,
                retain_weight = self.retain_weight,
                envelope_span = self.envelope_span,
                envelope_width = self.envelope_width,
                fallback = self.init_frontier
            )

        # enforce strict rate-limited frontier envelope around the capped k_star
        far_above = (idx - (k_star + self.envelope_span)).clamp(min = 0.)
        cap_envelope = torch.exp(-far_above / max(self.envelope_width, 1e-4))
        probe = self.probe_gain * torch.exp(-0.5 * ((idx - (k_star + self.probe_offset)) / max(self.probe_width, 1e-4)) ** 2)

        return torch.maximum(base * cap_envelope, probe * cap_envelope)

def hierarchical_group_score_fn(
    p: Tensor,
    counts: Tensor | None = None,
    *,
    target: float = 0.45,
    kappa: float = 4.0,
    eps: float = 0.05,
    unvisited_weight: float = 0.35,
    advance_threshold: float = 0.35,
    min_count: int = 4
) -> Tensor:
    # top-down hierarchical group router for SGSSampler
    # finds the first stage in the contiguous prefix that has not yet cleared advance_threshold,
    # focuses practice on that active stage plus a lookahead probe on the next stage,
    # and retains practice weighted by sgs_score_fn on earlier stages

    p = torch.as_tensor(p, dtype = torch.float32).reshape(-1)
    n = p.numel()
    if n <= 1:
        return torch.ones_like(p)

    p_clean = p.nan_to_num(0.0)
    if exists(counts):
        c = torch.as_tensor(counts, dtype = torch.float32, device = p.device).reshape(-1)
        cleared = (c >= min_count) & (p_clean >= advance_threshold)
    else:
        cleared = p_clean >= advance_threshold

    active = 0
    for i in range(n):
        if bool(cleared[i]):
            active = min(n - 1, i + 1)
        else:
            break

    idx = torch.arange(n, device = p.device, dtype = p.dtype)
    sgs = sgs_score_fn(p, counts, target = target, kappa = kappa, eps = eps, unvisited_weight = unvisited_weight)

    stage_focus = torch.where(
        idx == active,
        torch.ones_like(idx),
        torch.where(
            idx < active,
            torch.full_like(idx, 0.38) * (0.45 + 0.55 * sgs),
            torch.where(idx == active + 1, torch.full_like(idx, 0.22), torch.full_like(idx, 0.03))
        )
    )
    return stage_focus.clamp(min = eps)

# 3d pick-and-place configuration & hierarchical reverse causal curriculum
#
# following alphanist (omnireset / sgs) and play2perfect:
# instead of hand-designing multi-stage reward terms for reach -> grasp -> lift -> transport -> place,
# we parameterize initial reset states backward from the terminal goal completion state (w = 0)
# to the full native pick-and-place workspace distribution (w = 1), and organize the bank into
# SGSSampler's hierarchical tree of 4 macro stages and 11 fine sub-stages:
#
#   macro stage 0: place_hover (w in [0.00, 0.20])
#     - place_in_goal        (w in [0.00, 0.08]): grasped inside goal cylinder (pure dwell stabilization)
#     - place_hover_align    (w in (0.08, 0.20]): grasped hovering near goal (fine 3d descent & yaw alignment)
#   macro stage 1: in_hand_transport (w in (0.20, 0.50])
#     - transport_descent    (w in (0.20, 0.30]): grasped in approach corridor descending toward goal
#     - transport_lift_arc   (w in (0.30, 0.40]): grasped at peak 3d cruise clearance (table & shelf goals)
#     - transport_lift_off   (w in (0.40, 0.50]): grasped at table pick site (vertical lift-off + full arc)
#   macro stage 2: pre_grasp (w in (0.50, 0.75])
#     - grasp_cage_close     (w in (0.50, 0.58]): object on table, fingers straddling object ready to close
#     - grasp_descend_close  (w in (0.58, 0.67]): open fingers just above object, short descent + jaw close
#     - grasp_pre_hover      (w in (0.67, 0.75]): wrist at pre-grasp hover height with xy/yaw offset
#   macro stage 3: full_pick_place (w in (0.75, 1.00])
#     - reach_near_approach  (w in (0.75, 0.84]): open gripper mid-way between home and pick site
#     - reach_full_workspace (w in (0.84, 0.93]): open gripper at home pose across full workspace spread
#     - reach_native_full    (w in (0.93, 1.00]): full native 3d pick-and-place with shelf & full yaw diversity

STAGE_NAMES = (
    'place_hover',
    'in_hand_transport',
    'pre_grasp',
    'full_pick_place'
)

FINE_STAGE_SPECS = (
    # (macro_stage_idx, macro_name, fine_name, w_lo, w_hi)
    (0, 'place_hover',       'place_in_goal',        0.00, 0.08),
    (0, 'place_hover',       'place_hover_align',    0.08, 0.20),
    (1, 'in_hand_transport', 'transport_descent',    0.20, 0.30),
    (1, 'in_hand_transport', 'transport_lift_arc',   0.30, 0.40),
    (1, 'in_hand_transport', 'transport_lift_off',   0.40, 0.50),
    (2, 'pre_grasp',         'grasp_cage_close',     0.50, 0.58),
    (2, 'pre_grasp',         'grasp_descend_close',  0.58, 0.67),
    (2, 'pre_grasp',         'grasp_pre_hover',      0.67, 0.75),
    (3, 'full_pick_place',   'reach_near_approach',  0.75, 0.84),
    (3, 'full_pick_place',   'reach_full_workspace', 0.84, 0.93),
    (3, 'full_pick_place',   'reach_native_full',    0.93, 1.00),
)

FINE_STAGE_NAMES = tuple(spec[2] for spec in FINE_STAGE_SPECS)

@dataclass(frozen = True)
class PickPlaceConfig:
    obj_pos: tuple[float, float, float]
    obj_yaw: float
    goal_pos: tuple[float, float, float]
    goal_yaw: float
    ee_pos: tuple[float, float, float]
    ee_yaw: float
    gripper_aperture: float   # 0.0 = closed / grasping object, 1.0 = fully open
    grasped: bool
    stage: int
    difficulty: float
    fine_stage: int = 0

    @property
    def stage_name(self) -> str:
        return STAGE_NAMES[min(max(self.stage, 0), len(STAGE_NAMES) - 1)]

    @property
    def fine_stage_name(self) -> str:
        return FINE_STAGE_NAMES[min(max(self.fine_stage, 0), len(FINE_STAGE_NAMES) - 1)]

    def to_array(self) -> np.ndarray:
        return np.array([
            *self.obj_pos,
            self.obj_yaw,
            *self.goal_pos,
            self.goal_yaw,
            *self.ee_pos,
            self.ee_yaw,
            self.gripper_aperture,
            float(self.grasped),
            float(self.stage),
            self.difficulty
        ], dtype = np.float32)

    @classmethod
    def from_array(cls, arr: np.ndarray | Sequence[float]) -> PickPlaceConfig:
        a = np.asarray(arr, dtype = np.float32).reshape(-1)
        assert a.size == 16, f'expected 16 floats for PickPlaceConfig, got {a.size}'
        w = float(a[15])
        return cls(
            obj_pos = (float(a[0]), float(a[1]), float(a[2])),
            obj_yaw = float(a[3]),
            goal_pos = (float(a[4]), float(a[5]), float(a[6])),
            goal_yaw = float(a[7]),
            ee_pos = (float(a[8]), float(a[9]), float(a[10])),
            ee_yaw = float(a[11]),
            gripper_aperture = float(a[12]),
            grasped = bool(a[13] >= 0.5),
            stage = int(round(float(a[14]))),
            difficulty = w,
            fine_stage = fine_stage_for_difficulty(w)
        )

def stage_for_difficulty(w: float) -> int:
    w = float(np.clip(w, 0., 1.))
    if w <= 0.20:
        return 0
    if w <= 0.50:
        return 1
    if w <= 0.75:
        return 2
    return 3

def fine_stage_for_difficulty(w: float) -> int:
    w = float(np.clip(w, 0., 1.))
    for idx, (_, _, _, w_lo, w_hi) in enumerate(FINE_STAGE_SPECS):
        if w <= w_hi or idx == len(FINE_STAGE_SPECS) - 1:
            return idx
    return len(FINE_STAGE_SPECS) - 1

def reverse_pick_place_config(
    w: float,
    *,
    table_z: float = 0.025,
    shelf_z: float = 0.075,
    pick_center: tuple[float, float] = (-0.11, 0.0),
    goal_center: tuple[float, float] = (0.11, 0.0),
    ee_home: tuple[float, float, float] = (0.0, 0.0, 0.14),
    workspace_radius: float = 0.06,
    cruise_clearance: float = 0.07,
    max_yaw: float = math.pi * 0.65,
    shelf_prob: float = 0.35
) -> Callable:
    # continuous backward causal generator for 3d pick-and-place at difficulty w in [0, 1]
    # translation expands linearly with stage progress, while yaw rotation scales superlinearly (w ** 1.4)

    w = float(np.clip(w, 0., 1.))

    def sample(rng: np.random.Generator, idx: int = 0, step: int = 0) -> PickPlaceConfig:
        ww = float(np.clip(w + rng.normal(0., 0.012), 0., 1.))
        st = stage_for_difficulty(ww)
        fine_st = fine_stage_for_difficulty(ww)

        # goal diversity expands smoothly with difficulty; elevated shelf goals appear once transport is underway
        goal_spread = workspace_radius * min(1.0, 0.15 + 0.85 * (ww ** 1.1))
        use_shelf = (ww >= 0.32) and (rng.random() < shelf_prob * min(1.0, (ww - 0.30) / 0.55))
        gz = float(shelf_z if use_shelf else table_z)

        gx = float(goal_center[0] + rng.uniform(-goal_spread, goal_spread))
        gy = float(goal_center[1] + rng.uniform(-goal_spread, goal_spread))
        goal_pos = np.array([gx, gy, gz], dtype = np.float32)

        # staged yaw diversity
        yaw_scale = (ww ** 1.4) * max_yaw
        goal_yaw = float(rng.uniform(-yaw_scale * 0.5, yaw_scale * 0.5))

        # table pick pose on the opposite / general workspace region
        pick_spread = workspace_radius * min(1.0, 0.25 + 0.75 * ww)
        px = float(pick_center[0] + rng.uniform(-pick_spread, pick_spread))
        py = float(pick_center[1] + rng.uniform(-pick_spread, pick_spread))
        pick_pos = np.array([px, py, table_z], dtype = np.float32)
        pick_yaw = float(wrap_angle(goal_yaw + rng.uniform(-yaw_scale, yaw_scale)))

        if st == 0:
            # stage 0: in-grasp terminal placement -> sub-staged into place_in_goal and place_hover_align
            u = ww / 0.20
            jitter_xy = (0.002 + 0.018 * u) * rng.uniform(-1., 1., size = 2).astype(np.float32)
            jitter_z = float(rng.uniform(0.0, 0.016 * u))
            obj_pos = goal_pos + np.array([jitter_xy[0], jitter_xy[1], jitter_z], dtype = np.float32)
            obj_yaw = float(wrap_angle(goal_yaw + rng.uniform(-0.12 * u, 0.12 * u)))
            ee_pos = obj_pos.copy()
            ee_yaw = obj_yaw
            aperture = float(0.05 + 0.08 * u)
            grasped = True

        elif st == 1:
            # stage 1: in-hand 3D transport & lift arc -> transport_descent, transport_lift_arc, transport_lift_off
            u = (ww - 0.20) / 0.30
            arc_xy = lerp(goal_pos[:2], pick_pos[:2], u)
            arc_lift = 4. * u * (1. - u) * cruise_clearance
            base_z = float((1. - u) * goal_pos[2] + u * (table_z + 0.008))
            oz = max(table_z + 0.004, base_z + arc_lift)
            obj_pos = np.array([float(arc_xy[0]), float(arc_xy[1]), oz], dtype = np.float32)
            obj_yaw = lerp_angle(goal_yaw, pick_yaw, u)
            ee_pos = obj_pos.copy()
            ee_yaw = obj_yaw
            aperture = float(0.08 + 0.10 * u)
            grasped = True

        elif st == 2:
            # stage 2: grasp acquisition -> grasp_cage_close, grasp_descend_close, grasp_pre_hover
            u = (ww - 0.50) / 0.25
            obj_pos = pick_pos.copy()
            obj_yaw = pick_yaw
            hover_xy = obj_pos[:2] + (0.003 + 0.032 * u) * rng.uniform(-1., 1., size = 2).astype(np.float32)
            hover_z = float(table_z + 0.002 + 0.052 * (u ** 1.15))
            ee_pos = np.array([float(hover_xy[0]), float(hover_xy[1]), hover_z], dtype = np.float32)
            ee_yaw = float(wrap_angle(obj_yaw + rng.uniform(-0.35 * u, 0.35 * u)))
            aperture = float(0.32 + 0.68 * u)
            grasped = False

        else:
            # stage 3: full workspace reach -> reach_near_approach, reach_full_workspace, reach_native_full
            u = (ww - 0.75) / 0.25
            obj_pos = pick_pos.copy()
            obj_yaw = pick_yaw
            near_hover = np.array([pick_pos[0], pick_pos[1], table_z + 0.055], dtype = np.float32)
            home = np.asarray(ee_home, dtype = np.float32) + rng.uniform(-0.035, 0.035, size = 3).astype(np.float32)
            ee_pos = lerp(near_hover, home, u)
            ee_pos[2] = max(float(ee_pos[2]), table_z + 0.045)
            ee_yaw = float(wrap_angle(lerp_angle(obj_yaw, 0.0, u) + rng.uniform(-0.5 * u, 0.5 * u)))
            aperture = 1.0
            grasped = False

        return PickPlaceConfig(
            obj_pos = (float(obj_pos[0]), float(obj_pos[1]), float(obj_pos[2])),
            obj_yaw = float(obj_yaw),
            goal_pos = (float(goal_pos[0]), float(goal_pos[1]), float(goal_pos[2])),
            goal_yaw = float(goal_yaw),
            ee_pos = (float(ee_pos[0]), float(ee_pos[1]), float(ee_pos[2])),
            ee_yaw = float(ee_yaw),
            gripper_aperture = float(np.clip(aperture, 0., 1.)),
            grasped = bool(grasped),
            stage = int(st),
            difficulty = float(ww),
            fine_stage = int(fine_st)
        )

    return sample

def build_hierarchical_pick_place_bank(
    generators: Sequence[Callable],
    difficulties: np.ndarray,
    *,
    target: float = 0.45,
    kappa: float = 4.0
) -> tuple[dict, np.ndarray, np.ndarray]:
    # organizes a difficulty-ordered list of reverse_pick_place_config generators into
    # SGSSampler's 2-level hierarchical bank tree (4 macro stages -> 11 fine sub-stages)

    difficulties = np.asarray(difficulties, dtype = np.float32)
    macro_ids = np.asarray([stage_for_difficulty(w) for w in difficulties], dtype = int)
    fine_ids = np.asarray([fine_stage_for_difficulty(w) for w in difficulties], dtype = int)

    macro_targets = (
        min(0.55, target + 0.05),
        target,
        target,
        max(0.35, target - 0.05)
    )

    macro_groups = []
    for m_idx, m_name in enumerate(STAGE_NAMES):
        fine_groups = []
        for f_idx, (spec_m_idx, _, f_name, _, _) in enumerate(FINE_STAGE_SPECS):
            if spec_m_idx != m_idx:
                continue
            leaf_indices = np.where(fine_ids == f_idx)[0].tolist()
            if not leaf_indices:
                continue
            fine_groups.append(dict(
                name = f_name,
                target = macro_targets[m_idx],
                kappa = kappa,
                configs = [generators[i] for i in leaf_indices]
            ))

        if fine_groups:
            macro_groups.append(dict(
                name = m_name,
                target = macro_targets[m_idx],
                kappa = kappa,
                configs = fine_groups
            ))

    bank_tree = dict(
        name = 'pick_and_place',
        target = target,
        kappa = kappa,
        configs = macro_groups
    )
    return bank_tree, macro_ids, fine_ids

class PickAndPlaceCurriculum:
    def __init__(
        self,
        *,
        ladder_size: int = 64,
        native_size: int = 16,
        exponent: float = 1.15,
        target: float = 0.45,
        kappa: float = 4.0,
        window: int = 20,
        uniform_prob: float = 0.06,
        min_count: int = 4,
        max_frontier_step: int = 4,
        hierarchical: bool = True,
        seed: int = 0,
        **config_kwargs
    ):
        assert ladder_size >= 11, 'ladder_size must be at least 11 so every fine stage is populated'
        assert native_size >= 0, 'native_size must be non-negative'

        self.ladder_size = ladder_size
        self.native_size = native_size
        self.total_size = ladder_size + native_size
        self.hierarchical = hierarchical
        self.config_kwargs = config_kwargs
        self.rng = np.random.default_rng(seed)

        native_gen = reverse_pick_place_config(1.0, **config_kwargs)
        factory = lambda w: reverse_pick_place_config(w, **config_kwargs)

        self.generators, self.difficulties, self.native_mask = build_difficulty_bank(
            [factory],
            native_gen,
            ladder_size = ladder_size,
            native_size = native_size,
            exponent = exponent
        )

        self.bank_tree, self.stages, self.fine_stages = build_hierarchical_pick_place_bank(
            self.generators,
            self.difficulties,
            target = target,
            kappa = kappa
        )

        self.frontier = MonotoneFrontierTracker(
            self.total_size,
            threshold = 0.28,
            min_count = min_count,
            max_step_advance = max_frontier_step,
            target = target,
            kappa = kappa,
            group_ids = self.fine_stages if hierarchical else None
        )

        self.sampler = SGSSampler(
            configs = self.bank_tree if hierarchical else self.generators,
            target = target,
            kappa = kappa,
            window = window,
            uniform_prob = uniform_prob,
            score_fn = self.frontier,
            group_score_fn = hierarchical_group_score_fn if hierarchical else None,
            log_hierarchy = hierarchical,
            log_every = 32,
            seed = seed
        )

    @property
    def k_star(self) -> int:
        return self.frontier.k_star

    @property
    def frontier_difficulty(self) -> float:
        return float(self.difficulties[min(self.k_star, len(self.difficulties) - 1)])

    @property
    def frontier_stage(self) -> str:
        return STAGE_NAMES[int(self.stages[min(self.k_star, len(self.stages) - 1)])]

    @property
    def frontier_fine_stage(self) -> str:
        return FINE_STAGE_NAMES[int(self.fine_stages[min(self.k_star, len(self.fine_stages) - 1)])]

    @property
    def group_rates(self) -> dict[str, float]:
        return self.sampler.group_rates

    @property
    def group_probs(self) -> dict[str, float]:
        return self.sampler.group_probs

    def sample(self, batch_size: int = 1) -> tuple[list[PickPlaceConfig], np.ndarray]:
        configs, config_ids = self.sampler.sample(batch_size = batch_size)
        return configs, config_ids

    def update(self, config_ids, successes) -> int:
        self.sampler.update(config_ids, successes)
        return self.frontier.update_frontier(self.sampler.success_rates, self.sampler.counts)

    def build_exam_ladder(self, num_per_stage: int = 4, seed: int = 10_007) -> list[PickPlaceConfig]:
        exam_rng = np.random.default_rng(seed)
        stage_anchors = (0.08, 0.35, 0.62, 0.92)
        exam = []
        for s_idx, base_w in enumerate(stage_anchors):
            for k in range(num_per_stage):
                w = float(np.clip(base_w + (k - (num_per_stage - 1) / 2.) * 0.04, 0.02, 0.99))
                gen = reverse_pick_place_config(w, **self.config_kwargs)
                exam.append(gen(exam_rng, idx = s_idx * num_per_stage + k))
        return exam

    def wrap_env(self, env, **kwargs) -> SuccessGuidedSamplingWrapper:
        return SuccessGuidedSamplingWrapper(env, self.sampler, **kwargs)

    def stats(self) -> dict:
        out = curriculum_stats(self.sampler, difficulty = self.difficulties.tolist(), target = self.frontier.target)
        out.update(
            k_star = int(self.k_star),
            frontier_difficulty = self.frontier_difficulty,
            frontier_stage = self.frontier_stage,
            frontier_fine_stage = self.frontier_fine_stage,
            group_rates = self.group_rates,
            group_probs = self.group_probs
        )
        return out

# two-player adversarial 3d pick-and-place ("snatch & place") hierarchical curriculum & opponent league
#
# two grippers face each other across the table with one shared 3d object and mirrored target pedestals:
#   - protagonist (player 0) tries to pick, lift, evade/protect in 3d, and dwell-place at goal_0 (+x side)
#   - opponent (player 1) tries to intercept, strip/snatch the object, and dwell-place at goal_1 (-x side)
#   - canonical 180-deg rotation symmetry ((x, y, z) -> (-x, -y, z)) lets one policy play both seats
#   - hierarchical sgs stages both the protagonist's manipulation state AND the opponent's initial standoff

ADV_STAGE_NAMES = (
    'finish_place',
    'evade_transport',
    'contested_grasp',
    'symmetric_duel'
)

ADV_FINE_STAGE_SPECS = (
    (0, 'finish_place',    'finish_in_goal',          0.00, 0.12),
    (0, 'finish_place',    'finish_guarded_hover',    0.12, 0.25),
    (1, 'evade_transport', 'transport_evade_mid',     0.25, 0.40),
    (1, 'evade_transport', 'transport_escape_center', 0.40, 0.55),
    (2, 'contested_grasp', 'grasp_first_touch',       0.55, 0.68),
    (2, 'contested_grasp', 'grasp_contested_race',    0.68, 0.80),
    (3, 'symmetric_duel',  'duel_near_standoff',      0.80, 0.90),
    (3, 'symmetric_duel',  'duel_full_arena',         0.90, 1.00),
)

ADV_FINE_STAGE_NAMES = tuple(spec[2] for spec in ADV_FINE_STAGE_SPECS)

def adv_fine_stage_for_difficulty(w: float) -> int:
    w = float(np.clip(w, 0., 1.))
    for idx, (_, _, _, w_lo, w_hi) in enumerate(ADV_FINE_STAGE_SPECS):
        if w <= w_hi or idx == len(ADV_FINE_STAGE_SPECS) - 1:
            return idx
    return len(ADV_FINE_STAGE_SPECS) - 1

@dataclass(frozen = True)
class AdversarialPickPlaceConfig:
    obj_pos: tuple[float, float, float]
    obj_yaw: float
    goal0_pos: tuple[float, float, float]
    goal0_yaw: float
    goal1_pos: tuple[float, float, float]
    goal1_yaw: float
    ee0_pos: tuple[float, float, float]
    ee0_yaw: float
    ee0_aperture: float
    ee0_grasped: bool
    ee1_pos: tuple[float, float, float]
    ee1_yaw: float
    ee1_aperture: float
    stage: int
    difficulty: float
    fine_stage: int = 0

    @property
    def stage_name(self) -> str:
        return ADV_STAGE_NAMES[min(max(self.stage, 0), len(ADV_STAGE_NAMES) - 1)]

    @property
    def fine_stage_name(self) -> str:
        return ADV_FINE_STAGE_NAMES[min(max(self.fine_stage, 0), len(ADV_FINE_STAGE_NAMES) - 1)]

def mirror_3d_xy(pos: tuple[float, float, float] | np.ndarray, yaw: float | None = None):
    p = np.asarray(pos, dtype = np.float32)
    mirrored = (-float(p[0]), -float(p[1]), float(p[2]))
    if not exists(yaw):
        return mirrored
    return mirrored, float(wrap_angle(float(yaw) + math.pi))

def adversarial_pick_place_config(
    w: float,
    *,
    table_z: float = 0.025,
    shelf_z: float = 0.065,
    goal0_center: tuple[float, float] = (0.14, 0.0),
    standoff_far: float = 0.17,
    standoff_fair: float = 0.10,
    cruise_clearance: float = 0.07
) -> Callable:
    # reverse-causal 2-player 3d snatch-and-place generator at difficulty w in [0, 1]

    w = float(np.clip(w, 0., 1.))

    def sample(rng: np.random.Generator, idx: int = 0, step: int = 0) -> AdversarialPickPlaceConfig:
        ww = float(np.clip(w + rng.normal(0., 0.012), 0., 1.))
        st = 0 if ww <= 0.25 else (1 if ww <= 0.55 else (2 if ww <= 0.80 else 3))
        fine_st = adv_fine_stage_for_difficulty(ww)

        use_shelf = (ww >= 0.45) and (rng.random() < 0.35)
        gz = float(shelf_z if use_shelf else table_z)
        g0x = float(goal0_center[0] + rng.uniform(-0.025, 0.025) * ww)
        g0y = float(goal0_center[1] + rng.uniform(-0.045, 0.045) * ww)
        g0_yaw = float(rng.uniform(-0.5, 0.5) * (ww ** 1.3))
        goal0_pos = (g0x, g0y, gz)
        goal1_pos, goal1_yaw = mirror_3d_xy(goal0_pos, g0_yaw)

        center_spread = 0.035 * min(1.0, 0.3 + 0.7 * ww)
        pick_xy = rng.uniform(-center_spread, center_spread, size = 2).astype(np.float32)
        pick_pos = np.array([float(pick_xy[0]), float(pick_xy[1]), table_z], dtype = np.float32)
        pick_yaw = float(rng.uniform(-0.8, 0.8) * (ww ** 1.2))

        if st == 0:
            # protagonist already holds the lifted object near goal_0; opponent starts far on -x side
            u = ww / 0.25
            obj_xy = lerp(np.asarray(goal0_pos[:2]), pick_pos[:2], 0.35 * u)
            oz = float(gz + 0.008 + 0.030 * u)
            obj_pos = (float(obj_xy[0]), float(obj_xy[1]), oz)
            obj_yaw = lerp_angle(g0_yaw, pick_yaw, 0.35 * u)
            ee0_pos, ee0_yaw = obj_pos, obj_yaw
            ee0_aperture, ee0_grasped = 0.08, True
            ee1_pos = (-standoff_far, float(rng.uniform(-0.05, 0.05)), table_z + 0.07)
            ee1_yaw, ee1_aperture = math.pi, 1.0

        elif st == 1:
            # protagonist holds object near center/pick and must evade/transport past closing opponent
            u = (ww - 0.25) / 0.30
            obj_xy = lerp(np.asarray(goal0_pos[:2]) * 0.5, pick_pos[:2], u)
            oz = float(table_z + 0.015 + (1. - u) * cruise_clearance)
            obj_pos = (float(obj_xy[0]), float(obj_xy[1]), oz)
            obj_yaw = lerp_angle(g0_yaw, pick_yaw, u)
            ee0_pos, ee0_yaw = obj_pos, obj_yaw
            ee0_aperture, ee0_grasped = 0.10, True
            opp_x = -float(lerp(standoff_far, standoff_fair * 0.75, u))
            ee1_pos = (opp_x, float(obj_pos[1] + rng.uniform(-0.03, 0.03)), oz + 0.015)
            ee1_yaw, ee1_aperture = math.pi, 0.85

        elif st == 2:
            # object on table; protagonist in pre-grasp hover, opponent approaching from -x
            u = (ww - 0.55) / 0.25
            obj_pos = (float(pick_pos[0]), float(pick_pos[1]), float(table_z))
            obj_yaw = pick_yaw
            ee0_pos = (
                float(pick_pos[0] - 0.015 - 0.055 * u),
                float(pick_pos[1] + rng.uniform(-0.02, 0.02) * u),
                float(table_z + 0.012 + 0.045 * u)
            )
            ee0_yaw = float(wrap_angle(obj_yaw + rng.uniform(-0.25 * u, 0.25 * u)))
            ee0_aperture, ee0_grasped = float(0.45 + 0.55 * u), False
            opp_x = -float(lerp(standoff_far * 0.9, standoff_fair, u))
            ee1_pos = (opp_x, float(-ee0_pos[1]), float(table_z + 0.045 + 0.015 * u))
            ee1_yaw, ee1_aperture = math.pi, 1.0

        else:
            # stage 3: symmetric 50/50 duel opening — mirrored grippers racing for the center object
            u = (ww - 0.80) / 0.20
            obj_pos = (float(pick_pos[0]), float(pick_pos[1]), float(table_z))
            obj_yaw = pick_yaw
            standoff = float(lerp(standoff_fair * 0.85, standoff_fair * 1.15, u))
            lat_y = float(rng.uniform(-0.04, 0.04))
            hover_z = float(table_z + 0.055 + 0.02 * u)
            ee0_pos = (-standoff, lat_y, hover_z)
            ee0_yaw = 0.0
            ee0_aperture, ee0_grasped = 1.0, False
            ee1_pos, ee1_yaw = mirror_3d_xy(ee0_pos, ee0_yaw)
            ee1_aperture = 1.0

        return AdversarialPickPlaceConfig(
            obj_pos = obj_pos,
            obj_yaw = float(obj_yaw),
            goal0_pos = goal0_pos,
            goal0_yaw = float(g0_yaw),
            goal1_pos = goal1_pos,
            goal1_yaw = float(goal1_yaw),
            ee0_pos = ee0_pos,
            ee0_yaw = float(ee0_yaw),
            ee0_aperture = float(ee0_aperture),
            ee0_grasped = bool(ee0_grasped),
            ee1_pos = ee1_pos,
            ee1_yaw = float(ee1_yaw),
            ee1_aperture = float(ee1_aperture),
            stage = int(st),
            difficulty = float(ww),
            fine_stage = int(fine_st)
        )

    return sample

def build_hierarchical_adversarial_bank(
    generators: Sequence[Callable],
    difficulties: np.ndarray,
    *,
    target: float = 0.48,
    kappa: float = 3.5
) -> tuple[dict, np.ndarray, np.ndarray]:
    difficulties = np.asarray(difficulties, dtype = np.float32)
    macro_ids = np.asarray([0 if w <= 0.25 else (1 if w <= 0.55 else (2 if w <= 0.80 else 3)) for w in difficulties], dtype = int)
    fine_ids = np.asarray([adv_fine_stage_for_difficulty(w) for w in difficulties], dtype = int)

    macro_groups = []
    for m_idx, m_name in enumerate(ADV_STAGE_NAMES):
        fine_groups = []
        for f_idx, (spec_m_idx, _, f_name, _, _) in enumerate(ADV_FINE_STAGE_SPECS):
            if spec_m_idx != m_idx:
                continue
            leaf_indices = np.where(fine_ids == f_idx)[0].tolist()
            if not leaf_indices:
                continue
            fine_groups.append(dict(
                name = f_name,
                target = target,
                kappa = kappa,
                configs = [generators[i] for i in leaf_indices]
            ))
        if fine_groups:
            macro_groups.append(dict(
                name = m_name,
                target = target,
                kappa = kappa,
                configs = fine_groups
            ))

    bank_tree = dict(
        name = 'adversarial_snatch_and_place',
        target = target,
        kappa = kappa,
        configs = macro_groups
    )
    return bank_tree, macro_ids, fine_ids

# frozen past-snapshot league sampled by success-guided sampling at the 50% win-rate frontier

class OpponentLeague:
    def __init__(
        self,
        max_snapshots: int = 24,
        window: int = 24,
        target: float = 0.50,
        kappa: float = 3.5,
        eps: float = 0.05,
        uniform_prob: float = 0.15,
        seed: int = 0
    ):
        self.max_snapshots = max_snapshots
        self.window = window
        self.target = target
        self.kappa = kappa
        self.eps = eps
        self.uniform_prob = uniform_prob
        self.rng = np.random.default_rng(seed)

        self.snapshots: list[dict] = []
        self.history: list[deque] = []
        self.steps: list[int] = []

    def __len__(self) -> int:
        return len(self.snapshots)

    def add_snapshot(self, state_dict: dict, step: int = 0, init_win_rate: float = 0.5) -> int:
        snap = {k: v.detach().cpu().clone() for k, v in state_dict.items()}
        if len(self.snapshots) >= self.max_snapshots and len(self.snapshots) >= 4:
            # keep anchor snapshot 0, drop the highest-win-rate (easiest/mastered) older snapshot
            rates, _ = self.rates_and_counts()
            drop_idx = int(torch.argmax(rates[1:-1]).item()) + 1
            self.snapshots.pop(drop_idx)
            self.history.pop(drop_idx)
            self.steps.pop(drop_idx)

        self.snapshots.append(snap)
        hist = deque([float(init_win_rate)], maxlen = self.window)
        self.history.append(hist)
        self.steps.append(int(step))
        return len(self.snapshots) - 1

    def rates_and_counts(self) -> tuple[Tensor, Tensor]:
        if not self.history:
            return torch.zeros(0), torch.zeros(0)
        counts = torch.tensor([len(h) for h in self.history], dtype = torch.float32)
        rates = torch.tensor([float(np.mean(h)) if len(h) > 0 else 0.5 for h in self.history], dtype = torch.float32)
        return rates, counts

    def sample_probs(self) -> Tensor:
        n = len(self.snapshots)
        assert n > 0, 'opponent league is empty'
        rates, counts = self.rates_and_counts()
        scores = sgs_score_fn(
            rates,
            counts,
            target = self.target,
            kappa = self.kappa,
            eps = self.eps,
            unvisited_weight = 1.0
        )
        # slight recency bias toward newer snapshots
        recency = torch.linspace(0.85, 1.15, n)
        weights = scores * recency
        probs = weights / weights.sum().clamp(min = 1e-8)
        uniform = torch.full_like(probs, 1. / n)
        return (1. - self.uniform_prob) * probs + self.uniform_prob * uniform

    def sample_opponent(self) -> tuple[int, dict]:
        probs = self.sample_probs().numpy().astype(np.float64)
        probs = probs / probs.sum()
        idx = int(self.rng.choice(len(self.snapshots), p = probs))
        return idx, self.snapshots[idx]

    def update(self, snapshot_idx: int, win_rates: float | Sequence[float] | np.ndarray):
        if not (0 <= snapshot_idx < len(self.history)):
            return
        vals = np.asarray(win_rates, dtype = np.float32).reshape(-1)
        for v in vals:
            self.history[snapshot_idx].append(float(v))

# joint hierarchical task-opening and meta-criteria sgs curriculum for two-player 3d snatch-and-place

class AdversarialPickPlaceCurriculum:
    def __init__(
        self,
        *,
        ladder_size: int = 48,
        symmetric_size: int = 16,
        target: float = 0.48,
        kappa: float = 3.5,
        window: int = 20,
        min_count: int = 4,
        max_frontier_step: int = 4,
        hierarchical: bool = True,
        seed: int = 0,
        **config_kwargs
    ):
        assert ladder_size >= 8, 'ladder_size must be at least 8 so every adversarial fine stage is populated'
        self.ladder_size = ladder_size
        self.symmetric_size = symmetric_size
        self.total_size = ladder_size + symmetric_size
        self.hierarchical = hierarchical
        self.rng = np.random.default_rng(seed)

        sym_gen = adversarial_pick_place_config(1.0, **config_kwargs)
        factory = lambda w: adversarial_pick_place_config(w, **config_kwargs)

        self.generators, self.difficulties, self.symmetric_mask = build_difficulty_bank(
            [factory],
            sym_gen,
            ladder_size = ladder_size,
            native_size = symmetric_size,
            exponent = 1.15
        )

        self.bank_tree, self.stages, self.fine_stages = build_hierarchical_adversarial_bank(
            self.generators,
            self.difficulties,
            target = target,
            kappa = kappa
        )

        self.frontier = MonotoneFrontierTracker(
            self.total_size,
            threshold = 0.28,
            min_count = min_count,
            max_step_advance = max_frontier_step,
            target = target,
            kappa = kappa,
            group_ids = self.fine_stages if hierarchical else None
        )

        self.meta_criteria = SelfPlayMetaCriteria(
            contact_distance = 0.14,
            min_contested_steps = 2,
            min_block_travel = 0.025,
            min_deflection = 0.04,
            meta_threshold = 0.40
        )

        self.meta_history = [deque(maxlen = window) for _ in range(self.total_size)]
        self.meta_sgs = None

        self.sampler = SGSSampler(
            configs = self.bank_tree if hierarchical else self.generators,
            target = target,
            kappa = kappa,
            window = window,
            uniform_prob = 0.08,
            score_fn = self._score_fn,
            group_score_fn = hierarchical_group_score_fn if hierarchical else None,
            log_hierarchy = hierarchical,
            log_every = 32,
            seed = seed
        )

    def _score_fn(self, p: Tensor, counts: Tensor) -> Tensor:
        base_weights = self.frontier(p, counts)
        if exists(self.meta_sgs) and getattr(self.meta_sgs, 'use_contested_gate', False):
            return self.meta_sgs.modulate_config_weights(base_weights)
        meta_means = torch.tensor(
            [float(np.mean(h)) if len(h) > 0 else 0.5 for h in self.meta_history],
            dtype = base_weights.dtype,
            device = base_weights.device
        )
        # boost configurations that produce contested, dynamic 3d manipulation
        return base_weights * (0.7 + 0.6 * meta_means)

    @property
    def k_star(self) -> int:
        return self.frontier.k_star

    @property
    def frontier_difficulty(self) -> float:
        return float(self.difficulties[min(self.k_star, len(self.difficulties) - 1)])

    @property
    def frontier_stage(self) -> str:
        return ADV_STAGE_NAMES[int(self.stages[min(self.k_star, len(self.stages) - 1)])]

    @property
    def frontier_fine_stage(self) -> str:
        return ADV_FINE_STAGE_NAMES[int(self.fine_stages[min(self.k_star, len(self.fine_stages) - 1)])]

    @property
    def group_rates(self) -> dict[str, float]:
        return self.sampler.group_rates

    @property
    def group_probs(self) -> dict[str, float]:
        return self.sampler.group_probs

    def sample(self, batch_size: int = 1) -> tuple[list[AdversarialPickPlaceConfig], np.ndarray]:
        configs, config_ids = self.sampler.sample(batch_size = batch_size)
        return configs, config_ids

    def update(
        self,
        config_ids,
        protagonist_wins,
        meta_measure: SelfPlayMetaMeasure | None = None
    ) -> int:
        self.sampler.update(config_ids, protagonist_wins)
        if exists(meta_measure):
            ids = np.asarray(config_ids).reshape(-1)
            scores = meta_measure.meta_score.detach().cpu().numpy().reshape(-1)
            for cid, sc in zip(ids, scores):
                if 0 <= int(cid) < self.total_size:
                    self.meta_history[int(cid)].append(float(sc))

        return self.frontier.update_frontier(self.sampler.success_rates, self.sampler.counts)

    def stats(self) -> dict:
        out = curriculum_stats(self.sampler, difficulty = self.difficulties.tolist(), target = self.frontier.target)
        meta_vals = [float(np.mean(h)) for h in self.meta_history if len(h) > 0]
        out.update(
            k_star = int(self.k_star),
            frontier_difficulty = self.frontier_difficulty,
            frontier_stage = self.frontier_stage,
            frontier_fine_stage = self.frontier_fine_stage,
            mean_meta_score = float(np.mean(meta_vals)) if meta_vals else float('nan'),
            group_rates = self.group_rates,
            group_probs = self.group_probs
        )
        return out
