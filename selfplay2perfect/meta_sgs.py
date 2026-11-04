from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Callable, NamedTuple, Sequence

import numpy as np
import torch
from torch import Tensor

from env_ssl_wrapper import sgs_score_fn
from torch_einops_utils import cast_tensor

from selfplay2perfect.adversary import SelfCertifiedSampler, wilson_bounds
from selfplay2perfect.metrics import curriculum_stats

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else (d() if callable(d) else d)

def wrap_angle(angle):
    return (angle + math.pi) % (2. * math.pi) - math.pi

# joint 2-player self-play configuration layout (14 floats):
# [p0_x, p0_y, p1_x, p1_y, bx, by, b_th, g0_x, g0_y, g0_th, g1_x, g1_y, g1_th, opp_strength]

CONFIG_DIM = 14

def project_outside_t_block(px: float, py: float, bx: float, by: float, bth: float, min_clearance: float = 20.5) -> tuple[float, float]:
    c, s = math.cos(bth), math.sin(bth)
    dx, dy = px - bx, py - by
    u = c * dx + s * dy
    v = -s * dx + c * dy
    r = min_clearance

    # valid exterior of the union of expanded RECT1 [-60-r, 60+r]x[-r, 30+r] and RECT2 [-15-r, 15+r]x[30-r, 120+r]
    outside = (
        (v <= -r) or
        (v >= 120. + r) or
        (abs(u) >= 60. + r) or
        (v >= 30. + r and abs(u) >= 15. + r)
    )
    if not outside:
        sgn = 1. if u >= 0. else -1.
        candidates = [
            (u, -r),
            (u, 120. + r),
            (sgn * (60. + r), v),
            (sgn * max(abs(u), 15. + r), max(v, 30. + r)),
        ]
        u, v = min(candidates, key = lambda uv: (uv[0] - u) ** 2 + (uv[1] - v) ** 2)

    wx = float(np.clip(bx + c * u - s * v, 28., 484.))
    wy = float(np.clip(by + s * u + c * v, 28., 484.))
    return wx, wy

def pack_selfplay_config(
    p0,
    p1,
    block,
    g0,
    g1,
    opp_strength: float = 0.55
) -> np.ndarray:
    bx, by, bth = float(block[0]), float(block[1]), float(block[2])
    p0x, p0y = project_outside_t_block(float(p0[0]), float(p0[1]), bx, by, bth)
    p1x, p1y = project_outside_t_block(float(p1[0]), float(p1[1]), bx, by, bth)

    # ensure the two pushers do not spawn overlapping each other
    if math.hypot(p1x - p0x, p1y - p0y) < 36.:
        ang = math.atan2(p1y - by, p1x - bx) + 1.2
        p1x, p1y = project_outside_t_block(bx + 85. * math.cos(ang), by + 85. * math.sin(ang), bx, by, bth)

    return np.array([
        p0x, p0y,
        p1x, p1y,
        bx, by, bth,
        float(g0[0]), float(g0[1]), float(g0[2]),
        float(g1[0]), float(g1[1]), float(g1[2]),
        float(opp_strength)
    ], dtype = np.float32)

def unpack_selfplay_config(config) -> dict:
    arr = np.asarray(config, dtype = np.float32)
    assert arr.shape[-1] == CONFIG_DIM, f'expected config of length {CONFIG_DIM}, got {arr.shape}'
    return dict(
        p0 = arr[0:2],
        p1 = arr[2:4],
        block = arr[4:7],
        g0 = arr[7:10],
        g1 = arr[10:13],
        opp_strength = float(arr[13])
    )

def selfplay_config_difficulty(config, angle_weight: float = 45., opp_weight: float = 35.) -> float:
    parts = unpack_selfplay_config(config)
    bx, by, bth = parts['block']
    g0x, g0y, g0th = parts['g0']
    p0x, p0y = parts['p0']
    p1x, p1y = parts['p1']
    opp_strength = parts['opp_strength']

    dist_goal = math.hypot(bx - g0x, by - g0y)
    ang_err = abs(wrap_angle(bth - g0th))

    # wrong-side / standoff penalty: if protagonist starts on the goal side of the block, it must orbit first

    to_goal = np.array([g0x - bx, g0y - by], dtype = np.float64)
    to_goal_norm = np.linalg.norm(to_goal) + 1e-6
    to_p0 = np.array([p0x - bx, p0y - by], dtype = np.float64)
    cos_align = float(np.dot(to_goal / to_goal_norm, to_p0 / (np.linalg.norm(to_p0) + 1e-6)))
    wrong_side_bonus = max(0., cos_align + 0.3) * 25.

    # proximity of opponent to the block's initial manipulation zone

    opp_dist = math.hypot(p1x - bx, p1y - by)
    opp_threat = opp_weight * opp_strength * max(0., 1. - opp_dist / 180.)

    return float(dist_goal + angle_weight * ang_err + wrong_side_bonus + opp_threat)

# meta criteria for self-play success
#
# in single-agent play, success is simply reaching the goal.
# in 2-player self-play, an initial configuration (p0, p1, block, g0, g1) can degenerate in three ways:
#   1. uncontested walk-in: opponent never engages, reducing to trivial 1-player play
#   2. physical stalemate / vise deadlock: both pushers jam the block collinearly until timeout
#   3. unrecoverable blowout: opponent captures immediately with zero recovery opportunity
#
# SelfPlayMetaCriteria defines what counts as a *successful self-play rollout* at two levels:
#   - task_success: protagonist completes its dwelled goal under active contest
#   - meta_score / meta_success: the episode resolved decisively (not a stalemate), was genuinely
#     contested by the second player, involved dynamic perturbation / recovery work, and finished
#     with controlled dwell.
#
# Success-Guided Sampling (SGS) then uses task_success to aim at the competence frontier (p ~ target)
# while weighting and evolving initial states & goals by meta_score to keep self-play in the
# high-information, non-stalemated, contested manipulation regime.

class SelfPlayMetaMeasure(NamedTuple):
    task_success: Tensor        # (batch,) float in {0, 1}: protagonist dwelled goal completion
    meta_success: Tensor        # (batch,) bool: rollout met all self-play meta-criteria
    meta_score: Tensor          # (batch,) float in [0, 1]: continuous pedagogical quality of the rollout
    stalemate: Tensor           # (batch,) bool: timed out in a jammed / unresolved state
    uncontested: Tensor         # (batch,) bool: opponent never meaningfully engaged the object
    worth_harvesting: Tensor    # (batch,) bool: produced a contested recovery state worth adding to bank
    contestedness: Tensor       # (batch,) float in [0, 1]: intensity of bilateral physical interaction
    recovery_score: Tensor      # (batch,) float in [0, 1]: magnitude of perturbation / disadvantage overcome

class SelfPlayMetaCriteria:
    def __init__(
        self,
        contact_distance: float = 85.,
        min_contested_steps: int = 2,
        min_block_travel: float = 18.,
        min_deflection: float = 0.12,
        meta_threshold: float = 0.45,
        harvest_threshold: float = 0.58,
        require_contested_for_task: bool = False
    ):
        self.contact_distance = contact_distance
        self.min_contested_steps = min_contested_steps
        self.min_block_travel = min_block_travel
        self.min_deflection = min_deflection
        self.meta_threshold = meta_threshold
        self.harvest_threshold = harvest_threshold
        self.require_contested_for_task = require_contested_for_task

    def evaluate(
        self,
        protagonist_success,
        opponent_success,
        timeout,
        min_opp_dist,
        opp_contact_steps,
        block_travel,
        angle_deflection,
        recovery_gain,
        terminal_dwell
    ) -> SelfPlayMetaMeasure:
        prot_win = cast_tensor(protagonist_success, dtype = torch.bool)
        opp_win = cast_tensor(opponent_success, dtype = torch.bool)
        timed_out = cast_tensor(timeout, dtype = torch.bool)

        min_dist = cast_tensor(min_opp_dist, dtype = torch.float32)
        contact_steps = cast_tensor(opp_contact_steps, dtype = torch.float32)
        travel = cast_tensor(block_travel, dtype = torch.float32)
        deflection = cast_tensor(angle_deflection, dtype = torch.float32)
        recovery = cast_tensor(recovery_gain, dtype = torch.float32)
        dwell = cast_tensor(terminal_dwell, dtype = torch.float32)

        # 1. decisive resolution vs stalemate (anti-jamming criterion)

        resolved_by_goal = prot_win | opp_win
        mobile = travel >= self.min_block_travel
        stalemate = timed_out & ~resolved_by_goal & (travel < self.min_block_travel * 1.5)

        resolution_score = torch.where(
            resolved_by_goal,
            torch.ones_like(travel),
            (travel / (self.min_block_travel * 2.5)).clamp(0., 0.5)
        )
        resolution_score = torch.where(stalemate, torch.zeros_like(resolution_score), resolution_score)

        # 2. bilateral contestedness (opponent actually engaged and perturbed the block)
        # Scale-invariant offset so both 2D pixel space (contact_distance=85) and 3D meter space (contact_distance=0.14) work identically

        close_offset = 0.35 * self.contact_distance
        proximity_score = (1. - (min_dist - close_offset) / max(self.contact_distance - close_offset, 1e-5)).clamp(0., 1.)
        contact_score = (contact_steps / max(float(self.min_contested_steps) * 2., 1.)).clamp(0., 1.)
        deflection_score = (deflection / max(self.min_deflection * 2., 1e-4)).clamp(0., 1.)

        contestedness = (0.40 * proximity_score + 0.35 * contact_score + 0.25 * deflection_score).clamp(0., 1.)
        uncontested = (min_dist > self.contact_distance) & (contact_steps < self.min_contested_steps)

        # 3. dynamic recovery / counter-torque work (overcoming perturbation or adverse pose)

        rec_scale = max(self.min_block_travel * 2.5, 1e-4)
        recovery_score = (0.55 * (recovery / rec_scale).clamp(0., 1.) + 0.45 * deflection_score).clamp(0., 1.)

        # 4. controlled finish (dwell stability at completion)

        control_score = torch.where(
            prot_win,
            (dwell / 3.).clamp(0., 1.),
            torch.where(opp_win, torch.full_like(dwell, 0.6), torch.full_like(dwell, 0.2))
        )

        # composite meta-score in [0, 1]

        meta_score = (
            0.30 * resolution_score +
            0.35 * contestedness +
            0.20 * recovery_score +
            0.15 * control_score
        ).clamp(0., 1.)

        meta_score = torch.where(stalemate, meta_score * 0.15, meta_score)

        meta_success = (
            resolved_by_goal &
            mobile &
            ~uncontested &
            ~stalemate &
            (meta_score >= self.meta_threshold)
        )

        # task success fed to the frontier SGS kernel

        if self.require_contested_for_task:
            task_success = (prot_win & ~uncontested).float()
        else:
            task_success = prot_win.float()

        worth_harvesting = (
            prot_win &
            ~stalemate &
            ~uncontested &
            mobile &
            (meta_score >= self.harvest_threshold) &
            (deflection >= self.min_deflection)
        )

        return SelfPlayMetaMeasure(
            task_success = task_success,
            meta_success = meta_success,
            meta_score = meta_score,
            stalemate = stalemate,
            uncontested = uncontested,
            worth_harvesting = worth_harvesting,
            contestedness = contestedness,
            recovery_score = recovery_score
        )

# sampler with meta-criteria histories per configuration

class MetaSelfPlaySampler(SelfCertifiedSampler):
    def __init__(self, *args, mastery_window: int = 48, **kwargs):
        super().__init__(*args, mastery_window = mastery_window, **kwargs)
        self.meta_history = [deque(maxlen = mastery_window) for _ in self.configs]
        self.stalemate_history = [deque(maxlen = mastery_window) for _ in self.configs]
        self.contested_history = [deque(maxlen = mastery_window) for _ in self.configs]

    def update_meta(self, config_ids, measure: SelfPlayMetaMeasure):
        self.update(config_ids, measure.task_success)

        ids = np.asarray(config_ids).reshape(-1)
        meta_vals = measure.meta_score.detach().cpu().numpy().reshape(-1)
        stale_vals = measure.stalemate.detach().cpu().numpy().astype(np.float32).reshape(-1)
        contest_vals = measure.contestedness.detach().cpu().numpy().reshape(-1)

        for idx_raw, m_val, s_val, c_val in zip(ids, meta_vals, stale_vals, contest_vals):
            idx = int(idx_raw)
            if 0 <= idx < len(self.configs):
                self.meta_history[idx].append(float(m_val))
                self.stalemate_history[idx].append(float(s_val))
                self.contested_history[idx].append(float(c_val))

    def add_config(self, config, init_p: float | None = None, init_meta: float | None = None):
        idx = super().add_config(config, init_p)
        self.meta_history.append(
            deque([float(init_meta)], maxlen = self.mastery_window)
            if exists(init_meta) else deque(maxlen = self.mastery_window)
        )
        self.stalemate_history.append(deque(maxlen = self.mastery_window))
        self.contested_history.append(
            deque([float(init_meta)], maxlen = self.mastery_window)
            if exists(init_meta) else deque(maxlen = self.mastery_window)
        )
        return idx

    @property
    def meta_scores(self) -> torch.Tensor:
        vals = [float(np.mean(h)) if len(h) else float('nan') for h in self.meta_history]
        return torch.tensor(vals, dtype = torch.float32)

    @property
    def stalemate_rates(self) -> torch.Tensor:
        vals = [float(np.mean(h)) if len(h) else 0. for h in self.stalemate_history]
        return torch.tensor(vals, dtype = torch.float32)

    @property
    def contested_rates(self) -> torch.Tensor:
        vals = [float(np.mean(h)) if len(h) else float('nan') for h in self.contested_history]
        return torch.tensor(vals, dtype = torch.float32)

# default mutation operators on 14D joint self-play configurations

def harden_selfplay_config(config, rng: np.random.Generator) -> np.ndarray:
    parts = unpack_selfplay_config(config)
    p0 = parts['p0'].copy()
    p1 = parts['p1'].copy()
    bx, by, bth = parts['block']
    g0x, g0y, g0th = parts['g0']
    g1x, g1y, g1th = parts['g1']
    opp_strength = parts['opp_strength']

    # 1. push block further from protagonist's goal and increase angular misalignment

    factor = float(rng.uniform(1.22, 1.42))
    bx_new = np.clip(g0x + (bx - g0x) * factor + rng.normal(0., 8.), 75., 437.)
    by_new = np.clip(g0y + (by - g0y) * factor + rng.normal(0., 8.), 75., 437.)

    dth = wrap_angle(bth - g0th)
    sign = 1. if dth >= 0. else -1.
    dth_new = np.clip(dth * 1.30 + sign * float(rng.uniform(0.08, 0.22)), -1.35, 1.35)
    bth_new = (g0th + dth_new) % (2. * math.pi)

    # 2. place protagonist at a more demanding standoff / flanking angle

    push_dir = np.array([g0x - bx_new, g0y - by_new], dtype = np.float64)
    push_dir = push_dir / (np.linalg.norm(push_dir) + 1e-6)
    ortho = np.array([-push_dir[1], push_dir[0]])
    flank = float(rng.choice([-1., 1.]) * rng.uniform(18., 42.))
    standoff = float(rng.uniform(46., 68.))
    p0_new = np.clip(np.array([bx_new, by_new]) - push_dir * standoff + ortho * flank, 35., 477.)

    # 3. bring opponent closer to the interception corridor and slightly strengthen opponent

    opp_dir = np.array([g1x - bx_new, g1y - by_new], dtype = np.float64)
    opp_dir = opp_dir / (np.linalg.norm(opp_dir) + 1e-6)
    p1_new = np.clip(np.array([bx_new, by_new]) - opp_dir * float(rng.uniform(42., 62.)) + ortho * (-0.5 * flank), 35., 477.)

    if math.hypot(p0_new[0] - p1_new[0], p0_new[1] - p1_new[1]) < 42.:
        p1_new = np.clip(p1_new + ortho * 45., 35., 477.)

    opp_strength_new = float(np.clip(opp_strength + 0.05, 0.35, 0.78))

    return pack_selfplay_config(
        p0 = p0_new,
        p1 = p1_new,
        block = (bx_new, by_new, bth_new),
        g0 = (g0x, g0y, g0th),
        g1 = (g1x, g1y, g1th),
        opp_strength = opp_strength_new
    )

def soften_selfplay_config(config, rng: np.random.Generator) -> np.ndarray:
    parts = unpack_selfplay_config(config)
    bx, by, bth = parts['block']
    g0x, g0y, g0th = parts['g0']
    g1x, g1y, g1th = parts['g1']
    opp_strength = parts['opp_strength']

    # bring block closer to protagonist goal and reduce angular offset

    factor = 0.68
    bx_new = np.clip(g0x + (bx - g0x) * factor, 75., 437.)
    by_new = np.clip(g0y + (by - g0y) * factor, 75., 437.)
    dth = wrap_angle(bth - g0th) * 0.65
    bth_new = (g0th + dth) % (2. * math.pi)

    push_dir = np.array([g0x - bx_new, g0y - by_new], dtype = np.float64)
    push_dir = push_dir / (np.linalg.norm(push_dir) + 1e-6)
    ortho = np.array([-push_dir[1], push_dir[0]])

    # place protagonist behind the block and opponent at a wider oblique standoff

    p0_new = np.clip(np.array([bx_new, by_new]) - push_dir * 42., 35., 477.)
    p1_new = np.clip(np.array([bx_new, by_new]) + ortho * 68. - push_dir * 20., 35., 477.)

    opp_strength_new = float(np.clip(opp_strength - 0.06, 0.30, 0.75))

    return pack_selfplay_config(
        p0 = p0_new,
        p1 = p1_new,
        block = (bx_new, by_new, bth_new),
        g0 = (g0x, g0y, g0th),
        g1 = (g1x, g1y, g1th),
        opp_strength = opp_strength_new
    )

def unjam_selfplay_config(config, rng: np.random.Generator) -> np.ndarray:
    # breaks collinear head-on stalemates by rotating the opponent's goal axis to an oblique
    # angle (60 - 120 deg relative to g0) and staggering the two players' attack vectors

    parts = unpack_selfplay_config(config)
    bx, by, bth = parts['block']
    g0x, g0y, g0th = parts['g0']
    opp_strength = parts['opp_strength']

    vec_g0 = np.array([g0x - bx, g0y - by], dtype = np.float64)
    dist_g0 = max(float(np.linalg.norm(vec_g0)), 45.)
    dir_g0 = vec_g0 / dist_g0

    # rotate opponent goal to an oblique cross-axis angle around the block

    oblique_angle = float(rng.choice([-1., 1.]) * rng.uniform(1.05, 2.05))  # ~60 to 117 degrees
    c, s = math.cos(oblique_angle), math.sin(oblique_angle)
    dir_g1 = np.array([c * dir_g0[0] - s * dir_g0[1], s * dir_g0[0] + c * dir_g0[1]])

    g1_xy = np.clip(np.array([bx, by]) + dir_g1 * max(dist_g0, 75.), 90., 422.)
    g1_th = float((g0th + oblique_angle) % (2. * math.pi))

    ortho_g0 = np.array([-dir_g0[1], dir_g0[0]])
    p0_new = np.clip(np.array([bx, by]) - dir_g0 * 46. + ortho_g0 * float(rng.uniform(-15., 15.)), 35., 477.)
    p1_new = np.clip(np.array([bx, by]) - dir_g1 * 56. - ortho_g0 * float(rng.uniform(-20., 20.)), 35., 477.)

    return pack_selfplay_config(
        p0 = p0_new,
        p1 = p1_new,
        block = (bx, by, bth),
        g0 = (g0x, g0y, g0th),
        g1 = (g1_xy[0], g1_xy[1], g1_th),
        opp_strength = float(np.clip(opp_strength, 0.35, 0.65))
    )

# meta-criteria self-certified adversary

class MetaCriteriaAdversary:
    def __init__(
        self,
        configs,
        criteria: SelfPlayMetaCriteria | None = None,
        difficulty_of: Callable = selfplay_config_difficulty,
        make_harder: Callable = harden_selfplay_config,
        make_easier: Callable = soften_selfplay_config,
        unjam_fn: Callable = unjam_selfplay_config,
        *,
        target: float = 0.42,
        kappa: float = 2.5,
        eps: float = 0.06,
        window: int = 12,
        unvisited_weight: float = 0.55,
        uniform_prob: float = 0.08,
        pressure: float = 0.65,
        meta_power: float = 1.25,
        jam_penalty: float = 1.5,
        mastery_window: int = 36,
        mastery_threshold: float = 0.68,
        impossible_threshold: float = 0.16,
        jam_threshold: float = 0.45,
        min_attempts: int = 10,
        min_difficulty: float = 5.,
        max_difficulty: float = 260.,
        max_configs: int = 64,
        max_harvest_per_call: int = 1,
        seed: int = 0
    ):
        self.configs = [deepcopy(c) for c in configs]
        self.criteria = default(criteria, SelfPlayMetaCriteria)
        self.difficulty_of = difficulty_of
        self.make_harder = make_harder
        self.make_easier = make_easier
        self.unjam_fn = unjam_fn
        self.rng = np.random.default_rng(seed)

        self.target = target
        self.kappa = kappa
        self.eps = eps
        self.unvisited_weight = unvisited_weight
        self.pressure = pressure
        self.meta_power = meta_power
        self.jam_penalty = jam_penalty
        self.mastery_window = mastery_window
        self.mastery_threshold = mastery_threshold
        self.impossible_threshold = impossible_threshold
        self.jam_threshold = jam_threshold
        self.min_attempts = min_attempts
        self.min_difficulty = min_difficulty
        self.max_difficulty = max_difficulty
        self.max_configs = max_configs
        self.max_harvest_per_call = max_harvest_per_call

        self.difficulty = torch.tensor([difficulty_of(c) for c in self.configs], dtype = torch.float32)
        self.hardened = torch.zeros(len(self.configs), dtype = torch.bool)
        self.softened = torch.zeros(len(self.configs), dtype = torch.bool)
        self.unjammed = torch.zeros(len(self.configs), dtype = torch.bool)

        self.total_hardened = 0
        self.total_softened = 0
        self.total_unjammed = 0
        self.total_harvested = 0

        self.sampler = MetaSelfPlaySampler(
            configs = self.configs,
            window = window,
            uniform_prob = uniform_prob,
            score_fn = self.score_fn,
            mastery_window = mastery_window,
            seed = seed
        )

    def score_fn(self, p, counts, step):
        frontier = sgs_score_fn(
            p,
            counts,
            target = self.target,
            kappa = self.kappa,
            eps = self.eps,
            unvisited_weight = self.unvisited_weight
        )

        meta = self.sampler.meta_scores.nan_to_num(0.6).clamp(0., 1.)
        jam = self.sampler.stalemate_rates.nan_to_num(0.).clamp(0., 1.)

        meta_factor = (0.2 + meta).pow(self.meta_power)
        anti_jam_factor = (1. - 0.85 * jam).clamp(min = 0.1).pow(self.jam_penalty)

        norm_diff = self.difficulty / self.difficulty.max().clamp(min = 1e-8)
        diff_factor = 1. + self.pressure * norm_diff

        return frontier * meta_factor * anti_jam_factor * diff_factor

    def recent_stats(self):
        history = self.sampler.mastery_history
        counts = torch.tensor([len(h) for h in history], dtype = torch.float32)
        successes = torch.tensor([float(sum(h)) for h in history], dtype = torch.float32)
        return successes, counts

    def certified(self):
        successes, counts = self.recent_stats()
        return (counts > 0) & (successes > 0)

    def mastery_fraction(self):
        successes, counts = self.recent_stats()
        certified = (counts > 0) & (successes > 0)
        lo, _ = wilson_bounds(successes, counts)
        mastered = certified & (lo >= self.mastery_threshold)
        denom = int(certified.sum())
        return float(mastered.sum()) / denom if denom > 0 else float('nan')

    def objective(self):
        successes, counts = self.recent_stats()
        lo, _ = wilson_bounds(successes, counts)
        jam = self.sampler.stalemate_rates
        frontier = (counts > 0) & (successes > 0) & (lo < self.mastery_threshold) & (jam < self.jam_threshold)
        if not frontier.any():
            return float('nan')
        return float(self.difficulty[frontier].max())

    def record_episodes(self, config_ids, measure: SelfPlayMetaMeasure, candidate_configs = None):
        self.sampler.update_meta(config_ids, measure)

        harvested = 0
        if exists(candidate_configs):
            worth = measure.worth_harvesting.detach().cpu().numpy().astype(bool).reshape(-1)
            meta_scores = measure.meta_score.detach().cpu().numpy().reshape(-1)

            for idx, is_worth in enumerate(worth):
                if harvested >= self.max_harvest_per_call:
                    break
                if not is_worth or idx >= len(candidate_configs):
                    continue
                cand = candidate_configs[idx]
                if not exists(cand):
                    continue
                added = self.add_config(cand, init_p = float(self.target), init_meta = float(meta_scores[idx]))
                harvested += added
                self.total_harvested += added

        return harvested

    def add_config(self, config, init_p: float | None = None, init_meta: float | None = None) -> int:
        if len(self.configs) >= self.max_configs:
            return 0

        if not exists(config):
            return 0

        d = float(self.difficulty_of(config))
        if not (self.min_difficulty <= d <= self.max_difficulty):
            return 0

        cfg_copy = deepcopy(config)
        self.configs.append(cfg_copy)
        self.sampler.add_config(cfg_copy, init_p = init_p, init_meta = init_meta)

        self.difficulty = torch.cat((self.difficulty, torch.tensor([d], dtype = torch.float32)))
        self.hardened = torch.cat((self.hardened, torch.tensor([False])))
        self.softened = torch.cat((self.softened, torch.tensor([False])))
        self.unjammed = torch.cat((self.unjammed, torch.tensor([False])))

        return 1

    def refresh(self):
        successes, counts = self.recent_stats()
        lo, hi = wilson_bounds(successes, counts)
        jam = self.sampler.stalemate_rates
        meta = self.sampler.meta_scores.nan_to_num(0.5)

        enough = counts >= self.min_attempts

        # 1. unjam configs that frequently stalemate

        to_unjam = enough & (jam >= self.jam_threshold) & ~self.unjammed

        # 2. harden mastered configs that had genuine contested play

        to_harden = enough & (lo >= self.mastery_threshold) & (meta >= 0.35) & ~self.hardened & ~to_unjam

        # 3. soften impossible configs that are not simply jammed

        to_soften = enough & (hi <= self.impossible_threshold) & ~self.softened & ~to_unjam

        hardened = softened = unjammed = 0

        for index in to_unjam.nonzero().flatten().tolist():
            self.unjammed[index] = True
            if exists(self.unjam_fn):
                child = self.unjam_fn(deepcopy(self.configs[index]), self.rng)
                added = self.add_config(child, init_meta = 0.6)
                unjammed += added
                self.total_unjammed += added

        for index in to_harden.nonzero().flatten().tolist():
            self.hardened[index] = True
            if exists(self.make_harder):
                child = self.make_harder(deepcopy(self.configs[index]), self.rng)
                added = self.add_config(child, init_meta = float(meta[index]))
                hardened += added
                self.total_hardened += added

        for index in to_soften.nonzero().flatten().tolist():
            self.softened[index] = True
            if exists(self.make_easier):
                child = self.make_easier(deepcopy(self.configs[index]), self.rng)
                added = self.add_config(child, init_meta = float(meta[index]))
                softened += added
                self.total_softened += added

        return dict(hardened = hardened, softened = softened, unjammed = unjammed)

    def stats(self):
        out = curriculum_stats(self.sampler, difficulty = self.difficulty.tolist(), target = self.target)
        successes, counts = self.recent_stats()
        meta = self.sampler.meta_scores
        jam = self.sampler.stalemate_rates
        contest = self.sampler.contested_rates

        valid_meta = meta[~torch.isnan(meta)]
        valid_contest = contest[~torch.isnan(contest)]

        out.update(
            certified = int(((counts > 0) & (successes > 0)).sum()),
            mastery_fraction = self.mastery_fraction(),
            objective = self.objective(),
            mean_meta_score = float(valid_meta.mean()) if len(valid_meta) else float('nan'),
            mean_stalemate_rate = float(jam[counts > 0].mean()) if (counts > 0).any() else 0.,
            mean_contested_rate = float(valid_contest.mean()) if len(valid_contest) else float('nan'),
            total_hardened = self.total_hardened,
            total_softened = self.total_softened,
            total_unjammed = self.total_unjammed,
            total_harvested = self.total_harvested
        )
        return out


# multi-agent competition meta-configuration sgs

# 1. decisive-resolution & contestedness-gated meta-sgs
# in sparse-binary self-play (+1 win, -1 loss, 0 timeout), a configuration at p_win = 0.50
# is only informative if rollouts resolve decisively (win0 | win1) under bilateral physical contest

class ContestedMetaSGS:
    def __init__(
        self,
        num_configs: int,
        *,
        window: int = 20,
        target: float = 0.48,
        kappa: float = 3.8,
        decisive_power: float = 1.25,
        contest_gain: float = 0.85,
        eps: float = 0.05
    ):
        self.num_configs = num_configs
        self.window = window
        self.target = target
        self.kappa = kappa
        self.decisive_power = decisive_power
        self.contest_gain = contest_gain
        self.eps = eps

        self.win_hist = [deque(maxlen = window) for _ in range(num_configs)]
        self.decisive_hist = [deque(maxlen = window) for _ in range(num_configs)]
        self.contest_hist = [deque(maxlen = window) for _ in range(num_configs)]

    def update(self, config_ids, win0, win1, contestedness):
        ids = np.asarray(config_ids).reshape(-1)
        w0 = np.asarray(win0, dtype = np.float32).reshape(-1)
        w1 = np.asarray(win1, dtype = np.float32).reshape(-1)
        c_val = np.asarray(contestedness, dtype = np.float32).reshape(-1)

        for cid, a, b, c in zip(ids, w0, w1, c_val):
            k = int(cid)
            if 0 <= k < self.num_configs:
                self.win_hist[k].append(float(a))
                self.decisive_hist[k].append(float((a > 0.5) or (b > 0.5)))
                self.contest_hist[k].append(float(np.clip(c, 0., 1.)))

    def weights(self, base_weights: Tensor | None = None) -> Tensor:
        counts = torch.tensor([len(h) for h in self.win_hist], dtype = torch.float32)
        p_win = torch.tensor([float(np.mean(h)) if len(h) > 0 else self.target for h in self.win_hist], dtype = torch.float32)
        # Unvisited prior p_dec=0.35 so early visited configs are not penalized before policy bootstrap
        p_dec = torch.tensor([float(np.mean(h)) if len(h) > 0 else 0.35 for h in self.decisive_hist], dtype = torch.float32)
        q_con = torch.tensor([float(np.mean(h)) if len(h) > 0 else 0.25 for h in self.contest_hist], dtype = torch.float32)

        sgs = sgs_score_fn(p_win, counts, target = self.target, kappa = self.kappa, eps = self.eps, unvisited_weight = 0.65)
        decisive_gate = (0.45 + 0.55 * p_dec).pow(self.decisive_power)
        # Gate contestedness boost by decisive resolution rate so timeout jams near the object are never boosted
        contest_boost = 1.0 + self.contest_gain * (p_dec * q_con)

        out = sgs * decisive_gate * contest_boost
        if exists(base_weights):
            out = base_weights.to(out.dtype) * decisive_gate.to(base_weights.device) * contest_boost.to(base_weights.device)
        return out.clamp(min = 1e-4)

    def modulate(self, base_weights: Tensor) -> Tensor:
        return self.weights(base_weights = base_weights)

    def stats(self) -> dict:
        dec = [float(np.mean(h)) for h in self.decisive_hist if len(h) > 0]
        con = [float(np.mean(h)) for h in self.contest_hist if len(h) > 0]
        return dict(
            mean_decisive_rate = float(np.mean(dec)) if dec else 0.0,
            mean_contestedness = float(np.mean(con)) if con else 0.0
        )


# 2. coupled matchup tensor meta-sgs (stage x opponent snapshot x speed handicap)
# applies sgs over the joint (stage, opponent_idx, speed_tier) tensor so opponent speed/authority
# is conditioned on the stage and opponent to keep every matchup at the p* = 0.50 learning frontier

class CoupledMatchupMetaSGS:
    DEFAULT_SPEED_TIERS = (0.28, 0.45, 0.65, 0.85)

    def __init__(
        self,
        num_stages: int = 4,
        max_opponents: int = 16,
        speed_tiers: tuple[float, ...] = DEFAULT_SPEED_TIERS,
        *,
        window: int = 16,
        target: float = 0.50,
        kappa: float = 4.0,
        uniform_prob: float = 0.10,
        seed: int = 0
    ):
        self.num_stages = num_stages
        self.max_opponents = max_opponents
        self.speed_tiers = tuple(float(s) for s in speed_tiers)
        self.num_speeds = len(self.speed_tiers)
        self.window = window
        self.target = target
        self.kappa = kappa
        self.uniform_prob = uniform_prob
        self.rng = np.random.default_rng(seed)

        self.cell_history = {
            (st, op, sp): deque(maxlen = window)
            for st in range(num_stages)
            for op in range(max_opponents)
            for sp in range(self.num_speeds)
        }

    def cell_probs_for_stage(self, stage: int, num_active_opponents: int) -> np.ndarray:
        st = int(np.clip(stage, 0, self.num_stages - 1))
        n_opp = max(1, min(int(num_active_opponents), self.max_opponents))

        rates = []
        counts = []
        frontier_gates = []
        for op in range(n_opp):
            unlocked_sp = 0
            for sp_idx in range(self.num_speeds):
                h_prev = self.cell_history[(st, op, sp_idx)]
                if len(h_prev) >= 2 and float(np.mean(h_prev)) >= self.target * 0.80:
                    unlocked_sp = min(self.num_speeds - 1, sp_idx + 1)
            for sp_idx, sp_val in enumerate(self.speed_tiers):
                h = self.cell_history[(st, op, sp_idx)]
                counts.append(float(len(h)))
                default_p = self.target if sp_idx <= unlocked_sp else 0.05
                rates.append(float(np.mean(h)) if len(h) > 0 else default_p)
                gate = 1.0 if sp_idx <= unlocked_sp else (0.15 if sp_idx == unlocked_sp + 1 else 0.0)
                frontier_gates.append(gate)

        p_t = torch.tensor(rates, dtype = torch.float32)
        c_t = torch.tensor(counts, dtype = torch.float32)
        g_t = torch.tensor(frontier_gates, dtype = torch.float32)
        sgs_empirical = sgs_score_fn(p_t, c_t, target = self.target, kappa = self.kappa, eps = 0.04, unvisited_weight = 0.75)
        blend = sgs_empirical * g_t

        probs = (blend / blend.sum().clamp(min = 1e-8)).numpy().astype(np.float64)
        u_mask = (g_t.numpy() > 0).astype(np.float64)
        u = u_mask / max(u_mask.sum(), 1.0)
        probs = (1.0 - self.uniform_prob) * probs + self.uniform_prob * u
        probs /= probs.sum()
        return probs.reshape(n_opp, self.num_speeds)

    def speed_probs_for_stage(self, stage: int, opp_idx: int = 0, num_active_opponents: int | None = None) -> Tensor:
        n_opp = max(opp_idx + 1, int(num_active_opponents or (opp_idx + 1)))
        table = self.cell_probs_for_stage(stage, n_opp)
        row = table[min(opp_idx, table.shape[0] - 1)]
        return torch.as_tensor(row / max(row.sum(), 1e-8), dtype = torch.float32)

    def sample_matchup_for_stages(self, stages: Sequence[int] | np.ndarray, num_active_opponents: int) -> tuple[int, np.ndarray, np.ndarray]:
        stages_arr = np.asarray(stages, dtype = int).reshape(-1)
        n_opp = max(1, min(int(num_active_opponents), self.max_opponents))

        # Aggregate stage distribution to pick the opponent snapshot for this batch, then pick per-env speed tier
        stage_counts = np.bincount(np.clip(stages_arr, 0, self.num_stages - 1), minlength = self.num_stages).astype(np.float64)
        stage_dist = stage_counts / max(stage_counts.sum(), 1.0)

        opp_weights = np.zeros(n_opp, dtype = np.float64)
        per_stage_tables = [self.cell_probs_for_stage(st, n_opp) for st in range(self.num_stages)]
        for st in range(self.num_stages):
            opp_weights += stage_dist[st] * per_stage_tables[st].sum(axis = 1)
        opp_weights /= max(opp_weights.sum(), 1e-8)
        chosen_opp = int(self.rng.choice(n_opp, p = opp_weights))

        speed_indices = np.zeros(len(stages_arr), dtype = np.int32)
        speed_scales = np.zeros(len(stages_arr), dtype = np.float32)
        for i, st_raw in enumerate(stages_arr):
            st = int(np.clip(st_raw, 0, self.num_stages - 1))
            sp_probs = per_stage_tables[st][chosen_opp].copy()
            sp_probs /= max(sp_probs.sum(), 1e-8)
            sp_idx = int(self.rng.choice(self.num_speeds, p = sp_probs))
            speed_indices[i] = sp_idx
            speed_scales[i] = float(self.speed_tiers[sp_idx])

        return chosen_opp, speed_indices, speed_scales

    def update(self, stages, opp_idx: int, speed_indices, wins):
        st_arr = np.asarray(stages, dtype = int).reshape(-1)
        sp_arr = np.asarray(speed_indices, dtype = int).reshape(-1)
        w_arr = np.asarray(wins, dtype = np.float32).reshape(-1)
        op = int(np.clip(opp_idx, 0, self.max_opponents - 1))
        for st, sp, w in zip(st_arr, sp_arr, w_arr):
            key = (int(np.clip(st, 0, self.num_stages - 1)), op, int(np.clip(sp, 0, self.num_speeds - 1)))
            if key in self.cell_history:
                self.cell_history[key].append(float(w))

    def mean_frontier_alignment(self, num_active_opponents: int = 1) -> float:
        errs = [abs(float(np.mean(h)) - self.target) for h in self.cell_history.values() if len(h) > 0]
        return float(1.0 - np.mean(errs)) if errs else 0.5


# 3. counter-strategy / tactical archetype meta-sgs
# parameterizes the opponent's physical opening posture across 3 tactical archetypes:
#   0: 'race_snatch'       (symmetric ready posture racing for the center object)
#   1: 'high_arc_blockade' (opponent interposes its arm across the low table corridor)
#   2: 'contested_strip'   (opponent starts close to the pick zone to strip/disrupt lift)

class TacticalArchetypeMetaSGS:
    ARCHETYPE_NAMES = ('race_snatch', 'high_arc_blockade', 'contested_strip')

    def __init__(
        self,
        *,
        window: int = 24,
        target: float = 0.42,
        kappa: float = 3.5,
        weakness_gain: float = 0.65,
        uniform_prob: float = 0.12,
        seed: int = 0
    ):
        self.num_archetypes = len(self.ARCHETYPE_NAMES)
        self.window = window
        self.target = target
        self.kappa = kappa
        self.weakness_gain = weakness_gain
        self.uniform_prob = uniform_prob
        self.rng = np.random.default_rng(seed)

        self.history = [deque(maxlen = window) for _ in range(self.num_archetypes)]

    def sample_probs(self) -> Tensor:
        counts = torch.tensor([len(h) for h in self.history], dtype = torch.float32)
        unlocked = 0
        for i, h in enumerate(self.history):
            if len(h) >= 2 and float(np.mean(h)) >= self.target * 0.75:
                unlocked = min(self.num_archetypes - 1, i + 1)
        rates = torch.tensor(
            [float(np.mean(h)) if len(h) > 0 else (self.target if i <= unlocked else 0.05) for i, h in enumerate(self.history)],
            dtype = torch.float32
        )
        gates = torch.tensor(
            [1.0 if i <= unlocked else (0.15 if i == unlocked + 1 else 0.0) for i in range(self.num_archetypes)],
            dtype = torch.float32
        )

        sgs = sgs_score_fn(rates, counts, target = self.target, kappa = self.kappa, eps = 0.05, unvisited_weight = 0.85)
        # Boost archetypes where protagonist win rate is lower (adversarial counter-strategy focus)
        weakness_factor = 1.0 + self.weakness_gain * (1.0 - rates).clamp(0.0, 1.0)
        weights = sgs * weakness_factor * gates
        probs = weights / weights.sum().clamp(min = 1e-8)
        u_mask = (gates > 0).to(probs.dtype)
        u = u_mask / u_mask.sum().clamp(min = 1.0)
        return (1.0 - self.uniform_prob) * probs + self.uniform_prob * u

    def sample(self, batch_size: int = 1) -> np.ndarray:
        probs = self.sample_probs().numpy().astype(np.float64)
        probs /= probs.sum()
        return self.rng.choice(self.num_archetypes, size = batch_size, p = probs).astype(np.int32)

    def update(self, archetype_ids, wins):
        a_arr = np.asarray(archetype_ids, dtype = int).reshape(-1)
        w_arr = np.asarray(wins, dtype = np.float32).reshape(-1)
        for a, w in zip(a_arr, w_arr):
            if 0 <= int(a) < self.num_archetypes:
                self.history[int(a)].append(float(w))

    def rates(self) -> dict[str, float]:
        return {
            name: (float(np.mean(self.history[i])) if len(self.history[i]) > 0 else float('nan'))
            for i, name in enumerate(self.ARCHETYPE_NAMES)
        }


# 4. adversarial sim2real physics-envelope meta-sgs
# schedules sim2real domain randomization regimes (friction_scale, mass_scale, obs_noise_std) via sgs
# to concentrate physical stress-testing at the exact friction/mass boundary where grasp slip occurs

@dataclass(frozen = True)
class Sim2RealRegime:
    name: str
    friction_range: tuple[float, float]
    mass_range: tuple[float, float]
    obs_noise_std: float
    difficulty: float


class Sim2RealPhysicsMetaSGS:
    DEFAULT_REGIMES = (
        Sim2RealRegime('high_grip_light',    (1.05, 1.15), (0.88, 0.96), 0.0010, 0.15),
        Sim2RealRegime('nominal_balanced',   (0.94, 1.05), (0.96, 1.05), 0.0020, 0.45),
        Sim2RealRegime('heavy_inertia',      (0.78, 0.90), (1.08, 1.18), 0.0030, 0.75),
        Sim2RealRegime('slippery_adversary', (0.64, 0.75), (1.18, 1.28), 0.0040, 1.00),
    )

    def __init__(
        self,
        regimes: Sequence[Sim2RealRegime] = DEFAULT_REGIMES,
        *,
        window: int = 20,
        target: float = 0.48,
        kappa: float = 3.8,
        uniform_prob: float = 0.12,
        seed: int = 0
    ):
        self.regimes = tuple(regimes)
        self.num_regimes = len(self.regimes)
        self.window = window
        self.target = target
        self.kappa = kappa
        self.uniform_prob = uniform_prob
        self.rng = np.random.default_rng(seed)

        self.history = [deque(maxlen = window) for _ in range(self.num_regimes)]

    def sample_probs(self) -> Tensor:
        counts = torch.tensor([len(h) for h in self.history], dtype = torch.float32)
        unlocked = 0
        for i, h in enumerate(self.history):
            if len(h) >= 2 and float(np.mean(h)) >= self.target * 0.80:
                unlocked = min(self.num_regimes - 1, i + 1)
        rates = torch.tensor(
            [float(np.mean(h)) if len(h) > 0 else (self.target if i <= unlocked else 0.05) for i, h in enumerate(self.history)],
            dtype = torch.float32
        )
        gates = torch.tensor(
            [1.0 if i <= unlocked else (0.15 if i == unlocked + 1 else 0.0) for i in range(self.num_regimes)],
            dtype = torch.float32
        )
        sgs = sgs_score_fn(rates, counts, target = self.target, kappa = self.kappa, eps = 0.05, unvisited_weight = 0.75)
        weights = sgs * gates
        probs = weights / weights.sum().clamp(min = 1e-8)
        u_mask = (gates > 0).to(probs.dtype)
        u = u_mask / u_mask.sum().clamp(min = 1.0)
        return (1.0 - self.uniform_prob) * probs + self.uniform_prob * u

    def sample_regimes(self, batch_size: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        probs = self.sample_probs().numpy().astype(np.float64)
        probs /= probs.sum()
        r_ids = self.rng.choice(self.num_regimes, size = batch_size, p = probs).astype(np.int32)
        f_scales = np.zeros(batch_size, dtype = np.float32)
        m_scales = np.zeros(batch_size, dtype = np.float32)
        noise_stds = np.zeros(batch_size, dtype = np.float32)

        for i, rid in enumerate(r_ids):
            reg = self.regimes[int(rid)]
            f_scales[i] = float(self.rng.uniform(*reg.friction_range))
            m_scales[i] = float(self.rng.uniform(*reg.mass_range))
            noise_stds[i] = float(reg.obs_noise_std)

        return r_ids, f_scales, m_scales, noise_stds

    def update(self, regime_ids, wins):
        r_arr = np.asarray(regime_ids, dtype = int).reshape(-1)
        w_arr = np.asarray(wins, dtype = np.float32).reshape(-1)
        for r, w in zip(r_arr, w_arr):
            if 0 <= int(r) < self.num_regimes:
                self.history[int(r)].append(float(w))

    def rates(self) -> dict[str, float]:
        return {
            reg.name: (float(np.mean(self.history[i])) if len(self.history[i]) > 0 else float('nan'))
            for i, reg in enumerate(self.regimes)
        }


# unified multi-agent competition meta-configuration sgs controller

class MultiAgentMetaConfigSGS:
    def __init__(
        self,
        num_configs: int = 60,
        num_stages: int = 4,
        max_opponents: int = 16,
        *,
        window: int = 20,
        use_contested_gate: bool = True,
        use_coupled_matchup: bool = True,
        use_tactical_archetypes: bool = True,
        use_sim2real_sgs: bool = True,
        seed: int = 0
    ):
        self.num_configs = num_configs
        self.num_stages = num_stages
        self.max_opponents = max_opponents
        self.use_contested_gate = use_contested_gate
        self.use_coupled_matchup = use_coupled_matchup
        self.use_tactical_archetypes = use_tactical_archetypes
        self.use_sim2real_sgs = use_sim2real_sgs

        self.contested = ContestedMetaSGS(num_configs, window = window)
        self.matchup = CoupledMatchupMetaSGS(num_stages = num_stages, max_opponents = max_opponents, window = window, seed = seed)
        self.tactical = TacticalArchetypeMetaSGS(window = window, seed = seed + 1)
        self.physics = Sim2RealPhysicsMetaSGS(window = window, seed = seed + 2)

    def modulate_config_weights(self, base_weights: Tensor) -> Tensor:
        if not self.use_contested_gate:
            return base_weights
        return self.contested.modulate(base_weights)

    def sample(
        self,
        batch_size: int = 1,
        stages: Sequence[int] | np.ndarray | None = None,
        num_active_opponents: int = 1
    ) -> dict[str, np.ndarray | int]:
        stages_arr = np.zeros(batch_size, dtype = int) if not exists(stages) else np.asarray(stages, dtype = int).reshape(-1)
        return self.sample_meta_batch(stages_arr, num_active_opponents = num_active_opponents)

    def sample_meta_batch(
        self,
        stages: Sequence[int] | np.ndarray,
        num_active_opponents: int
    ) -> dict[str, np.ndarray | int]:
        stages_arr = np.asarray(stages, dtype = int).reshape(-1)
        n = len(stages_arr)

        if self.use_coupled_matchup:
            opp_idx, speed_ids, speed_scales = self.matchup.sample_matchup_for_stages(stages_arr, num_active_opponents)
        else:
            opp_idx = max(0, int(num_active_opponents) - 1)
            speed_ids = np.ones(n, dtype = np.int32)
            speed_scales = np.full(n, 0.56, dtype = np.float32)

        if self.use_tactical_archetypes:
            archetype_ids = self.tactical.sample(n)
        else:
            archetype_ids = np.zeros(n, dtype = np.int32)

        if self.use_sim2real_sgs:
            regime_ids, f_scales, m_scales, noise_stds = self.physics.sample_regimes(n)
        else:
            regime_ids = np.ones(n, dtype = np.int32)
            f_scales = np.ones(n, dtype = np.float32)
            m_scales = np.ones(n, dtype = np.float32)
            noise_stds = np.full(n, 0.002, dtype = np.float32)

        return dict(
            opp_idx = opp_idx,
            speed_ids = speed_ids,
            speed_scales = speed_scales,
            archetype_ids = archetype_ids,
            regime_ids = regime_ids,
            friction_scales = f_scales,
            mass_scales = m_scales,
            obs_noise_stds = noise_stds
        )

    def update(
        self,
        *,
        config_ids,
        stages,
        opp_idx: int,
        speed_ids,
        archetype_ids,
        regime_ids,
        win0,
        win1,
        contestedness
    ):
        if self.use_contested_gate:
            self.contested.update(config_ids, win0, win1, contestedness)
        if self.use_coupled_matchup:
            self.matchup.update(stages, opp_idx, speed_ids, win0)
        if self.use_tactical_archetypes:
            st_arr = np.asarray(stages, dtype = int).reshape(-1)
            mask_tac = st_arr >= 2
            if np.any(mask_tac):
                self.tactical.update(np.asarray(archetype_ids).reshape(-1)[mask_tac], np.asarray(win0).reshape(-1)[mask_tac])
            else:
                self.tactical.update(archetype_ids, win0)
        if self.use_sim2real_sgs:
            if self.use_contested_gate:
                st_arr = np.asarray(stages, dtype = int).reshape(-1)
                mask_phys = st_arr >= 2
                if np.any(mask_phys):
                    self.physics.update(np.asarray(regime_ids).reshape(-1)[mask_phys], np.asarray(win0).reshape(-1)[mask_phys])
                else:
                    self.physics.update(regime_ids, win0)
            else:
                self.physics.update(regime_ids, win0)

    def stats(self) -> dict:
        out = {}
        out.update(self.contested.stats())
        out['matchup_frontier_alignment'] = self.matchup.mean_frontier_alignment()
        out['tactical_rates'] = self.tactical.rates()
        out['physics_rates'] = self.physics.rates()
        return out

