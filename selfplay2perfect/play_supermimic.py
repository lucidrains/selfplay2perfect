from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

from einops import rearrange
import mujoco
import numpy as np
import torch
from torch import Tensor, as_tensor
from torch.nn import Module, SiLU, init
from torch_einops_utils import pad_right_at_dim, safe_cat, temp_eval
from torch_einops_utils.shape import size
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from supermimic_pytorch import (
    AnticipatoryContactHead,
    Critic,
    HistoryWindow,
    SuperMimic,
    WorldModel,
    WorldModelEnsemble,
    WorldModelTrainer,
)

from play2perfect_core import TOOL_TYPES
from selfplay2perfect.envs.play2perfect_dex import (
    DIM_ACTION,
    DIM_ARM,
    DIM_CRITIC_FEAT,
    DIM_GOAL,
    DIM_HAND,
    DIM_OBS,
    DIM_PHYS,
    DIM_TOOL,
    HAND_CLOSE_ACTION,
    NUM_FINGERS,
    SL_CONTACTS,
    SL_OBJ_POS,
    TABLE_ORIGIN,
    ZONE_NAMES,
    GoalPoseRelabeler,
    Play2PerfectDexEnv,
    Play2PerfectReward,
    mat_to_quat_wxyz_np,
    play_state_to_critic_feat,
    play_state_to_obs,
    play_termination_fn,
    rot6d_to_mat_np,
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def select_device(device: str | None = None) -> torch.device:
    if exists(device):
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def _import_plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt

# goal-invariant world model wrapper

class GoalInvariantWorldModel(Module):
    # strips 9d goal slice before world-model dynamics and reattaches (goal, tool) on output

    def __init__(
        self,
        inner: WorldModel | WorldModelEnsemble,
        *,
        dim_phys: int = DIM_PHYS,
        dim_goal: int = DIM_GOAL,
        dim_tool: int = DIM_TOOL,
    ):
        super().__init__()
        self.inner = inner
        self.dim_phys = int(dim_phys)
        self.dim_goal = int(dim_goal)
        self.dim_tool = int(dim_tool)
        self.dim_state = self.dim_phys + self.dim_goal + self.dim_tool
        self.structured_input = False
        self.is_latent = False
        self.state_normalizer = None

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            inner = self._modules.get('inner')
            if exists(inner):
                if name == 'has_step_context':
                    return inner.dim_step_context > 0
                return getattr(inner, name)
            raise

    def _split(self, state: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        p, g = self.dim_phys, self.dim_phys + self.dim_goal
        return state[..., :p], state[..., p:g], state[..., g:]

    def _reattach(self, pred, goal: Tensor, tool: Tensor):
        return pred._replace(state = torch.cat((pred.state, goal, tool), dim = -1))

    def rollout(self, state: Tensor, actions: Tensor, next_states: Tensor, sim_context: Tensor | None = None, **kwargs):
        phys0, _, tool0 = self._split(state)
        return self.inner.rollout(
            phys0, actions, next_states[..., : self.dim_phys],
            sim_context = default(sim_context, tool0), **kwargs,
        )

    def forward(self, state: Tensor, action: Tensor, sim_context: Tensor | None = None, next_state: Tensor | None = None, **kwargs):
        phys, goal, tool = self._split(state)
        next_phys = next_state[..., : self.dim_phys] if exists(next_state) else None
        out = self.inner(phys, action, sim_context = default(sim_context, tool), next_state = next_phys, **kwargs)
        if hasattr(out, 'state'):
            return self._reattach(out, goal, tool)
        idx = 0 if hasattr(out[0], 'state') else 1
        return (*out[:idx], self._reattach(out[idx], goal, tool), *out[idx + 1 :])

# actor, asymmetric critic & streaming deploy policy

class Play2PerfectCritic(Critic):
    # asymmetric critic enriched with differentiable 6d relational pose features

    def __init__(self, *, dim_hiddens: tuple[int, ...] = (512, 512), state_noise_scale: float = 0.02):
        super().__init__(
            dim_state = DIM_CRITIC_FEAT,
            dim_goal = 0,
            dim_sim_context = 0,
            dim_hiddens = dim_hiddens,
            activation = SiLU(),
            normed_mlp = True,
            state_normalizer = True,
            state_noise_scale = state_noise_scale,
        )

    def latent(self, states: Tensor, goal = None, sim_context = None, **kwargs) -> Tensor:
        return super().latent(play_state_to_critic_feat(states), goal = goal, sim_context = sim_context, **kwargs)


class Play2PerfectActor(Module):
    # deployable 29-dof policy (no privileged physics)

    def __init__(
        self,
        obs_window: int = 2,
        action_window: int = 2,
        dim_hiddens: tuple[int, ...] = (512, 512, 256),
    ):
        super().__init__()
        self.dim_obs = DIM_OBS
        self.dim_action = DIM_ACTION
        self.dim_hidden = int(dim_hiddens[-1])
        self.obs_window = int(obs_window)
        self.action_window = int(action_window)
        self.obs_history = HistoryWindow(obs_window, DIM_OBS, pad_mode = 'replicate')
        self.action_history = HistoryWindow(action_window, DIM_ACTION, lag = 1, pad_mode = 'zero')
        self.dim_in = obs_window * DIM_OBS + action_window * DIM_ACTION
        self.net = NormedMLP(self.dim_in, *dim_hiddens, DIM_ACTION, activation = SiLU())
        init.orthogonal_(self.net.layers[-1][0].weight, gain = 0.01)
        init.zeros_(self.net.layers[-1][0].bias)

    def latent(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        x = torch.cat(x, dim = -1) if isinstance(x, (list, tuple)) else x
        pad = self.dim_in - size(x, '... [d]')
        x = pad_right_at_dim(x, pad, dim = -1) if pad > 0 else x
        for layer in self.net.layers[:-1]:
            x = layer(x)
        return x

    def forward(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        return self.net.final_norm(self.net.layers[-1](self.latent(x))).tanh()


class Play2PerfectDeployPolicy:
    # streaming policy with temporally correlated ar(1) exploration noise

    def __init__(
        self,
        actor: Play2PerfectActor,
        obs_normalizer,
        batch_size: int,
        device: torch.device,
        noise: float = 0.0,
    ):
        self.actor = actor
        self.obs_normalizer = obs_normalizer
        self.noise = float(noise)
        self.device = device
        self.batch_size = int(batch_size)
        self.obs_cache = None
        self.action_cache = actor.action_history.init_cache(batch_size, device = device)
        self.ar_arm = torch.zeros((batch_size, DIM_ARM), device = device)
        self.ar_hand_shared = torch.zeros((batch_size, 1), device = device)
        self.ar_hand_indiv = torch.zeros((batch_size, DIM_HAND), device = device)
        self.close_action = torch.as_tensor(HAND_CLOSE_ACTION, device = device, dtype = torch.float32)
        self.warmup_hold_mask = torch.rand(batch_size, 1, device = device) < 0.75

    def _ar_step(self, buf: Tensor, rho: float, scale: float) -> Tensor:
        return rho * buf + scale * torch.randn_like(buf)

    def _step_ar_noise(self, *, random: bool, state: Tensor | None = None) -> Tensor:
        rho = 0.88 if random else 0.82
        s = math.sqrt(max(0.0, 1.0 - rho * rho))
        self.ar_arm = self._ar_step(self.ar_arm, rho, s)
        self.ar_hand_shared = self._ar_step(self.ar_hand_shared, rho, s)
        self.ar_hand_indiv = self._ar_step(self.ar_hand_indiv, rho, s)

        if not random:
            return torch.cat((self.ar_arm, 0.55 * self.ar_hand_shared + 0.65 * self.ar_hand_indiv), dim = -1)

        hand_n = 0.72 * self.ar_hand_shared + 0.35 * self.ar_hand_indiv
        if not exists(state):
            return torch.cat((self.ar_arm * 0.75, hand_n * 0.85), dim = -1)

        in_contact = (state[:, SL_CONTACTS].sum(dim = -1, keepdim = True) >= 1.5) & self.warmup_hold_mask
        hold_hand = 0.75 * self.close_action.unsqueeze(0) + 0.25 * self.ar_hand_indiv
        return torch.cat((
            torch.where(in_contact, self.ar_arm * 0.85, self.ar_arm * 0.75),
            torch.where(in_contact, hold_hand, hand_n * 0.85),
        ), dim = -1)

    @torch.no_grad()
    def __call__(self, state: Tensor, *, random: bool = False) -> Tensor:
        obs = play_state_to_obs(state)
        obs = self.obs_normalizer.normalize(obs) if exists(self.obs_normalizer) else obs
        obs_w, self.obs_cache = self.actor.obs_history.step(obs, self.obs_cache)
        past_act = self.actor.action_history.read(self.action_cache)

        ar = self._step_ar_noise(random = random, state = state)
        if random:
            action = ar.clamp(-1.0, 1.0)
        else:
            feat = safe_cat((rearrange(obs_w, 'b w d -> b (w d)'), rearrange(past_act, 'b w d -> b (w d)')), dim = -1)
            action = (self.actor(feat) + ar * self.noise).clamp(-1.0, 1.0)

        self.action_cache = self.actor.action_history.push(action, self.action_cache)
        return action

    def reset(self, done: Tensor | None = None):
        fresh = torch.rand(self.batch_size, 1, device = self.device) < 0.75
        if not exists(done):
            self.obs_cache = None
            self.action_cache = self.actor.action_history.init_cache(self.batch_size, device = self.device)
            for buf in (self.ar_arm, self.ar_hand_shared, self.ar_hand_indiv):
                buf.zero_()
            self.warmup_hold_mask = fresh
            return

        self.obs_cache = self.actor.obs_history.reset(self.obs_cache, done)
        self.action_cache = self.actor.action_history.reset(self.action_cache, done)
        for buf in (self.ar_arm, self.ar_hand_shared, self.ar_hand_indiv):
            buf[done] = 0.0
        self.warmup_hold_mask = torch.where(done.unsqueeze(-1), fresh, self.warmup_hold_mask)

# factory

def build_play2perfect_supermimic(
    *,
    obs_window: int = 2,
    action_window: int = 2,
    actor_hiddens: tuple[int, ...] = (512, 512, 256),
    wm_hiddens: tuple[int, ...] = (512, 512, 512),
    critic_hiddens: tuple[int, ...] = (512, 512),
    num_ensemble: int = 2,
    epistemic_penalty_weight: float = 0.10,
    action_smoothness_weight: float = 0.04,
    critic_state_noise: float = 0.02,
    risk_aversion: float = 0.25,
    discount_factor: float = 0.985,
    wm_lr: float = 5e-4,
    wm_lr_end: float = 5e-5,
    wm_weight_decay: float = 1e-2,
    wm_total_steps: int | None = None,
    num_goals: int = 4096,
    goal_zones: Sequence[str] | str | None = None,
    goal_pos_scale: float = 1.0,
    goal_rot_max_deg: float = 180.0,
    goal_seed: int = 12345,
    use_contact_aux: bool = True,
    contact_num_bins: int = 4,
    contact_bin_width: int = 4,
    contact_first_contact: bool = True,
    device: str | torch.device | None = None,
) -> dict:
    dev = select_device(str(device) if exists(device) else None)

    actor = Play2PerfectActor(
        obs_window = obs_window,
        action_window = action_window,
        dim_hiddens = actor_hiddens,
    ).to(dev)

    wm_kwargs = dict(
        dim_state = DIM_PHYS,
        dim_action = DIM_ACTION,
        dim_sim_context = DIM_TOOL,
        dim_hiddens = wm_hiddens,
        activation = SiLU(),
        normed_mlp = True,
        pred_residual_state = True,
        pred_terminal = False,
        pred_reward = False,
        num_contacts = NUM_FINGERS,
        contact_loss_weight = 0.15,
        rollout_loss_decay = 0.95,
        state_noise_scale = 0.015,
        state_normalizer = True,
    )
    inner_wm = (
        WorldModelEnsemble(lambda: WorldModel(**wm_kwargs), num_members = num_ensemble)
        if num_ensemble > 1
        else WorldModel(**wm_kwargs)
    )
    world_model = GoalInvariantWorldModel(inner_wm).to(dev)
    critic = Play2PerfectCritic(dim_hiddens = critic_hiddens, state_noise_scale = critic_state_noise).to(dev)
    reward_fn = Play2PerfectReward().to(dev)

    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        critic = critic,
        use_ema_critic = True,
        critic_ema_decay = 0.99,
        state_to_obs = play_state_to_obs,
        obs_history = actor.obs_history,
        action_history = actor.action_history,
        obs_normalizer = True,
        reward_fn = reward_fn,
        termination_fn = play_termination_fn,
        action_smoothness_weight = action_smoothness_weight,
        epistemic_penalty_weight = epistemic_penalty_weight if num_ensemble > 1 else 0.0,
        discount_factor = discount_factor,
        observation_noise_scale = 0.008,
        use_median_grad_clip = True,
        risk_aversion = risk_aversion,
    ).to(dev)

    wm_trainer = WorldModelTrainer(
        world_model,
        lr = wm_lr,
        weight_decay = wm_weight_decay,
        lr_end = wm_lr_end if exists(wm_total_steps) else None,
        total_steps = wm_total_steps,
    )

    relabeler = GoalPoseRelabeler(
        device = dev,
        num_poses = num_goals,
        goal_pos_scale = goal_pos_scale,
        goal_rot_max_deg = goal_rot_max_deg,
        goal_zones = goal_zones,
        seed = goal_seed,
    )

    contact_head = (
        AnticipatoryContactHead.from_supermimic(
            supermimic,
            NUM_FINGERS,
            num_bins = contact_num_bins,
            bin_width = contact_bin_width,
            first_contact = contact_first_contact,
            num_feet = NUM_FINGERS,
        ).to(dev)
        if use_contact_aux else None
    )

    return dict(
        device = dev,
        actor = actor,
        world_model = world_model,
        critic = critic,
        reward_fn = reward_fn,
        supermimic = supermimic,
        wm_trainer = wm_trainer,
        relabeler = relabeler,
        contact_head = contact_head,
    )

# evaluation

@torch.no_grad()
def evaluate_play2perfect(
    actor: Play2PerfectActor,
    obs_normalizer,
    device: torch.device,
    *,
    reward_fn: Play2PerfectReward | None = None,
    split: str = 'test',
    families: Sequence[str] = TOOL_TYPES,
    num_episodes: int = 24,
    horizon: int = 120,
    seed: int = 3035,
    **env_kwargs,
) -> dict:
    # always evaluates zero-shot from 100% tabletop starts (balanced_eval forces in_hand_frac = 0)
    env = Play2PerfectDexEnv(
        num_envs = num_episodes,
        families = families,
        split = split,
        max_steps = horizon + 10,
        in_hand_frac = 0.0,
        balanced_eval = True,
        seed = seed,
        **env_kwargs,
    )
    env.reset_all(clean = False)
    fams = list(env.slot_family)
    init_zones = env.goal_zone.copy()
    policy = Play2PerfectDeployPolicy(actor, obs_normalizer, num_episodes, device, noise = 0.0)

    alive = np.ones(num_episodes, dtype = bool)
    lifted_ever = np.zeros(num_episodes, dtype = bool)
    grasped_ever = np.zeros(num_episodes, dtype = bool)
    max_lift_cm = np.zeros(num_episodes, dtype = np.float32)
    min_kp_err = np.full(num_episodes, 99.0, dtype = np.float32)
    min_pos_err = np.full(num_episodes, 99.0, dtype = np.float32)
    min_rot_deg = np.full(num_episodes, 180.0, dtype = np.float32)
    first_goal_hit = np.zeros(num_episodes, dtype = bool)
    eval_next_states, eval_actions, eval_alive = [], [], []

    with temp_eval(actor):
        for _ in range(horizon):
            if not alive.any():
                break
            step_alive = alive.copy()
            act = policy(as_tensor(env.states, device = device)).cpu().numpy()
            next_s, _, term, _, info = env.step(act, auto_reset = False)

            eval_next_states.append(next_s.copy())
            eval_actions.append(act.copy())
            eval_alive.append(step_alive)

            lifted_ever |= info['lifted'] & step_alive
            grasped_ever |= info['grasped'] & step_alive
            max_lift_cm = np.maximum(max_lift_cm, np.where(step_alive, next_s[:, SL_OBJ_POS.start + 2] * 100.0, 0.0))

            first_mask = step_alive & (~first_goal_hit)
            min_kp_err = np.where(first_mask, np.minimum(min_kp_err, info['kp_error']), min_kp_err)
            min_pos_err = np.where(first_mask, np.minimum(min_pos_err, info['pos_error']), min_pos_err)
            min_rot_deg = np.where(first_mask, np.minimum(min_rot_deg, info['rot_error_deg']), min_rot_deg)
            first_goal_hit |= info['goal_hit'] & step_alive
            alive &= ~term

    ev_return = 0.0
    if exists(reward_fn) and eval_next_states:
        ns_t = as_tensor(np.stack(eval_next_states, axis = 1), dtype = torch.float32, device = device)
        act_t = as_tensor(np.stack(eval_actions, axis = 1), dtype = torch.float32, device = device)
        alive_t = as_tensor(np.stack(eval_alive, axis = 1), dtype = torch.float32, device = device)
        ev_return = float((reward_fn(ns_t, actions = act_t) * alive_t).sum(dim = 1).mean().item())

    goals_total = env.goals_reached.astype(np.float32)
    per_zone = {
        zname: round(float(np.mean(first_goal_hit[init_zones == zi]) * 100.0), 1) if np.any(init_zones == zi) else 0.0
        for zi, zname in enumerate(ZONE_NAMES)
    }
    per_fam = {
        fam: round(float(np.mean([first_goal_hit[i] for i in range(num_episodes) if fams[i] == fam]) * 100.0), 1)
        for fam in families
        if fam in fams
    }
    env.close()

    return dict(
        ev_return = round(ev_return, 2),
        ev_success_pct = round(float(first_goal_hit.mean() * 100.0), 1),
        ev_goals_per_ep = round(float(goals_total.mean()), 2),
        ev_max_goals = int(goals_total.max()) if len(goals_total) else 0,
        ev_lift_pct = round(float(lifted_ever.mean() * 100.0), 1),
        ev_grasp_pct = round(float(grasped_ever.mean() * 100.0), 1),
        ev_max_lift_cm = round(float(max_lift_cm.mean()), 1),
        ev_kp_err_cm = round(float(min_kp_err.mean() * 100.0), 2),
        ev_pos_err_cm = round(float(min_pos_err.mean() * 100.0), 2),
        ev_rot_err_deg = round(float(min_rot_deg.mean()), 1),
        ev_survival_pct = round(float(alive.mean() * 100.0), 1),
        per_zone_pct = per_zone,
        per_fam_pct = per_fam,
    )

# 3d mujoco rendering

def _draw_hud(rgb: np.ndarray, title: str, detail: str, *, hit: bool, near: bool) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.fromarray(rgb)
    w = img.width
    dr = ImageDraw.Draw(img, 'RGBA')
    accent = (34, 175, 95) if hit else (56, 140, 225)
    dr.rectangle((0, 0, w, 40), fill = (12, 16, 24, 224))
    dr.rectangle((0, 0, w, 4), fill = (*accent, 255))
    dr.text((8, 6), title, fill = (242, 246, 252))
    dr.text((8, 22), detail, fill = (115, 245, 165) if near else (200, 214, 232))
    return np.asarray(img)

def _join_sep(imgs: list[np.ndarray], axis: int, px: int = 4, val: int = 22) -> np.ndarray:
    shape = list(imgs[0].shape)
    shape[axis] = px
    sep = np.full(shape, val, dtype = np.uint8)
    interleaved = [x for img in imgs for x in (sep, img)][1:]
    return np.concatenate(interleaved, axis = axis)

def _tile_grid(panel_frames: list[list[np.ndarray]], horizon: int, res: tuple[int, int]) -> list[np.ndarray]:
    w, h = res
    cols = min(3, len(panel_frames))
    rows_n = math.ceil(len(panel_frames) / cols)
    blank = np.full((h, w, 3), 18, dtype = np.uint8)
    grid = [
        _join_sep([
            _join_sep([panel_frames[r * cols + c][t] if (r * cols + c) < len(panel_frames) else blank for c in range(cols)], axis = 1)
            for r in range(rows_n)
        ], axis = 0)
        for t in range(horizon)
    ]
    return grid + [grid[-1]] * 12

@torch.no_grad()
def render_play2perfect_showcase(
    actor: Play2PerfectActor,
    obs_normalizer,
    device: torch.device,
    out_dir: Path | str,
    *,
    split: str = 'test',
    families: Sequence[str] = TOOL_TYPES,
    num_candidates: int = 24,
    num_showcase: int = 6,
    horizon: int = 120,
    kp_tolerance: float = 0.060,
    res: tuple[int, int] = (440, 330),
    fps: int = 24,
    seed: int = 3035,
    **env_kwargs,
) -> dict:
    import imageio.v2 as imageio
    from PIL import Image

    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)

    env = Play2PerfectDexEnv(
        num_envs = num_candidates,
        families = families,
        split = split,
        max_steps = horizon + 10,
        kp_tolerance = kp_tolerance,
        in_hand_frac = 0.0,
        balanced_eval = True,
        seed = seed,
        **env_kwargs,
    )
    env.reset_all(clean = False)
    policy = Play2PerfectDeployPolicy(actor, obs_normalizer, num_candidates, device, noise = 0.0)

    qpos_hist = [[] for _ in range(num_candidates)]
    goal_pos_hist = [[] for _ in range(num_candidates)]
    goal_rot_hist = [[] for _ in range(num_candidates)]
    meta_hist = [[] for _ in range(num_candidates)]
    min_kp = np.full(num_candidates, 99.0, dtype = np.float32)

    with temp_eval(actor):
        for step in range(horizon):
            for i in range(num_candidates):
                qpos_hist[i].append(env.mjds[i].qpos.copy())
                goal_pos_hist[i].append(env.goal_pos[i].copy())
                goal_rot_hist[i].append(env.goal_rot[i].copy())

            act = policy(as_tensor(env.states, device = device)).cpu().numpy()
            next_s, _, _, _, info = env.step(act, auto_reset = False)
            min_kp = np.minimum(min_kp, info['kp_error'])

            for i in range(num_candidates):
                meta_hist[i].append(dict(
                    step = step,
                    kp_cm = float(info['kp_error'][i] * 100.0),
                    pos_cm = float(info['pos_error'][i] * 100.0),
                    rot_deg = float(info['rot_error_deg'][i]),
                    lift_cm = float(next_s[i, SL_OBJ_POS.start + 2] * 100.0),
                    contacts = int(round(info['n_contacts'][i])),
                    goals = int(info['goals_reached'][i]),
                ))

    # select diverse tool families prioritizing goal hits then lowest 6d error
    order = sorted(range(num_candidates), key = lambda i: (-int(env.goals_reached[i]), float(min_kp[i])))
    chosen, used_fams = [], set()
    for i in order:
        if env.slot_family[i] not in used_fams:
            chosen.append(i)
            used_fams.add(env.slot_family[i])
        if len(chosen) == num_showcase:
            break
    for i in order:
        if len(chosen) < num_showcase and i not in chosen:
            chosen.append(i)

    w, h = res
    vopt = mujoco.MjvOption()
    vopt.geomgroup[:3] = 1
    vopt.geomgroup[3] = 0

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = 132.0, -24.0, 1.05
    cam.lookat[:] = [0.0, 0.04, 0.66]

    mjm0 = env.mjms[0]
    ghost_gids = [
        g for g in range(mjm0.ngeom)
        if (mujoco.mj_id2name(mjm0, mujoco.mjtObj.mjOBJ_GEOM, g) or '').startswith(('ghost_kp_', 'ghost_edge_'))
    ]
    near_mat = mujoco.mj_name2id(mjm0, mujoco.mjtObj.mjOBJ_MATERIAL, 'ghost_near')
    far_mat = mujoco.mj_name2id(mjm0, mujoco.mjtObj.mjOBJ_MATERIAL, 'ghost_far')
    tag_prefix = 'UNSEEN' if split == 'test' else 'TRAIN'

    panel_frames = []
    for idx in chosen:
        mjm = env.mjms[idx]
        mjd = mujoco.MjData(mjm)
        renderer = mujoco.Renderer(mjm, height = h, width = w)
        fam = env.slot_family[idx]
        tool = env.slot_tools[idx]
        mass_g = int(round(float(tool.mass) * 1000)) if exists(tool) else 35

        frames_i = []
        for q_arr, gp, gr, inf in zip(qpos_hist[idx], goal_pos_hist[idx], goal_rot_hist[idx], meta_hist[idx]):
            mjm.body_pos[env.goal_bid] = gp + TABLE_ORIGIN
            mjm.body_quat[env.goal_bid] = mat_to_quat_wxyz_np(rot6d_to_mat_np(gr))
            is_near = inf['kp_cm'] <= kp_tolerance * 100.0
            mat_id = near_mat if is_near else far_mat
            if mat_id >= 0:
                mjm.geom_matid[ghost_gids] = mat_id

            mjd.qpos[:] = q_arr
            mujoco.mj_forward(mjm, mjd)
            renderer.update_scene(mjd, camera = cam, scene_option = vopt)
            frames_i.append(_draw_hud(
                renderer.render(),
                f'{tag_prefix} {fam.upper()} ({mass_g}g) | Goals Hit: {inf["goals"]}',
                f't={inf["step"]:03d} | z:{inf["lift_cm"]:+4.1f}cm | pos:{inf["pos_cm"]:4.1f}cm | kp:{inf["kp_cm"]:4.1f}cm | rot:{inf["rot_deg"]:3.0f}d | c:{inf["contacts"]}',
                hit = inf['goals'] > 0,
                near = is_near,
            ))

        renderer.close()
        panel_frames.append(frames_i)

    grid_frames = _tile_grid(panel_frames, horizon, res)
    mp4_path = out_path / f'play2perfect_{split}_showcase.mp4'
    gif_path = out_path / f'play2perfect_{split}_showcase.gif'
    strip_path = out_path / f'play2perfect_{split}_filmstrip.png'

    imageio.mimsave(mp4_path, grid_frames, fps = fps, codec = 'libx264', quality = 8)
    gif_w = min(900, grid_frames[0].shape[1])
    gif_h = int(grid_frames[0].shape[0] * gif_w / grid_frames[0].shape[1])
    imageio.mimsave(
        gif_path,
        [np.asarray(Image.fromarray(f).resize((gif_w, gif_h), Image.Resampling.LANCZOS)) for f in grid_frames[::2]],
        fps = max(8, fps // 2),
        loop = 0,
    )

    snap_ts = np.linspace(0, horizon - 1, 5, dtype = int).tolist()
    strip_rows = [
        np.concatenate([np.asarray(Image.fromarray(pf[t]).resize((320, 240), Image.Resampling.LANCZOS)) for t in snap_ts], axis = 1)
        for pf in panel_frames
    ]
    Image.fromarray(_join_sep(strip_rows, axis = 0, val = 255)).save(strip_path)

    out = dict(
        mp4 = str(mp4_path),
        gif = str(gif_path),
        filmstrip = str(strip_path),
        chosen_tools = [env.slot_family[i] for i in chosen],
        chosen_goals_hit = [int(env.goals_reached[i]) for i in chosen],
    )
    env.close()
    return out

# plotting

def save_alternating_convergence_plot(
    history: list[dict],
    out_path: Path | str,
    *,
    method_label: str = 'HPO',
):
    if len(history) < 2:
        return
    plt = _import_plt()

    segments = []
    for h in history:
        p = h.get('phase', 'supermimic')
        if not segments or segments[-1][0] != p:
            segments.append((p, [segments[-1][1][-1], h] if segments else [h]))
        else:
            segments[-1][1].append(h)

    has_po = any(p != 'supermimic' for p, _ in segments)
    is_alt = len(segments) > 2

    def plot_metric(ax, key, *, sm_color = '#1f77b4', po_color = '#d62728', label_base = '', marker = 'o', ls = '-', baseline = False):
        seen = set()
        for seg_idx, (p, seg) in enumerate(segments):
            is_sm = p == 'supermimic'
            tag = 'sm' if is_sm else 'po'
            lbl = None
            if tag not in seen:
                seen.add(tag)
                lbl = f'{label_base} ({"SuperMimic" if is_sm else method_label})' if has_po else label_base
            xs = [h['env_steps'] / 1000.0 for h in seg if key in h]
            ys = [h[key] for h in seg if key in h]
            if not xs:
                continue
            ax.plot(xs, ys, ls = ls, marker = marker, ms = 3.5, color = sm_color if is_sm else po_color, label = lbl)
            if baseline and seg_idx > 0:
                ax.scatter([xs[0]], [ys[0]], color = '#222222', marker = '*', s = 55, zorder = 5)

    fig, axes = plt.subplots(2, 3, figsize = (15.0, 7.8), dpi = 150)

    specs = (
        (axes[0, 0], dict(title = 'Unseen Multi-Tool Return', ylabel = 'Episode Return'),
         (('ev_return', 'Unseen Return', '#1f77b4', '#d62728', 'o', '-', True),)),
        (axes[0, 1], dict(title = '6D Goal Success & Lift (Unseen)', ylabel = '%', ylim = (-5, 105)),
         (('ev_success_pct', '1st Goal Hit %', '#1f77b4', '#d62728', 'o', '-', True),
          ('ev_lift_pct', 'Lift %', '#2a9d8f', '#e76f51', 's', '--', False))),
        (axes[0, 2], dict(title = 'Multi-Goal Chaining (Goals / Ep)', ylabel = 'Mean Goals Hit'),
         (('ev_goals_per_ep', 'Goals / Ep', '#6a4c93', '#d62728', 'o', '-', True),)),
        (axes[1, 0], dict(title = '6D Keypoint & 3D Pos Error', ylabel = 'cm'),
         (('ev_kp_err_cm', '6D Keypoint Err', '#1f77b4', '#d62728', 'o', '-', True),
          ('ev_pos_err_cm', '3D Pos Err', '#2a9d8f', '#e76f51', 's', '--', False))),
        (axes[1, 1], dict(title = 'Orientation Error & Peak Lift', ylabel = 'deg / cm'),
         (('ev_rot_err_deg', 'Rot Err (deg)', '#457b9d', '#d62728', 'o', '-', True),
          ('ev_max_lift_cm', 'Peak Lift (cm)', '#2a9d8f', '#f4a261', 's', '--', False))),
    )
    for ax, ax_kw, series in specs:
        for key, lbl, sm_c, po_c, m, ls, base in series:
            plot_metric(ax, key, sm_color = sm_c, po_color = po_c, label_base = lbl, marker = m, ls = ls, baseline = base)
        ax.set(xlabel = 'Env steps (k)', **ax_kw)
    axes[1, 0].axhline(6.0, color = 'gray', ls = ':', lw = 1.0, label = '6.0cm tol')

    ax_d = axes[1, 2]
    wm_pts = [h for h in history if h.get('wm_loss', 0.0) > 0.0]
    if wm_pts:
        ax_d.plot([h['env_steps'] / 1000.0 for h in wm_pts], [h['wm_loss'] for h in wm_pts], '-o', ms = 3, color = '#1f77b4', label = 'WM loss')
    po_pts = [h for h in history if h.get('phase', 'supermimic') != 'supermimic' and 'action_std' in h]
    if po_pts:
        xs = [h['env_steps'] / 1000.0 for h in po_pts]
        ax_d.plot(xs, [h['action_std'] for h in po_pts], '-o', ms = 3, color = '#d62728', label = f'{method_label} std')
        if 'critic_ev' in po_pts[0]:
            ax_d.plot(xs, [h['critic_ev'] for h in po_pts], '--s', ms = 3, color = '#2a9d8f', label = 'Critic R²')
    ax_d.set(title = 'Training Diagnostics', xlabel = 'Env steps (k)', ylabel = 'Value')

    counts = dict(sm = 0, po = 0)
    band_labels = []
    for p, _ in segments:
        k = 'sm' if p == 'supermimic' else 'po'
        counts[k] += 1
        band_labels.append(f'{"WM" if k == "sm" else method_label} #{counts[k]}' if is_alt else ('WM' if k == 'sm' else method_label))

    for ax_idx, ax in enumerate(axes.flat):
        if ax_idx == 0 and is_alt:
            y_lo, y_hi = ax.get_ylim()
            ax.set_ylim(y_lo, y_lo + 1.14 * (y_hi - y_lo))
        for seg_idx, ((p, seg), blbl) in enumerate(zip(segments, band_labels)):
            x0, x1 = seg[0]['env_steps'] / 1000.0, seg[-1]['env_steps'] / 1000.0
            if seg_idx > 0:
                ax.axvline(x0, color = '#333333', ls = '-.', lw = 1.0, alpha = 0.7)
            if p != 'supermimic':
                ax.axvspan(x0, x1, color = '#d62728', alpha = 0.05)
            elif is_alt:
                ax.axvspan(x0, x1, color = '#1f77b4', alpha = 0.04)
            if ax_idx == 0 and is_alt and x1 > x0:
                ax.text(
                    0.5 * (x0 + x1), 0.975, blbl,
                    transform = ax.get_xaxis_transform(), ha = 'center', va = 'top',
                    fontsize = 7.5, fontweight = 'bold',
                    color = '#1f77b4' if p == 'supermimic' else '#d62728',
                    bbox = dict(boxstyle = 'round,pad=0.15', fc = 'white', ec = 'none', alpha = 0.78),
                )
        ax.legend(fontsize = 7.5, loc = 'best')
        ax.grid(alpha = 0.3)

    title = (
        f'Alternating SuperMimic (WM+BPTT) ↔ {method_label} — Play2Perfect 29-DoF Multi-Tool'
        if is_alt
        else f'Play2Perfect 29-DoF Multi-Tool — SuperMimic → {method_label}'
    )
    fig.suptitle(title, fontsize = 12, fontweight = 'bold')
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(out_path, bbox_inches = 'tight')
    plt.close(fig)


def save_method_comparison_plot(
    runs: dict[str, list[dict]],
    out_path: Path | str,
    *,
    title: str = 'Play2Perfect 29-DoF Multi-Tool: SuperMimic WM vs PPO / HPO',
):
    if not runs:
        return
    plt = _import_plt()

    palette = ('#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e', '#17becf')
    markers = ('o', '^', 's', 'D', 'v', 'P')

    def run_best(ys: list[float], *, minimize: bool = False) -> list[float]:
        out, cur = [], (float('inf') if minimize else -float('inf'))
        for y in ys:
            cur = min(cur, y) if minimize else max(cur, y)
            out.append(cur)
        return out

    fig, axes = plt.subplots(2, 3, figsize = (16.0, 8.8), dpi = 150)
    panels = (
        (axes[0, 0], 'env_steps', 1e-3, 'ev_return', False, 'Unseen Return vs Env Steps', 'Env Steps (k)', 'Return'),
        (axes[0, 1], 'elapsed_s', 1.0,  'ev_return', False, 'Unseen Return vs Wall-Clock', 'Wall-Clock (s)', 'Return'),
        (axes[0, 2], 'env_steps', 1e-3, 'ev_lift_pct', False, 'Unseen Tool Lift %', 'Env Steps (k)', 'Lift %'),
        (axes[1, 0], 'env_steps', 1e-3, 'ev_pos_err_cm', True, '3D Goal Position Error (cm)', 'Env Steps (k)', 'cm'),
        (axes[1, 1], 'env_steps', 1e-3, 'ev_kp_err_cm', True, '6D Keypoint Error (cm)', 'Env Steps (k)', 'cm'),
        (axes[1, 2], 'env_steps', 1e-3, 'ev_success_pct', False, 'Strict 6D Goal Hit %', 'Env Steps (k)', 'Hit %'),
    )

    for idx, (label, hist) in enumerate(runs.items()):
        color, marker = palette[idx % len(palette)], markers[idx % len(markers)]
        lbl_l = label.lower()
        is_po_only = ('ppo' in lbl_l or 'hpo' in lbl_l) and ('supermimic' not in lbl_l and 'sm' not in lbl_l)
        ls = '--' if is_po_only else '-'
        for ax, xk, xs_scale, yk, minimize, _, _, _ in panels:
            pts = [h for h in hist if xk in h and yk in h]
            if not pts:
                continue
            xs = [h[xk] * xs_scale for h in pts]
            ys = [h[yk] for h in pts]
            ax.plot(xs, ys, color = color, alpha = 0.25, lw = 1.1)
            ax.plot(xs, run_best(ys, minimize = minimize), color = color, ls = ls, marker = marker, ms = 3.8, lw = 2.2, label = label)

    axes[1, 0].axhline(5.0, color = 'gray', ls = ':', lw = 1.0, label = '5.0 cm pos tol')
    axes[1, 1].axhline(6.0, color = 'gray', ls = ':', lw = 1.0, label = '6.0 cm kp tol')

    for ax, _, _, _, _, p_title, xl, yl in panels:
        ax.set(title = p_title, xlabel = xl, ylabel = yl)
        ax.grid(alpha = 0.25)
        ax.legend(fontsize = 8, loc = 'best')

    fig.suptitle(title, fontsize = 13, fontweight = 'bold')
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(out_path, bbox_inches = 'tight')
    plt.close(fig)
