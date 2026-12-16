from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Callable, Literal, NamedTuple, Sequence

from einops import rearrange
from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer
import numpy as np
from tqdm import tqdm

import torch
from torch import Tensor, as_tensor, cat
from torch.distributions import Normal
import torch.nn.functional as F
from torch.nn import Module, Parameter, SiLU
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_einops_utils import frozen, temp_eval
from x_ppo import calc_gae, hpo_actor_loss, ppo_actor_loss

from supermimic_pytorch import (
    AnticipatoryContactHead,
    HistoryWindow,
    SuperMimic,
    WorldModel,
    WorldModelEnsemble,
    WorldModelTrainer,
)

from selfplay2perfect.envs.play2perfect_dex import (
    DIM_ACTION,
    DIM_PHYS,
    DIM_STATE,
    DIM_TOOL,
    NUM_FINGERS,
    play_state_to_obs,
    play_termination_fn,
)
from selfplay2perfect.play_supermimic import (
    GoalInvariantWorldModel,
    Play2PerfectCritic,
    default,
    exists,
    select_device,
)
from selfplay2perfect.vision import (
    DEFAULT_CAMERA_LOOKAT,
    DEFAULT_CAMERA_SPECS,
    DIM_SCENE,
    SCENE_NOISE_MAX,
    SCENE_NOISE_MIN,
    VISION_CHANNELS,
    VISION_IMAGE_SIZE,
    MultiViewWorkspaceRenderer,
    PerceptionMode,
    Play2PerfectVisionActor,
    Play2PerfectVisionDeployPolicy,
    VisionHistory,
    add_scene_noise,
    assemble_actor_obs,
    augment_vision,
    cosine_decay,
    evaluate_vision_policy,
    format_vision_eval,
    play_state_to_proprio,
    play_state_to_scene,
    scale_grad,
    scene_reconstruction_loss,
    vision_actor_from_config,
)

# helpers

def clone_state_dict(module: Module) -> dict:
    return {
        key: (value.detach().cpu().clone() if torch.is_tensor(value) else value)
        for key, value in module.state_dict().items()
    }

def load_state_dict(module: Module, state_dict: dict, device: torch.device):
    module.load_state_dict({
        key: (value.to(device) if torch.is_tensor(value) else value)
        for key, value in state_dict.items()
    })

def explained_variance(preds: Tensor, targets: Tensor) -> float:
    var_y = targets.var(unbiased = False).item()
    if var_y < 1e-8:
        return 0.

    return float(1. - (targets - preds).var(unbiased = False).item() / var_y)

def eval_score(metrics: dict) -> float:
    return metrics['ev_success_pct'] * 3. + metrics['ev_return']

# containers

class AsymmetricRollout(NamedTuple):
    states: Tensor
    next_states: Tensor
    proprio_w: Tensor
    past_act: Tensor
    vision_w: Tensor | None
    gt_scene_w: Tensor
    actions: Tensor
    env_actions: Tensor
    old_log_probs: Tensor
    old_values: Tensor
    rewards: Tensor
    returns: Tensor
    advantages: Tensor
    terminated: Tensor
    truncated: Tensor
    contacts: Tensor
    raw_vision: np.ndarray | None

class AsymmetricPOStats(NamedTuple):
    actor_loss: float
    critic_loss: float
    rec_loss: float
    entropy: float
    critic_ev: float
    action_std: float
    max_abs_log_ratio: float
    mean_reward: float
    obj_mm: float
    goal_mm: float

# asymmetric on-policy HPO / PPO (actor gets live 3-cam RGB + proprio; critic gets privileged 135-d state)

class AsymmetricVisionPolicyOptimizer(Module):
    def __init__(
        self,
        actor: Play2PerfectVisionActor,
        critic: Play2PerfectCritic,
        reward_fn: Module,
        *,
        method: Literal['ppo', 'hpo'] = 'hpo',
        lr: float = 8e-5,
        vis_lr: float = 8e-5,
        lr_end: float | None = None,
        total_steps: int | None = None,
        critic_lr: float = 3e-4,
        weight_decay: float = 1e-5,
        max_grad_norm: float = 0.5,
        init_action_std: float = 0.09,
        min_action_std: float = 0.03,
        max_action_std: float = 0.30,
        eps_clip: float = 0.18,
        per_action_dim: bool = True,
        entropy_weight: float = 1e-4,
        rec_weight: float = 2.5,
        vis_grad_scale: float = 0.15,
        gamma: float = 0.985,
        lam: float = 0.95,
        epochs: int = 4,
        minibatch_size: int = 256,
        on_rollout: Callable[[AsymmetricRollout], None] | None = None,
        update_ema_critic: Callable[[], None] | None = None,
        sync_ema_critic: Callable[[], None] | None = None,
    ):
        super().__init__()
        assert method in ('ppo', 'hpo'), f'unknown method {method!r}'

        self.actor = actor
        self.critic = critic
        self.reward_fn = reward_fn
        self.method = method

        self.lr = lr
        self.vis_lr = vis_lr
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.min_log_std = math.log(min_action_std)
        self.max_log_std = math.log(max_action_std)
        self.eps_clip = eps_clip
        self.per_action_dim = per_action_dim
        self.entropy_weight = entropy_weight
        self.rec_weight = rec_weight
        self.vis_grad_scale = vis_grad_scale
        self.gamma = gamma
        self.lam = lam
        self.epochs = epochs
        self.minibatch_size = minibatch_size

        self.on_rollout = on_rollout
        self.update_ema_critic = update_ema_critic
        self.sync_ema_critic = sync_ema_critic

        device = next(actor.parameters()).device
        self.action_log_std = Parameter(torch.full((DIM_ACTION,), math.log(init_action_std), device = device))
        self.actor_optimizer = self._make_actor_optimizer(lr, vis_lr)
        self.critic_optimizer = AdamW(critic.parameters(), lr = critic_lr, weight_decay = weight_decay)

        self.scheduler = None
        self._clamp_steps = None
        if exists(total_steps):
            self._init_scheduler(total_steps = total_steps, lr_end = lr_end)

        self.steps = 0
        self.proprio_cache = None
        self.scene_cache = None
        self.action_cache = None
        self.vision_history = VisionHistory(actor.vision_window, device = 'cpu')
        self.scene_history = HistoryWindow(actor.obs_window, DIM_SCENE, pad_mode = 'replicate')

    @property
    def device(self) -> torch.device:
        return self.action_log_std.device

    @property
    def action_std(self) -> Tensor:
        return self.action_log_std.clamp(self.min_log_std, self.max_log_std).exp()

    @property
    def mean_action_std(self) -> float:
        return float(self.action_std.detach().mean().item())

    def _make_actor_optimizer(self, lr: float, vis_lr: float) -> AdamW:
        groups = [dict(params = list(self.actor.policy_parameters()) + [self.action_log_std], lr = lr)]
        perception_params = self.actor.perception_parameters()
        if perception_params:
            groups.append(dict(params = perception_params, lr = vis_lr))
        return AdamW(groups, weight_decay = self.weight_decay)

    def _init_scheduler(self, *, total_steps: int, lr_end: float | None = None):
        t_max = max(1, total_steps)
        self.scheduler = CosineAnnealingLR(self.actor_optimizer, T_max = t_max, eta_min = default(lr_end, self.lr * 0.15))
        self._clamp_steps = t_max

    def reset(self, done: Tensor | None = None):
        if not exists(done):
            self.proprio_cache = None
            self.scene_cache = None
            self.action_cache = None
            self.vision_history.reset()
            return

        done = as_tensor(done, dtype = torch.bool, device = self.device)
        self.proprio_cache = self.actor.proprio_history.reset(self.proprio_cache, done)
        self.scene_cache = self.scene_history.reset(self.scene_cache, done)
        self.action_cache = self.actor.action_history.reset(self.action_cache, done)
        self.vision_history.reset(done)

    def enter_phase(
        self,
        *,
        lr: float | None = None,
        vis_lr: float | None = None,
        lr_end: float | None = None,
        total_steps: int | None = None,
        action_std: float | None = None,
        reset_actor_optimizer: bool = True,
        reset_critic_optimizer: bool = False,
    ):
        self.reset()
        self.lr = default(lr, self.lr)
        self.vis_lr = default(vis_lr, self.vis_lr)

        if reset_actor_optimizer:
            self.actor_optimizer = self._make_actor_optimizer(self.lr, self.vis_lr)
        else:
            self.actor_optimizer.param_groups[0]['lr'] = self.lr
            if len(self.actor_optimizer.param_groups) > 1:
                self.actor_optimizer.param_groups[1]['lr'] = self.vis_lr

        if reset_critic_optimizer:
            self.critic_optimizer.state.clear()

        if exists(total_steps):
            self._init_scheduler(total_steps = total_steps, lr_end = lr_end)
            self.steps = 0

        if exists(action_std):
            log_std = min(max(math.log(action_std), self.min_log_std), self.max_log_std)
            with torch.no_grad():
                self.action_log_std.fill_(log_std)

        return self

    @torch.no_grad()
    def collect(
        self,
        envs,
        renderer: MultiViewWorkspaceRenderer | None,
        steps: int,
        *,
        update_critic_normalizer: bool = False,
    ) -> AsymmetricRollout:
        assert steps >= 1
        device = self.device

        if not exists(self.action_cache):
            self.action_cache = self.actor.action_history.init_cache(envs.num_envs, device = device)

        trajectory = []
        vision_windows = []
        raw_vision = []

        with temp_eval(self.actor), temp_eval(self.critic):
            for _ in range(steps):
                cur_state = as_tensor(envs.states.copy(), dtype = torch.float32, device = device)
                proprio = play_state_to_proprio(cur_state, include_goal = self.actor.include_goal)
                proprio_w, self.proprio_cache = self.actor.proprio_history.step(proprio, self.proprio_cache)
                gt_scene_w, self.scene_cache = self.scene_history.step(play_state_to_scene(cur_state), self.scene_cache)
                past_act = self.actor.action_history.read(self.action_cache)

                actor_in = dict(proprio = proprio_w, past_act = past_act)
                if self.actor.use_vision:
                    assert exists(renderer), 'renderer required when actor.use_vision=True'
                    raw_frames = renderer.render_env(envs)
                    vis_w_cpu = self.vision_history.push(raw_frames)
                    actor_in['vision'] = vis_w_cpu.to(device)
                    vision_windows.append(vis_w_cpu.clone())
                    raw_vision.append(raw_frames)
                elif not self.actor.has_perception:
                    actor_in['scene'] = gt_scene_w

                mean = self.actor(actor_in)
                dist = Normal(mean, self.action_std.expand_as(mean))
                action = dist.sample()
                env_action = action.clamp(-1., 1.)
                value = self.critic(cur_state, update_normalizer = update_critic_normalizer)

                self.action_cache = self.actor.action_history.push(env_action, self.action_cache)
                next_s_np, next_c_np, term_np, trunc_np, _ = envs.step(env_action.cpu().numpy(), auto_reset = True)

                trajectory.append((
                    cur_state,
                    as_tensor(next_s_np, dtype = torch.float32, device = device),
                    proprio_w,
                    past_act,
                    gt_scene_w,
                    action,
                    env_action,
                    dist.log_prob(action),
                    value,
                    as_tensor(term_np, dtype = torch.bool, device = device),
                    as_tensor(trunc_np, dtype = torch.bool, device = device),
                    as_tensor(next_c_np, dtype = torch.float32, device = device),
                ))

                done_np = term_np | trunc_np
                if done_np.any():
                    self.reset(as_tensor(done_np, dtype = torch.bool, device = device))

            (
                states, next_states, proprio_w, past_act, gt_scene_w,
                actions, env_actions, old_log_probs, old_values,
                terminated, truncated, contacts,
            ) = (torch.stack(col, dim = 1) for col in zip(*trajectory))

            rewards = self.reward_fn(next_states, actions = env_actions)
            gae = calc_gae(
                rewards,
                old_values,
                next_values = self.critic(next_states),
                terminated = terminated,
                truncated = truncated,
                gamma = self.gamma,
                lam = self.lam,
                finite_time = True,
                return_advantages = True,
            )

        rollout = AsymmetricRollout(
            states = states,
            next_states = next_states,
            proprio_w = proprio_w,
            past_act = past_act,
            vision_w = torch.stack(vision_windows, dim = 1) if vision_windows else None,
            gt_scene_w = gt_scene_w,
            actions = actions,
            env_actions = env_actions,
            old_log_probs = old_log_probs,
            old_values = old_values,
            rewards = rewards,
            returns = gae.returns,
            advantages = gae.advantages,
            terminated = terminated,
            truncated = truncated,
            contacts = contacts,
            raw_vision = np.stack(raw_vision, axis = 1) if raw_vision else None,
        )

        if exists(self.on_rollout):
            self.on_rollout(rollout)

        return rollout

    def _fit_critic_only(self, flat_states: Tensor, flat_returns: Tensor) -> float:
        self.critic.train()
        num_samples = flat_returns.shape[0]
        critic_loss_val = 0.

        for _ in range(self.epochs):
            perm = torch.randperm(num_samples, device = self.device)
            for start in range(0, num_samples, self.minibatch_size):
                idx = perm[start : start + self.minibatch_size]
                critic_loss = F.mse_loss(self.critic(flat_states[idx]), flat_returns[idx].detach())

                self.critic_optimizer.zero_grad(set_to_none = True)
                critic_loss.backward()
                clip_grad_norm_(self.critic.parameters(), 1.)
                self.critic_optimizer.step()

                if exists(self.update_ema_critic):
                    self.update_ema_critic()

                critic_loss_val = float(critic_loss.item())

        return critic_loss_val

    def update(self, rollout: AsymmetricRollout, *, critic_only: bool = False) -> AsymmetricPOStats:
        device = self.device
        mean_reward = float(rollout.rewards.mean().item())
        critic_ev = explained_variance(rollout.old_values, rollout.returns)

        flat_states = rearrange(rollout.states, 'b t ... -> (b t) ...')
        flat_returns = rearrange(rollout.returns, 'b t -> (b t)')

        if critic_only:
            c_loss = self._fit_critic_only(flat_states, flat_returns)
            return AsymmetricPOStats(0., c_loss, 0., 0., critic_ev, self.mean_action_std, 0., mean_reward, 0., 0.)

        flat_proprio = rearrange(rollout.proprio_w, 'b t ... -> (b t) ...')
        flat_past_act = rearrange(rollout.past_act, 'b t ... -> (b t) ...')
        flat_gt_scene = rearrange(rollout.gt_scene_w, 'b t ... -> (b t) ...')
        flat_vision = rearrange(rollout.vision_w, 'b t ... -> (b t) ...') if exists(rollout.vision_w) else None
        flat_actions = rearrange(rollout.actions, 'b t ... -> (b t) ...')
        flat_old_lp = rearrange(rollout.old_log_probs, 'b t ... -> (b t) ...')
        flat_adv = rearrange(rollout.advantages, 'b t -> (b t)')
        num_samples = flat_returns.shape[0]

        actor_loss_fn = hpo_actor_loss if self.method == 'hpo' else ppo_actor_loss
        loss_kwargs = dict(eps_clip = self.eps_clip, normalize_advantages = True, per_action_dim = self.per_action_dim)
        if self.method == 'hpo':
            loss_kwargs['target_scale'] = 1.25

        self.actor.train()
        self.critic.train()

        actor_val = 0.
        critic_val = 0.
        rec_val = 0.
        entropy_val = 0.
        max_log_ratio = 0.
        obj_mm = 0.
        goal_mm = 0.

        for _ in range(self.epochs):
            perm = torch.randperm(num_samples, device = device)

            for start in range(0, num_samples, self.minibatch_size):
                idx = perm[start : start + self.minibatch_size]

                mb_in = dict(proprio = flat_proprio[idx], past_act = flat_past_act[idx])
                if self.actor.use_vision:
                    mb_in['vision'] = flat_vision[idx.cpu()].to(device)
                elif not self.actor.has_perception:
                    mb_in['scene'] = flat_gt_scene[idx]

                if self.actor.has_perception:
                    mean, pred_scene, contact_logits = self.actor(
                        mb_in,
                        scene_grad_scale = self.vis_grad_scale,
                        return_scene = True,
                        return_contact_logits = True,
                    )
                else:
                    mean = self.actor(mb_in)
                    pred_scene = None
                    contact_logits = None

                dist = Normal(mean, self.action_std.expand_as(mean))
                log_probs = dist.log_prob(flat_actions[idx])
                entropy = dist.entropy().sum(dim = -1).mean()

                actor_loss = actor_loss_fn(log_probs, flat_old_lp[idx].detach(), flat_adv[idx].detach(), **loss_kwargs)
                if actor_loss.ndim > 0:
                    actor_loss = actor_loss.mean()

                total_actor = actor_loss - self.entropy_weight * entropy
                if self.actor.has_perception and self.rec_weight > 0.:
                    rec_loss, rec_stats = scene_reconstruction_loss(
                        pred_scene,
                        flat_gt_scene[idx],
                        include_goal = self.actor.include_goal,
                        contact_logits = contact_logits,
                    )
                    total_actor = total_actor + self.rec_weight * rec_loss
                    rec_val = rec_stats['loss']
                    obj_mm = rec_stats['obj_mm']
                    goal_mm = rec_stats['goal_mm']

                critic_loss = F.mse_loss(self.critic(flat_states[idx]), flat_returns[idx].detach())

                self.actor_optimizer.zero_grad(set_to_none = True)
                self.critic_optimizer.zero_grad(set_to_none = True)
                (total_actor + 0.5 * critic_loss).backward()

                # clip policy and perception groups independently so L_rec cannot crush policy gradients

                clip_grad_norm_(self.actor_optimizer.param_groups[0]['params'], self.max_grad_norm)
                for group in self.actor_optimizer.param_groups[1:]:
                    clip_grad_norm_(group['params'], 1.)
                clip_grad_norm_(self.critic.parameters(), 1.)

                self.actor_optimizer.step()
                self.critic_optimizer.step()

                if exists(self.update_ema_critic):
                    self.update_ema_critic()

                with torch.no_grad():
                    diff = log_probs - flat_old_lp[idx]
                    ratio_diff = diff if self.per_action_dim else diff.sum(dim = -1)
                    max_log_ratio = max(max_log_ratio, float(ratio_diff.abs().max().item()))

                actor_val = float(actor_loss.item())
                critic_val = float(critic_loss.item())
                entropy_val = float(entropy.item())

        self.steps += 1
        if exists(self.scheduler) and (not exists(self._clamp_steps) or self.steps <= self._clamp_steps):
            self.scheduler.step()

        return AsymmetricPOStats(
            actor_loss = actor_val,
            critic_loss = critic_val,
            rec_loss = rec_val,
            entropy = entropy_val,
            critic_ev = critic_ev,
            action_std = self.mean_action_std,
            max_abs_log_ratio = max_log_ratio,
            mean_reward = mean_reward,
            obj_mm = obj_mm,
            goal_mm = goal_mm,
        )

    def warmup_critic(
        self,
        envs,
        renderer: MultiViewWorkspaceRenderer | None,
        steps: int,
        *,
        num_rollouts: int = 4,
        min_rollouts: int = 1,
        target_ev: float | None = 0.75,
    ) -> list[tuple[float, float]]:
        need_norm = exists(self.critic.state_normalizer) and self.critic.state_normalizer.count.item() == 0
        history = []

        for idx in range(1, num_rollouts + 1):
            rollout = self.collect(envs, renderer, steps, update_critic_normalizer = need_norm)
            stats = self.update(rollout, critic_only = True)
            history.append((stats.critic_ev, stats.critic_loss))

            if exists(target_ev) and idx >= min_rollouts and stats.critic_ev >= target_ev:
                break

        if exists(self.sync_ema_critic):
            self.sync_ema_critic()

        return history

    def step(self, envs, renderer: MultiViewWorkspaceRenderer | None, steps: int) -> AsymmetricPOStats:
        return self.update(self.collect(envs, renderer, steps))

# plotting

def save_asymmetric_plot(
    history: list[dict],
    out_path: Path | str,
    *,
    title: str = 'Play2Perfect 29-DoF — Single-Stage Asymmetric Actor-Critic (3-Cam VisionSimba)',
    blind_history: list[dict] | None = None,
    ablation_bars: list[tuple[str, dict, str]] | None = None,
):
    if len(history) < 2 and not exists(ablation_bars):
        return

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize = (12.4, 7.8), dpi = 150)
    steps_k = [entry['env_steps'] / 1000. for entry in history]
    blind_k = [entry['env_steps'] / 1000. for entry in blind_history] if exists(blind_history) else []

    top_specs = (
        (axes[0, 0], 'ev_success_pct', 'gt_diag_success_pct', '#17becf', dict(title = 'Held-Out Success %', ylabel = 'Success %', ylim = (-5, 108))),
        (axes[0, 1], 'ev_return', 'gt_diag_return', '#1f77b4', dict(title = 'Held-Out Episode Return', ylabel = 'Return')),
    )
    for ax, key, gt_key, color, ax_kw in top_specs:
        ax.plot(steps_k, [h[key] for h in history], '-o', ms = 3.5, lw = 2., color = color, label = '3-Cam VisionSimba')
        if history and gt_key in history[-1]:
            ax.plot(steps_k, [h.get(gt_key, float('nan')) for h in history], '--', lw = 1.4, color = '#9467bd', alpha = 0.8, label = 'GT-Scene Diag')
        if blind_k:
            ax.plot(blind_k, [h[key] for h in blind_history], '--s', ms = 3., lw = 1.6, color = '#7f7f7f', label = 'Blind Proprio')
        ax.set(xlabel = 'Env Steps (k)', **ax_kw)

    ax = axes[1, 0]
    if history and 'ev_obj_loc_mm' in history[-1]:
        ax.plot(steps_k, [h.get('ev_obj_loc_mm', float('nan')) for h in history], '-o', ms = 3.2, lw = 2., color = '#2ca02c', label = '3D Object (mm)')
        if 'ev_goal_loc_mm' in history[-1]:
            ax.plot(steps_k, [h.get('ev_goal_loc_mm', float('nan')) for h in history], '--^', ms = 3.2, lw = 1.8, color = '#1f77b4', label = '3D Target Pad (mm)')
        ax.set(title = '3D Localization Error (From Pixels Only)', xlabel = 'Env Steps (k)', ylabel = 'Error (mm)')
    else:
        ax.plot(steps_k, [h['ev_xy_err_cm'] for h in history], '-o', ms = 3.2, lw = 2., color = '#ff7f0e', label = 'Min XY Err (cm)')
        ax.set(title = 'Min Target Pad XY Error', xlabel = 'Env Steps (k)', ylabel = 'cm')

    ax = axes[1, 1]
    if exists(ablation_bars):
        positions = np.arange(len(ablation_bars))
        values = [metrics['ev_success_pct'] for _, metrics, _ in ablation_bars]
        colors = [color for _, _, color in ablation_bars]
        bars = ax.bar(positions, values, width = 0.58, color = colors, edgecolor = '#222222')

        for bar, (_, metrics, _) in zip(bars, ablation_bars):
            ax.text(
                bar.get_x() + 0.5 * bar.get_width(),
                min(104., bar.get_height() + 2.5),
                f'{bar.get_height():.0f}%\n(ret {metrics["ev_return"]:.0f})',
                ha = 'center',
                va = 'bottom',
                fontsize = 8.,
                fontweight = 'bold',
            )

        ax.set_xticks(positions)
        ax.set_xticklabels([label for label, _, _ in ablation_bars], fontsize = 8.2)
        ax.set(title = 'Causal Vision Ablation', ylabel = 'Success %', ylim = (0, 118))
    else:
        ax.plot(steps_k, [h['ev_lift_pct'] for h in history], '-o', ms = 3.2, lw = 2., color = '#2a9d8f', label = 'Lift %')
        if history and 'p_gt' in history[-1]:
            ax.plot(steps_k, [h.get('p_gt', 0.) * 100. for h in history], ':', lw = 1.8, color = '#e76f51', label = 'Sensing p_gt %')
        ax.set(title = 'Lift % & Sensing Curriculum', xlabel = 'Env Steps (k)', ylabel = '%', ylim = (-5, 105))

    for ax in axes.flat:
        ax.grid(alpha = 0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize = 8.)

    fig.suptitle(title, fontsize = 12.5, fontweight = 'bold')
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(out_path, bbox_inches = 'tight')
    plt.close(fig)

# single-stage asymmetric training config & trainer

@dataclass
class AsymmetricConfig:
    perception: PerceptionMode = 'vision'
    seed: int = 42
    horizon: int = 100
    obs_window: int = 2
    action_window: int = 2
    vision_window: int = 2
    include_goal: bool = False
    vision_image_size: int = VISION_IMAGE_SIZE
    vision_dim: int = 48
    vision_depth: int = 2
    vision_dim_proj: int = 24
    vision_dim_out: int = 128
    vision_downsample_factor: int = 8
    scene_hiddens: tuple[int, ...] = (256, 256)
    actor_hiddens: tuple[int, ...] = (512, 512, 256)
    wm_hiddens: tuple[int, ...] = (512, 512, 512)
    critic_hiddens: tuple[int, ...] = (512, 512)
    num_ensemble: int = 2
    camera_specs: Sequence[tuple[str, float, float, float]] = DEFAULT_CAMERA_SPECS
    camera_lookat: np.ndarray = field(default_factory = lambda: DEFAULT_CAMERA_LOOKAT.copy())
    num_cycles: int = 1
    sm_iterations: int = 50
    sm_continue_iterations: int = 10
    po_method: Literal['ppo', 'hpo'] = 'hpo'
    po_iterations: int = 24
    po_rollout_steps: int = 100
    po_epochs: int = 4
    po_lr: float = 8e-5
    po_vis_lr: float = 8e-5
    po_init_std: float = 0.09
    po_rec_weight: float = 2.5
    po_vis_grad_scale: float = 0.15
    po_critic_warmup: int = 4
    po_critic_target_ev: float = 0.75
    warmup_steps: int = 160
    warmup_wm_updates: int = 240
    warmup_vis_updates: int = 120
    collect_steps: int = 36
    wm_updates: int = 20
    vis_updates: int = 8
    policy_updates: int = 8
    critic_updates: int = 6
    wm_horizon: int = 16
    imag_horizon: int = 16
    batch_size: int = 128
    wm_batch_size: int = 256
    minibatch_size: int = 256
    buffer_capacity: int = 48_000
    in_hand_frac: float = 0.35
    goal_relabel_prob: float = 0.50
    actor_lr: float = 5e-4
    vis_lr: float = 5e-4
    rec_joint_weight: float = 2.0
    bptt_vis_grad_scale: float = 0.25
    gt_start: float = 0.75
    gt_anneal_frac: float = 0.25
    use_contact_aux: bool = True
    contact_aux_weight: float = 0.25
    contact_num_bins: int = 4
    contact_bin_width: int = 4
    contact_first_contact: bool = True
    contact_aux_lr: float = 3e-4
    eval_every: int = 5
    po_eval_every: int = 4
    clean_eval_reset: bool = True
    save_video: bool = True
    resume_from: str | None = None
    device: str | torch.device | None = None

class AsymmetricVisionTrainer:
    def __init__(
        self,
        *,
        train_env_factory: Callable,
        eval_env_factory: Callable,
        reward_fn: Module,
        out_dir: str | Path,
        relabeler = None,
        config: AsymmetricConfig | None = None,
        **cfg_kwargs,
    ):
        cfg = config if exists(config) else AsymmetricConfig(**cfg_kwargs)
        self.cfg = cfg
        self.device = select_device(str(cfg.device) if exists(cfg.device) else None)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.eval_env_factory = eval_env_factory
        self.relabeler = relabeler
        self.out_path = Path(out_dir)
        self.out_path.mkdir(parents = True, exist_ok = True)

        # deployable unprivileged actor

        self.actor_cfg = dict(
            perception = cfg.perception,
            obs_window = cfg.obs_window,
            action_window = cfg.action_window,
            vision_window = cfg.vision_window,
            image_size = cfg.vision_image_size,
            num_views = len(cfg.camera_specs),
            include_goal = cfg.include_goal,
            vision_dim = cfg.vision_dim,
            vision_depth = cfg.vision_depth,
            vision_dim_proj = cfg.vision_dim_proj,
            vision_dim_out = cfg.vision_dim_out,
            vision_downsample_factor = cfg.vision_downsample_factor,
            scene_hiddens = list(cfg.scene_hiddens),
            dim_hiddens = list(cfg.actor_hiddens),
        )
        self.actor = vision_actor_from_config(self.actor_cfg).to(self.device)
        self.asymmetric = self.actor.has_perception
        self.use_vision = self.actor.use_vision

        self.tag = f'asymmetric_{cfg.perception}'
        self.label = dict(
            vision = 'Asymmetric VisionSimba (3-Cam)',
            blind = 'Asymmetric Blind (Proprio)',
            state = 'State Actor + Asymmetric Critic',
        )[cfg.perception]
        self.accent = (23, 190, 207) if self.use_vision else ((130, 130, 130) if cfg.perception == 'blind' else (148, 103, 189))

        # environments & renderer

        self.train_envs = train_env_factory()
        self.num_envs = self.train_envs.num_envs
        self.renderer = (
            MultiViewWorkspaceRenderer(
                self.train_envs.proto['mjm'],
                image_size = cfg.vision_image_size,
                camera_specs = cfg.camera_specs,
                lookat = cfg.camera_lookat,
            )
            if self.use_vision else None
        )

        # privileged world model & critic

        wm_kwargs = dict(
            dim_state = DIM_PHYS,
            dim_action = DIM_ACTION,
            dim_sim_context = DIM_TOOL,
            dim_hiddens = cfg.wm_hiddens,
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
            WorldModelEnsemble(lambda: WorldModel(**wm_kwargs), num_members = cfg.num_ensemble)
            if cfg.num_ensemble > 1 else WorldModel(**wm_kwargs)
        )
        self.world_model = GoalInvariantWorldModel(inner_wm).to(self.device)
        self.critic = Play2PerfectCritic(dim_hiddens = cfg.critic_hiddens, state_noise_scale = 0.02).to(self.device)
        self.reward_fn = reward_fn.to(self.device)

        self._imag_ctx = dict(step = 0, scene0 = None, bias = None, step_sigma = None)
        self.supermimic = SuperMimic(
            actor = self.actor,
            world_model = self.world_model,
            critic = self.critic,
            use_ema_critic = True,
            critic_ema_decay = 0.99,
            state_to_obs = self.state_to_obs,
            obs_history = self.actor.obs_history,
            action_history = self.actor.action_history,
            obs_normalizer = None,
            reward_fn = self.reward_fn,
            termination_fn = play_termination_fn,
            action_smoothness_weight = 0.03,
            epistemic_penalty_weight = 0.10 if cfg.num_ensemble > 1 else 0.,
            discount_factor = 0.985,
            observation_noise_scale = 0.003 if self.asymmetric else 0.008,
            use_median_grad_clip = True,
            risk_aversion = 0.20,
        ).to(self.device)

        self.ema_actor = EMA(self.actor, beta = 0.96, include_online_model = False, update_after_step = 0, update_every = 1).to(self.device)
        self.critic_opt = AdamW(self.critic.parameters(), lr = 3e-4, weight_decay = 1e-5)

        self.contact_head = (
            AnticipatoryContactHead.from_supermimic(
                self.supermimic,
                NUM_FINGERS,
                num_bins = cfg.contact_num_bins,
                bin_width = cfg.contact_bin_width,
                first_contact = cfg.contact_first_contact,
                num_feet = NUM_FINGERS,
            ).to(self.device)
            if cfg.use_contact_aux else None
        )
        self.contact_opt = AdamW(self.contact_head.parameters(), lr = cfg.contact_aux_lr, weight_decay = 0.) if exists(self.contact_head) else None
        self.contact_stats = None

        extra_cycles = max(0, cfg.num_cycles - 1)
        wm_total = cfg.warmup_wm_updates + max(1, cfg.sm_iterations) * cfg.wm_updates + extra_cycles * cfg.sm_continue_iterations * max(1, cfg.wm_updates // 2)
        self.wm_trainer = WorldModelTrainer(self.world_model, lr = 5e-4, weight_decay = 1e-2, lr_end = 1e-4, total_steps = max(1, wm_total))

        self.perc_params = self.actor.perception_parameters()
        self.vis_total = cfg.warmup_vis_updates + (max(1, cfg.sm_iterations) + extra_cycles * cfg.sm_continue_iterations) * (cfg.vis_updates + cfg.policy_updates)
        self.vis_opt = AdamW(self.perc_params, lr = cfg.vis_lr, weight_decay = 1e-4) if self.asymmetric else None
        self.vis_sched = CosineAnnealingLR(self.vis_opt, T_max = max(1, self.vis_total), eta_min = cfg.vis_lr * 0.1) if self.asymmetric else None

        self.noise_min = as_tensor(SCENE_NOISE_MIN, device = self.device)
        self.noise_max = as_tensor(SCENE_NOISE_MAX, device = self.device)
        self.ema_scene_rms = self.noise_min.clone() * 2.

        # replay buffer & state

        fields = dict(
            state = ('float', DIM_STATE),
            action = ('float', DIM_ACTION),
            next_state = ('float', DIM_STATE),
            contacts = ('float', NUM_FINGERS),
            terminal = 'float',
            truncated = 'float',
        )
        if self.use_vision:
            fields['vision'] = ('uint8', (len(cfg.camera_specs), VISION_CHANNELS, cfg.vision_image_size, cfg.vision_image_size))

        self.buffer = StreamReplayBuffer(num_streams = self.num_envs, capacity = cfg.buffer_capacity, fields = fields)
        self.recent_mix = [(0.55, dict(max_age = max(24_000, self.num_envs * 900))), (0.45, dict())]
        self.wm_fit_kwargs = dict(
            batch_size = cfg.wm_batch_size,
            horizon = cfg.wm_horizon,
            fields = ('state', 'action', 'next_state', 'contacts'),
            sample_kwargs = dict(mixture = self.recent_mix),
        )

        self.deploy = Play2PerfectVisionDeployPolicy(self.actor, self.num_envs, self.device, noise = 0.20)
        self.seed_horizon = max(cfg.obs_window, cfg.action_window + 1, cfg.vision_window if self.use_vision else 1)
        self.critic_horizon = min(20, cfg.wm_horizon) if cfg.horizon <= 24 else 20

        self.best_ckpt = self.out_path / f'{self.tag}_best.pt'
        self.last_ckpt = self.out_path / f'{self.tag}_last.pt'
        self.policy_opt: AsymmetricVisionPolicyOptimizer | None = None

        self.history: list[dict] = []
        self.total_steps = 0
        self.best_score = -float('inf')
        self.wm_loss = 0.
        self.rec_info = dict(loss = 0., obj_mm = 0., goal_mm = 0.)
        self.start_time = time.perf_counter()

    # asymmetric WM-BPTT bridge

    @property
    def scene_sigma(self) -> Tensor:
        return torch.clamp(self.ema_scene_rms * 0.95, min = self.noise_min, max = self.noise_max)

    def state_to_obs(self, state: Tensor, sim_context: Tensor | None = None) -> Tensor:
        step = self._imag_ctx['step']
        self._imag_ctx['step'] = step + 1

        if self.asymmetric and state.ndim == 2:
            proprio = play_state_to_proprio(state, include_goal = self.cfg.include_goal)

            if step == 0 and exists(self._imag_ctx['scene0']):
                return assemble_actor_obs(proprio, self._imag_ctx['scene0'], include_goal = self.cfg.include_goal)

            if exists(self._imag_ctx['bias']):
                noisy_scene = add_scene_noise(
                    play_state_to_scene(state),
                    self._imag_ctx['bias'],
                    self._imag_ctx['step_sigma'],
                    include_goal = self.cfg.include_goal,
                )
                return assemble_actor_obs(proprio, noisy_scene, include_goal = self.cfg.include_goal)

        return play_state_to_obs(state)

    # checkpoints, logging & evaluation

    def save_checkpoint(self, eval_actor: Module, path: Path, extra: dict = dict()):
        cfg = self.cfg
        torch.save(dict(
            mode = self.tag,
            perception = cfg.perception,
            seed = cfg.seed,
            actor_cfg = self.actor_cfg,
            camera_specs = [list(spec) for spec in cfg.camera_specs],
            camera_lookat = cfg.camera_lookat.tolist(),
            actor = eval_actor.state_dict(),
            critic = self.critic.state_dict(),
            world_model = self.world_model.state_dict(),
            env_steps = self.total_steps,
            history = self.history,
            **extra,
        ), path)

    def write_summary(self, best_final: dict | None = None) -> dict:
        cfg = self.cfg
        payload = dict(
            mode = self.tag,
            perception = cfg.perception,
            seed = cfg.seed,
            actor_cfg = self.actor_cfg,
            env_steps = self.total_steps,
            total_s = round(time.perf_counter() - self.start_time, 2),
            history = self.history,
            best_ckpt = str(self.best_ckpt),
        )
        if exists(best_final):
            payload['best_final'] = best_final

        (self.out_path / f'metrics_{self.tag}.json').write_text(json.dumps(payload, indent = 2))
        save_asymmetric_plot(
            self.history,
            self.out_path / f'convergence_{self.tag}.png',
            title = f'Play2Perfect 29-DoF — {self.label} (Single-Stage Asymmetric Critic, s{cfg.seed})',
        )
        return payload

    def evaluate(
        self,
        phase: str,
        cycle: int,
        eval_actor: Module,
        *,
        p_gt: float = 0.,
        extra: dict = dict(),
    ) -> dict:
        cfg = self.cfg
        metrics = evaluate_vision_policy(
            self.eval_env_factory,
            eval_actor,
            self.device,
            reward_fn = self.reward_fn,
            renderer = self.renderer,
            horizon = cfg.horizon,
            clean_reset = cfg.clean_eval_reset,
            camera_specs = cfg.camera_specs,
            camera_lookat = cfg.camera_lookat,
        )
        gt_metrics = (
            evaluate_vision_policy(
                self.eval_env_factory,
                eval_actor,
                self.device,
                reward_fn = self.reward_fn,
                horizon = cfg.horizon,
                clean_reset = cfg.clean_eval_reset,
                use_gt_diag = True,
            )
            if self.asymmetric else None
        )

        elapsed = time.perf_counter() - self.start_time
        entry = dict(
            phase = phase,
            cycle = cycle,
            env_steps = self.total_steps,
            elapsed_s = round(elapsed, 2),
            p_gt = round(p_gt, 3),
            wm_loss = round(self.wm_loss, 5),
            **metrics,
            **extra,
        )
        if self.asymmetric:
            entry.update(
                rec_loss = round(self.rec_info['loss'], 5),
                train_obj_mm = round(self.rec_info['obj_mm'], 2),
            )
        if exists(gt_metrics):
            entry.update(
                gt_diag_return = gt_metrics['ev_return'],
                gt_diag_success_pct = gt_metrics['ev_success_pct'],
            )
        if exists(self.contact_stats):
            entry.update(
                contact_loss = round(self.contact_stats.loss, 5),
                contact_acc = round(self.contact_stats.foot_acc, 4),
            )
        self.history.append(entry)

        gt_str = f' | [GTdiag ret {gt_metrics["ev_return"]:5.1f} succ {gt_metrics["ev_success_pct"]:4.1f}%]' if exists(gt_metrics) else ''
        pgt_str = f' pgt={p_gt:.2f}' if self.asymmetric else ''
        tqdm.write(f'[{self.tag} {phase:10s} c{cycle}{pgt_str}] steps {self.total_steps:6d} | {format_vision_eval(metrics)}{gt_str} | {elapsed:5.1f}s')

        if eval_score(metrics) > self.best_score:
            self.best_score = eval_score(metrics)
            self.save_checkpoint(eval_actor, self.best_ckpt, extra = dict(best = metrics))

        self.save_checkpoint(eval_actor, self.last_ckpt)
        self.write_summary()
        return metrics

    # data collection & perception updates

    def collect(self, num_steps: int, *, random: bool = False, noise: float = 0.18, p_gt: float = 0.):
        prev_pgt = self.deploy.p_gt
        self.deploy.noise = noise
        self.deploy.p_gt = p_gt
        self.deploy.scene_sigma = self.scene_sigma

        if abs(p_gt - prev_pgt) > 1e-6:
            self.deploy.resample_modes()

        with temp_eval(self.actor), torch.no_grad():
            for _ in range(num_steps):
                cur_states = self.train_envs.states.copy()
                cur_tensor = as_tensor(cur_states, dtype = torch.float32, device = self.device)
                proprio = play_state_to_proprio(cur_tensor, include_goal = self.cfg.include_goal)
                scene_gt = play_state_to_scene(cur_tensor) if (random or not self.asymmetric or p_gt > 0.) else None
                vision_u8 = self.renderer.render_env(self.train_envs) if self.use_vision else None

                actions_np = self.deploy(proprio, vision_u8, scene_gt = scene_gt, random = random).cpu().numpy()
                next_states, next_contacts, term, trunc, _ = self.train_envs.step(actions_np, auto_reset = True)
                done = term | trunc

                extra = dict(vision = vision_u8) if self.use_vision else dict()
                self.buffer.store_steps(
                    state = cur_states,
                    action = actions_np,
                    next_state = next_states,
                    contacts = next_contacts,
                    terminal = term.astype(np.float32),
                    truncated = trunc.astype(np.float32),
                    end_episodes = done,
                    **extra,
                )
                self.total_steps += self.num_envs

                if done.any():
                    self.deploy.reset(as_tensor(done, dtype = torch.bool, device = self.device))

    def store_rollout(self, rollout: AsymmetricRollout):
        states = rollout.states.detach().cpu().numpy()
        actions = rollout.env_actions.detach().cpu().numpy()
        next_states = rollout.next_states.detach().cpu().numpy()
        contacts = rollout.contacts.detach().cpu().numpy()
        terminated = rollout.terminated.detach().cpu().numpy()
        truncated = rollout.truncated.detach().cpu().numpy()
        done = terminated | truncated

        for t in range(states.shape[1]):
            extra = dict(vision = rollout.raw_vision[:, t]) if exists(rollout.raw_vision) else dict()
            self.buffer.store_steps(
                state = states[:, t],
                action = actions[:, t],
                next_state = next_states[:, t],
                contacts = contacts[:, t],
                terminal = terminated[:, t].astype(np.float32),
                truncated = truncated[:, t].astype(np.float32),
                end_episodes = done[:, t],
                **extra,
            )

        self.total_steps += states.shape[0] * states.shape[1]

    def update_perception(self, num_updates: int):
        cfg = self.cfg
        if not self.asymmetric or num_updates <= 0:
            return

        self.actor.train()
        fields = ('state', 'vision') if self.use_vision else ('state',)

        for _ in range(num_updates):
            try:
                batch = self.buffer.sample(
                    cfg.batch_size,
                    horizon = self.seed_horizon,
                    to_named_tuple = fields,
                    mixture = self.recent_mix,
                    device = self.device,
                )
            except ValueError:
                break

            proprio_w = play_state_to_proprio(batch.state[:, -cfg.obs_window:], include_goal = cfg.include_goal)
            gt_scene_w = play_state_to_scene(batch.state[:, -cfg.obs_window:])
            vision_w = augment_vision(batch.vision[:, -cfg.vision_window:]) if self.use_vision else None

            pred_scene, logits = self.actor.predict_scene(vision_w, proprio_w, return_contact_logits = True)
            loss_rec, info = scene_reconstruction_loss(pred_scene, gt_scene_w, include_goal = cfg.include_goal, contact_logits = logits)

            self.ema_scene_rms = 0.95 * self.ema_scene_rms + 0.05 * info['rms_vec']
            self.rec_info = dict(loss = info['loss'], obj_mm = info['obj_mm'], goal_mm = info['goal_mm'])

            self.vis_opt.zero_grad(set_to_none = True)
            loss_rec.backward()
            clip_grad_norm_(self.perc_params, 1.)
            self.vis_opt.step()

            if self.vis_sched.last_epoch < self.vis_total:
                self.vis_sched.step()

            self.ema_actor.update()

    # phase A: asymmetric SuperMimic WM-BPTT + privileged critic + perception L_rec

    def _imagination_seed(self, seed_batch, p_gt: float, sigma: Tensor):
        cfg = self.cfg
        if not self.asymmetric:
            states = (
                self.relabeler.relabel(seed_batch.state, cfg.goal_relabel_prob)
                if (exists(self.relabeler) and cfg.goal_relabel_prob > 0.) else seed_batch.state
            )
            self._imag_ctx.update(step = 0, scene0 = None, bias = None, step_sigma = None)
            return states[:, -1], play_state_to_obs(states[:, -cfg.obs_window : -1]), None

        raw_states = seed_batch.state
        proprio_w = play_state_to_proprio(raw_states[:, -cfg.obs_window:], include_goal = cfg.include_goal)
        vision_w = augment_vision(seed_batch.vision[:, -cfg.vision_window:]) if self.use_vision else None

        scene_hat, logits = self.actor.predict_scene(vision_w, proprio_w, return_contact_logits = True)
        loss_rec, info = scene_reconstruction_loss(
            scene_hat,
            play_state_to_scene(raw_states[:, -cfg.obs_window:]),
            include_goal = cfg.include_goal,
            contact_logits = logits,
        )
        self.ema_scene_rms = 0.96 * self.ema_scene_rms + 0.04 * info['rms_vec']
        self.rec_info = dict(loss = info['loss'], obj_mm = info['obj_mm'], goal_mm = info['goal_mm'])

        scene_bptt = scale_grad(scene_hat, cfg.bptt_vis_grad_scale)
        bias = torch.randn((raw_states.shape[0], DIM_SCENE), device = self.device) * (0.70 * sigma)
        use_gt_mask = (torch.rand((raw_states.shape[0], 1, 1), device = self.device) < p_gt) if p_gt > 0. else None

        seed_states = raw_states
        if exists(self.relabeler) and cfg.goal_relabel_prob > 0.:
            if cfg.include_goal:
                seed_states = self.relabeler.relabel(raw_states, cfg.goal_relabel_prob)
            elif exists(use_gt_mask) and use_gt_mask.any():
                relabeled = self.relabeler.relabel(raw_states, cfg.goal_relabel_prob)
                seed_states = torch.where(use_gt_mask, relabeled, raw_states)

        if exists(use_gt_mask):
            noisy_gt = add_scene_noise(play_state_to_scene(seed_states[:, -cfg.obs_window:]), bias, 0.35 * sigma, include_goal = cfg.include_goal)
            scene_seq = torch.where(use_gt_mask, noisy_gt, scene_bptt)
        else:
            scene_seq = scene_bptt

        past_proprio = play_state_to_proprio(seed_states[:, -cfg.obs_window : -1], include_goal = cfg.include_goal)
        past_obs = assemble_actor_obs(past_proprio, scene_seq[:, :-1], include_goal = cfg.include_goal)
        self._imag_ctx.update(step = 0, scene0 = scene_seq[:, -1], bias = bias, step_sigma = 0.45 * sigma)
        return seed_states[:, -1], past_obs, loss_rec

    def _step_wm_critic(self, rollout, is_first: bool):
        cfg = self.cfg
        for idx in range(cfg.critic_updates):
            if is_first and idx % 2 == 0:
                critic_loss = self.supermimic.critic_loss(
                    rollout.states,
                    rollout.rewards,
                    pred_terminal = rollout.terminals,
                    lam = 0.95,
                )
            else:
                batch = self.buffer.sample(
                    cfg.wm_batch_size,
                    horizon = self.critic_horizon,
                    max_age = 20_000,
                    fallback_on_empty = True,
                    to_named_tuple = ('state', 'action', 'next_state', 'terminal', 'truncated'),
                    device = self.device,
                )
                with torch.no_grad():
                    real_rewards = self.reward_fn(batch.next_state, actions = batch.action)
                critic_loss = self.supermimic.critic_loss(
                    cat((batch.state, batch.next_state[:, -1:]), dim = 1),
                    real_rewards,
                    pred_terminal = batch.terminal,
                    truncated = batch.truncated,
                    lam = 0.95,
                )

            self.critic_opt.zero_grad(set_to_none = True)
            critic_loss.backward()
            clip_grad_norm_(self.critic.parameters(), 1.)
            self.critic_opt.step()
            self.supermimic.update_ema()

    def _step_wm_policy(
        self,
        pol_opt: AdamW,
        pol_sched: CosineAnnealingLR,
        pol_params: list[Parameter],
        seed_fields: tuple[str, ...],
        *,
        p_gt: float,
        sigma: Tensor,
        risk: float,
        is_first: bool,
        step_sched: bool,
    ):
        cfg = self.cfg
        seed_batch = self.buffer.sample(
            cfg.batch_size,
            horizon = self.seed_horizon,
            mixture = self.recent_mix,
            to_named_tuple = seed_fields,
            device = self.device,
        )
        past_act = seed_batch.action[:, -(cfg.action_window + 1) : -1]
        s0, past_obs, loss_rec = self._imagination_seed(seed_batch, p_gt, sigma)

        rollout = self.supermimic(
            s0,
            past_obs = past_obs,
            past_actions = past_act,
            num_rollout_timesteps = cfg.imag_horizon,
            update_normalizer = False,
        )
        self._imag_ctx.update(scene0 = None, bias = None, step_sigma = None)

        with torch.no_grad(), frozen(self.supermimic.target_critic, eval = True):
            baseline = self.supermimic.target_critic(s0)

        actor_loss = self.supermimic.actor_loss(
            rollout.rewards,
            pred_terminal = rollout.terminals,
            final_state = rollout.states[:, -1],
            actions = rollout.actions,
            past_actions = past_act,
            uncertainties = rollout.uncertainties,
            baseline_value = baseline,
            risk_aversion = risk,
        )
        if exists(loss_rec):
            actor_loss = actor_loss + cfg.rec_joint_weight * loss_rec

        pol_opt.zero_grad(set_to_none = True)
        if exists(self.vis_opt):
            self.vis_opt.zero_grad(set_to_none = True)

        actor_loss.backward()
        clip_grad_norm_(pol_params, 2.)
        clip_grad_value_(pol_params, 0.2)
        pol_opt.step()

        if step_sched:
            pol_sched.step()

        if exists(self.vis_opt):
            clip_grad_norm_(self.perc_params, 1.)
            self.vis_opt.step()
            if self.vis_sched.last_epoch < self.vis_total:
                self.vis_sched.step()

        self.ema_actor.update()
        self._step_wm_critic(rollout, is_first)
        self._step_contact_aux(pol_opt, pol_params)

    def _step_contact_aux(self, pol_opt: AdamW, pol_params: list[Parameter]):
        cfg = self.cfg
        if not exists(self.contact_head):
            return

        t0 = max(cfg.obs_window - 1, cfg.action_window)
        seq_len = t0 + self.contact_head.horizon

        try:
            cb = self.buffer.sample(
                cfg.batch_size,
                horizon = seq_len,
                mixture = self.recent_mix,
                to_named_tuple = ('state', 'action', 'contacts'),
                device = self.device,
            )
        except ValueError:
            return

        self._imag_ctx.update(step = 0, scene0 = None, bias = None, step_sigma = None)
        a_loss, c_loss, stats = self.contact_head.actor_critic_losses(
            self.supermimic, cb.state, cb.action, cb.contacts, t0 = t0
        )
        self.contact_stats = stats

        pol_opt.zero_grad(set_to_none = True)
        self.critic_opt.zero_grad(set_to_none = True)
        self.contact_opt.zero_grad(set_to_none = True)

        (cfg.contact_aux_weight * (a_loss + c_loss)).backward()
        clip_grad_norm_(pol_params, 2.)
        clip_grad_norm_(self.critic.parameters(), 1.)
        clip_grad_norm_(self.contact_head.parameters(), 1.)

        pol_opt.step()
        self.critic_opt.step()
        self.contact_opt.step()
        self.ema_actor.update()
        self.supermimic.update_ema()

    def run_world_model_phase(self, cycle: int) -> float | None:
        cfg = self.cfg
        is_first = cycle == 1
        sm_iters = cfg.sm_iterations if is_first else cfg.sm_continue_iterations
        if sm_iters <= 0:
            return None

        if not is_first:
            self.supermimic.sync_ema_critic()
            self.ema_actor.ema_model.load_state_dict(self.actor.state_dict())
            self.train_envs.reset_all()
            self.deploy.reset()
            self.collect(max(cfg.wm_horizon, cfg.collect_steps), noise = 0.07)
            self.wm_loss = self.wm_trainer.fit(self.buffer, max(8, cfg.wm_updates), **self.wm_fit_kwargs)
            self.update_perception(max(4, cfg.vis_updates))

        cur_lr = cfg.actor_lr if is_first else 8e-5 * (0.85 ** max(0, cycle - 2))
        lr_warmup = 0 if is_first else min(8, sm_iters * cfg.policy_updates)
        pol_params = self.actor.policy_parameters()
        pol_opt = AdamW(pol_params, lr = cur_lr, betas = (0.9, 0.95), weight_decay = 1e-5)
        pol_sched = CosineAnnealingLR(pol_opt, T_max = max(1, sm_iters * cfg.policy_updates - lr_warmup), eta_min = cur_lr * 0.15)

        anneal_iters = (
            max(1, int(round(sm_iters * cfg.gt_anneal_frac)))
            if (self.asymmetric and is_first and not exists(cfg.resume_from) and cfg.gt_anneal_frac > 0.) else 0
        )

        best_score = -float('inf')
        best_sd = None
        sm_step = 0
        last_ev = self.evaluate('supermimic', cycle, self.ema_actor.ema_model, p_gt = cfg.gt_start if anneal_iters > 0 else 0.) if is_first else None

        seed_fields = ('state', 'action', 'vision') if self.use_vision else ('state', 'action')
        pbar = tqdm(range(1, sm_iters + 1), desc = f'{self.tag} SM c{cycle}', dynamic_ncols = True)

        for it in pbar:
            frac = (it - 1) / max(1, sm_iters - 1)
            if is_first:
                self.train_envs.in_hand_frac = cfg.in_hand_frac * (1. - 0.85 * frac)

            p_gt = max(0., cfg.gt_start * (1. - (it - 1) / float(anneal_iters))) if anneal_iters > 0 else 0.
            noise = 0.07 if not is_first else 0.22 + (0.06 - 0.22) * frac

            self.collect(cfg.collect_steps, noise = noise, p_gt = p_gt)
            self.wm_loss = self.wm_trainer.fit(self.buffer, cfg.wm_updates if is_first else max(8, cfg.wm_updates // 2), **self.wm_fit_kwargs)
            self.update_perception(cfg.vis_updates)

            self.actor.train()
            self.critic.train()
            cur_risk = 0. if not is_first else cosine_decay(0.20, 0., frac)
            sigma = self.scene_sigma

            for _ in range(cfg.policy_updates):
                sm_step += 1
                if lr_warmup > 0 and sm_step <= lr_warmup:
                    for group in pol_opt.param_groups:
                        group['lr'] = cur_lr * (sm_step / lr_warmup)

                self._step_wm_policy(
                    pol_opt,
                    pol_sched,
                    pol_params,
                    seed_fields,
                    p_gt = p_gt,
                    sigma = sigma,
                    risk = cur_risk,
                    is_first = is_first,
                    step_sched = sm_step > lr_warmup,
                )

            if it % cfg.eval_every == 0 or it == sm_iters:
                last_ev = self.evaluate('supermimic', cycle, self.ema_actor.ema_model, p_gt = p_gt)
                if eval_score(last_ev) > best_score:
                    best_score = eval_score(last_ev)
                    best_sd = clone_state_dict(self.ema_actor.ema_model)

            if exists(last_ev):
                pbar.set_postfix(
                    steps = f'{self.total_steps / 1000:.1f}k',
                    ret = f'{last_ev["ev_return"]:.1f}',
                    succ = f'{last_ev["ev_success_pct"]:.0f}%',
                    pgt = f'{p_gt:.2f}',
                )

        pbar.close()

        if exists(best_sd):
            load_state_dict(self.actor, best_sd, self.device)
        else:
            self.actor.load_state_dict(self.ema_actor.ema_model.state_dict())

        self.ema_actor.ema_model.load_state_dict(self.actor.state_dict())
        self.supermimic.sync_ema_critic()
        return best_score if exists(best_sd) else None

    # phase B: end-to-end live-vision asymmetric HPO / PPO

    def run_policy_opt_phase(self, cycle: int, prev_score: float | None):
        cfg = self.cfg
        if cfg.po_iterations <= 0:
            return

        if not exists(self.policy_opt):
            self.policy_opt = AsymmetricVisionPolicyOptimizer(
                actor = self.actor,
                critic = self.critic,
                reward_fn = self.reward_fn,
                method = cfg.po_method,
                lr = cfg.po_lr,
                vis_lr = cfg.po_vis_lr,
                lr_end = cfg.po_lr * 0.15,
                total_steps = max(1, cfg.po_iterations),
                init_action_std = cfg.po_init_std,
                rec_weight = cfg.po_rec_weight if self.asymmetric else 0.,
                vis_grad_scale = cfg.po_vis_grad_scale,
                epochs = cfg.po_epochs,
                minibatch_size = cfg.minibatch_size,
                on_rollout = self.store_rollout,
                update_ema_critic = self.supermimic.update_ema,
                sync_ema_critic = self.supermimic.sync_ema_critic,
            ).to(self.device)

        self.train_envs.in_hand_frac = 0. if cycle == cfg.num_cycles else self.train_envs.in_hand_frac * 0.5
        phase_lr = cfg.po_lr * (0.85 ** (cycle - 1))
        self.policy_opt.enter_phase(
            lr = phase_lr,
            vis_lr = cfg.po_vis_lr * (0.85 ** (cycle - 1)),
            lr_end = phase_lr * 0.15,
            total_steps = cfg.po_iterations,
            action_std = cfg.po_init_std,
        )

        self.train_envs.reset_all()
        self.policy_opt.warmup_critic(
            self.train_envs,
            self.renderer,
            cfg.po_rollout_steps,
            num_rollouts = cfg.po_critic_warmup,
            min_rollouts = 1,
            target_ev = cfg.po_critic_target_ev,
        )

        best_score = prev_score if exists(prev_score) else -float('inf')
        best_sd = clone_state_dict(self.actor)
        last_ev = None

        pbar = tqdm(range(1, cfg.po_iterations + 1), desc = f'{self.tag} {cfg.po_method.upper()} c{cycle}', dynamic_ncols = True)

        for po_it in pbar:
            stats = self.policy_opt.step(self.train_envs, self.renderer, cfg.po_rollout_steps)

            if self.asymmetric:
                self.rec_info = dict(loss = stats.rec_loss, obj_mm = stats.obj_mm, goal_mm = stats.goal_mm)

            if cycle < cfg.num_cycles and cfg.sm_continue_iterations > 0:
                self.wm_loss = self.wm_trainer.fit(self.buffer, max(4, cfg.wm_updates // 4), **self.wm_fit_kwargs)

            if po_it % cfg.po_eval_every == 0 or po_it == cfg.po_iterations:
                last_ev = self.evaluate(
                    cfg.po_method,
                    cycle,
                    self.actor,
                    p_gt = 0.,
                    extra = dict(action_std = round(stats.action_std, 4), critic_ev = round(stats.critic_ev, 4)),
                )
                if eval_score(last_ev) > best_score:
                    best_score = eval_score(last_ev)
                    best_sd = clone_state_dict(self.actor)

            if exists(last_ev):
                pbar.set_postfix(
                    steps = f'{self.total_steps / 1000:.1f}k',
                    ret = f'{last_ev["ev_return"]:.1f}',
                    succ = f'{last_ev["ev_success_pct"]:.0f}%',
                    R2 = f'{stats.critic_ev:.2f}',
                )

        pbar.close()

        load_state_dict(self.actor, best_sd, self.device)
        self.supermimic.sync_ema_critic()
        self.ema_actor.ema_model.load_state_dict(self.actor.state_dict())

    # warmup, resume & main loop

    def _warmup_or_resume(self) -> float | None:
        cfg = self.cfg

        if exists(cfg.resume_from):
            ckpt = torch.load(cfg.resume_from, map_location = self.device, weights_only = False)
            self.actor.load_state_dict(ckpt['actor'])
            self.ema_actor.ema_model.load_state_dict(ckpt['actor'])
            if 'critic' in ckpt:
                self.critic.load_state_dict(ckpt['critic'])
                self.supermimic.sync_ema_critic()
            if 'world_model' in ckpt:
                self.world_model.load_state_dict(ckpt['world_model'])
            if 'history' in ckpt:
                self.history = list(ckpt['history'])
                self.total_steps = int(self.history[-1]['env_steps']) if self.history else 0
            return eval_score(self.evaluate('resume', 0, self.actor))

        self.train_envs.in_hand_frac = cfg.in_hand_frac
        self.train_envs.reset_all()
        self.deploy.reset()
        self.collect(cfg.warmup_steps, random = True, noise = 0.22)

        sample = self.buffer.sample(min(4096, self.total_steps), fields = ('state',), device = self.device)['state']
        self.actor.init_normalizers(sample)
        self.ema_actor.ema_model.load_state_dict(self.actor.state_dict())

        if cfg.sm_iterations > 0:
            self.wm_loss = self.wm_trainer.fit(self.buffer, cfg.warmup_wm_updates, **self.wm_fit_kwargs)
        if self.asymmetric and cfg.warmup_vis_updates > 0:
            self.update_perception(cfg.warmup_vis_updates)

        return None

    def train(self) -> dict:
        cfg = self.cfg
        num_views = len(cfg.camera_specs) if self.use_vision else 0
        num_params = sum(p.numel() for p in self.actor.parameters())
        tqdm.write(
            f'[{self.tag} s{cfg.seed}] Single-stage Asymmetric Actor-Critic | '
            f'views={num_views} ({cfg.vision_image_size}x{cfg.vision_image_size}) | '
            f'proprio={self.actor.dim_proprio}d | params={num_params:,} | dev={self.device}'
        )

        resume_score = self._warmup_or_resume()

        try:
            for cycle in range(1, cfg.num_cycles + 1):
                self.train_envs.in_hand_frac = (
                    cfg.in_hand_frac * (0.5 ** (cycle - 1))
                    if (cycle < cfg.num_cycles or cfg.po_iterations > 0) else 0.
                )
                sm_score = self.run_world_model_phase(cycle)
                self.run_policy_opt_phase(cycle, sm_score if exists(sm_score) else resume_score)
        finally:
            self.train_envs.close()
            if exists(self.renderer):
                self.renderer.close()

        best_final = None
        if self.best_ckpt.exists():
            best_state = torch.load(self.best_ckpt, map_location = self.device, weights_only = False)['actor']
            self.actor.load_state_dict(best_state)
            best_final = evaluate_vision_policy(
                self.eval_env_factory,
                self.actor,
                self.device,
                reward_fn = self.reward_fn,
                horizon = cfg.horizon,
                clean_reset = cfg.clean_eval_reset,
                camera_specs = cfg.camera_specs,
                camera_lookat = cfg.camera_lookat,
                render_path = (self.out_path / f'pick_place_{self.tag}.mp4') if cfg.save_video else None,
                render_label = f'{self.label} ({self.total_steps // 1000}k)',
                render_accent = self.accent,
            )
            self.save_checkpoint(self.actor, self.best_ckpt, extra = dict(best = best_final))

        payload = self.write_summary(best_final = best_final)
        if exists(best_final):
            tqdm.write(f'[DONE {self.tag} s{cfg.seed}] steps={self.total_steps:,} | {format_vision_eval(best_final)} | t={payload["total_s"]:.1f}s')

        return payload

def train_asymmetric_vision_policy(**kwargs) -> dict:
    return AsymmetricVisionTrainer(**kwargs).train()
