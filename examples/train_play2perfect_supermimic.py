from __future__ import annotations

import json
import math
from pathlib import Path
import time

from ema_pytorch import EMA
import fire
from memmap_replay_buffer import StreamReplayBuffer
import numpy as np
import torch
from torch import Tensor, as_tensor
from torch.nn import Module
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_einops_utils import frozen, temp_eval
from tqdm import tqdm

from play2perfect_core import TOOL_TYPES
from selfplay2perfect.envs.play2perfect_dex import (
    DIM_ACTION,
    DIM_STATE,
    NUM_FINGERS,
    GoalPoseRelabeler,
    Play2PerfectDexEnv,
    Play2PerfectReward,
    parse_csv,
    play_state_to_obs,
)
from selfplay2perfect.play_supermimic import (
    Play2PerfectDeployPolicy,
    build_play2perfect_supermimic,
    default,
    evaluate_play2perfect,
    exists,
    render_play2perfect_showcase,
    save_alternating_convergence_plot,
    select_device,
)
from selfplay2perfect.asymmetric import train_asymmetric_vision_policy
from selfplay2perfect.vision import VISION_IMAGE_SIZE

# helpers

def _mode_preset(mode: str) -> dict:
    mode = str(mode).lower().strip()
    assert mode in ('alternating', 'supermimic', 'ppo', 'hpo'), f'unknown mode {mode!r}'
    if mode in ('ppo', 'hpo'):
        return dict(
            policy_opt_method = mode, num_cycles = 1, num_iterations = 0, hpo_iterations = 130,
            hpo_lr = 3e-4, hpo_init_std = 0.25, hpo_wm_updates = 0, hpo_wm_replay_ratio = 0.0,
            num_ensemble = 1, out_dir = f'runs/play2perfect_{mode}_only',
        )
    if mode == 'supermimic':
        return dict(
            policy_opt_method = 'hpo', num_cycles = 1, num_iterations = 35, hpo_iterations = 0,
            hpo_lr = 4e-5, hpo_init_std = 0.09, hpo_wm_updates = None, hpo_wm_replay_ratio = None,
            num_ensemble = 2, out_dir = 'runs/play2perfect_supermimic_only',
        )
    return dict(
        policy_opt_method = 'hpo', num_cycles = 3, num_iterations = 30, hpo_iterations = 30,
        hpo_lr = 4e-5, hpo_init_std = 0.09, hpo_wm_updates = None, hpo_wm_replay_ratio = None,
        num_ensemble = 2, out_dir = None,
    )

def _resolve_families(families, num_tool_families: int | None) -> tuple[str, ...]:
    if exists(families) and exists(num_tool_families):
        raise ValueError('pass either --families or --num_tool_families, not both')
    if exists(families):
        fam_tuple = parse_csv(families) or tuple(TOOL_TYPES)
    elif exists(num_tool_families):
        n = int(num_tool_families)
        assert 1 <= n <= len(TOOL_TYPES), f'num_tool_families must be in 1..{len(TOOL_TYPES)}, got {n}'
        fam_tuple = tuple(TOOL_TYPES[:n])
    else:
        fam_tuple = tuple(TOOL_TYPES)
    unknown = [f for f in fam_tuple if f not in TOOL_TYPES]
    if unknown:
        raise ValueError(f'unknown tool families {unknown}; expected subset of {TOOL_TYPES}')
    return fam_tuple

def _start_xy_range(scale: float) -> tuple[tuple[float, float], tuple[float, float]]:
    s = max(0.0, float(scale))
    return ((-0.090 - 0.055 * s, -0.090 + 0.055 * s), (0.070 - 0.045 * s, 0.070 + 0.045 * s))

def _clone_sd(mod: Module) -> dict:
    return {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in mod.state_dict().items()}

def _load_sd(mod: Module, sd: dict, dev: torch.device):
    mod.load_state_dict({k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in sd.items()})

def _postfix(base: dict, ev: dict | None) -> dict:
    if exists(ev):
        base.update(ret = f'{ev["ev_return"]:.1f}', lift = f'{ev["ev_lift_pct"]:.0f}%', hit = f'{ev["ev_success_pct"]:.0f}%', pos = f'{ev["ev_pos_err_cm"]:.1f}cm')
    return base

def format_eval(ev: dict) -> str:
    return (
        f'ret {ev["ev_return"]:6.1f} | hit {ev["ev_success_pct"]:4.1f}% '
        f'(goals {ev["ev_goals_per_ep"]:.2f}, max {ev["ev_max_goals"]}) | '
        f'lift {ev["ev_lift_pct"]:4.0f}% ({ev["ev_max_lift_cm"]:4.1f}cm) | '
        f'kp {ev["ev_kp_err_cm"]:4.1f}cm | pos {ev["ev_pos_err_cm"]:4.1f}cm | rot {ev["ev_rot_err_deg"]:4.1f}deg'
    )

# alternating supermimic <-> policy-opt runner

class Play2PerfectRunner:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.mode = cfg['mode']
        self.method = cfg['policy_opt_method']
        self.method_tag = self.method.upper()
        self.alternating = cfg['num_cycles'] > 1
        self.out_path = Path(cfg['out_dir'])
        self.out_path.mkdir(parents = True, exist_ok = True)

        torch.manual_seed(cfg['seed'])
        np.random.seed(cfg['seed'])

        self.families = _resolve_families(cfg['families'], cfg['num_tool_families'])
        self.goal_zones = parse_csv(cfg['goal_zones'])
        self.eval_num_goals = int(default(cfg['eval_num_goals'], cfg['num_goals']))
        self.eval_goal_seed = int(default(cfg['eval_goal_seed'], cfg['goal_seed']))
        start_xy_range = _start_xy_range(cfg['start_xy_scale'])

        shared_env = dict(
            families = self.families,
            train_per_family = cfg['train_per_family'],
            test_per_family = cfg['test_per_family'],
            train_tool_seed = cfg['train_tool_seed'],
            test_tool_seed = cfg['test_tool_seed'],
            use_sim2real = cfg['use_sim2real'],
            kp_tolerance = cfg['kp_tolerance'],
            pos_tolerance = cfg['pos_tolerance'],
            dwell_steps = cfg['dwell_steps'],
            chain_goals = cfg['chain_goals'],
            goal_zones = self.goal_zones,
            goal_pos_scale = cfg['goal_pos_scale'],
            goal_rot_max_deg = cfg['goal_rot_max_deg'],
            goal_min_chain_dist = cfg['goal_min_chain_dist'],
            start_xy_range = start_xy_range,
            start_yaw_jitter = cfg['start_yaw_jitter'],
            num_workers = cfg['num_workers'],
        )
        self.eval_env_kwargs = {**shared_env, 'num_goals': self.eval_num_goals, 'goal_seed': self.eval_goal_seed}
        self.envs = Play2PerfectDexEnv(
            num_envs = cfg['num_envs'], split = 'train', max_steps = cfg['horizon'],
            num_goals = cfg['num_goals'], goal_seed = cfg['goal_seed'],
            in_hand_frac = cfg['in_hand_frac'], seed = cfg['seed'], **shared_env,
        )

        wm_total_steps = (
            cfg['warmup_wm_updates']
            + max(1, cfg['num_iterations']) * cfg['wm_updates']
            + max(0, cfg['num_cycles'] - 1) * cfg['sm_continue_iterations'] * cfg['sm_continue_wm_updates']
            + cfg['num_cycles'] * cfg['hpo_iterations'] * cfg['hpo_wm_updates']
        )
        stack = build_play2perfect_supermimic(
            obs_window = cfg['obs_window'],
            action_window = cfg['action_window'],
            actor_hiddens = cfg['actor_hiddens'],
            wm_hiddens = cfg['wm_hiddens'],
            critic_hiddens = cfg['critic_hiddens'],
            num_ensemble = cfg['num_ensemble'],
            epistemic_penalty_weight = cfg['epistemic_penalty_weight'],
            action_smoothness_weight = cfg['action_smoothness_weight'],
            critic_state_noise = cfg['critic_state_noise'],
            risk_aversion = cfg['risk_aversion'],
            discount_factor = 0.985,
            wm_lr = 1e-4 if (cfg['num_iterations'] == 0 and exists(cfg['resume_from'])) else cfg['wm_lr'],
            wm_lr_end = 1e-4,
            wm_weight_decay = cfg['wm_weight_decay'],
            wm_total_steps = wm_total_steps,
            num_goals = cfg['num_goals'],
            goal_zones = self.goal_zones,
            goal_pos_scale = cfg['goal_pos_scale'],
            goal_rot_max_deg = cfg['goal_rot_max_deg'],
            goal_seed = cfg['goal_seed'],
            use_contact_aux = cfg['use_contact_aux'],
            contact_num_bins = cfg['contact_num_bins'],
            contact_bin_width = cfg['contact_bin_width'],
            contact_first_contact = cfg['contact_first_contact'],
            device = cfg['device'],
        )
        self.dev = stack['device']
        self.actor, self.world_model, self.critic = stack['actor'], stack['world_model'], stack['critic']
        self.reward_fn, self.supermimic = stack['reward_fn'], stack['supermimic']
        self.wm_trainer, self.relabeler = stack['wm_trainer'], stack['relabeler']
        self.contact_head = stack['contact_head']
        self.contact_opt = AdamW(self.contact_head.parameters(), lr = cfg['contact_aux_lr'], weight_decay = 0.) if exists(self.contact_head) else None
        self.contact_stats = None
        self.ema_actor = EMA(self.actor, beta = 0.96, include_online_model = False, update_after_step = 0, update_every = 1).to(self.dev)
        self.critic_opt = AdamW(self.critic.parameters(), lr = 3e-4, weight_decay = 1e-5)
        self.deploy = Play2PerfectDeployPolicy(self.actor, self.supermimic.obs_normalizer, cfg['num_envs'], self.dev, noise = 0.20)

        self.buffer = StreamReplayBuffer(
            num_streams = cfg['num_envs'],
            capacity = int(cfg['buffer_capacity']),
            fields = dict(
                state = ('float', DIM_STATE), action = ('float', DIM_ACTION),
                next_state = ('float', DIM_STATE), contacts = ('float', NUM_FINGERS),
                terminal = 'float', truncated = 'float',
            ),
        )
        self.recent_mix = [(0.5, dict(max_age = max(40_000, cfg['num_envs'] * 1500))), (0.5, dict())]
        self.wm_fit_kwargs = dict(
            batch_size = cfg['batch_size'], horizon = cfg['wm_horizon'],
            fields = ('state', 'action', 'next_state', 'contacts'),
            sample_kwargs = dict(mixture = self.recent_mix),
        )

        self.policy_config = dict(
            obs_window = cfg['obs_window'], action_window = cfg['action_window'],
            actor_hiddens = list(cfg['actor_hiddens']), families = list(self.families),
            train_per_family = int(cfg['train_per_family']), test_per_family = int(cfg['test_per_family']),
            num_goals = int(cfg['num_goals']), eval_num_goals = self.eval_num_goals,
            goal_zones = list(self.goal_zones) if exists(self.goal_zones) else None,
            goal_pos_scale = float(cfg['goal_pos_scale']), goal_rot_max_deg = float(cfg['goal_rot_max_deg']),
            goal_min_chain_dist = float(cfg['goal_min_chain_dist']),
            goal_seed = int(cfg['goal_seed']), eval_goal_seed = self.eval_goal_seed,
            start_xy_scale = float(cfg['start_xy_scale']), start_yaw_jitter = float(cfg['start_yaw_jitter']),
            chain_goals = bool(cfg['chain_goals']), dim_state = DIM_STATE, dim_action = DIM_ACTION,
        )

        self.ckpt_path = self.out_path / 'play2perfect_supermimic_actor.pt'
        self.po_ckpt_path = self.out_path / f'play2perfect_{self.method}.pt'
        self.po = None
        self.history: list[dict] = []
        self.total_steps = 0
        self.global_iter = 0
        self.wm_loss = 0.0
        self.sm_final = None
        self.best_overall = self.best_sm = -float('inf')
        self.buffer_warmed = self.critic_loaded = False
        self.t0 = time.perf_counter()

        if exists(cfg['resume_from']):
            self.load_ckpt(cfg['resume_from'], load_history = True)

    # persistence & assets

    def load_ckpt(self, path: Path | str, *, load_history: bool = False):
        ckpt = torch.load(path, map_location = self.dev, weights_only = False)
        self.actor.load_state_dict(ckpt['actor'])
        self.ema_actor.ema_model.load_state_dict(ckpt['actor'])
        self.supermimic.obs_normalizer.load_state_dict(ckpt['obs_normalizer'])
        if 'critic' in ckpt:
            self.critic.load_state_dict(ckpt['critic'])
            self.supermimic.sync_ema_critic()
            self.critic_loaded = True
        if 'world_model' in ckpt:
            self.world_model.load_state_dict(ckpt['world_model'])
        if load_history and 'history' in ckpt:
            self.history = list(ckpt['history'])
            self.total_steps = self.history[-1]['env_steps'] if self.history else 0

    def save_ckpt(self, path: Path, eval_actor: Module, extra: dict = dict()):
        torch.save(dict(
            actor = eval_actor.state_dict(),
            obs_normalizer = self.supermimic.obs_normalizer.state_dict(),
            critic = self.critic.state_dict(),
            world_model = self.world_model.state_dict(),
            config = self.policy_config,
            history = self.history,
            **extra,
        ), path)

    def write_metrics(self, final_unseen = None, final_seen = None, media = None) -> dict:
        payload = dict(
            mode = self.mode, policy_opt_method = self.method, num_envs = self.cfg['num_envs'],
            config = self.policy_config, history = self.history,
            supermimic_final = self.sm_final, final_unseen = final_unseen,
            final_seen = final_seen, media = media,
            total_steps = self.total_steps, total_s = round(time.perf_counter() - self.t0, 1),
        )
        (self.out_path / 'metrics.json').write_text(json.dumps(payload, indent = 2))
        return payload

    def render_showcase(self, eval_actor: Module, media_dir: Path) -> dict:
        render_kwargs = {k: v for k, v in self.eval_env_kwargs.items() if k != 'num_workers'}
        return render_play2perfect_showcase(
            eval_actor, self.supermimic.obs_normalizer, self.dev, media_dir,
            split = 'test', num_candidates = max(24, len(self.families) * 2),
            num_showcase = min(6, max(2, len(self.families))), horizon = max(self.cfg['horizon'], 150),
            **render_kwargs,
        )

    def save_assets(self, eval_actor: Module, tag: str, *, render_media: bool = True):
        self.write_metrics()
        save_alternating_convergence_plot(self.history, self.out_path / 'convergence.png', method_label = self.method_tag)
        if self.cfg['save_video'] and render_media:
            media_dir = self.out_path / 'assets' / tag
            info = self.render_showcase(eval_actor, media_dir)
            tqdm.write(f'[Assets {tag}] saved plot + metrics + media ({media_dir})')
            return info
        return None

    # data collection & evaluation

    def collect(self, n_steps: int, *, random: bool = False, noise: float = 0.18):
        self.deploy.noise = noise
        with temp_eval(self.actor), torch.no_grad():
            for _ in range(n_steps):
                cur_s = self.envs.states.copy()
                if not random:
                    self.supermimic.obs_normalizer.init_stats(play_state_to_obs(as_tensor(cur_s, device = self.dev)))
                act_np = self.deploy(as_tensor(cur_s, device = self.dev), random = random).cpu().numpy()
                next_s, next_c, term, trunc, _ = self.envs.step(act_np, auto_reset = True)
                done = term | trunc
                self.buffer.store_steps(
                    state = cur_s, action = act_np, next_state = next_s, contacts = next_c,
                    terminal = term.astype(np.float32), truncated = trunc.astype(np.float32),
                    end_episodes = done,
                )
                self.total_steps += self.cfg['num_envs']
                if done.any():
                    self.deploy.reset(as_tensor(done, device = self.dev))

    def warmup(self, *, train_wm: bool):
        if self.buffer_warmed:
            return
        resuming = exists(self.cfg['resume_from'])
        self.collect(self.cfg['warmup_steps'], random = not resuming, noise = 0.22)
        if not resuming:
            sample_s = self.buffer.sample(min(4096, self.total_steps), fields = ('state',), device = self.dev)['state']
            self.supermimic.obs_normalizer.update(play_state_to_obs(sample_s))
        self.supermimic.obs_normalizer.freeze()
        if train_wm:
            self.wm_loss = self.wm_trainer.fit(self.buffer, self.cfg['warmup_wm_updates'], **self.wm_fit_kwargs)
        self.buffer_warmed = True

    def store_po_rollout(self, rollout):
        s, a, ns = (t.detach().cpu().numpy() for t in (rollout.states, rollout.env_actions, rollout.next_states))
        c = rollout.contacts.detach().cpu().numpy() if exists(rollout.contacts) else np.zeros((*s.shape[:2], NUM_FINGERS), dtype = np.float32)
        term = rollout.terminated.detach().cpu().numpy()
        trunc = rollout.truncated.detach().cpu().numpy() if exists(rollout.truncated) else np.zeros_like(term)
        done = term | trunc
        for t in range(s.shape[1]):
            self.buffer.store_steps(
                state = s[:, t], action = a[:, t], next_state = ns[:, t], contacts = c[:, t],
                terminal = term[:, t].astype(np.float32), truncated = trunc[:, t].astype(np.float32),
                end_episodes = done[:, t],
            )

    def step_env(self, actions: Tensor):
        next_s, next_c, term, trunc, _ = self.envs.step(actions.cpu().numpy(), auto_reset = True)
        self.total_steps += self.cfg['num_envs']
        return next_s, None, term, trunc, dict(contacts = next_c)

    def evaluate(self, eval_actor: Module, *, split: str = 'test') -> dict:
        return evaluate_play2perfect(
            eval_actor, self.supermimic.obs_normalizer, self.dev,
            reward_fn = self.reward_fn, split = split,
            num_episodes = self.cfg['eval_episodes'], horizon = self.cfg['horizon'],
            **self.eval_env_kwargs,
        )

    def ensure_po(self):
        if exists(self.po):
            return self.po
        c = self.cfg
        replay_fn = (
            lambda bs, h: self.buffer.sample(bs, horizon = h, to_named_tuple = ('state', 'action', 'next_state', 'contacts'), mixture = self.recent_mix, device = self.dev)
        ) if c['hpo_wm_replay_ratio'] > 0.0 else None
        self.po = self.supermimic.policy_optimizer(
            method = self.method, lr = c['hpo_lr'], lr_end = c['hpo_lr'] * 0.1,
            total_steps = max(1, c['hpo_iterations']), critic_lr = 3e-4,
            init_action_std = c['hpo_init_std'], min_action_std = 0.03, max_action_std = 0.35,
            action_clip = (-1.0, 1.0), eps_clip = 0.18, per_action_dim = True,
            entropy_weight = 2e-4, epochs = 4, minibatch_size = c['minibatch_size'],
            world_model_trainer = self.wm_trainer if c['hpo_wm_updates'] > 0 else None,
            world_model_horizon = c['wm_horizon'], world_model_updates = c['hpo_wm_updates'],
            world_model_batch_size = c['batch_size'],
            world_model_replay_fn = replay_fn, world_model_replay_ratio = c['hpo_wm_replay_ratio'],
            on_rollout = self.store_po_rollout if (self.alternating or c['hpo_wm_replay_ratio'] > 0.0) else None,
            sync_ema_critic = True,
        )
        return self.po

    def _step_contact_aux(self, actor_opt: AdamW):
        if not exists(self.contact_head):
            return

        c = self.cfg
        t0 = max(c['obs_window'] - 1, c['action_window'])
        try:
            cb = self.buffer.sample(
                c['batch_size'],
                horizon = t0 + self.contact_head.horizon,
                mixture = self.recent_mix,
                to_named_tuple = ('state', 'action', 'contacts'),
                device = self.dev,
            )
        except ValueError:
            return

        a_loss, c_loss, self.contact_stats = self.contact_head.actor_critic_losses(
            self.supermimic, cb.state, cb.action, cb.contacts, t0 = t0
        )
        actor_opt.zero_grad(set_to_none = True)
        self.critic_opt.zero_grad(set_to_none = True)
        self.contact_opt.zero_grad(set_to_none = True)

        (c['contact_aux_weight'] * (a_loss + c_loss)).backward()
        clip_grad_norm_(self.actor.parameters(), 2.0)
        clip_grad_norm_(self.critic.parameters(), 1.0)
        clip_grad_norm_(self.contact_head.parameters(), 1.0)

        actor_opt.step()
        self.critic_opt.step()
        self.contact_opt.step()
        self.ema_actor.update()
        self.supermimic.update_ema()

    # phase A: differentiable world model + bptt

    def run_supermimic_phase(self, cycle: int) -> dict | None:
        c = self.cfg
        is_first = cycle == 1
        sm_iters = c['num_iterations'] if is_first else c['sm_continue_iterations']

        if sm_iters <= 0:
            if not is_first:
                return None
            if not exists(c['resume_from']):
                self.warmup(train_wm = False)
            ev = self.sm_final = self.evaluate(self.actor)
            if not self.history:
                self.history.append(dict(
                    phase = self.method if c['num_iterations'] == 0 else 'supermimic',
                    cycle = cycle, iteration = 0, env_steps = self.total_steps,
                    elapsed_s = round(time.perf_counter() - self.t0, 1), wm_loss = 0.0, **ev,
                ))
            return ev

        self.warmup(train_wm = True)
        is_cont = not is_first
        if is_cont:
            self.supermimic.obs_normalizer.freeze()
            self.supermimic.sync_ema_critic()
            self.ema_actor.ema_model.load_state_dict(self.actor.state_dict())
            self.envs.reset_all()
            self.deploy.reset()
            refresh_steps = min(max(20, 1280 // max(1, c['num_envs'])), max(c['wm_horizon'], c['collect_steps'] * 2))
            self.collect(refresh_steps, random = False, noise = 0.07)
            self.wm_loss = self.wm_trainer.fit(self.buffer, min(60, max(1, c['sm_continue_wm_updates'] * 4)), **self.wm_fit_kwargs)
            cur_lr = c['sm_continue_lr'] * (0.85 ** max(0, cycle - 2))
            cur_wm_updates, cur_kl, lr_warmup = c['sm_continue_wm_updates'], c['sm_kl_weight'], min(8, sm_iters * c['policy_updates'])
            self.ensure_po()
        else:
            cur_lr, cur_wm_updates, cur_kl, lr_warmup = c['actor_lr'], c['wm_updates'], 0.0, 0

        actor_opt = AdamW(self.actor.parameters(), lr = cur_lr, betas = (0.9, 0.95), weight_decay = 1e-5)
        actor_sched = CosineAnnealingLR(actor_opt, T_max = max(1, sm_iters * c['policy_updates'] - lr_warmup), eta_min = cur_lr * (0.25 if is_cont else 0.1))

        seed_h = max(c['obs_window'], c['action_window'] + 1)
        critic_h = min(20, c['wm_horizon']) if c['horizon'] <= 24 else 20
        best_ret, best_actor_sd, best_norm_sd = -float('inf'), None, None

        def record_eval() -> dict:
            nonlocal best_ret, best_actor_sd, best_norm_sd
            ev = self.evaluate(self.ema_actor.ema_model)
            self.history.append(dict(
                phase = 'supermimic', cycle = cycle, iteration = self.global_iter,
                env_steps = self.total_steps, elapsed_s = round(time.perf_counter() - self.t0, 1),
                wm_loss = round(self.wm_loss, 5), **ev,
            ))
            if ev['ev_return'] > best_ret:
                best_ret, best_actor_sd, best_norm_sd = ev['ev_return'], _clone_sd(self.ema_actor.ema_model), _clone_sd(self.supermimic.obs_normalizer)
            if is_first and ev['ev_return'] > self.best_sm:
                self.best_sm = ev['ev_return']
                self.save_ckpt(self.ckpt_path, self.ema_actor.ema_model)
            if (c['hpo_iterations'] > 0 or self.alternating) and ev['ev_return'] > self.best_overall:
                self.best_overall = ev['ev_return']
                self.save_ckpt(self.po_ckpt_path, self.ema_actor.ema_model)
            return ev

        last_ev = record_eval() if is_first else None
        sm_step = 0
        pbar = tqdm(range(1, sm_iters + 1), desc = f'SM c{cycle}', dynamic_ncols = True)
        for it in pbar:
            self.global_iter += 1
            frac = (it - 1) / max(1, sm_iters - 1)
            start_noise = 0.08 if exists(c['resume_from']) else 0.24
            self.collect(c['collect_steps'], noise = 0.07 if is_cont else start_noise + (0.06 - start_noise) * frac)
            self.wm_loss = self.wm_trainer.fit(self.buffer, cur_wm_updates, **self.wm_fit_kwargs)

            self.actor.train()
            self.critic.train()
            cur_risk = 0.0 if (is_cont or c['risk_aversion'] == 0.0) else c['risk_aversion'] * 0.5 * (1.0 + math.cos(math.pi * frac))

            for _ in range(c['policy_updates']):
                sm_step += 1
                if lr_warmup > 0 and sm_step <= lr_warmup:
                    for pg in actor_opt.param_groups:
                        pg['lr'] = cur_lr * (sm_step / lr_warmup)

                sample_kw = dict(max_age = 16_000, fallback_on_empty = True) if is_cont else dict(mixture = self.recent_mix)
                sb = self.buffer.sample(c['batch_size'], horizon = seed_h, to_named_tuple = ('state', 'action'), device = self.dev, **sample_kw)
                relabeled = self.relabeler.relabel(sb.state, c['goal_relabel_prob'])
                s0, past_obs, past_act = relabeled[:, -1], play_state_to_obs(relabeled[:, :-1]), sb.action[:, -(c['action_window'] + 1) : -1]

                rollout = self.supermimic(s0, past_obs = past_obs, past_actions = past_act, num_rollout_timesteps = c['imag_horizon'], update_normalizer = False)
                with torch.no_grad(), frozen(self.supermimic.target_critic, eval = True):
                    v0 = self.supermimic.target_critic(s0)

                actor_loss = self.supermimic.actor_loss(
                    rollout.rewards, pred_terminal = rollout.terminals, final_state = rollout.states[:, -1],
                    actions = rollout.actions, past_actions = past_act, uncertainties = rollout.uncertainties,
                    baseline_value = v0, risk_aversion = cur_risk,
                )
                if cur_kl > 0.0:
                    actor_loss = actor_loss + cur_kl * self.po.policy_kl_loss(self.ema_actor.ema_model, s0, past_obs = past_obs, past_actions = past_act) / DIM_ACTION

                actor_opt.zero_grad(set_to_none = True)
                actor_loss.backward()
                clip_grad_norm_(self.actor.parameters(), 2.0)
                actor_opt.step()
                if sm_step > lr_warmup:
                    actor_sched.step()
                self.ema_actor.update()

                for c_i in range(c['critic_updates']):
                    if not is_cont and c_i % 2 == 0:
                        c_loss = self.supermimic.critic_loss(rollout.states, rollout.rewards, pred_terminal = rollout.terminals, lam = 0.95)
                    else:
                        rb = self.buffer.sample(
                            c['batch_size'], horizon = critic_h, max_age = 10_000 if is_cont else 30_000,
                            fallback_on_empty = True, to_named_tuple = ('state', 'action', 'next_state', 'terminal', 'truncated'), device = self.dev,
                        )
                        with torch.no_grad():
                            r_rews = self.reward_fn(rb.next_state, actions = rb.action)
                        c_loss = self.supermimic.critic_loss(
                            torch.cat((rb.state, rb.next_state[:, -1:]), dim = 1), r_rews,
                            pred_terminal = rb.terminal, truncated = rb.truncated, lam = 0.95,
                        )
                    self.critic_opt.zero_grad(set_to_none = True)
                    c_loss.backward()
                    clip_grad_norm_(self.critic.parameters(), 1.0)
                    self.critic_opt.step()
                    self.supermimic.update_ema()

                self._step_contact_aux(actor_opt)

            if it % c['eval_every'] == 0 or it == sm_iters:
                last_ev = record_eval()
            if c['save_every'] > 0 and it % c['save_every'] == 0 and it < sm_iters:
                self.save_assets(self.ema_actor.ema_model, f'sm_c{cycle}_step_{self.total_steps:07d}')
            pbar.set_postfix(_postfix(dict(steps = f'{self.total_steps / 1000:.1f}k', wm = f'{self.wm_loss:.3f}'), last_ev))
        pbar.close()

        if exists(best_actor_sd):
            _load_sd(self.actor, best_actor_sd, self.dev)
            self.ema_actor.ema_model.load_state_dict(self.actor.state_dict())
            if exists(best_norm_sd):
                _load_sd(self.supermimic.obs_normalizer, best_norm_sd, self.dev)
        elif is_first and self.ckpt_path.exists():
            self.load_ckpt(self.ckpt_path)
        else:
            self.actor.load_state_dict(self.ema_actor.ema_model.state_dict())
        if self.alternating:
            self.supermimic.obs_normalizer.freeze()
            self.supermimic.sync_ema_critic()

        sm_ev = self.evaluate(self.actor)
        if is_first:
            self.sm_final = sm_ev
            self.save_ckpt(self.ckpt_path, self.actor, extra = dict(final = sm_ev))
        tqdm.write(f'[SM c{cycle} end] {format_eval(sm_ev)}')
        return sm_ev

    # phase B: on-policy policy optimization (hpo / ppo)

    def run_policy_opt_phase(self, cycle: int, sm_ev: dict | None):
        c = self.cfg
        po_iters = c['hpo_iterations']
        if po_iters <= 0:
            return

        po = self.ensure_po()
        if c['num_cycles'] > 1:
            self.envs.in_hand_frac = 0.0 if cycle == c['num_cycles'] else float(self.envs.in_hand_frac * 0.5)
        lr = c['hpo_lr'] * (0.85 ** (cycle - 1)) if c['num_cycles'] > 1 else c['hpo_lr']
        po.enter_phase(
            lr = lr, lr_end = lr * (0.2 if c['num_cycles'] > 1 else 0.1), total_steps = po_iters,
            action_std = c['hpo_init_std'], reset_actor_optimizer = True, reset_critic_optimizer = False,
        )

        self.envs.reset_all()
        warmup_iters = c['hpo_critic_warmup'] if (self.critic_loaded or cycle > 1 or c['num_iterations'] > 0) else max(c['hpo_critic_warmup'], 10)
        if exists(sm_ev) and sm_ev['ev_return'] > self.best_overall:
            self.best_overall = sm_ev['ev_return']
            self.save_ckpt(self.po_ckpt_path, self.actor, extra = dict(action_log_std = po.action_log_std.detach().cpu(), final = sm_ev))

        po.warmup_critic(
            lambda: self.envs.states, self.step_env, c['hpo_rollout_steps'],
            num_rollouts = warmup_iters, min_rollouts = 1, target_ev = c['hpo_critic_target_ev'], verbose = False,
        )

        best_ret = sm_ev['ev_return'] if exists(sm_ev) else -float('inf')
        best_sd = _clone_sd(self.actor)
        last_ev = sm_ev

        pbar = tqdm(range(1, po_iters + 1), desc = f'{self.method_tag} c{cycle}', dynamic_ncols = True)
        for po_it in pbar:
            self.global_iter += 1
            if c['num_cycles'] == 1 and c['num_iterations'] == 0:
                frac = (po_it - 1) / max(1, po_iters - 1)
                self.envs.in_hand_frac = float(c['in_hand_frac'] + (c['in_hand_final_frac'] - c['in_hand_frac']) * frac)
            stats = po.step(lambda: self.envs.states, self.step_env, c['hpo_rollout_steps'])
            if stats.wm_loss > 0.0:
                self.wm_loss = stats.wm_loss

            if po_it % c['hpo_eval_every'] == 0 or po_it == po_iters:
                last_ev = self.evaluate(self.actor)
                self.history.append(dict(
                    phase = self.method, cycle = cycle, iteration = self.global_iter, po_iteration = po_it,
                    env_steps = self.total_steps, elapsed_s = round(time.perf_counter() - self.t0, 1),
                    action_std = round(stats.action_std, 4), max_abs_log_ratio = round(stats.max_abs_log_ratio, 4),
                    critic_ev = round(stats.critic_ev, 4), actor_loss = round(stats.actor_loss, 5),
                    critic_loss = round(stats.critic_loss, 5), wm_loss = round(stats.wm_loss, 5), **last_ev,
                ))
                if last_ev['ev_return'] > best_ret:
                    best_ret, best_sd = last_ev['ev_return'], _clone_sd(self.actor)
                if last_ev['ev_return'] > self.best_overall:
                    self.best_overall = last_ev['ev_return']
                    self.save_ckpt(self.po_ckpt_path, self.actor, extra = dict(action_log_std = po.action_log_std.detach().cpu()))

            if c['save_every'] > 0 and po_it % c['save_every'] == 0 and po_it < po_iters:
                self.save_assets(self.actor, f'{self.method}_c{cycle}_step_{self.total_steps:07d}')
            pbar.set_postfix(_postfix(dict(steps = f'{self.total_steps / 1000:.1f}k', std = f'{stats.action_std:.2f}', R2 = f'{stats.critic_ev:.2f}'), last_ev))
        pbar.close()

        _load_sd(self.actor, best_sd, self.dev)
        po.sync_target_critic()
        self.ema_actor.ema_model.load_state_dict(self.actor.state_dict())
        self.buffer_warmed = True

        tqdm.write(f'[{self.method_tag} c{cycle} end] {format_eval(self.evaluate(self.actor))}')
        self.save_assets(self.actor, f'c{cycle}', render_media = c['render_every_cycle'])

    # full run

    def run(self) -> dict:
        c = self.cfg
        zones = ','.join(self.goal_zones) if exists(self.goal_zones) else 'all(4)'
        tqdm.write(
            f'[Play2Perfect] mode={self.mode} ({self.method_tag}) | dev={self.dev} | envs={c["num_envs"]} | '
            f'tools={len(self.families)}x{c["train_per_family"]} (test {len(self.families)}x{c["test_per_family"]}) | '
            f'goals={c["num_goals"]} (zones={zones}, pos={c["goal_pos_scale"]:.2f}, rot<={c["goal_rot_max_deg"]:.0f}deg, chain={c["chain_goals"]})'
        )

        for cycle in range(1, c['num_cycles'] + 1):
            frac = (cycle - 1) / max(1, c['num_cycles'] - 1) if c['num_cycles'] > 1 else 1.0
            self.envs.in_hand_frac = float(c['in_hand_frac'] + (c['in_hand_final_frac'] - c['in_hand_frac']) * frac)
            sm_ev = self.run_supermimic_phase(cycle)
            self.run_policy_opt_phase(cycle, sm_ev)

        if exists(self.po) and self.po_ckpt_path.exists():
            self.load_ckpt(self.po_ckpt_path)
        elif self.ckpt_path.exists():
            self.load_ckpt(self.ckpt_path)

        final_unseen = self.evaluate(self.actor, split = 'test')
        final_seen = self.evaluate(self.actor, split = 'train')
        if exists(self.po):
            self.save_ckpt(
                self.po_ckpt_path, self.actor,
                extra = dict(action_log_std = self.po.action_log_std.detach().cpu(), final_unseen = final_unseen, final_seen = final_seen, supermimic_final = self.sm_final),
            )

        media = self.render_showcase(self.actor, self.out_path / 'media') if c['save_video'] else None
        save_alternating_convergence_plot(self.history, self.out_path / 'convergence.png', method_label = self.method_tag)
        payload = self.write_metrics(final_unseen = final_unseen, final_seen = final_seen, media = media)
        tqdm.write(f'[FINAL] UNSEEN: {format_eval(final_unseen)} | SEEN: {format_eval(final_seen)} | steps={self.total_steps} | time={time.perf_counter() - self.t0:.1f}s')
        self.envs.close()
        return payload

def _run_asymmetric_vision(cfg: dict) -> dict:
    dev = select_device(cfg['device'])
    families = _resolve_families(cfg['families'], cfg['num_tool_families'])
    goal_zones = parse_csv(cfg['goal_zones'])
    eval_num_goals = int(default(cfg['eval_num_goals'], cfg['num_goals']))
    eval_goal_seed = int(default(cfg['eval_goal_seed'], cfg['goal_seed']))

    shared_env = dict(
        families = families,
        train_per_family = cfg['train_per_family'],
        test_per_family = cfg['test_per_family'],
        train_tool_seed = cfg['train_tool_seed'],
        test_tool_seed = cfg['test_tool_seed'],
        use_sim2real = cfg['use_sim2real'],
        kp_tolerance = cfg['kp_tolerance'],
        pos_tolerance = cfg['pos_tolerance'],
        dwell_steps = cfg['dwell_steps'],
        chain_goals = cfg['chain_goals'],
        goal_zones = goal_zones,
        goal_pos_scale = cfg['goal_pos_scale'],
        goal_rot_max_deg = cfg['goal_rot_max_deg'],
        goal_min_chain_dist = cfg['goal_min_chain_dist'],
        start_xy_range = _start_xy_range(cfg['start_xy_scale']),
        start_yaw_jitter = cfg['start_yaw_jitter'],
        num_workers = cfg['num_workers'],
    )
    train_env_factory = lambda: Play2PerfectDexEnv(
        num_envs = cfg['num_envs'],
        split = 'train',
        max_steps = cfg['horizon'],
        num_goals = cfg['num_goals'],
        goal_seed = cfg['goal_seed'],
        in_hand_frac = cfg['in_hand_frac'],
        seed = cfg['seed'],
        **shared_env,
    )
    eval_env_factory = lambda: Play2PerfectDexEnv(
        num_envs = cfg['eval_episodes'],
        split = 'test',
        max_steps = cfg['horizon'],
        num_goals = eval_num_goals,
        goal_seed = eval_goal_seed,
        in_hand_frac = 0.,
        balanced_eval = True,
        seed = cfg['seed'] + 3035,
        **shared_env,
    )
    relabeler = GoalPoseRelabeler(
        device = dev,
        num_poses = cfg['num_goals'],
        goal_pos_scale = cfg['goal_pos_scale'],
        goal_rot_max_deg = cfg['goal_rot_max_deg'],
        goal_zones = goal_zones,
        seed = cfg['goal_seed'],
    )

    return train_asymmetric_vision_policy(
        train_env_factory = train_env_factory,
        eval_env_factory = eval_env_factory,
        reward_fn = Play2PerfectReward().to(dev),
        relabeler = relabeler,
        out_dir = cfg['out_dir'],
        perception = 'blind' if cfg['blind'] else 'vision',
        seed = cfg['seed'],
        horizon = cfg['horizon'],
        obs_window = cfg['obs_window'],
        action_window = cfg['action_window'],
        vision_window = cfg['vision_window'],
        include_goal = cfg['vision_include_goal'],
        vision_image_size = cfg['vision_image_size'],
        vision_dim = cfg['vision_dim'],
        vision_depth = cfg['vision_depth'],
        vision_dim_proj = cfg['vision_dim_proj'],
        vision_dim_out = cfg['vision_dim_out'],
        vision_downsample_factor = cfg['vision_downsample_factor'],
        actor_hiddens = cfg['actor_hiddens'],
        wm_hiddens = cfg['wm_hiddens'],
        critic_hiddens = cfg['critic_hiddens'],
        num_ensemble = cfg['num_ensemble'],
        num_cycles = cfg['num_cycles'],
        sm_iterations = cfg['num_iterations'],
        sm_continue_iterations = cfg['sm_continue_iterations'],
        po_method = cfg['policy_opt_method'],
        po_iterations = cfg['hpo_iterations'],
        po_rollout_steps = cfg['hpo_rollout_steps'],
        po_lr = cfg['hpo_lr'],
        po_init_std = cfg['hpo_init_std'],
        po_critic_warmup = cfg['hpo_critic_warmup'],
        po_critic_target_ev = default(cfg['hpo_critic_target_ev'], 0.75),
        warmup_steps = cfg['warmup_steps'],
        warmup_wm_updates = cfg['warmup_wm_updates'],
        warmup_vis_updates = cfg['warmup_vis_updates'],
        collect_steps = cfg['collect_steps'],
        wm_updates = cfg['wm_updates'],
        vis_updates = cfg['vis_updates'],
        policy_updates = cfg['policy_updates'],
        critic_updates = cfg['critic_updates'],
        wm_horizon = cfg['wm_horizon'],
        imag_horizon = cfg['imag_horizon'],
        batch_size = min(cfg['batch_size'], 128),
        wm_batch_size = cfg['batch_size'],
        minibatch_size = cfg['minibatch_size'],
        buffer_capacity = min(cfg['buffer_capacity'], 48_000),
        in_hand_frac = cfg['in_hand_frac'],
        goal_relabel_prob = cfg['goal_relabel_prob'],
        actor_lr = cfg['actor_lr'],
        vis_lr = cfg['vis_lr'],
        gt_start = cfg['gt_start'],
        gt_anneal_frac = cfg['gt_anneal_frac'],
        use_contact_aux = cfg['use_contact_aux'],
        contact_aux_weight = cfg['contact_aux_weight'],
        contact_num_bins = cfg['contact_num_bins'],
        contact_bin_width = cfg['contact_bin_width'],
        contact_first_contact = cfg['contact_first_contact'],
        contact_aux_lr = cfg['contact_aux_lr'],
        eval_every = cfg['eval_every'],
        po_eval_every = cfg['hpo_eval_every'],
        clean_eval_reset = False,
        save_video = cfg['save_video'],
        resume_from = cfg['resume_from'],
        device = dev,
    )

# cli entrypoint

def train(
    mode: str = 'alternating',
    out_dir: str | None = None,
    seed: int = 42,
    # tool scaling
    families: tuple[str, ...] | str | None = None,
    num_tool_families: int | None = None,
    train_per_family: int = 10,
    test_per_family: int = 3,
    train_tool_seed: int = 100,
    test_tool_seed: int = 999,
    # diverse 6d goal & tabletop scaling
    num_goals: int = 4096,
    eval_num_goals: int | None = None,
    goal_zones: tuple[str, ...] | str | None = None,
    goal_pos_scale: float = 1.0,
    goal_rot_max_deg: float = 180.0,
    goal_min_chain_dist: float = 0.10,
    goal_seed: int = 12345,
    eval_goal_seed: int | None = None,
    start_xy_scale: float = 1.0,
    start_yaw_jitter: float = 0.45,
    chain_goals: bool = True,
    # schedule, architecture & compute
    num_cycles: int | None = None,
    num_iterations: int | None = None,
    sm_continue_iterations: int = 15,
    num_envs: int = 16,
    num_workers: int | None = None,
    horizon: int = 120,
    wm_horizon: int = 16,
    imag_horizon: int = 16,
    batch_size: int = 256,
    minibatch_size: int = 256,
    buffer_capacity: int = 200_000,
    warmup_steps: int = 200,
    warmup_wm_updates: int = 300,
    collect_steps: int = 40,
    wm_updates: int = 24,
    sm_continue_wm_updates: int = 16,
    policy_updates: int = 8,
    critic_updates: int = 6,
    obs_window: int = 2,
    action_window: int = 2,
    num_ensemble: int | None = None,
    wm_hiddens: tuple[int, ...] = (512, 512, 512),
    actor_hiddens: tuple[int, ...] = (512, 512, 256),
    critic_hiddens: tuple[int, ...] = (512, 512),
    wm_lr: float = 5e-4,
    wm_weight_decay: float = 1e-2,
    actor_lr: float = 5e-4,
    sm_continue_lr: float = 8e-5,
    sm_kl_weight: float = 1.0,
    goal_relabel_prob: float = 0.50,
    epistemic_penalty_weight: float = 0.12,
    action_smoothness_weight: float = 0.03,
    critic_state_noise: float | None = None,
    risk_aversion: float = 0.25,
    kp_tolerance: float = 0.060,
    pos_tolerance: float = 0.050,
    dwell_steps: int = 4,
    use_sim2real: bool = True,
    in_hand_frac: float = 0.35,
    in_hand_final_frac: float = 0.10,
    # eval & periodic asset saving
    eval_every: int = 5,
    eval_episodes: int = 24,
    save_every: int = 15,
    save_video: bool = True,
    render_every_cycle: bool = True,
    resume_from: str | None = None,
    # on-policy optimizer (hpo / ppo)
    policy_opt_method: str | None = None,
    hpo_iterations: int | None = None,
    hpo_rollout_steps: int = 96,
    hpo_lr: float | None = None,
    hpo_init_std: float | None = None,
    hpo_critic_warmup: int = 6,
    hpo_critic_target_ev: float | None = None,
    hpo_wm_updates: int | None = None,
    hpo_wm_replay_ratio: float | None = None,
    hpo_eval_every: int = 10,
    # anticipatory first-contact auxiliary prediction (survival-rl)
    use_contact_aux: bool = True,
    contact_aux_weight: float = 0.25,
    contact_num_bins: int = 4,
    contact_bin_width: int = 4,
    contact_first_contact: bool = True,
    contact_aux_lr: float = 3e-4,
    # single-stage asymmetric 3-camera VisionSimba mode (skips teacher-to-student distillation)
    use_vision: bool = False,
    blind: bool = False,
    vision_include_goal: bool = True,
    vision_window: int = 2,
    vision_image_size: int = VISION_IMAGE_SIZE,
    vision_dim: int = 48,
    vision_depth: int = 2,
    vision_dim_proj: int = 24,
    vision_dim_out: int = 128,
    vision_downsample_factor: int = 8,
    vis_updates: int = 8,
    warmup_vis_updates: int = 120,
    vis_lr: float = 5.0e-4,
    gt_start: float = 0.75,
    gt_anneal_frac: float = 0.35,
    device: str | None = None,
):
    cfg = dict(locals())
    cfg['mode'] = str(mode).lower().strip()
    preset = _mode_preset(cfg['mode'])
    for k in ('policy_opt_method', 'num_cycles', 'num_iterations', 'hpo_iterations', 'hpo_lr', 'hpo_init_std', 'num_ensemble'):
        cfg[k] = default(cfg[k], preset[k])
    cfg['out_dir'] = default(out_dir, default(preset['out_dir'], f'runs/play2perfect_supermimic_alt_{cfg["policy_opt_method"]}'))

    alt = cfg['num_cycles'] > 1
    cfg['critic_state_noise'] = default(critic_state_noise, 0.025 if alt else 0.0)
    cfg['hpo_critic_target_ev'] = default(hpo_critic_target_ev, 0.75 if alt else None)
    cfg['hpo_wm_updates'] = default(hpo_wm_updates, default(preset['hpo_wm_updates'], 12 if alt else 6))
    cfg['hpo_wm_replay_ratio'] = default(hpo_wm_replay_ratio, default(preset['hpo_wm_replay_ratio'], 0.5 if alt else 0.0))

    if use_vision or blind:
        return _run_asymmetric_vision(cfg)

    runner = Play2PerfectRunner(cfg)
    return runner.run()


if __name__ == '__main__':
    fire.Fire(train, serialize = lambda _: '')
