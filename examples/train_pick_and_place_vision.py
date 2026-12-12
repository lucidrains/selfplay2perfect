# 29-dof kuka iiwa14 + sharpa hand tabletop pick-and-place:
# learn privileged teacher (SuperMimic WM + HPO/PPO) -> distill into 3-cam VisionSimba student via x-ppo DaggerDistiller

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

from supermimic_pytorch import WelfordNormalizer

from selfplay2perfect.envs.pick_and_place_dex import (
    DEFAULT_PICK_XY_RANGE,
    DEFAULT_PLACE_XY_RANGE,
    PickPlaceDexEnv,
    PickPlaceGoalRelabeler,
    PickPlaceReward,
)
from selfplay2perfect.envs.play2perfect_dex import (
    DIM_ACTION,
    DIM_OBS,
    DIM_STATE,
    NUM_FINGERS,
    parse_csv,
    play_state_to_obs,
)
from selfplay2perfect.play_supermimic import (
    Play2PerfectActor,
    Play2PerfectDeployPolicy,
    build_play2perfect_supermimic,
    default,
    exists,
    select_device,
)
from selfplay2perfect.vision_dagger import (
    DIM_PRIV,
    VISION_IMAGE_SIZE,
    distill_vision_student,
    evaluate_policy_rollout,
    evaluate_vision_student,
    format_vision_eval,
    save_vision_comparison_plot,
    student_actor_from_config,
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

def resolve_families(families) -> tuple[str, ...]:
    return default(parse_csv(families), ('mallet',))

# teacher eval & checkpoint loading

@torch.no_grad()
def evaluate_pick_place_teacher(
    env_factory,
    actor: Play2PerfectActor,
    obs_normalizer: WelfordNormalizer,
    device: torch.device,
    *,
    reward_fn: PickPlaceReward,
    horizon: int = 100,
    clean_reset: bool = True,
    render_path: Path | None = None,
    render_label: str = 'Privileged Teacher (116-d)',
) -> dict:
    deploy_policy = None

    def step_teacher(env, states: Tensor):
        nonlocal deploy_policy
        if not exists(deploy_policy):
            deploy_policy = Play2PerfectDeployPolicy(actor, obs_normalizer, env.num_envs, device, noise = 0.)
        return deploy_policy(states), None

    with temp_eval(actor):
        return evaluate_policy_rollout(
            env_factory,
            step_teacher,
            device,
            reward_fn = reward_fn,
            horizon = horizon,
            clean_reset = clean_reset,
            render_path = render_path,
            render_label = render_label,
            render_accent = (148, 103, 189),
            render_cam_image_size = VISION_IMAGE_SIZE,
        )

def load_teacher_checkpoint(
    ckpt_path: str | Path,
    device: torch.device,
) -> tuple[Play2PerfectActor, WelfordNormalizer, dict]:
    ckpt = torch.load(ckpt_path, map_location = device, weights_only = False)
    config = ckpt.get('config', {})

    actor = Play2PerfectActor(
        obs_window = int(config.get('obs_window', 2)),
        action_window = int(config.get('action_window', 2)),
        dim_hiddens = tuple(int(hidden) for hidden in config.get('actor_hiddens', (512, 512, 256))),
    ).to(device)
    actor.load_state_dict(ckpt['actor'])
    actor.eval().requires_grad_(False)

    obs_norm = WelfordNormalizer(DIM_OBS).to(device)
    obs_norm.load_state_dict(ckpt['obs_normalizer'])
    obs_norm.freeze()
    return actor, obs_norm, ckpt

# stage 1: privileged pick-and-place teacher (SuperMimic WM + HPO/PPO)

def train_pick_place_teacher(
    *,
    out_path: Path,
    families: tuple[str, ...],
    seed: int,
    num_envs: int,
    horizon: int,
    obs_window: int,
    action_window: int,
    actor_hiddens: tuple[int, ...],
    wm_hiddens: tuple[int, ...],
    critic_hiddens: tuple[int, ...],
    num_ensemble: int,
    num_cycles: int,
    sm_iterations: int,
    sm_continue_iterations: int,
    po_method: str,
    po_iterations: int,
    po_rollout_steps: int,
    warmup_steps: int,
    warmup_wm_updates: int,
    collect_steps: int,
    wm_updates: int,
    policy_updates: int,
    critic_updates: int,
    wm_horizon: int,
    imag_horizon: int,
    batch_size: int,
    minibatch_size: int,
    buffer_capacity: int,
    in_hand_frac: float,
    goal_relabel_prob: float,
    eval_episodes: int,
    eval_every: int,
    po_eval_every: int,
    save_video: bool,
    device: str | None,
    resume_teacher: str | None = None,
    po_lr: float = 5e-5,
    po_init_std: float = 0.10,
) -> tuple[Path, dict]:
    device = select_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_path.mkdir(parents = True, exist_ok = True)

    env_kwargs = dict(
        families = families,
        max_steps = horizon,
        pick_xy_range = DEFAULT_PICK_XY_RANGE,
        place_xy_range = DEFAULT_PLACE_XY_RANGE,
    )
    train_envs = PickPlaceDexEnv(num_envs = num_envs, split = 'train', in_hand_frac = in_hand_frac, seed = seed, **env_kwargs)
    eval_env_factory = lambda: PickPlaceDexEnv(
        num_envs = eval_episodes,
        split = 'test',
        in_hand_frac = 0.,
        balanced_eval = True,
        seed = seed + 3000,
        **env_kwargs,
    )

    wm_total_steps = (
        warmup_wm_updates
        + max(1, sm_iterations) * wm_updates
        + max(0, num_cycles - 1) * sm_continue_iterations * max(1, wm_updates // 2)
        + num_cycles * po_iterations * 8
    )
    stack = build_play2perfect_supermimic(
        obs_window = obs_window,
        action_window = action_window,
        actor_hiddens = actor_hiddens,
        wm_hiddens = wm_hiddens,
        critic_hiddens = critic_hiddens,
        num_ensemble = num_ensemble,
        epistemic_penalty_weight = 0.10,
        action_smoothness_weight = 0.03,
        critic_state_noise = 0.02,
        risk_aversion = 0.20,
        discount_factor = 0.985,
        wm_lr = 5e-4,
        wm_lr_end = 1e-4,
        wm_weight_decay = 1e-2,
        wm_total_steps = wm_total_steps,
        device = device,
    )
    actor = stack['actor']
    world_model = stack['world_model']
    critic = stack['critic']
    supermimic = stack['supermimic']
    wm_trainer = stack['wm_trainer']

    reward_fn = PickPlaceReward().to(device)
    supermimic.reward_fn = reward_fn
    relabeler = PickPlaceGoalRelabeler(DEFAULT_PLACE_XY_RANGE, device = device)

    ema_actor = EMA(actor, beta = 0.96, include_online_model = False, update_after_step = 0, update_every = 1).to(device)
    critic_optim = AdamW(critic.parameters(), lr = 3e-4, weight_decay = 1e-5)
    deploy = Play2PerfectDeployPolicy(actor, supermimic.obs_normalizer, num_envs, device, noise = 0.20)

    buffer = StreamReplayBuffer(
        num_streams = num_envs,
        capacity = int(buffer_capacity),
        fields = dict(
            state = ('float', DIM_STATE),
            action = ('float', DIM_ACTION),
            next_state = ('float', DIM_STATE),
            contacts = ('float', NUM_FINGERS),
            terminal = 'float',
            truncated = 'float',
        ),
    )
    recent_mix = [(0.55, dict(max_age = max(30_000, num_envs * 1200))), (0.45, dict())]
    wm_fit_kwargs = dict(
        batch_size = batch_size,
        horizon = wm_horizon,
        fields = ('state', 'action', 'next_state', 'contacts'),
        sample_kwargs = dict(mixture = recent_mix),
    )

    teacher_config = dict(
        task = 'pick_and_place',
        families = list(families),
        obs_window = obs_window,
        action_window = action_window,
        actor_hiddens = list(actor_hiddens),
        horizon = horizon,
        pick_xy_range = [list(bounds) for bounds in DEFAULT_PICK_XY_RANGE],
        place_xy_range = [list(bounds) for bounds in DEFAULT_PLACE_XY_RANGE],
    )
    best_ckpt_path = out_path / 'teacher_best.pt'
    history = []
    total_steps = 0
    best_score = -float('inf')
    start_time = time.perf_counter()

    def save_teacher(eval_actor: Module, extra: dict = dict()):
        torch.save(dict(
            actor = eval_actor.state_dict(),
            obs_normalizer = supermimic.obs_normalizer.state_dict(),
            critic = critic.state_dict(),
            world_model = world_model.state_dict(),
            config = teacher_config,
            history = history,
            **extra,
        ), best_ckpt_path)

    def collect(num_steps: int, *, random: bool = False, noise: float = 0.18):
        nonlocal total_steps
        deploy.noise = noise

        with temp_eval(actor), torch.no_grad():
            for _ in range(num_steps):
                curr_states = train_envs.states.copy()
                curr_states_tensor = as_tensor(curr_states, device = device)

                if not random:
                    supermimic.obs_normalizer.init_stats(play_state_to_obs(curr_states_tensor))

                actions_np = deploy(curr_states_tensor, random = random).cpu().numpy()
                next_states, next_contacts, terminated, truncated, _ = train_envs.step(actions_np, auto_reset = True)
                done = terminated | truncated

                buffer.store_steps(
                    state = curr_states,
                    action = actions_np,
                    next_state = next_states,
                    contacts = next_contacts,
                    terminal = terminated.astype(np.float32),
                    truncated = truncated.astype(np.float32),
                    end_episodes = done,
                )
                total_steps += num_envs

                if done.any():
                    deploy.reset(as_tensor(done, device = device))

    def store_po_rollout(rollout):
        states = rollout.states.detach().cpu().numpy()
        actions = rollout.env_actions.detach().cpu().numpy()
        next_states = rollout.next_states.detach().cpu().numpy()
        contacts = (
            rollout.contacts.detach().cpu().numpy()
            if exists(rollout.contacts)
            else np.zeros((*states.shape[:2], NUM_FINGERS), dtype = np.float32)
        )
        terminated = rollout.terminated.detach().cpu().numpy()
        truncated = rollout.truncated.detach().cpu().numpy() if exists(rollout.truncated) else np.zeros_like(terminated)
        done = terminated | truncated

        for step in range(states.shape[1]):
            buffer.store_steps(
                state = states[:, step],
                action = actions[:, step],
                next_state = next_states[:, step],
                contacts = contacts[:, step],
                terminal = terminated[:, step].astype(np.float32),
                truncated = truncated[:, step].astype(np.float32),
                end_episodes = done[:, step],
            )

    def step_env(actions: Tensor):
        nonlocal total_steps
        next_states, next_contacts, terminated, truncated, _ = train_envs.step(actions.cpu().numpy(), auto_reset = True)
        total_steps += num_envs
        return next_states, None, terminated, truncated, dict(contacts = next_contacts)

    def record_eval(phase: str, cycle: int, eval_actor: Module, wm_loss: float = 0.) -> dict:
        nonlocal best_score

        eval_metrics = evaluate_pick_place_teacher(
            eval_env_factory,
            eval_actor,
            supermimic.obs_normalizer,
            device,
            reward_fn = reward_fn,
            horizon = horizon,
        )
        entry = dict(
            phase = phase,
            cycle = cycle,
            env_steps = int(total_steps),
            elapsed_s = round(time.perf_counter() - start_time, 1),
            wm_loss = round(float(wm_loss), 5),
            **eval_metrics,
        )
        history.append(entry)

        score = eval_metrics['ev_success_pct'] * 3. + eval_metrics['ev_return']
        if score > best_score:
            best_score = score
            save_teacher(eval_actor, extra = dict(best = eval_metrics))

        tqdm.write(
            f'[Teacher {phase:10s} c{cycle}] steps {total_steps:6d} | '
            f'{format_vision_eval(eval_metrics)} | pos {eval_metrics["ev_pos_err_cm"]:4.1f}cm | '
            f'wm {wm_loss:.4f} | {entry["elapsed_s"]:5.1f}s'
        )
        return eval_metrics

    tqdm.write(f'[Teacher Pick&Place] device={device} | envs={num_envs} | families={families} | cycles={num_cycles} ({po_method.upper()})')

    wm_loss = 0.
    if exists(resume_teacher):
        resume_ckpt = torch.load(resume_teacher, map_location = device, weights_only = False)
        actor.load_state_dict(resume_ckpt['actor'])
        ema_actor.ema_model.load_state_dict(resume_ckpt['actor'])
        supermimic.obs_normalizer.load_state_dict(resume_ckpt['obs_normalizer'])
        supermimic.obs_normalizer.freeze()

        if 'critic' in resume_ckpt:
            critic.load_state_dict(resume_ckpt['critic'])
            supermimic.sync_ema_critic()
        if 'world_model' in resume_ckpt:
            world_model.load_state_dict(resume_ckpt['world_model'])
        if 'history' in resume_ckpt:
            history = list(resume_ckpt['history'])
            total_steps = int(history[-1]['env_steps']) if history else 0

        record_eval('resume', 0, actor)
    else:
        collect(warmup_steps, random = True, noise = 0.22)
        warmup_sample = buffer.sample(min(4096, total_steps), fields = ('state',), device = device)['state']
        supermimic.obs_normalizer.update(play_state_to_obs(warmup_sample))
        supermimic.obs_normalizer.freeze()
        if sm_iterations > 0:
            wm_loss = wm_trainer.fit(buffer, warmup_wm_updates, **wm_fit_kwargs)

    policy_opt = None
    seed_horizon = max(obs_window, action_window + 1)
    critic_horizon = min(20, wm_horizon) if horizon <= 24 else 20

    def ensure_policy_opt():
        nonlocal policy_opt
        if exists(policy_opt):
            return policy_opt

        use_wm = sm_iterations > 0 or (num_cycles > 1 and sm_continue_iterations > 0)
        replay_fn = (
            lambda sample_batch_size, sample_horizon: buffer.sample(
                sample_batch_size,
                horizon = sample_horizon,
                to_named_tuple = ('state', 'action', 'next_state', 'contacts'),
                mixture = recent_mix,
                device = device,
            )
        ) if use_wm else None

        policy_opt = supermimic.policy_optimizer(
            method = po_method,
            lr = po_lr,
            lr_end = po_lr * 0.15,
            total_steps = max(1, po_iterations),
            critic_lr = 3e-4,
            init_action_std = po_init_std,
            min_action_std = 0.03,
            max_action_std = 0.30,
            action_clip = (-1., 1.),
            eps_clip = 0.18,
            per_action_dim = True,
            entropy_weight = 2e-4,
            epochs = 4,
            minibatch_size = minibatch_size,
            world_model_trainer = wm_trainer if use_wm else None,
            world_model_horizon = wm_horizon,
            world_model_updates = 8 if use_wm else 0,
            world_model_batch_size = batch_size,
            world_model_replay_fn = replay_fn,
            world_model_replay_ratio = 0.5 if use_wm else 0.,
            on_rollout = store_po_rollout if use_wm else None,
            sync_ema_critic = True,
        )
        return policy_opt

    try:
        for cycle in range(1, num_cycles + 1):
            is_first = cycle == 1
            train_envs.in_hand_frac = float(in_hand_frac * (0.5 ** (cycle - 1))) if cycle < num_cycles else 0.

            sm_iters = sm_iterations if is_first else sm_continue_iterations
            if sm_iters > 0:
                if not is_first:
                    supermimic.obs_normalizer.freeze()
                    supermimic.sync_ema_critic()
                    ema_actor.ema_model.load_state_dict(actor.state_dict())
                    train_envs.reset_all()
                    deploy.reset()
                    collect(max(wm_horizon, collect_steps), noise = 0.07)
                    wm_loss = wm_trainer.fit(buffer, max(8, wm_updates), **wm_fit_kwargs)
                    ensure_policy_opt()

                actor_lr = 5e-4 if is_first else 8e-5 * (0.85 ** max(0, cycle - 2))
                kl_weight = 0. if is_first else 1.
                lr_warmup = 0 if is_first else min(8, sm_iters * policy_updates)

                actor_optim = AdamW(actor.parameters(), lr = actor_lr, betas = (0.9, 0.95), weight_decay = 1e-5)
                actor_scheduler = CosineAnnealingLR(
                    actor_optim,
                    T_max = max(1, sm_iters * policy_updates - lr_warmup),
                    eta_min = actor_lr * 0.15,
                )
                best_phase_score = -float('inf')
                best_phase_state_dict = None
                sm_step = 0
                last_eval = record_eval('supermimic', cycle, ema_actor.ema_model, wm_loss) if is_first else None

                pbar = tqdm(range(1, sm_iters + 1), desc = f'Teacher SM c{cycle}', dynamic_ncols = True)
                for iteration in pbar:
                    progress = (iteration - 1) / max(1, sm_iters - 1)
                    explore_noise = 0.07 if not is_first else 0.22 + (0.06 - 0.22) * progress
                    collect(collect_steps, noise = explore_noise)

                    num_wm_updates = wm_updates if is_first else max(8, wm_updates // 2)
                    wm_loss = wm_trainer.fit(buffer, num_wm_updates, **wm_fit_kwargs)

                    actor.train()
                    critic.train()
                    risk_aversion = 0. if not is_first else 0.20 * 0.5 * (1. + math.cos(math.pi * progress))

                    for _ in range(policy_updates):
                        sm_step += 1
                        if lr_warmup > 0 and sm_step <= lr_warmup:
                            for param_group in actor_optim.param_groups:
                                param_group['lr'] = actor_lr * (sm_step / lr_warmup)

                        seed_batch = buffer.sample(
                            batch_size,
                            horizon = seed_horizon,
                            mixture = recent_mix,
                            to_named_tuple = ('state', 'action'),
                            device = device,
                        )
                        relabeled = relabeler.relabel(seed_batch.state, goal_relabel_prob)
                        init_state = relabeled[:, -1]
                        past_obs = play_state_to_obs(relabeled[:, :-1])
                        past_actions = seed_batch.action[:, -(action_window + 1):-1]

                        rollout = supermimic(
                            init_state,
                            past_obs = past_obs,
                            past_actions = past_actions,
                            num_rollout_timesteps = imag_horizon,
                            update_normalizer = False,
                        )
                        with torch.no_grad(), frozen(supermimic.target_critic, eval = True):
                            baseline_value = supermimic.target_critic(init_state)

                        actor_loss = supermimic.actor_loss(
                            rollout.rewards,
                            pred_terminal = rollout.terminals,
                            final_state = rollout.states[:, -1],
                            actions = rollout.actions,
                            past_actions = past_actions,
                            uncertainties = rollout.uncertainties,
                            baseline_value = baseline_value,
                            risk_aversion = risk_aversion,
                        )
                        if kl_weight > 0.:
                            kl_loss = policy_opt.policy_kl_loss(ema_actor.ema_model, init_state, past_obs = past_obs, past_actions = past_actions)
                            actor_loss = actor_loss + kl_weight * kl_loss / DIM_ACTION

                        actor_optim.zero_grad(set_to_none = True)
                        actor_loss.backward()
                        clip_grad_norm_(actor.parameters(), 2.)
                        actor_optim.step()
                        if sm_step > lr_warmup:
                            actor_scheduler.step()
                        ema_actor.update()

                        for critic_step in range(critic_updates):
                            if is_first and critic_step % 2 == 0:
                                critic_loss = supermimic.critic_loss(
                                    rollout.states,
                                    rollout.rewards,
                                    pred_terminal = rollout.terminals,
                                    lam = 0.95,
                                )
                            else:
                                replay_batch = buffer.sample(
                                    batch_size,
                                    horizon = critic_horizon,
                                    max_age = 20_000,
                                    fallback_on_empty = True,
                                    to_named_tuple = ('state', 'action', 'next_state', 'terminal', 'truncated'),
                                    device = device,
                                )
                                with torch.no_grad():
                                    replay_rewards = reward_fn(replay_batch.next_state, actions = replay_batch.action)

                                critic_states = torch.cat((replay_batch.state, replay_batch.next_state[:, -1:]), dim = 1)
                                critic_loss = supermimic.critic_loss(
                                    critic_states,
                                    replay_rewards,
                                    pred_terminal = replay_batch.terminal,
                                    truncated = replay_batch.truncated,
                                    lam = 0.95,
                                )

                            critic_optim.zero_grad(set_to_none = True)
                            critic_loss.backward()
                            clip_grad_norm_(critic.parameters(), 1.)
                            critic_optim.step()
                            supermimic.update_ema()

                    if iteration % eval_every == 0 or iteration == sm_iters:
                        last_eval = record_eval('supermimic', cycle, ema_actor.ema_model, wm_loss)
                        score = last_eval['ev_success_pct'] * 3. + last_eval['ev_return']
                        if score > best_phase_score:
                            best_phase_score = score
                            best_phase_state_dict = clone_state_dict(ema_actor.ema_model)

                    if exists(last_eval):
                        pbar.set_postfix(
                            steps = f'{total_steps / 1000:.1f}k',
                            ret = f'{last_eval["ev_return"]:.1f}',
                            succ = f'{last_eval["ev_success_pct"]:.0f}%',
                        )
                pbar.close()

                if exists(best_phase_state_dict):
                    load_state_dict(actor, best_phase_state_dict, device)
                else:
                    actor.load_state_dict(ema_actor.ema_model.state_dict())

                ema_actor.ema_model.load_state_dict(actor.state_dict())
                supermimic.sync_ema_critic()

            if po_iterations > 0:
                policy_opt = ensure_policy_opt()
                train_envs.in_hand_frac = 0. if cycle == num_cycles else float(train_envs.in_hand_frac * 0.5)
                phase_po_lr = po_lr * (0.85 ** (cycle - 1))

                policy_opt.enter_phase(
                    lr = phase_po_lr,
                    lr_end = phase_po_lr * 0.15,
                    total_steps = po_iterations,
                    action_std = po_init_std,
                    reset_actor_optimizer = True,
                    reset_critic_optimizer = False,
                )
                train_envs.reset_all()
                policy_opt.warmup_critic(
                    lambda: train_envs.states,
                    step_env,
                    po_rollout_steps,
                    num_rollouts = 4,
                    min_rollouts = 1,
                    target_ev = 0.75,
                    verbose = False,
                )

                best_po_score = -float('inf')
                best_po_state_dict = clone_state_dict(actor)
                last_eval = None

                pbar = tqdm(range(1, po_iterations + 1), desc = f'Teacher {po_method.upper()} c{cycle}', dynamic_ncols = True)
                for po_iter in pbar:
                    stats = policy_opt.step(lambda: train_envs.states, step_env, po_rollout_steps)
                    wm_loss = stats.wm_loss if stats.wm_loss > 0. else wm_loss

                    if po_iter % po_eval_every == 0 or po_iter == po_iterations:
                        last_eval = record_eval(po_method, cycle, actor, wm_loss)
                        score = last_eval['ev_success_pct'] * 3. + last_eval['ev_return']
                        if score > best_po_score:
                            best_po_score = score
                            best_po_state_dict = clone_state_dict(actor)

                    if exists(last_eval):
                        pbar.set_postfix(
                            steps = f'{total_steps / 1000:.1f}k',
                            ret = f'{last_eval["ev_return"]:.1f}',
                            succ = f'{last_eval["ev_success_pct"]:.0f}%',
                        )
                pbar.close()

                load_state_dict(actor, best_po_state_dict, device)
                policy_opt.sync_target_critic()
                ema_actor.ema_model.load_state_dict(actor.state_dict())
    finally:
        train_envs.close()

    actor, obs_norm, _ = load_teacher_checkpoint(best_ckpt_path, device)
    final_eval = evaluate_pick_place_teacher(
        eval_env_factory,
        actor,
        obs_norm,
        device,
        reward_fn = reward_fn,
        horizon = horizon,
        render_path = (out_path / 'pick_place_teacher.mp4') if save_video else None,
        render_label = f'Privileged Teacher ({total_steps // 1000}k)',
    )
    save_teacher(actor, extra = dict(final = final_eval, total_steps = int(total_steps)))

    summary = dict(
        config = teacher_config,
        total_steps = int(total_steps),
        total_s = round(time.perf_counter() - start_time, 1),
        final = final_eval,
        history = history,
    )
    (out_path / 'metrics_teacher.json').write_text(json.dumps(summary, indent = 2))
    tqdm.write(f'[DONE Teacher] steps={total_steps:,} | {format_vision_eval(final_eval)} | ckpt={best_ckpt_path}')
    return best_ckpt_path, final_eval

# cli entrypoint: teacher -> 3-cam VisionSimba DAgger -> blind control & causal ablation

def run(
    out_dir: str = 'runs/pick_place_vision',
    families: tuple[str, ...] | str = ('mallet',),
    seed: int = 42,
    # stage 1: privileged teacher
    teacher_ckpt: str | None = None,
    resume_teacher: str | None = None,
    po_lr: float = 5e-5,
    po_init_std: float = 0.10,
    num_envs: int = 16,
    horizon: int = 100,
    obs_window: int = 2,
    action_window: int = 2,
    actor_hiddens: tuple[int, ...] = (512, 512, 256),
    wm_hiddens: tuple[int, ...] = (512, 512, 512),
    critic_hiddens: tuple[int, ...] = (512, 512),
    num_ensemble: int = 2,
    num_cycles: int = 2,
    sm_iterations: int = 25,
    sm_continue_iterations: int = 12,
    po_method: str = 'hpo',
    po_iterations: int = 24,
    po_rollout_steps: int = 96,
    warmup_steps: int = 160,
    warmup_wm_updates: int = 240,
    collect_steps: int = 36,
    wm_updates: int = 20,
    policy_updates: int = 8,
    critic_updates: int = 6,
    wm_horizon: int = 16,
    imag_horizon: int = 16,
    batch_size: int = 256,
    minibatch_size: int = 256,
    buffer_capacity: int = 160_000,
    in_hand_frac: float = 0.35,
    goal_relabel_prob: float = 0.50,
    eval_episodes: int = 16,
    eval_every: int = 5,
    po_eval_every: int = 6,
    # stage 2: 3-cam VisionSimba student DAgger (x-mlps-pytorch + x-ppo)
    distill_vision: bool = True,
    vision_ckpt: str | None = None,
    vision_window: int = 2,
    vision_image_size: int = VISION_IMAGE_SIZE,
    vision_dim: int = 48,
    vision_depth: int = 2,
    vision_dim_proj: int = 24,
    vision_dim_out: int = 128,
    vision_downsample_factor: int = 8,
    vision_share_params: bool = False,
    vision_view_embed_mode: str = 'film',
    vision_combine_views: str = 'concat',
    student_hiddens: tuple[int, ...] = (512, 512, 256),
    dagger_num_envs: int = 16,
    dagger_bc_steps: int = 120,
    dagger_bc_epochs: int = 12,
    dagger_iters: int = 14,
    dagger_rollout_steps: int = 100,
    dagger_epochs: int = 2,
    dagger_batch_size: int = 128,
    dagger_max_samples: int = 12_288,
    dagger_buffer_size: int = 24_000,
    dagger_lr: float = 3e-4,
    dagger_lr_end: float = 3e-5,
    dagger_aux_priv_weight: float = 0.5,
    dagger_rep_align_weight: float = 0.25,
    dagger_eval_every: int = 2,
    # stage 3: controls & causal vision ablation
    blind_student: bool = False,
    run_blind_control: bool = False,
    run_causal_ablation: bool = True,
    save_video: bool = True,
    device: str | None = None,
) -> dict:
    device = select_device(device)
    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)
    tool_families = resolve_families(families)
    reward_fn = PickPlaceReward().to(device)

    if exists(teacher_ckpt):
        ckpt_path = Path(teacher_ckpt)
        assert ckpt_path.exists(), f'teacher_ckpt not found: {ckpt_path}'

        teacher_actor, teacher_obs_norm, ckpt_data = load_teacher_checkpoint(ckpt_path, device)
        teacher_config = ckpt_data.get('config', {})
        tool_families = tuple(teacher_config.get('families', tool_families))
        obs_window = int(teacher_config.get('obs_window', obs_window))
        action_window = int(teacher_config.get('action_window', action_window))
        horizon = int(teacher_config.get('horizon', horizon))

        eval_env_factory = lambda: PickPlaceDexEnv(
            num_envs = eval_episodes,
            families = tool_families,
            split = 'test',
            max_steps = horizon,
            in_hand_frac = 0.,
            balanced_eval = True,
            seed = seed + 3000,
        )
        teacher_eval = evaluate_pick_place_teacher(eval_env_factory, teacher_actor, teacher_obs_norm, device, reward_fn = reward_fn, horizon = horizon)
        tqdm.write(f'[Loaded Teacher] {format_vision_eval(teacher_eval)} | ckpt={ckpt_path}')
    else:
        ckpt_path, teacher_eval = train_pick_place_teacher(
            out_path = out_path,
            families = tool_families,
            seed = seed,
            num_envs = num_envs,
            horizon = horizon,
            obs_window = obs_window,
            action_window = action_window,
            actor_hiddens = actor_hiddens,
            wm_hiddens = wm_hiddens,
            critic_hiddens = critic_hiddens,
            num_ensemble = num_ensemble,
            num_cycles = num_cycles,
            sm_iterations = sm_iterations,
            sm_continue_iterations = sm_continue_iterations,
            po_method = po_method,
            po_iterations = po_iterations,
            po_rollout_steps = po_rollout_steps,
            warmup_steps = warmup_steps,
            warmup_wm_updates = warmup_wm_updates,
            collect_steps = collect_steps,
            wm_updates = wm_updates,
            policy_updates = policy_updates,
            critic_updates = critic_updates,
            wm_horizon = wm_horizon,
            imag_horizon = imag_horizon,
            batch_size = batch_size,
            minibatch_size = minibatch_size,
            buffer_capacity = buffer_capacity,
            in_hand_frac = in_hand_frac,
            goal_relabel_prob = goal_relabel_prob,
            eval_episodes = eval_episodes,
            eval_every = eval_every,
            po_eval_every = po_eval_every,
            save_video = save_video,
            device = str(device),
            resume_teacher = resume_teacher,
            po_lr = po_lr,
            po_init_std = po_init_std,
        )
        teacher_actor, teacher_obs_norm, _ = load_teacher_checkpoint(ckpt_path, device)

    result: dict = dict(teacher_ckpt = str(ckpt_path), teacher_ev = teacher_eval)
    if not distill_vision:
        return result

    train_env_factory = lambda: PickPlaceDexEnv(
        num_envs = dagger_num_envs,
        families = tool_families,
        split = 'train',
        max_steps = horizon,
        in_hand_frac = 0.,
        balanced_eval = False,
        seed = seed + 100,
    )
    eval_env_factory = lambda: PickPlaceDexEnv(
        num_envs = eval_episodes,
        families = tool_families,
        split = 'test',
        max_steps = horizon,
        in_hand_frac = 0.,
        balanced_eval = True,
        seed = seed + 3000,
    )

    dagger_kwargs = dict(
        teacher_actor = teacher_actor,
        teacher_obs_norm = teacher_obs_norm,
        train_env_factory = train_env_factory,
        eval_env_factory = eval_env_factory,
        reward_fn = reward_fn,
        teacher_eval = teacher_eval,
        seed = seed,
        obs_window = obs_window,
        action_window = action_window,
        vision_window = vision_window,
        include_goal = False,
        vision_image_size = vision_image_size,
        vision_dim = vision_dim,
        vision_depth = vision_depth,
        vision_dim_proj = vision_dim_proj,
        vision_dim_out = vision_dim_out,
        vision_downsample_factor = vision_downsample_factor,
        vision_share_params = vision_share_params,
        vision_view_embed_mode = vision_view_embed_mode,
        vision_combine_views = vision_combine_views,
        student_hiddens = student_hiddens,
        dagger_bc_steps = dagger_bc_steps,
        dagger_bc_epochs = dagger_bc_epochs,
        dagger_iters = dagger_iters,
        dagger_rollout_steps = dagger_rollout_steps,
        dagger_epochs = dagger_epochs,
        dagger_batch_size = dagger_batch_size,
        dagger_max_samples = dagger_max_samples,
        dagger_buffer_size = dagger_buffer_size,
        dagger_lr = dagger_lr,
        dagger_lr_end = dagger_lr_end,
        dagger_aux_priv_weight = dagger_aux_priv_weight,
        dagger_rep_align_weight = dagger_rep_align_weight,
        dagger_eval_every = dagger_eval_every,
        eval_horizon = horizon,
        save_video = save_video,
        device = device,
    )

    if exists(vision_ckpt):
        vision_ckpt_path = Path(vision_ckpt)
        assert vision_ckpt_path.exists(), f'vision_ckpt not found: {vision_ckpt_path}'

        vision_ckpt_data = torch.load(vision_ckpt_path, map_location = device, weights_only = False)
        vision_metrics_path = vision_ckpt_path.parent / 'metrics_vision_dagger.json'
        vision_history = (
            json.loads(vision_metrics_path.read_text())['history']
            if vision_metrics_path.exists()
            else vision_ckpt_data.get('history', [])
        )
        vision_result = dict(
            best_ckpt = str(vision_ckpt_path),
            history = vision_history,
            env_steps = int(vision_ckpt_data.get('env_steps', 0)),
        )
    else:
        subdir = 'blind_dagger' if blind_student else 'vision_dagger'
        vision_result = distill_vision_student(out_dir = out_path / subdir, blind_student = blind_student, **dagger_kwargs)

    result['blind_dagger' if blind_student else 'vision_dagger'] = vision_result

    if blind_student:
        return result

    blind_result = (
        distill_vision_student(out_dir = out_path / 'blind_dagger', blind_student = True, **dagger_kwargs)
        if run_blind_control else None
    )
    if exists(blind_result):
        result['blind_dagger'] = blind_result

    if run_causal_ablation and Path(vision_result['best_ckpt']).exists():
        vision_ckpt_data = torch.load(vision_result['best_ckpt'], map_location = device, weights_only = False)
        student = student_actor_from_config(vision_ckpt_data['student_cfg']).to(device)
        student.load_state_dict(vision_ckpt_data['student'])
        student.eval()

        priv_norm = WelfordNormalizer(DIM_PRIV).to(device)
        priv_norm.load_state_dict(vision_ckpt_data['priv_norm'])
        priv_norm.freeze()

        eval_kwargs = dict(
            reward_fn = reward_fn,
            teacher_actor = teacher_actor,
            teacher_obs_norm = teacher_obs_norm,
            priv_norm = priv_norm,
            horizon = horizon,
        )
        live_eval = evaluate_vision_student(
            eval_env_factory,
            student,
            device,
            camera_mode = 'live',
            render_path = (out_path / 'vision_dagger' / 'pick_place_vision_dagger.mp4') if save_video else None,
            render_label = f'VisionSimba 3-Cam ({int(vision_ckpt_data.get("env_steps", 0)) // 1000}k)',
            **eval_kwargs,
        )
        blackout_eval = evaluate_vision_student(eval_env_factory, student, device, camera_mode = 'blackout', **eval_kwargs)
        frozen_eval = evaluate_vision_student(eval_env_factory, student, device, camera_mode = 'freeze_t0', **eval_kwargs)

        ablation = dict(
            teacher = teacher_eval,
            live = live_eval,
            blackout = blackout_eval,
            freeze_t0 = frozen_eval,
        )
        if exists(blind_result) and exists(blind_result.get('best_final')):
            ablation['blind'] = blind_result['best_final']
        result['causal_ablation'] = ablation

        blind_line = f'\n  Blind Proprio-Only Control     : {format_vision_eval(ablation["blind"])}' if 'blind' in ablation else ''
        tqdm.write(
            '[Causal Vision Ablation]\n'
            f'  Privileged Teacher (116-d)     : {format_vision_eval(teacher_eval)}\n'
            f'  3-Cam VisionSimba (Live)       : {format_vision_eval(live_eval)}\n'
            f'  3-Cam VisionSimba (Blackout)   : {format_vision_eval(blackout_eval)}\n'
            f'  3-Cam VisionSimba (Frozen t=0) : {format_vision_eval(frozen_eval)}'
            + blind_line
        )

        ablation_bars = [
            ('Privileged\nTeacher', teacher_eval, '#9467bd'),
            ('VisionSimba\n3-Cam Live', live_eval, '#17becf'),
            ('VisionSimba\nBlackout', blackout_eval, '#d62728'),
            ('VisionSimba\nFrozen t=0', frozen_eval, '#ff7f0e'),
            *( [('Blind\nProprio Only', ablation['blind'], '#7f7f7f')] if 'blind' in ablation else [] ),
        ]
        save_vision_comparison_plot(
            vision_result['history'],
            blind_result['history'] if exists(blind_result) else None,
            ablation_bars,
            teacher_eval,
            out_path / 'vision_dagger_comparison.png',
        )
        (out_path / 'causal_ablation.json').write_text(json.dumps(ablation, indent = 2))

    return result

if __name__ == '__main__':
    fire.Fire(run, serialize = lambda _: '')
