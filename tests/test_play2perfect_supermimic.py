"""Unit and integration tests for 29-DoF Play2Perfect + Alternating SuperMimic v0.3.1."""

from __future__ import annotations

import numpy as np
import torch
from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer

from play2perfect_core import TOOL_TYPES
from selfplay2perfect.envs.play2perfect_dex import (
    DIM_ACTION,
    DIM_OBS,
    DIM_PHYS,
    DIM_STATE,
    NUM_FINGERS,
    SL_GOAL,
    SL_TOOL,
    Play2PerfectDexEnv,
    Play2PerfectReward,
    play_state_to_obs,
    rot6d_to_mat_torch,
)
from selfplay2perfect.play_supermimic import (
    Play2PerfectDeployPolicy,
    build_play2perfect_supermimic,
    evaluate_play2perfect,
)


def test_dex_env_29dof_all_12_tools_and_goal_chaining():
    env = Play2PerfectDexEnv(
        num_envs = 12,
        families = TOOL_TYPES,
        split = 'train',
        use_sim2real = True,
        max_steps = 20,
        balanced_eval = True,
        seed = 0,
    )
    assert env.states.shape == (12, DIM_STATE)
    assert len(set(env.slot_family)) == 12

    for _ in range(5):
        act = np.random.default_rng(1).uniform(-0.3, 0.3, size = (12, DIM_ACTION)).astype(np.float32)
        ns, nc, term, trunc, info = env.step(act, auto_reset = True)
        assert ns.shape == (12, DIM_STATE)
        assert nc.shape == (12, NUM_FINGERS)
        assert np.all(np.isfinite(ns))
        assert np.all(np.isfinite(info['kp_error']))
        assert np.all(info['rot_error_deg'] >= 0.0)


def test_obs_and_reward_differentiable_and_orthonormal():
    s = torch.randn(4, DIM_STATE, requires_grad = True)
    obs = play_state_to_obs(s)
    assert obs.shape == (4, DIM_OBS)

    R = rot6d_to_mat_torch(s[:, 63:69])
    eye = torch.eye(3).expand(4, 3, 3)
    assert torch.allclose(R.transpose(-1, -2) @ R, eye, atol = 1e-4)

    rew_fn = Play2PerfectReward()
    acts = torch.randn(4, DIM_ACTION, requires_grad = True)
    r = rew_fn(s, actions = acts)
    assert r.shape == (4,)
    r.sum().backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()
    assert acts.grad is not None and torch.isfinite(acts.grad).all()
    # Deployable obs must NOT depend on privileged object velocity or tool_priv
    s2 = s.detach().clone()
    s2[:, 69:75] += 5.0   # obj_vel
    s2[:, 95:99] += 5.0   # tool_priv
    assert torch.allclose(play_state_to_obs(s.detach()), play_state_to_obs(s2))


def test_goal_invariant_world_model_and_alternating_supermimic_hpo_cycle():
    torch.manual_seed(0)
    num_envs = 4
    env = Play2PerfectDexEnv(num_envs = num_envs, families = ('hammer', 'wrench'), split = 'train', max_steps = 24, seed = 0)
    stack = build_play2perfect_supermimic(
        obs_window = 2,
        action_window = 2,
        actor_hiddens = (64, 64),
        wm_hiddens = (64, 64),
        critic_hiddens = (64, 64),
        num_ensemble = 2,
        device = 'cpu',
    )
    sm = stack['supermimic']
    wm = stack['world_model']
    actor = stack['actor']
    critic = stack['critic']
    wm_trainer = stack['wm_trainer']
    relabeler = stack['relabeler']

    # 1. Verify strict goal invariance of GoalInvariantWorldModel physics predictions
    s_a = torch.as_tensor(env.states, dtype = torch.float32)
    s_b = relabeler.relabel(s_a, relabel_prob = 1.0)
    act = torch.zeros(num_envs, DIM_ACTION)
    wm.eval()
    with torch.no_grad():
        pred_a = wm(s_a, act)
        pred_b = wm(s_b, act)
    assert torch.allclose(pred_a.state[:, :DIM_PHYS], pred_b.state[:, :DIM_PHYS], atol = 1e-6)
    assert torch.allclose(pred_a.state[:, SL_GOAL], s_a[:, SL_GOAL])
    assert torch.allclose(pred_b.state[:, SL_GOAL], s_b[:, SL_GOAL])
    assert torch.allclose(pred_a.state[:, SL_TOOL], s_a[:, SL_TOOL])

    # 2. Fill StreamReplayBuffer and run Phase A (WM + BPTT with Goal Relabeling)
    buf = StreamReplayBuffer(
        num_streams = num_envs,
        capacity = 4096,
        fields = dict(
            state = ('float', DIM_STATE),
            action = ('float', DIM_ACTION),
            next_state = ('float', DIM_STATE),
            contacts = ('float', NUM_FINGERS),
            terminal = 'float',
            is_real = ('bool', (), False),
        ),
    )
    deploy = Play2PerfectDeployPolicy(actor, sm.obs_normalizer, num_envs, torch.device('cpu'), noise = 0.2)
    for _ in range(20):
        cur_s = env.states.copy()
        a_np = deploy(torch.as_tensor(cur_s), random = True).numpy()
        ns, nc, term, trunc, _ = env.step(a_np, auto_reset = True)
        buf.store_steps(state = cur_s, action = a_np, next_state = ns, contacts = nc, terminal = term.astype(np.float32), is_real = np.ones(num_envs, dtype = bool), end_episodes = term | trunc)

    sm.obs_normalizer.update(play_state_to_obs(torch.as_tensor(env.states)))
    wm_loss = wm_trainer.fit(buf, 3, batch_size = 8, horizon = 4, fields = ('state', 'action', 'next_state', 'contacts'))
    assert np.isfinite(wm_loss) and wm_loss > 0.0

    sb = buf.sample(8, horizon = 3, to_named_tuple = ('state', 'action'), device = 'cpu')
    s0 = relabeler.relabel(sb.state[:, -1], relabel_prob = 0.5)
    past_obs = play_state_to_obs(sb.state[:, :-1])
    past_act = sb.action[:, -3:-1]

    rollout = sm(s0, past_obs = past_obs, past_actions = past_act, num_rollout_timesteps = 4)
    a_loss = sm.actor_loss(
        rollout.rewards,
        pred_terminal = rollout.terminals,
        final_state = rollout.states[:, -1],
        actions = rollout.actions,
        past_actions = past_act,
        uncertainties = rollout.uncertainties,
    )
    actor.zero_grad()
    a_loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in actor.parameters() if p.grad is not None)
    assert np.isfinite(grad_norm) and grad_norm > 0.0

    c_loss = sm.critic_loss(rollout.states, rollout.rewards, pred_terminal = rollout.terminals)
    critic.zero_grad()
    c_loss.backward()
    sm.update_ema()

    # 2b. Verify first-contact anticipatory contact auxiliary head (survival-rl)
    contact_head = stack['contact_head']
    assert contact_head.first_contact is True
    cb = buf.sample(4, horizon = 2 + contact_head.horizon, to_named_tuple = ('state', 'action', 'contacts'), device = 'cpu')
    ca_loss, cc_loss, c_stats = contact_head.actor_critic_losses(sm, cb.state, cb.action, cb.contacts, t0 = 2)
    assert torch.isfinite(ca_loss) and torch.isfinite(cc_loss) and np.isfinite(c_stats.loss)
    actor.zero_grad()
    critic.zero_grad()
    contact_head.zero_grad()
    (ca_loss + cc_loss).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in critic.parameters())

    # 3. Seamless alternating handoff to Phase B: PolicyOptimizer (HPO + co-trained WM + replay)
    sm.obs_normalizer.freeze()
    sm.sync_ema_critic()
    ema_actor = EMA(actor, beta = 0.95, include_online_model = False)

    def store_po_rollout(r):
        s, a, ns = (t.detach().cpu().numpy() for t in (r.states, r.env_actions, r.next_states))
        c = r.contacts.detach().cpu().numpy()
        term = r.terminated.detach().cpu().numpy()
        done = term | r.truncated.detach().cpu().numpy()
        for t in range(s.shape[1]):
            buf.store_steps(state = s[:, t], action = a[:, t], next_state = ns[:, t], contacts = c[:, t], terminal = term[:, t].astype(np.float32), is_real = np.ones(s.shape[0], dtype = bool), end_episodes = done[:, t])

    po = sm.policy_optimizer(
        method = 'hpo',
        lr = 1e-4,
        init_action_std = 0.08,
        action_clip = (-1.0, 1.0),
        per_action_dim = True,
        epochs = 2,
        minibatch_size = 16,
        world_model_trainer = wm_trainer,
        world_model_horizon = 4,
        world_model_updates = 2,
        world_model_batch_size = 8,
        world_model_replay_fn = lambda bs, h: buf.sample(bs, horizon = h, to_named_tuple = ('state', 'action', 'next_state', 'contacts'), device = 'cpu'),
        world_model_replay_ratio = 0.5,
        on_rollout = store_po_rollout,
        sync_ema_critic = True,
    )

    def get_state():
        return env.states

    def step_env(actions):
        ns, nc, term, trunc, _ = env.step(actions.cpu().numpy(), auto_reset = True)
        return ns, None, term, trunc, dict(contacts = nc)

    po.enter_phase(lr = 1e-4, total_steps = 2, action_std = 0.08)
    po.warmup_critic(get_state, step_env, 8, num_rollouts = 1)
    stats = po.step(get_state, step_env, 8)
    assert np.isfinite(stats.actor_loss) and np.isfinite(stats.critic_loss) and np.isfinite(stats.wm_loss)
    assert stats.wm_loss > 0.0

    # 4. Return to Cycle 2 SuperMimic BPTT with KL trust-region anchor!
    po.sync_target_critic()
    ema_actor.ema_model.load_state_dict(actor.state_dict())
    kl = po.policy_kl_loss(ema_actor.ema_model, s0, past_obs = past_obs, past_actions = past_act)
    assert torch.isfinite(kl) and kl.item() >= 0.0

    # 5. Eval sanity check (100% tabletop starts)
    ev = evaluate_play2perfect(actor, sm.obs_normalizer, torch.device('cpu'), reward_fn = stack['reward_fn'], split = 'test', families = ('hammer', 'wrench'), num_episodes = 2, horizon = 8)
    assert 'ev_return' in ev and 'ev_kp_err_cm' in ev


def test_mixed_in_hand_training_resets_and_strict_tabletop_eval():
    # Training env with in_hand_frac=1.0 starts genuinely holding diverse tools above table
    train_env = Play2PerfectDexEnv(
        num_envs = 6,
        families = ('hammer', 'screwdriver', 'wrench', 'mallet', 'pipette', 'roller'),
        split = 'train',
        in_hand_frac = 1.0,
        balanced_eval = False,
        seed = 7,
    )
    obj_z = train_env.states[:, 62]
    n_c = train_env.contacts.sum(axis = -1)
    assert np.all(obj_z > 0.06), f'expected elevated in-hand tools, got z={obj_z}'
    assert np.all(n_c >= 2.0), f'expected multi-finger real contacts, got {n_c}'

    # Balanced eval env ALWAYS enforces 100% tabletop starts even if in_hand_frac > 0 is passed
    eval_env = Play2PerfectDexEnv(
        num_envs = 4,
        families = ('hammer', 'wrench'),
        split = 'test',
        in_hand_frac = 1.0,
        balanced_eval = True,
        seed = 7,
    )
    assert eval_env.in_hand_frac == 0.0
    assert np.all(eval_env.states[:, 62] < 0.06)
    train_env.close()
    eval_env.close()


def test_ppo_and_supermimic_researcher_comparison_modes(tmp_path):
    """Verify both pure PPO baseline and SuperMimic+PPO alternating modes plus comparison plotting."""
    from examples.train_play2perfect_supermimic import train as run_train
    from selfplay2perfect.play_supermimic import save_method_comparison_plot

    common = dict(
        families = ('hammer', 'wrench'),
        num_envs = 2,
        horizon = 12,
        wm_horizon = 4,
        imag_horizon = 4,
        batch_size = 8,
        minibatch_size = 8,
        buffer_capacity = 2048,
        warmup_steps = 8,
        warmup_wm_updates = 2,
        collect_steps = 4,
        wm_updates = 2,
        sm_continue_wm_updates = 2,
        policy_updates = 1,
        critic_updates = 1,
        wm_hiddens = (64, 64),
        actor_hiddens = (64, 64),
        critic_hiddens = (64, 64),
        num_ensemble = 1,
        hpo_rollout_steps = 8,
        hpo_critic_warmup = 1,
        eval_every = 1,
        hpo_eval_every = 1,
        eval_episodes = 2,
        save_video = False,
        render_every_cycle = False,
        device = 'cpu',
    )

    res_ppo = run_train(mode = 'ppo', out_dir = str(tmp_path / 'ppo'), hpo_iterations = 1, **common)
    assert res_ppo['mode'] == 'ppo' and res_ppo['policy_opt_method'] == 'ppo'
    assert (tmp_path / 'ppo' / 'metrics.json').exists()

    res_alt = run_train(
        mode = 'alternating',
        policy_opt_method = 'ppo',
        out_dir = str(tmp_path / 'alt_ppo'),
        num_cycles = 2,
        num_iterations = 1,
        sm_continue_iterations = 1,
        hpo_iterations = 1,
        **common,
    )
    assert res_alt['mode'] == 'alternating' and res_alt['policy_opt_method'] == 'ppo'
    assert (tmp_path / 'alt_ppo' / 'metrics.json').exists()

    plot_path = tmp_path / 'compare.png'
    save_method_comparison_plot(
        {'SuperMimic <-> PPO': res_alt['history'], 'Pure PPO Alone': res_ppo['history']},
        plot_path,
    )
    assert plot_path.exists() and plot_path.stat().st_size > 1000


def test_tool_and_goal_diversity_scaling_cli_params(tmp_path):
    """Verify CLI parameters cleanly scale tool counts/families and 6D goal-pose diversity."""
    import pytest
    import mujoco
    from examples.train_play2perfect_supermimic import train as run_train
    from selfplay2perfect.envs.play2perfect_dex import (
        DIM_ARM,
        LOCAL_OBJ_R,
        Q_ARM_READY,
        get_play2perfect_model_assets,
        get_reachable_goal_bank,
        get_tool_pools,
        rot6d_to_mat_np,
    )

    # 1. Scaling procedural tool pool counts cleanly per requested family
    tr_pool, te_pool = get_tool_pools(
        train_per_family = 15,
        test_per_family = 5,
        families = ('hammer', 'screwdriver', 'wrench'),
    )
    assert set(tr_pool.keys()) == {'hammer', 'screwdriver', 'wrench'}
    assert all(len(v) == 15 for v in tr_pool.values())
    assert all(len(v) == 5 for v in te_pool.values())

    # 2. Goal bank scaling: count, spatial zones, 3D volume, SO(3) orientation cap, and held-out seed
    pos_a, rot_a, zones_a = get_reachable_goal_bank(
        64,
        goal_pos_scale = 0.65,
        goal_rot_max_deg = 35.0,
        goal_zones = ('low_near', 'mid_lift'),
        seed = 101,
    )
    pos_b, rot_b, _ = get_reachable_goal_bank(
        64,
        goal_pos_scale = 0.65,
        goal_rot_max_deg = 35.0,
        goal_zones = ('low_near', 'mid_lift'),
        seed = 202,
    )
    assert pos_a.shape == (64, 3) and rot_a.shape == (64, 6)
    assert set(int(z) for z in zones_a).issubset({0, 2})
    assert not np.allclose(pos_a, pos_b)

    proto = get_play2perfect_model_assets()
    d = mujoco.MjData(proto['mjm'])
    d.qpos[:DIM_ARM] = Q_ARM_READY
    mujoco.mj_kinematics(proto['mjm'], d)
    R_ref = (d.xmat[proto['link7_bid']].reshape(3, 3) @ LOCAL_OBJ_R).astype(np.float32)
    R_goals = rot6d_to_mat_np(rot_a)
    cos_ang = np.clip((np.einsum('nij,ij->n', R_goals, R_ref) - 1.0) * 0.5, -1.0, 1.0)
    ang_deg = np.degrees(np.arccos(cos_ang))
    assert float(ang_deg.max()) <= 35.5, f'expected goal rotations <= 35deg, got max {ang_deg.max():.2f}deg'

    # 3. End-to-end CLI smoke check with num_tool_families + goal diversity scaling flags
    res = run_train(
        mode = 'supermimic',
        out_dir = str(tmp_path / 'scaled_cli'),
        num_tool_families = 3,
        train_per_family = 6,
        test_per_family = 2,
        num_goals = 32,
        eval_num_goals = 16,
        goal_zones = 'low_near,mid_lift',
        goal_pos_scale = 0.7,
        goal_rot_max_deg = 45.0,
        goal_min_chain_dist = 0.06,
        goal_seed = 111,
        eval_goal_seed = 222,
        start_xy_scale = 0.5,
        start_yaw_jitter = 0.8,
        num_envs = 2,
        num_workers = 1,
        horizon = 12,
        wm_horizon = 4,
        imag_horizon = 4,
        batch_size = 8,
        buffer_capacity = 1024,
        warmup_steps = 8,
        warmup_wm_updates = 2,
        collect_steps = 4,
        wm_updates = 2,
        policy_updates = 1,
        critic_updates = 1,
        num_iterations = 1,
        wm_hiddens = (64, 64),
        actor_hiddens = (64, 64),
        critic_hiddens = (64, 64),
        num_ensemble = 1,
        eval_every = 1,
        eval_episodes = 2,
        save_video = False,
        render_every_cycle = False,
        device = 'cpu',
    )
    cfg = res['config']
    assert len(cfg['families']) == 3
    assert cfg['train_per_family'] == 6 and cfg['test_per_family'] == 2
    assert cfg['num_goals'] == 32 and cfg['eval_num_goals'] == 16
    assert cfg['goal_zones'] == ['low_near', 'mid_lift']
    assert cfg['goal_pos_scale'] == 0.7 and cfg['goal_rot_max_deg'] == 45.0
    assert cfg['goal_seed'] == 111 and cfg['eval_goal_seed'] == 222
    assert cfg['start_xy_scale'] == 0.5 and cfg['start_yaw_jitter'] == 0.8

    # 4. Reject ambiguous --families + --num_tool_families combination
    with pytest.raises(ValueError):
        run_train(
            mode = 'supermimic',
            out_dir = str(tmp_path / 'bad'),
            families = 'hammer',
            num_tool_families = 2,
            device = 'cpu',
        )
