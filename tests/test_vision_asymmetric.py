from __future__ import annotations

import mujoco
import numpy as np
import pytest
import torch

from selfplay2perfect import (
    AnticipatoryContactHead,
    DIM_PROPRIO,
    DIM_PROPRIO_WITH_GOAL,
    DIM_SCENE,
    VISION_NUM_VIEWS,
    AsymmetricVisionPolicyOptimizer,
    MultiViewWorkspaceRenderer,
    PickPlaceDexEnv,
    PickPlaceGoalRelabeler,
    PickPlaceReward,
    Play2PerfectCritic,
    Play2PerfectDexEnv,
    Play2PerfectVisionActor,
    Play2PerfectVisionDeployPolicy,
    assemble_actor_obs,
    play_state_to_obs,
    play_state_to_proprio,
    play_state_to_scene,
    scene_reconstruction_loss,
)
from selfplay2perfect.envs.play2perfect_dex import DIM_ACTION, DIM_OBS, DIM_STATE

def test_pick_place_env_reward_and_unprivileged_scene_assembly():
    env = PickPlaceDexEnv(num_envs = 4, families = ('mallet', 'hammer'), max_steps = 20, seed = 0)
    try:
        assert env.states.shape == (4, DIM_STATE)
        obj_xy = env.states[:, 60:62]
        goal_xy = env.states[:, 80:82]
        assert np.all(obj_xy[:, 0] < 0.) and np.all(goal_xy[:, 0] > 0.)
        assert np.all(np.linalg.norm(obj_xy - goal_xy, axis = -1) > 0.10)

        # differentiable reward

        states = torch.tensor(env.states, dtype = torch.float32, requires_grad = True)
        actions = torch.zeros((4, DIM_ACTION), requires_grad = True)
        rewards = PickPlaceReward()(states, actions = actions)
        assert rewards.shape == (4,) and torch.isfinite(rewards).all()

        rewards.sum().backward()
        assert states.grad is not None and torch.isfinite(states.grad).all()
        assert actions.grad is not None and torch.isfinite(actions.grad).all()

        # unprivileged 60-d proprio must not depend on object, goal, contacts, or tool

        clean_states = states.detach().clone()
        perturbed_states = clean_states.clone()
        perturbed_states[:, 60:99] += 7.5

        proprio_clean = play_state_to_proprio(clean_states, include_goal = False)
        proprio_perturbed = play_state_to_proprio(perturbed_states, include_goal = False)
        assert proprio_clean.shape == (4, DIM_PROPRIO)
        assert torch.allclose(proprio_clean, proprio_perturbed)

        # exact differentiable assembly of 116-d obs from (unprivileged proprio, 29-d scene)

        scene = play_state_to_scene(clean_states)
        assert scene.shape == (4, DIM_SCENE)
        assembled = assemble_actor_obs(proprio_clean, scene, include_goal = False)
        expected = play_state_to_obs(clean_states)
        assert assembled.shape == (4, DIM_OBS)
        assert torch.allclose(assembled, expected, atol = 1e-5)

        proprio_goal = play_state_to_proprio(clean_states, include_goal = True)
        assert proprio_goal.shape == (4, DIM_PROPRIO_WITH_GOAL)
        scene_wrong_goal = scene.clone()
        scene_wrong_goal[:, 9:18] += 5.0
        assembled_goal = assemble_actor_obs(proprio_goal, scene_wrong_goal, include_goal = True)
        assert torch.allclose(assembled_goal, expected, atol = 1e-5)

        # goal relabeling changes only goal xy

        relabeled_states = PickPlaceGoalRelabeler().relabel(clean_states, relabel_prob = 1.)
        assert not torch.allclose(relabeled_states[:, 80:82], clean_states[:, 80:82])
        assert torch.allclose(relabeled_states[:, 82], clean_states[:, 82])

        next_states, next_contacts, terminated, _, info = env.step(
            np.zeros((4, DIM_ACTION), dtype = np.float32),
            auto_reset = False,
        )
        assert next_states.shape == (4, DIM_STATE) and np.all(np.isfinite(next_states))
        assert next_contacts.shape == (4, 5) and not terminated.any() and not info['place_hit'].any()
    finally:
        env.close()

def test_multiview_3cam_renderer_reflects_object_goal_and_tool_changes():
    env = PickPlaceDexEnv(num_envs = 2, families = ('mallet', 'eraser'), max_steps = 16, seed = 3)
    renderer = MultiViewWorkspaceRenderer(env.proto['mjm'], image_size = 32)
    try:
        env.goal_pos[0, :2] = [0.06, -0.05]
        env.goal_pos[1, :2] = [0.14, 0.06]
        for slot_idx in range(2):
            env._sync_goal_mocap(slot_idx)
            mujoco.mj_forward(env.mjms[slot_idx], env.mjds[slot_idx])

        frames = renderer.render_env(env)
        assert frames.shape == (2, VISION_NUM_VIEWS, 3, 32, 32) and frames.dtype == np.uint8

        for view_idx in range(VISION_NUM_VIEWS):
            assert float(frames[0, view_idx].std()) > 5.

        assert float(np.abs(frames[0, 0].astype(float) - frames[0, 1].astype(float)).mean()) > 5.
        assert float(np.abs(frames[0, 0].astype(float) - frames[0, 2].astype(float)).mean()) > 5.
        assert float(np.abs(frames[0].astype(float) - frames[1].astype(float)).mean()) > 1.5
    finally:
        renderer.close()
        env.close()

def test_asymmetric_vision_actor_shapes_grads_and_no_priv_guard():
    torch.manual_seed(0)

    actor = Play2PerfectVisionActor(
        perception = 'vision',
        obs_window = 2,
        action_window = 2,
        vision_window = 2,
        image_size = 32,
        include_goal = False,
        vision_dim = 16,
        vision_depth = 1,
        vision_dim_proj = 8,
        vision_dim_out = 32,
        vision_downsample_factor = 4,
        scene_hiddens = (64, 64),
        dim_hiddens = (64, 64),
    )

    state = dict(
        proprio = torch.randn(4, 2, DIM_PROPRIO),
        past_act = torch.randn(4, 2, DIM_ACTION),
        vision = torch.randint(0, 256, (4, 2, VISION_NUM_VIEWS, 3, 32, 32), dtype = torch.uint8),
    )

    action, pred_scene, contact_logits = actor(state, return_scene = True, return_contact_logits = True)
    assert action.shape == (4, DIM_ACTION) and (action.abs() <= 1.).all()
    assert pred_scene.shape == (4, 2, DIM_SCENE)
    assert contact_logits.shape == (4, 2, 5)

    # gradients from pure action loss must reach VisionSimba & scene_head end-to-end

    action.pow(2).mean().backward()
    for name, param in actor.vision_encoder.named_parameters():
        assert param.grad is not None and param.grad.abs().sum() > 0, f'missing task grad on {name}'
    for name, param in actor.scene_head.named_parameters():
        assert param.grad is not None and param.grad.abs().sum() > 0, f'missing task grad on {name}'

    # reconstruction loss gradients

    actor.zero_grad()
    pred_scene, contact_logits = actor.predict_scene(state['vision'], state['proprio'], return_contact_logits = True)
    gt_scene = torch.randn(4, 2, DIM_SCENE)
    gt_scene[..., -5:] = torch.randint(0, 2, (4, 2, 5)).float()
    rec_loss, info = scene_reconstruction_loss(pred_scene, gt_scene, include_goal = False, contact_logits = contact_logits)
    assert torch.isfinite(rec_loss) and info['obj_mm'] >= 0. and info['goal_mm'] >= 0.
    rec_loss.backward()
    for name, param in actor.vision_encoder.named_parameters():
        assert param.grad is not None and param.grad.abs().sum() > 0, f'missing rec grad on {name}'

    # reject privileged 116-d obs or 99-d state

    with pytest.raises(AssertionError):
        actor(dict(proprio = torch.randn(4, 2, DIM_OBS), past_act = state['past_act'], vision = state['vision']))
    with pytest.raises(AssertionError):
        actor(dict(proprio = torch.randn(4, 2, DIM_STATE), past_act = state['past_act'], vision = state['vision']))

    # latent feeds AnticipatoryContactHead (first-contact default)

    flat = torch.randn(4, actor.dim_in)
    h = actor.latent(flat)
    assert h.shape == (4, actor.dim_hidden)
    head = AnticipatoryContactHead(dim = actor.dim_hidden, num_actions = actor.dim_action, num_contacts = 5, num_bins = 4, bin_width = 4, num_feet = 5)
    assert head.first_contact is True
    tg, mk = head.targets((torch.rand(4, 16, 5) > 0.7).float())
    c_loss, c_stats = head(h, torch.randn(4, actor.dim_action), targets = tg, mask = mk, return_stats = True)
    assert torch.isfinite(c_loss) and np.isfinite(c_stats.loss)
    c_loss.backward()

@pytest.mark.parametrize('method', ('ppo', 'hpo'))
def test_asymmetric_vision_policy_optimizer_end_to_end(method):
    torch.manual_seed(0)
    device = torch.device('cpu')

    envs = PickPlaceDexEnv(num_envs = 2, families = ('mallet',), max_steps = 16, seed = 0)
    renderer = MultiViewWorkspaceRenderer(envs.proto['mjm'], image_size = 32)
    try:
        actor = Play2PerfectVisionActor(
            perception = 'vision',
            obs_window = 2,
            action_window = 2,
            vision_window = 2,
            image_size = 32,
            include_goal = False,
            vision_dim = 16,
            vision_depth = 1,
            vision_dim_proj = 8,
            vision_dim_out = 32,
            vision_downsample_factor = 4,
            scene_hiddens = (64, 64),
            dim_hiddens = (64, 64),
        ).to(device)
        actor.init_normalizers(torch.as_tensor(envs.states, dtype = torch.float32, device = device))

        critic = Play2PerfectCritic(dim_hiddens = (64, 64)).to(device)
        reward_fn = PickPlaceReward().to(device)

        po = AsymmetricVisionPolicyOptimizer(
            actor = actor,
            critic = critic,
            reward_fn = reward_fn,
            method = method,
            lr = 1e-3,
            vis_lr = 1e-3,
            epochs = 1,
            minibatch_size = 4,
        ).to(device)

        warmup_hist = po.warmup_critic(envs, renderer, steps = 4, num_rollouts = 1)
        assert len(warmup_hist) == 1

        rollout = po.collect(envs, renderer, steps = 4)
        assert rollout.vision_w.dtype == torch.uint8 and rollout.vision_w.device.type == 'cpu'
        assert rollout.vision_w.shape == (2, 4, 2, VISION_NUM_VIEWS, 3, 32, 32)

        before_vis = [p.detach().clone() for p in actor.vision_encoder.parameters()]
        before_net = [p.detach().clone() for p in actor.net.parameters()]
        before_critic = [p.detach().clone() for p in critic.parameters()]

        stats = po.update(rollout)
        assert np.isfinite(stats.actor_loss) and np.isfinite(stats.critic_loss) and np.isfinite(stats.rec_loss)
        assert any(not torch.equal(a, b) for a, b in zip(before_vis, actor.vision_encoder.parameters()))
        assert any(not torch.equal(a, b) for a, b in zip(before_net, actor.net.parameters()))
        assert any(not torch.equal(a, b) for a, b in zip(before_critic, critic.parameters()))

        proprio = play_state_to_proprio(torch.as_tensor(envs.states, dtype = torch.float32, device = device), include_goal = False)
        vision_frames = renderer.render_env(envs)
        for mode in ('live', 'blackout', 'freeze_t0'):
            policy = Play2PerfectVisionDeployPolicy(actor, batch_size = 2, device = device, camera_mode = mode)
            actions = policy(proprio, vision_frames)
            assert actions.shape == (2, DIM_ACTION) and torch.isfinite(actions).all()
            policy.reset(torch.tensor([True, False]))
            actions_after = policy(proprio, vision_frames)
            assert actions_after.shape == (2, DIM_ACTION) and torch.isfinite(actions_after).all()
    finally:
        renderer.close()
        envs.close()

def test_pick_place_asymmetric_vision_script_end_to_end_smoke(tmp_path):
    from examples.train_pick_and_place_vision import run as run_pick_place_vision

    result = run_pick_place_vision(
        out_dir = str(tmp_path / 'pp_asym'),
        families = ('mallet',),
        seed = 0,
        use_vision = True,
        num_envs = 2,
        horizon = 10,
        vision_image_size = 32,
        vision_dim = 16,
        vision_depth = 1,
        vision_dim_proj = 8,
        vision_dim_out = 32,
        vision_downsample_factor = 4,
        scene_hiddens = (64, 64),
        actor_hiddens = (64, 64),
        wm_hiddens = (64, 64),
        critic_hiddens = (64, 64),
        num_ensemble = 1,
        num_cycles = 1,
        sm_iterations = 2,
        po_iterations = 1,
        po_rollout_steps = 4,
        po_epochs = 1,
        po_critic_warmup = 1,
        po_vis_grad_scale = 0.15,
        warmup_steps = 6,
        warmup_wm_updates = 2,
        warmup_vis_updates = 2,
        collect_steps = 4,
        wm_updates = 2,
        vis_updates = 2,
        policy_updates = 1,
        critic_updates = 1,
        wm_horizon = 4,
        imag_horizon = 4,
        batch_size = 4,
        wm_batch_size = 8,
        minibatch_size = 4,
        buffer_capacity = 256,
        eval_episodes = 2,
        eval_every = 1,
        po_eval_every = 1,
        run_blind_control = True,
        run_causal_ablation = True,
        save_video = False,
        device = 'cpu',
    )

    assert (tmp_path / 'pp_asym' / 'asymmetric_vision' / 'asymmetric_vision_best.pt').exists()
    assert (tmp_path / 'pp_asym' / 'asymmetric_blind' / 'asymmetric_blind_best.pt').exists()
    assert (tmp_path / 'pp_asym' / 'asymmetric_vision_comparison.png').exists()
    assert set(result['causal_ablation'].keys()) == {'gt_diag', 'live', 'blackout', 'freeze_t0', 'blind'}

def test_play2perfect_dex_asymmetric_vision_smoke(tmp_path):
    from examples.train_play2perfect_supermimic import train as run_p2p

    result = run_p2p(
        mode = 'alternating',
        out_dir = str(tmp_path / 'p2p_asym_vis'),
        families = ('hammer',),
        use_vision = True,
        vision_include_goal = True,
        vision_image_size = 32,
        vision_dim = 16,
        vision_depth = 1,
        vision_dim_proj = 8,
        vision_dim_out = 32,
        vision_downsample_factor = 4,
        num_cycles = 1,
        num_iterations = 1,
        hpo_iterations = 1,
        hpo_rollout_steps = 4,
        hpo_critic_warmup = 1,
        num_envs = 2,
        num_workers = 1,
        horizon = 10,
        wm_horizon = 4,
        imag_horizon = 4,
        batch_size = 4,
        minibatch_size = 4,
        buffer_capacity = 256,
        warmup_steps = 6,
        warmup_wm_updates = 2,
        warmup_vis_updates = 2,
        collect_steps = 4,
        wm_updates = 2,
        vis_updates = 2,
        policy_updates = 1,
        critic_updates = 1,
        wm_hiddens = (64, 64),
        actor_hiddens = (64, 64),
        critic_hiddens = (64, 64),
        num_ensemble = 1,
        eval_every = 1,
        hpo_eval_every = 1,
        eval_episodes = 2,
        save_video = False,
        device = 'cpu',
    )

    assert result['perception'] == 'vision'
    assert (tmp_path / 'p2p_asym_vis' / 'asymmetric_vision_best.pt').exists()
