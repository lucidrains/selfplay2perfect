from __future__ import annotations

import mujoco
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from supermimic_pytorch import WelfordNormalizer
from x_ppo import DaggerDistiller, mse_loss

from selfplay2perfect import (
    DIM_PRIV,
    DIM_PROPRIO,
    DIM_PROPRIO_WITH_GOAL,
    VISION_NUM_VIEWS,
    MultiViewWorkspaceRenderer,
    PickPlaceDexEnv,
    PickPlaceGoalRelabeler,
    PickPlaceReward,
    Play2PerfectActor,
    Play2PerfectDexEnv,
    Play2PerfectVisionDaggerEnv,
    Play2PerfectVisionDeployPolicy,
    Play2PerfectVisionStudentActor,
    make_vision_augment_fn,
    play_state_to_obs,
    play_state_to_priv,
    play_state_to_proprio,
)
from selfplay2perfect.envs.play2perfect_dex import DIM_ACTION, DIM_OBS, DIM_STATE

def test_pick_place_env_reward_and_unprivileged_split():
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
        assert torch.allclose(play_state_to_obs(clean_states)[:, :DIM_PROPRIO], proprio_clean)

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

def test_vision_student_shapes_grads_and_no_priv_guard():
    torch.manual_seed(0)

    student = Play2PerfectVisionStudentActor(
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
        dim_hiddens = (64, 64),
    )

    state = dict(
        proprio = torch.randn(4, 2, DIM_PROPRIO),
        past_act = torch.randn(4, 2, DIM_ACTION),
        vision = torch.randint(0, 256, (4, 2, VISION_NUM_VIEWS, 3, 32, 32), dtype = torch.uint8),
    )

    action = student(state)
    aux_priv = student.predict_aux(state)
    assert action.shape == (4, DIM_ACTION) and (action.abs() <= 1.).all()
    assert aux_priv.shape == (4, DIM_PRIV)

    (action.pow(2).mean() + aux_priv.pow(2).mean()).backward()
    for name, param in student.vision_encoder.named_parameters():
        assert param.grad is not None and param.grad.abs().sum() > 0, f'missing grad on {name}'

    # reject privileged 116-d teacher obs or 99-d state

    with pytest.raises(AssertionError):
        student(dict(proprio = torch.randn(4, 2, DIM_OBS), past_act = state['past_act'], vision = state['vision']))
    with pytest.raises(AssertionError):
        student(dict(proprio = torch.randn(4, 2, DIM_STATE), past_act = state['past_act'], vision = state['vision']))

def test_pick_place_3cam_dagger_distill_end_to_end():
    torch.manual_seed(0)
    device = torch.device('cpu')

    envs = PickPlaceDexEnv(num_envs = 2, families = ('mallet',), max_steps = 16, seed = 0)
    renderer = MultiViewWorkspaceRenderer(envs.proto['mjm'], image_size = 32)
    try:
        teacher = Play2PerfectActor(obs_window = 2, action_window = 2, dim_hiddens = (64, 64)).to(device).eval()
        teacher_norm = WelfordNormalizer(DIM_OBS).to(device)
        teacher_norm.update(play_state_to_obs(torch.as_tensor(envs.states, device = device)))
        teacher_norm.freeze()

        priv_norm = WelfordNormalizer(DIM_PRIV).to(device)
        priv_norm.update(play_state_to_priv(torch.as_tensor(envs.states, device = device)))
        priv_norm.freeze()

        student = Play2PerfectVisionStudentActor(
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
            dim_hiddens = (64, 64),
        ).to(device)
        student.init_proprio_norm_from_teacher(teacher_norm)

        dagger_env = Play2PerfectVisionDaggerEnv(
            envs,
            renderer,
            teacher_norm,
            priv_norm,
            obs_window = 2,
            action_window = 2,
            include_goal = False,
            device = device,
        )
        distiller = DaggerDistiller(
            student,
            teacher,
            env = dagger_env,
            optimizer = torch.optim.AdamW(student.parameters(), lr = 1e-3),
            student_state_fn = lambda obs, info, step: dict(
                proprio = obs['proprio'],
                past_act = obs['past_act'],
                vision = obs['vision'],
            ),
            teacher_obs_fn = lambda obs, info, step: obs['teacher_feat'],
            aux_obs_fn = lambda obs, info, step: obs['priv'],
            aux_layer = 'aux_feat',
            aux_loss_fn = lambda feat, target: F.smooth_l1_loss(student.aux_priv_head(feat), target, reduction = 'none').mean(dim = -1),
            aux_loss_weight = 0.5,
            student_layer = 'net.layers.1',
            teacher_layer = 'net.layers.1',
            rep_align_weight = 0.25,
            loss_fn = mse_loss,
            buffer_size = 32,
            buffer_device = 'cpu',
            history_windows = dict(proprio = 2, vision = 2),
            augment_fn = make_vision_augment_fn(),
            batch_size = 4,
            epochs = 1,
            device = device,
        )

        bc_stats = distiller.pretrain(steps = 4, epochs = 1, return_loss_breakdown = True)
        assert bc_stats['labeled'] == 8 and bc_stats['beta'] == 1.
        assert torch.isfinite(bc_stats['loss_breakdown'].loss)
        assert torch.isfinite(bc_stats['loss_breakdown'].alignment)
        assert torch.isfinite(bc_stats['loss_breakdown'].aux)

        # uint8 3-camera frames stored at 1x memory on cpu

        uint8_buffers = [buf for buf in distiller.state_buffers if buf.dtype == torch.uint8]
        assert len(uint8_buffers) == 1 and uint8_buffers[0].shape == (32, VISION_NUM_VIEWS, 3, 32, 32)

        step_stats = distiller.step(
            collect_steps = 4,
            epochs = 1,
            sample = False,
            beta = 0.5,
            student_noise = 0.02,
            return_loss_breakdown = True,
        )
        assert step_stats['labeled'] == 8 and step_stats['beta'] == 0.5
        assert torch.isfinite(step_stats['loss_breakdown'].loss)

        proprio = play_state_to_proprio(torch.as_tensor(envs.states, device = device), include_goal = False)
        vision_frames = renderer.render_env(envs)

        for mode in ('live', 'blackout', 'freeze_t0'):
            policy = Play2PerfectVisionDeployPolicy(student, batch_size = 2, device = device, camera_mode = mode)
            actions = policy(proprio, vision_frames)
            assert actions.shape == (2, DIM_ACTION) and torch.isfinite(actions).all()
    finally:
        renderer.close()
        envs.close()

def test_pick_place_vision_script_end_to_end_smoke(tmp_path):
    from examples.train_pick_and_place_vision import run as run_pick_place_vision

    result = run_pick_place_vision(
        out_dir = str(tmp_path / 'pp_vision'),
        families = ('mallet',),
        seed = 0,
        num_envs = 2,
        horizon = 10,
        actor_hiddens = (64, 64),
        wm_hiddens = (64, 64),
        critic_hiddens = (64, 64),
        num_ensemble = 1,
        num_cycles = 1,
        sm_iterations = 1,
        po_iterations = 1,
        po_rollout_steps = 6,
        warmup_steps = 6,
        warmup_wm_updates = 2,
        collect_steps = 4,
        wm_updates = 2,
        policy_updates = 1,
        critic_updates = 1,
        wm_horizon = 4,
        imag_horizon = 4,
        batch_size = 8,
        minibatch_size = 8,
        buffer_capacity = 512,
        eval_episodes = 2,
        eval_every = 1,
        po_eval_every = 1,
        vision_image_size = 32,
        vision_dim = 16,
        vision_depth = 1,
        vision_dim_proj = 8,
        vision_dim_out = 32,
        vision_downsample_factor = 4,
        student_hiddens = (64, 64),
        dagger_num_envs = 2,
        dagger_bc_steps = 4,
        dagger_bc_epochs = 1,
        dagger_iters = 1,
        dagger_rollout_steps = 4,
        dagger_epochs = 1,
        dagger_batch_size = 4,
        dagger_max_samples = 16,
        dagger_buffer_size = 64,
        dagger_eval_every = 1,
        run_blind_control = True,
        run_causal_ablation = True,
        save_video = False,
        device = 'cpu',
    )

    assert (tmp_path / 'pp_vision' / 'teacher_best.pt').exists()
    assert (tmp_path / 'pp_vision' / 'vision_dagger' / 'vision_dagger_best.pt').exists()
    assert (tmp_path / 'pp_vision' / 'blind_dagger' / 'blind_dagger_best.pt').exists()
    assert (tmp_path / 'pp_vision' / 'vision_dagger_comparison.png').exists()
    assert set(result['causal_ablation'].keys()) == {'teacher', 'live', 'blackout', 'freeze_t0', 'blind'}

def test_play2perfect_dex_include_goal_vision_student_compat():
    device = torch.device('cpu')
    env = Play2PerfectDexEnv(num_envs = 2, families = ('hammer',), max_steps = 12, seed = 0)
    renderer = MultiViewWorkspaceRenderer(env.proto['mjm'], image_size = 32)
    try:
        proprio = play_state_to_proprio(torch.as_tensor(env.states, dtype = torch.float32, device = device), include_goal = True)
        assert proprio.shape == (2, DIM_PROPRIO_WITH_GOAL)

        student = Play2PerfectVisionStudentActor(
            obs_window = 2,
            action_window = 2,
            vision_window = 2,
            image_size = 32,
            include_goal = True,
            vision_dim = 16,
            vision_depth = 1,
            vision_dim_proj = 8,
            vision_dim_out = 32,
            vision_downsample_factor = 4,
            dim_hiddens = (64, 64),
        ).to(device)
        policy = Play2PerfectVisionDeployPolicy(student, batch_size = 2, device = device)
        actions = policy(proprio, renderer.render_env(env))
        assert actions.shape == (2, DIM_ACTION) and torch.isfinite(actions).all()
    finally:
        renderer.close()
        env.close()
