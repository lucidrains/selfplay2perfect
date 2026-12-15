import tempfile

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
from dataclasses import replace
from einops import rearrange, repeat

from x_ppo import calc_gae, dones_to_masks, ppo_actor_loss

from selfplay2perfect import ActorCritic, SAPG, Experience, all_reduce_mean_

# helpers

def make_agent(num_blocks = 2, **kwargs):
    defaults = dict(
        dim_obs = 4,
        dim_action = 1,
        dim_priv_obs = 2,
        num_blocks = num_blocks,
        dim_proprio_embed = 16,
        dim_scene_embed = 8,
        dim_embed = 16,
        expansion_factor = 2.
    )

    return ActorCritic(**{**defaults, **kwargs})

def make_experience(agent, num_envs = 4, num_steps = 6, seed = 0):
    torch.manual_seed(seed)

    num_blocks = agent.num_blocks
    block_ids = repeat(torch.arange(num_blocks), 'b -> (b e)', e = num_envs // num_blocks)

    obs = torch.randn(num_envs, num_steps, agent.dim_obs)
    priv_obs = torch.randn(num_envs, num_steps, 2)
    actions = torch.rand(num_envs, num_steps, 1) * 2. - 1.

    aux = dict(
        scene = torch.randn(num_envs, num_steps, 16, 3),
        past_action = torch.randn(num_envs, num_steps, agent.dim_action),
        has_past_actions = torch.ones(num_envs, num_steps, dtype = torch.bool)
    )

    with torch.no_grad():
        log_probs, values, _ = agent.evaluate_actions(obs, actions, priv_obs = priv_obs, block_ids = block_ids, **aux)

    return Experience(
        obs = obs,
        actions = actions,
        log_probs = log_probs,
        values = torch.cat((values, values[:, -1:]), dim = -1),
        rewards = torch.randn(num_envs, num_steps),
        block_ids = block_ids,
        priv_obs = priv_obs,
        aux = aux,
        terminated = torch.zeros(num_envs, num_steps),
        truncated = torch.zeros(num_envs, num_steps)
    )

def calc_advantages(exp):
    terminate_masks, done_masks = dones_to_masks(terminated = exp.terminated, truncated = exp.truncated)

    gae = calc_gae(exp.rewards, exp.values, masks = terminate_masks, done_masks = done_masks, gamma = 0.99, lam = 0.95, return_advantages = True)

    return gae.advantages, gae.returns

# tests

def test_block_ids():
    sapg = SAPG(make_agent(), num_blocks = 2)
    assert torch.equal(sapg.block_ids_for_envs(4), torch.tensor([0, 0, 1, 1]))

def test_loss_is_finite_and_gradients_flow():
    agent = make_agent()
    sapg = SAPG(agent, num_blocks = 2)

    out = sapg.loss(make_experience(agent))

    assert torch.isfinite(out.loss)
    assert out.entropy_per_block.shape == (2,)

    out.loss.backward()

    for name, param in agent.named_parameters():
        assert param.grad is not None, f'no gradient for {name}'
        assert torch.isfinite(param.grad).all()

def test_with_a_single_block_sapg_reduces_to_ppo():
    # a single block has no followers to aggregate, and no entropy bonus to hand out - plain ppo over the batch

    agent = make_agent(num_blocks = 1)
    sapg = SAPG(agent, num_blocks = 1, ent_coef = 0.1, critic_coef = 0.5, use_hpo = False)

    exp = make_experience(agent, num_envs = 2)

    out = sapg.loss(exp)

    def flatten(t):
        return rearrange(t, 'e t -> (e t)')

    log_prob, value, _ = agent.evaluate_actions(exp.obs, exp.actions, priv_obs = exp.priv_obs, block_ids = exp.block_ids, **exp.aux)
    advantages, returns = calc_advantages(exp)

    expected_policy_loss = ppo_actor_loss(
        flatten(log_prob),
        flatten(exp.log_probs),
        flatten(advantages),
        eps_clip = 0.1,
        normalize_advantages = True
    ).mean()

    expected_value_loss = torch.nn.functional.mse_loss(value, returns)

    assert torch.allclose(out.policy_loss, expected_policy_loss, atol = 1e-6)
    assert torch.allclose(out.value_loss, expected_value_loss, atol = 1e-6)
    assert torch.allclose(out.loss, expected_policy_loss + 0.5 * expected_value_loss, atol = 1e-6)
    assert out.off_policy_loss == 0.

def test_follower_only_does_not_contribute_off_policy():
    # single block - no followers, so no aggregation and no entropy bonus

    agent = make_agent(num_blocks = 1)
    sapg = SAPG(agent, num_blocks = 1, ent_coef = 0.1)

    exp = make_experience(agent, num_envs = 2)

    out = sapg.loss(exp)
    assert out.off_policy_loss == 0.

    no_entropy = SAPG(agent, num_blocks = 1, ent_coef = 0.).loss(exp)

    assert torch.allclose(out.loss, no_entropy.loss)

def test_off_policy_aggregation_with_identical_exploration():
    # when every block explores identically, the importance weights are one,
    # and the leader's off policy term is the plain surrogate over the follower data, subsampled to the leader's count

    agent = make_agent(num_blocks = 2)

    with torch.no_grad():
        agent.log_temperature.copy_(agent.log_temperature[0].expand_as(agent.log_temperature))

    sapg = SAPG(agent, num_blocks = 2, normalize_advantages = False, use_hpo = False)

    exp = make_experience(agent, num_envs = 4)

    out = sapg.loss(exp)

    advantages, _ = calc_advantages(exp)

    followers = exp.block_ids != 0
    follower_advantages = rearrange(advantages[followers], 'e t -> (e t)')
    follower_log_probs = rearrange(exp.log_probs[followers], 'e t -> (e t)')

    expected = ppo_actor_loss(follower_log_probs, follower_log_probs, follower_advantages, eps_clip = 0.1).mean()

    assert torch.allclose(out.off_policy_loss, expected, atol = 1e-6)

def test_followers_get_entropy_bonuses_at_increasing_scales():
    agent = make_agent(num_blocks = 2)

    exp = make_experience(agent)

    no_entropy = SAPG(agent, num_blocks = 2, ent_coef = 0.).loss(exp)
    with_entropy = SAPG(agent, num_blocks = 2, ent_coef = 0.1).loss(exp)

    # block 1 is the only follower - bonus of 0.1 * 1 * entropy

    expected_delta = -0.1 * no_entropy.entropy_per_block[1]

    assert torch.allclose(with_entropy.loss - no_entropy.loss, expected_delta, atol = 1e-6)

def test_collect_from_wrapped_env():
    from env_ssl_wrapper import StandardizeEnvWrapper, AutoresetVectorMockEnv

    env = StandardizeEnvWrapper(AutoresetVectorMockEnv(), device = 'cpu')

    agent = make_agent(dim_action = 2)

    sapg = SAPG(agent, num_blocks = 2)

    num_envs, num_steps = 4, 8
    exp = sapg.collect(env, num_steps)

    assert exp.obs.shape == (num_envs, num_steps, 4)
    assert exp.actions.shape == (num_envs, num_steps, 2)
    assert exp.log_probs.shape == (num_envs, num_steps)
    assert exp.values.shape == (num_envs, num_steps + 1)
    assert exp.rewards.shape == (num_envs, num_steps)
    assert torch.equal(exp.block_ids, torch.tensor([0, 0, 1, 1]))

    out = sapg.loss(exp)
    assert torch.isfinite(out.loss)

def test_collect_with_privileged_observations():
    # mirrors the contract of the batched play environment in the training script

    class DictObsPlayMock:
        is_vector = True
        num_envs = 4

        def __init__(self):
            self.t = 0

        def reset(self, **kwargs):
            self.t = 0
            return dict(obs = np.zeros((4, 5), dtype = np.float32), priv_obs = np.zeros((4, 2), dtype = np.float32)), {}

        def step(self, action):
            self.t += 1
            obs = dict(
                obs = np.full((4, 5), self.t, dtype = np.float32),
                priv_obs = np.zeros((4, 2), dtype = np.float32)
            )
            return obs, np.ones(4, dtype = np.float32), np.zeros(4, dtype = bool), np.zeros(4, dtype = bool), {}

    from env_ssl_wrapper import StandardizeEnvWrapper

    env = StandardizeEnvWrapper(DictObsPlayMock(), device = 'cpu')

    agent = ActorCritic(
        dim_obs = 5,
        dim_action = 1,
        dim_priv_obs = 2,
        num_blocks = 2,
        dim_proprio_embed = 16,
        dim_scene_embed = 8,
        dim_embed = 16,
        expansion_factor = 2.
    )

    sapg = SAPG(agent, num_blocks = 2)

    exp = sapg.collect(env, num_steps = 5)

    assert exp.priv_obs.shape == (4, 5, 2)
    assert torch.allclose(exp.rewards, torch.ones(4, 5))

    out = sapg.loss(exp)
    assert torch.isfinite(out.loss)

def test_collect_with_scene_and_past_action():
    # whatever the environment puts beyond the observation and the privileged state rides along to the agent

    class DictObsMock:
        is_vector = True
        num_envs = 4
        t = 0

        def reset(self, **kwargs):
            self.t = 0
            return self.observe(), {}

        def observe(self):
            return dict(
                obs = np.zeros((4, 5), dtype = np.float32),
                priv_obs = np.zeros((4, 2), dtype = np.float32),
                scene = np.zeros((4, 8, 3), dtype = np.float32),
                past_action = np.zeros((4, 1), dtype = np.float32),
                has_past_actions = np.zeros(4, dtype = bool)
            )

        def step(self, action):
            self.t += 1
            return self.observe(), np.ones(4, dtype = np.float32), np.zeros(4, dtype = bool), np.zeros(4, dtype = bool), {}

    from env_ssl_wrapper import StandardizeEnvWrapper

    env = StandardizeEnvWrapper(DictObsMock(), device = 'cpu')

    sapg = SAPG(make_agent(dim_obs = 5), num_blocks = 2)

    exp = sapg.collect(env, num_steps = 5)

    assert exp.aux['scene'].shape == (4, 5, 8, 3)
    assert exp.aux['past_action'].shape == (4, 5, 1)
    assert exp.aux['has_past_actions'].shape == (4, 5)

    out = sapg.loss(exp)
    assert torch.isfinite(out.loss)

def test_update_takes_the_epochs_and_moves_the_agent():
    # the foolproof path - one call sequences the passes, clips, and steps the optimizer

    agent = make_agent(num_blocks = 1)
    sapg = SAPG(agent, num_blocks = 1, critic_coef = 0.5)

    exp = make_experience(agent, num_envs = 2)

    before = [param.detach().clone() for param in agent.parameters()]

    opt = torch.optim.Adam(agent.parameters(), lr = 1e-2)
    out = sapg.update(exp, opt, epochs = 4)

    moved = [not torch.equal(old, new) for old, new in zip(before, (param.detach() for param in agent.parameters()))]

    assert torch.isfinite(out.loss)
    assert sum(moved) >= len(moved) - 1, 'an update should move essentially every parameter'

    # the same number of passes as calling the loss and stepping by hand

    with pytest.raises(AssertionError):
        sapg.update(exp, opt, epochs = 0)


def test_update_reduces_the_loss_over_the_epochs():
    agent = make_agent(num_blocks = 1)

    torch.manual_seed(0)
    exp = make_experience(agent, num_envs = 4, num_steps = 8, seed = 1)

    sapg = SAPG(agent, num_blocks = 1)
    opt = torch.optim.Adam(agent.parameters(), lr = 1e-3)

    losses = []

    for _ in range(30):
        out = sapg.update(exp, opt, epochs = 1)
        losses.append(out.loss.item())

    early = sum(losses[:5]) / 5
    late = sum(losses[-5:]) / 5

    assert late < early, f'loss should come down, went from {early:.3f} to {late:.3f}'
    assert torch.isfinite(out.loss)


def test_loss_without_dones_treats_the_rollout_as_one_episode():
    agent = make_agent(num_blocks = 1)
    sapg = SAPG(agent, num_blocks = 1)

    exp = make_experience(agent, num_envs = 2)
    exp.terminated = None
    exp.truncated = None

    out = sapg.loss(exp)

    assert torch.isfinite(out.loss)


def test_experience_validation_fails_loudly():
    agent = make_agent(num_blocks = 2)
    sapg = SAPG(agent, num_blocks = 2)

    exp = make_experience(agent)

    with pytest.raises(AssertionError):
        # values must carry the bootstrap the last value adds

        sapg.loss(replace(exp, values = exp.values[..., :-1]))

    with pytest.raises(AssertionError):
        # block ids must index into the blocks that were declared

        sapg.loss(replace(exp, block_ids = exp.block_ids + 2))

    with pytest.raises(AssertionError):
        sapg.loss(replace(exp, rewards = exp.rewards[:, :-1]))

def sync_worker(rank, world, store_path, queue):
    torch.distributed.init_process_group(
        'gloo',
        store = torch.distributed.FileStore(store_path, world),
        rank = rank,
        world_size = world
    )

    torch.manual_seed(0)
    agent = make_agent()

    # rank specific gradients and statistics - their population average is known exactly

    for param in agent.parameters():
        param.grad = torch.full_like(param, float(rank + 1))

    for buffer in agent.proprio_norm.buffers():
        buffer.fill_(float(rank + 1))

    sapg = SAPG(agent, num_blocks = 2)

    sapg.sync_gradients()
    sapg.sync_buffers()

    expected = torch.full((), (world + 1.) / 2.)

    # mixed dtypes coalesce into one all reduce each, and the reduction lands in place

    tensors = [torch.full((4,), float(rank + 1)), torch.full((2,), float(rank + 1), dtype = torch.float64)]
    all_reduce_mean_(tensors, world = world)

    queue.put((rank, dict(
        grads_averaged = all(torch.allclose(param.grad, expected) for param in agent.parameters()),
        buffers_averaged = all(torch.allclose(buffer, expected) for buffer in agent.proprio_norm.buffers()),
        mixed_dtypes_averaged = all(torch.allclose(tensor, expected.to(tensor.dtype)) for tensor in tensors)
    )))

    torch.distributed.destroy_process_group()


def test_sync_averages_across_the_population():
    world = 2
    context = mp.get_context('spawn')
    queue = context.Queue()
    store_path = tempfile.mkdtemp(prefix = 'sapg-distributed-') + '/store'

    mp.spawn(sync_worker, args = (world, store_path, queue), nprocs = world, join = True)

    results = dict(queue.get() for _ in range(world))

    assert results[0] == results[1], 'the ranks disagree on the population average'
    assert all(results[0].values()), f'sync failed - {results[0]}'


def test_sync_is_a_noop_without_a_process_group():
    # a single node run takes the same code path - the syncs must leave everything alone

    agent = make_agent()

    for param in agent.parameters():
        param.grad = torch.ones_like(param)

    sapg = SAPG(agent, num_blocks = 2)

    sapg.sync_gradients()
    sapg.sync_buffers()

    assert all(torch.equal(param.grad, torch.ones_like(param)) for param in agent.parameters())

    mean, var = agent.proprio_norm.mean, agent.proprio_norm.var
    assert torch.equal(mean, torch.zeros_like(mean)) and torch.equal(var, torch.ones_like(var))

    tensor = torch.arange(4.)
    reference = tensor.clone()

    all_reduce_mean_([tensor])

    assert torch.equal(tensor, reference)


def test_sapg_with_hpo():
    agent = make_agent(num_blocks = 2)
    sapg = SAPG(agent, num_blocks = 2)

    exp = make_experience(agent, num_envs = 4, num_steps = 8)
    opt = torch.optim.Adam(agent.parameters(), lr = 1e-3)

    out = sapg.update(exp, opt, epochs = 4)

    assert torch.isfinite(out.loss)
    assert torch.isfinite(out.policy_loss)
    assert torch.isfinite(out.off_policy_loss)


def test_sapg_hpo_anchors_old_leader_log_probs_across_epochs():
    # regression test: across multiple optimization epochs in `sapg.update`, the leader's off-policy
    # HPO surrogate must anchor `old_leader_log_prob` at theta_0 so cumulative log_ratios track true drift
    # and on-policy / off-policy actor gradients stay aligned instead of fighting each other

    torch.manual_seed(7)
    agent = make_agent(num_blocks = 4, dim_action = 4)
    sapg = SAPG(agent, num_blocks = 4, clip_range = 0.2)

    exp = make_experience(agent, num_envs = 16, num_steps = 8, seed = 7)
    followers = exp.block_ids != 0

    agent.eval()
    with torch.no_grad():
        follower_aux = {k: v[followers] for k, v in exp.aux.items()}
        lp0, *_ = agent.evaluate_actions(exp.obs[followers], exp.actions[followers], priv_obs = exp.priv_obs[followers], block_ids = 0, **follower_aux)
        old_leader_log_prob = rearrange(lp0, 'e t -> (e t)').detach()
        chosen = torch.arange(32)
    agent.train()

    opt = torch.optim.Adam(agent.parameters(), lr = 1e-3)

    for ep in range(4):
        out = sapg.loss(exp, old_leader_log_prob = old_leader_log_prob, off_policy_chosen = chosen)

        g_on = torch.autograd.grad(out.policy_loss, list(agent.actor.parameters()), retain_graph = True)
        g_off = torch.autograd.grad(out.off_policy_loss, list(agent.actor.parameters()), retain_graph = True)

        v_on = torch.cat([g.flatten() for g in g_on])
        v_off = torch.cat([g.flatten() for g in g_off])
        cos = torch.nn.functional.cosine_similarity(v_on.unsqueeze(0), v_off.unsqueeze(0)).item()

        assert (cos > 0. if ep == 0 else cos >= 0.), f'expected non-opposing on-policy and off-policy HPO gradients, got cos={cos:.3f}'

        opt.zero_grad()
        out.loss.backward()
        opt.step()
