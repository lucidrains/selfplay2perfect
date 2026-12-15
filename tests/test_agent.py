import torch
from torch import nn
from einops import repeat

from x_mlps_pytorch import Feedforwards, ContinuousPastActions
from mean_conc_beta import Beta, TransformedBeta

from selfplay2perfect import ActorCritic
from selfplay2perfect.agent import PointCloudEncoder

# helpers

def make_agent(**kwargs):
    defaults = dict(
        dim_obs = 5,
        dim_action = 2,
        dim_priv_obs = 3,
        num_blocks = 4
    )

    return ActorCritic(**{**defaults, **kwargs})

def make_inputs(agent, batch = 8, num_points = 32):
    return dict(
        obs = torch.randn(batch, agent.dim_obs),
        priv_obs = torch.randn(batch, agent.dim_priv_obs),
        scene = torch.randn(batch, num_points, 3),
        past_action = torch.randn(batch, agent.dim_action),
        block_ids = torch.randint(0, agent.num_blocks, (batch,))
    )

def evaluate(agent, inputs, actions):
    return agent.evaluate_actions(inputs['obs'], actions, **{key: value for key, value in inputs.items() if key != 'obs'})

# tests

def test_forward_gives_action_dist_and_value():
    agent = make_agent()

    dist, value = agent(**make_inputs(agent))

    assert isinstance(dist, TransformedBeta)
    assert dist.mean.shape == (8, 2)
    assert value.shape == (8,)

    # the action distribution lives on the action bounds

    low, high = dist.bounds
    assert (low == -1.).all() and (high == 1.).all()
    assert (dist.sample().abs() <= 1.).all()

def test_act_and_evaluate_actions():
    agent = make_agent()
    inputs = make_inputs(agent)

    action, log_prob, value = agent.act(**inputs)
    eval_log_prob, eval_value, entropy = evaluate(agent, inputs, action)

    assert action.shape == (8, 2)
    assert log_prob.shape == (8,)
    assert torch.allclose(eval_log_prob, log_prob, atol = 1e-6)
    assert torch.allclose(eval_value, value, atol = 1e-6)
    assert torch.isfinite(entropy).all()

    # the same value is available without sampling

    assert torch.allclose(agent.value(inputs['obs'], inputs['priv_obs'], scene = inputs['scene'], past_action = inputs['past_action']), value, atol = 1e-6)

def test_sequence_inputs():
    agent = make_agent()
    inputs = make_inputs(agent, batch = 4)

    inputs = {
        **inputs,
        'obs': repeat(inputs['obs'], 'b d -> b t d', t = 7),
        'priv_obs': repeat(inputs['priv_obs'], 'b d -> b t d', t = 7),
        'scene': repeat(inputs['scene'], 'b n d -> b t n d', t = 7),
        'past_action': repeat(inputs['past_action'], 'b d -> b t d', t = 7),
        'block_ids': torch.arange(4)
    }

    dist, value = agent(**inputs)

    assert dist.mean.shape == (4, 7, 2)
    assert value.shape == (4, 7)

def test_gradients_flow():
    agent = make_agent()
    inputs = make_inputs(agent)

    dist, value = agent(**inputs)

    loss = dist.log_prob(dist.sample()).sum() + value.sum()
    loss.backward()

    for name, param in agent.named_parameters():
        assert param.grad is not None, f'no gradient for {name}'
        assert torch.isfinite(param.grad).all()

def test_structure_matches_the_paper():
    agent = make_agent()

    # the scene branch, by default a two layer elu encoder per point, to 128

    assert isinstance(agent.scene_encoder, PointCloudEncoder)
    assert agent.scene_encoder.proj.layers[0][0].in_features == 3
    assert agent.scene_encoder.proj.layers[0][0].out_features == 256
    assert isinstance(agent.scene_encoder.proj.layers[0][1], torch.nn.ELU)
    assert agent.scene_encoder.proj.layers[1].out_features == 128

    # unprivileged proprioception, the last action, and its presence flag, running normalized, to 150

    dim_proprio = agent.dim_obs + agent.dim_action + 1

    assert isinstance(agent.past_action_encoder, ContinuousPastActions)
    assert agent.proprio_norm.mean.shape == (dim_proprio,)
    assert agent.proprio_encoder.layers[0][0].in_features == dim_proprio
    assert agent.proprio_encoder.layers[0][0].out_features == 150
    assert agent.proprio_encoder.layers[1].out_features == 150

    # privileged state branch feeds strictly into the asymmetric critic

    assert agent.priv_norm.mean.shape == (agent.dim_priv_obs,)
    assert agent.priv_encoder.layers[0][0].in_features == agent.dim_priv_obs
    assert agent.priv_encoder.layers[1].out_features == agent.dim_priv_embed

    # fused to 278 for the deployable actor, and 278 + dim_priv_embed for the privileged critic

    for tower, dim_in, dim_out in (
        (agent.actor, 150 + 128, 4),
        (agent.critic, 150 + 128 + agent.dim_priv_embed, 1),
    ):
        assert isinstance(tower, Feedforwards)
        assert tower.proj_in.in_features == dim_in
        assert tower.proj_in.out_features == 256
        assert len(tower.layers) == 2
        assert tower.layers[0][1].out_features == 1024
        assert tower.layers[0][4].out_features == 256
        assert tower.proj_out.out_features == dim_out

    # separate parameters for the actor and the critic, and no per block exploration by default

    actor_params = {id(param) for param in agent.actor.parameters()}

    assert not actor_params & {id(param) for param in agent.critic.parameters()}
    assert (agent.temperature == 1.).all()

    # the action distribution is the mean / concentration beta

    assert isinstance(agent.beta, Beta)

def test_asymmetric_critic_gets_privileged_while_actor_is_invariant():
    agent = make_agent()
    inputs = make_inputs(agent)

    dist_a, value_a = agent(**inputs)
    dist_b, value_b = agent(**{**inputs, 'priv_obs': inputs['priv_obs'] + 5.})
    dist_none, _ = agent(**{**inputs, 'priv_obs': None})

    # actor distribution must be strictly invariant to privileged state (deployable without priv_obs)

    assert torch.allclose(dist_a.mean, dist_b.mean, atol = 1e-6)
    assert torch.allclose(dist_a.variance, dist_b.variance, atol = 1e-6)
    assert torch.allclose(dist_a.mean, dist_none.mean, atol = 1e-6)
    assert torch.allclose(dist_a.variance, dist_none.variance, atol = 1e-6)

    # critic value must use privileged state

    assert not torch.allclose(value_a, value_b)

    # actor loss must not send gradients to privileged inputs or privileged encoder

    priv_obs = inputs['priv_obs'].clone().requires_grad_(True)
    dist, _ = agent(**{**inputs, 'priv_obs': priv_obs})
    dist.mean.sum().backward()

    assert priv_obs.grad is None
    assert all(p.grad is None for p in agent.priv_encoder.parameters())

    # critic loss must send gradients to privileged inputs and privileged encoder

    agent.zero_grad()
    priv_obs = inputs['priv_obs'].clone().requires_grad_(True)
    _, value = agent(**{**inputs, 'priv_obs': priv_obs})
    value.sum().backward()

    assert priv_obs.grad is not None and priv_obs.grad.abs().sum() > 0.
    assert all(p.grad is not None and p.grad.abs().sum() > 0. for p in agent.priv_encoder.parameters())

def test_scene_encoder_is_swappable():
    # the scene does not have to be a point cloud - any encoder that lands on the embedding dim will do

    image_encoder = nn.Sequential(
        nn.Conv2d(3, 4, 3, stride = 2),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(4 * 3 * 3, 32)
    )

    agent = make_agent(dim_scene_embed = 32, scene_encoder = image_encoder)
    inputs = make_inputs(agent)

    dist, value = agent(**{**inputs, 'scene': torch.randn(8, 3, 8, 8)})

    assert dist.mean.shape == (8, 2)
    assert value.shape == (8,)

def test_point_cloud_is_permutation_invariant():
    agent = make_agent()
    inputs = make_inputs(agent)

    dist, value = agent(**inputs)
    shuffled_dist, shuffled_value = agent(**{**inputs, 'scene': inputs['scene'][:, torch.randperm(32)]})

    assert torch.allclose(dist.mean, shuffled_dist.mean, atol = 1e-6)
    assert torch.allclose(value, shuffled_value, atol = 1e-6)

def test_last_action_informs_the_policy():
    agent = make_agent()
    inputs = make_inputs(agent)

    dist, _ = agent(**inputs)
    moved_dist, _ = agent(**{**inputs, 'past_action': inputs['past_action'] + 1.})

    assert not torch.allclose(dist.mean, moved_dist.mean)

    # the first step of an episode has no last action - it is zeroed, and the presence flag is cleared

    first_dist, _ = agent(**{**inputs, 'past_action': None})
    zeros_dist, _ = agent(**{**inputs, 'past_action': torch.zeros_like(inputs['past_action'])})

    assert not torch.allclose(first_dist.mean, zeros_dist.mean, atol = 1e-6)

def test_without_scene():
    agent = make_agent()
    inputs = make_inputs(agent)

    dist, value = agent(**{**inputs, 'scene': None})

    assert dist.mean.shape == (8, 2)
    assert value.shape == (8,)

def test_each_block_has_its_own_exploration():
    agent = make_agent()
    inputs = make_inputs(agent)

    # the same inputs everywhere, so only the temperature differs

    inputs = {key: value[:1].expand_as(value) for key, value in inputs.items()}

    with torch.no_grad():
        agent.log_temperature.copy_(torch.arange(agent.num_blocks).float() - 1.5)

    block_ids = repeat(torch.arange(4), 'b -> (b e)', e = 2)
    dist, _ = agent(**{**inputs, 'block_ids': block_ids})

    # a higher temperature widens the beta, entropies rise monotonically across the blocks

    entropy = dist.entropy().sum(dim = -1)
    per_block_entropy = entropy.view(agent.num_blocks, -1).mean(dim = -1)

    assert (per_block_entropy[1:] > per_block_entropy[:-1]).all()
    assert not torch.allclose(agent.temperature[0], agent.temperature[1])

def test_running_normalization_tracks_rollouts_alone():
    agent = make_agent()
    inputs = make_inputs(agent)

    with torch.no_grad():
        agent.act(**{**inputs, 'obs': inputs['obs'] + 10.})

    moved = agent.proprio_norm.mean.clone()
    assert moved.abs().sum() > 0.

    # the loss pass leaves the statistics alone, keeping the ppo ratios honest

    agent(**inputs)

    assert torch.equal(moved, agent.proprio_norm.mean)
