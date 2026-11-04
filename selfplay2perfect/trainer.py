from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from env_ssl_wrapper import StandardizeEnvWrapper

from selfplay2perfect.agent import ActorCritic
from selfplay2perfect.curriculum import OpponentLeague
from selfplay2perfect.sapg import SAPG

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

# one policy, split into sapg blocks - block 0 leads, the rest explore and hand their data back

class Population(nn.Module):
    def __init__(self, model: ActorCritic, size: int | None = None):
        super().__init__()
        size = default(size, getattr(model, 'num_blocks', 1))
        assert size >= 1, f'population size must be positive, got {size}'

        self.model = model
        self.size = size

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def act(self, *args, **kwargs):
        return self.model.act(*args, **kwargs)

    def value(self, *args, **kwargs):
        return self.model.value(*args, **kwargs)

# environments - one env, a list of envs, or a vector env

class EnvGroup:
    is_vector_env = True

    def __init__(self, envs):
        self.envs = list(envs)
        self.num_envs = sum(_num_envs(env) for env in self.envs)
        self.autoresets = all(getattr(env, 'autoresets', True) for env in self.envs)

    def reset(self, **kwargs):
        observations = []

        for env in self.envs:
            obs, _ = env.reset(**kwargs)
            observations.append(obs)

        return _merge(observations), {}

    def step(self, action):
        outputs, start = [], 0

        for env in self.envs:
            end = start + _num_envs(env)
            outputs.append(env.step(action[start:end]))
            start = end

        return tuple(_merge([out[i] for out in outputs]) for i in range(5))

def _num_envs(env):
    return int(getattr(env, 'num_envs', 1))

def _collect_envs(envs):
    if isinstance(envs, (list, tuple)):
        return [one_env for env in envs for one_env in _collect_envs(env)]

    if not hasattr(envs, 'num_envs'):
        envs = StandardizeEnvWrapper(envs, pad_episodes = False, done_tracker = False)

    return [envs]

def _cat(values):
    if isinstance(values[0], torch.Tensor):
        return torch.cat(values)

    if isinstance(values[0], np.ndarray):
        return np.concatenate(values)

    return list(values)

def _merge(values):
    value = values[0]

    if isinstance(value, dict):
        keys = set().union(*(v.keys() for v in values))
        return {key: _merge([v[key] for v in values if key in v]) for key in keys}

    return _cat(values)

def _walk(env):
    while True:
        yield env

        if not hasattr(env, 'env') or env.env is env:
            return

        env = env.env

def _each(env):
    if isinstance(env, EnvGroup):
        for sub_env in env.envs:
            yield from _each(sub_env)
        return

    yield from _walk(env)

def _set_attr(env, name, value):
    for one_env in _each(env):
        if hasattr(one_env, name):
            setattr(one_env, name, value)

def _completed(env):
    if isinstance(env, EnvGroup):
        return [episode for sub_env in env.envs for episode in _completed(sub_env)]

    return list(getattr(env, 'completed_episodes', []))

def _clear_completed(env):
    for one_env in _each(env):
        episodes = getattr(one_env, 'completed_episodes', None)

        if isinstance(episodes, list):
            episodes.clear()

def _sim2real(env):
    for one_env in _each(env):
        if hasattr(one_env, 'use_sim2real'):
            return bool(one_env.use_sim2real)

    return None

# train

def train(
    model: ActorCritic | Population,
    envs,
    curriculum = None,
    self_play = False,
    population: Population | int | None = None,
    *,
    iterations: int = 100,
    horizon: int = 32,
    epochs: int = 4,
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    ent_coef: float = 0.002,
    critic_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    snapshot_every: int = 10,
    league_size: int = 16,
    output: str | Path = 'policy.pt',
    log_every: int = 10,
    seed: int = 0,
    device: str | torch.device | None = None,
    verbose: bool = True
):
    """Train one policy against one env or many, optionally in a self-play league.

    `population` is the number of sapg blocks, or a `Population` wrapping the model.
    `self_play` keeps a league of past policies as the opponent of environments that expose `opponent_agent`.
    A policy trained on a `use_sim2real=True` environment transfers to the real arm with a low sim2real gap.
    Writes `policy.pt` and returns the trained model.
    """

    assert iterations >= 1, 'iterations must be positive'

    if isinstance(model, Population):
        population, model = model, model.model
    elif isinstance(population, int):
        population = Population(model, population)
    elif population is None:
        population = Population(model)
    else:
        model = population.model

    assert population.size <= getattr(model, 'num_blocks', population.size), 'population cannot exceed the model blocks'

    device = torch.device(default(device, 'cuda' if torch.cuda.is_available() else 'cpu'))
    torch.manual_seed(seed)
    np.random.seed(seed)

    model.to(device)
    model.train()

    env_list = _collect_envs(envs)
    env = env_list[0] if len(env_list) == 1 else EnvGroup(env_list)

    if exists(curriculum):
        _set_attr(env, 'curriculum', curriculum)

    num_envs = _num_envs(env)
    assert num_envs % population.size == 0, f'{num_envs} environments cannot be split into {population.size} blocks'

    opponent, league, opponent_index = None, None, 0

    if self_play:
        assert any(hasattr(one_env, 'opponent_agent') for one_env in _each(env)), 'self_play needs an environment exposing `opponent_agent`'

        opponent = deepcopy(model).to(device)
        opponent.eval()
        _set_attr(env, 'opponent_agent', opponent)

        league = OpponentLeague(max_snapshots = league_size, seed = seed)
        opponent_index = league.add_snapshot(model.state_dict(), step = 0)

    sapg = SAPG(
        model,
        num_blocks = population.size,
        clip_range = clip_range,
        gamma = gamma,
        gae_lambda = gae_lambda,
        ent_coef = ent_coef,
        critic_coef = critic_coef,
        max_grad_norm = max_grad_norm
    )

    opt = AdamW(model.parameters(), lr = lr, weight_decay = 1e-4)
    scheduler = CosineAnnealingLR(opt, T_max = iterations, eta_min = lr * 0.1)

    for iteration in range(1, iterations + 1):
        if self_play:
            opponent_index, state_dict = league.sample_opponent()
            opponent.load_state_dict(state_dict)
            opponent.eval()

        experience = sapg.collect(env, horizon, reset = iteration == 1)
        out = sapg.update(experience, opt, epochs = epochs)
        scheduler.step()

        episodes = _completed(env)

        if self_play and episodes:
            league.update(opponent_index, [episode.get('success', 0.) for episode in episodes])

        _clear_completed(env)

        if self_play and iteration % snapshot_every == 0:
            league.add_snapshot(model.state_dict(), step = iteration)

        if verbose and (iteration == 1 or iteration % log_every == 0 or iteration == iterations):
            print(
                f'iteration {iteration:04d} | loss {out.loss.item():.4f} | '
                f'policy {out.policy_loss.item():.4f} | value {out.value_loss.item():.4f}'
            )

    model.eval()

    output = Path(output)
    output.parent.mkdir(parents = True, exist_ok = True)

    torch.save(dict(
        policy = model.state_dict(),
        population = population.size,
        self_play = self_play,
        sim2real = _sim2real(env)
    ), output)

    if verbose:
        print(f'saved policy to {output}')

    return model

# loading

def load_policy(model: ActorCritic, path: str | Path = 'policy.pt'):
    checkpoint = torch.load(path, map_location = 'cpu', weights_only = False)
    state_dict = checkpoint.get('policy', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict)
    return model
