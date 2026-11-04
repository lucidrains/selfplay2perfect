from __future__ import annotations

import torch

from einops import rearrange

from torch_einops_utils import cast_tensor

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else (d() if callable(d) else d)

# self play for play pretraining
# instead of goals sampled uniformly at random, the policy proposes its own goals
# new goals are drawn from the states it has already achieved, with a radius that widens on success and contracts on failure
# (asymmetric self play - sukhbaatar et al.)

class SelfPlayGoalProposer:
    def __init__(
        self,
        num_envs,
        dim_goal,
        pool_size = 4096,
        init_radius = 0.1,
        min_radius = 1e-3,
        max_radius = 1.,
        widen_factor = 1.05,
        shrink_factor = 0.99,
        device = None
    ):
        device = default(device, 'cpu')

        self.num_envs = num_envs
        self.dim_goal = dim_goal
        self.min_radius, self.max_radius = min_radius, max_radius
        self.widen_factor, self.shrink_factor = widen_factor, shrink_factor

        self.pool = torch.zeros(pool_size, dim_goal, device = device)
        self.pool_count = self.pool_index = 0

        self.radius = torch.full((num_envs,), init_radius, device = device)
        self.goals = torch.zeros(num_envs, dim_goal, device = device)

    @property
    def device(self):
        return self.radius.device

    # states the policy has achieved go into a pool, to be proposed back as goals later

    def add_states(self, states):
        assert states.shape[-1] == self.dim_goal, f'expected states of dimension {self.dim_goal}, received {states.shape[-1]}'

        states = rearrange(cast_tensor(states, device = self.device), '... d -> (...) d')

        pool_size = self.pool.shape[0]
        num_states = min(states.shape[0], pool_size)
        states = states[-num_states:]

        indices = (self.pool_index + torch.arange(num_states, device = self.device)) % pool_size

        self.pool[indices] = states
        self.pool_index = (self.pool_index + num_states) % pool_size
        self.pool_count = min(self.pool_count + num_states, pool_size)

    def propose(self, states, resample = None):
        # states - (env, dim_goal) states to anchor the new goals on
        # resample - (env,) mask of environments that get a fresh goal, defaults to all

        assert states.shape[-1] == self.dim_goal, f'expected states of dimension {self.dim_goal}, received {states.shape[-1]}'

        states = cast_tensor(states, device = self.device)
        resample = default(resample, torch.ones(self.num_envs, dtype = torch.bool, device = self.device))
        resample = cast_tensor(resample, device = self.device, dtype = torch.bool)

        num_resample = int(resample.sum())

        if num_resample == 0:
            return self.goals

        # anchor on states already achieved, fall back to the current state when the pool is still empty

        if self.pool_count > 0:
            pool_indices = torch.randint(0, self.pool_count, (num_resample,), device = self.device)
            anchors = self.pool[pool_indices]
        else:
            anchors = states[resample]

        # uniform within the current radius ball

        direction = torch.randn(num_resample, self.dim_goal, device = self.device)
        direction = direction / direction.norm(dim = -1, keepdim = True).clamp(min = 1e-8)

        scale = rearrange(self.radius[resample], 'n -> n 1') * torch.rand(num_resample, 1, device = self.device).pow(1. / self.dim_goal)

        self.goals[resample] = anchors + direction * scale

        return self.goals

    def update(self, success, timeout = None):
        # goal achieved - widen the radius, goal timed out - contract it

        success = cast_tensor(success, device = self.device, dtype = torch.bool)

        scale = torch.ones_like(self.radius)
        scale = torch.where(success, self.widen_factor, scale)

        if exists(timeout):
            timeout = cast_tensor(timeout, device = self.device, dtype = torch.bool)
            scale = torch.where(timeout, self.shrink_factor, scale)

        self.radius = (self.radius * scale).clamp(self.min_radius, self.max_radius)
