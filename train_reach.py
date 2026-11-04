from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from selfplay2perfect import ActorCritic, Population, train

# a contrived 2d reach task - the smallest env that exercises the whole interface
# the policy sees its position, the goal, and the vector between them
# actions are direct velocities, success is binary, and the curriculum grows the goal radius

class RadiusCurriculum:
    def __init__(
        self,
        initial: float = 0.3,
        max_radius: float = 1.0,
        step: float = 0.05
    ):
        self.radius = initial
        self.max_radius = max_radius
        self.step = step
        self.rate = 0.5

    def sample(self, num_goals: int, rng: np.random.Generator):
        angle = rng.uniform(0., 2. * math.pi, num_goals)
        direction = np.stack((np.cos(angle), np.sin(angle)), axis = -1).astype(np.float32)
        radius = self.radius * rng.uniform(0.2, 1., num_goals).astype(np.float32)
        return radius[:, None] * direction

    def update(self, successes):
        rate = float(np.mean(successes)) if len(successes) else 0.
        self.rate = 0.9 * self.rate + 0.1 * rate

        if self.rate > 0.6:
            self.radius = float(np.clip(self.radius + self.step, 0., self.max_radius))

class ReachEnv:
    is_vector_env = True
    autoresets = True

    def __init__(
        self,
        num_envs: int = 32,
        curriculum: RadiusCurriculum | None = None,
        max_steps: int = 20,
        tolerance: float = 0.12,
        step_scale: float = 0.25,
        seed: int = 0
    ):
        self.num_envs = num_envs
        self.curriculum = curriculum
        self.max_steps = max_steps
        self.tolerance = tolerance
        self.step_scale = step_scale

        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros((num_envs, 2), dtype = np.float32)
        self.goal = np.zeros((num_envs, 2), dtype = np.float32)
        self.steps = np.zeros(num_envs, dtype = np.int32)
        self.completed = []

    def _obs(self):
        obs = np.concatenate((self.pos, self.goal, self.goal - self.pos), axis = -1)
        return dict(obs = obs.astype(np.float32))

    def _sample_goals(self, indices):
        if self.curriculum is None:
            angle = self.rng.uniform(0., 2. * math.pi, len(indices))
            self.goal[indices] = np.stack((np.cos(angle), np.sin(angle)), axis = -1)
        else:
            self.goal[indices] = self.curriculum.sample(len(indices), self.rng)

    def reset(self, **kwargs):
        self.pos[:] = 0.
        self.steps[:] = 0
        self._sample_goals(np.arange(self.num_envs))
        return self._obs(), {}

    def step(self, action):
        action = action.detach().cpu().numpy() if isinstance(action, torch.Tensor) else np.asarray(action)

        self.pos += self.step_scale * np.clip(action, -1., 1.).astype(np.float32)
        self.steps += 1

        distance = np.linalg.norm(self.pos - self.goal, axis = -1)
        terminated = distance < self.tolerance
        truncated = (self.steps >= self.max_steps) & (~terminated)

        # sparse binary reward - the curriculum and the evaluation both consume only success
        reward = terminated.astype(np.float32)

        done = terminated | truncated

        if done.any():
            self.completed.extend(terminated[done].tolist())

            if self.curriculum is not None:
                self.curriculum.update(terminated[done])

            self.pos[done] = 0.
            self.steps[done] = 0
            self._sample_goals(np.flatnonzero(done))

        return self._obs(), reward, terminated, truncated, {}

# policy

def make_policy(num_blocks: int = 4):
    return ActorCritic(
        dim_obs = 6,
        dim_action = 2,
        num_blocks = num_blocks,
        dim_proprio_embed = 128,
        dim_embed = 128,
        expansion_factor = 2.
    )

@torch.no_grad()
def evaluate(model, episodes: int = 128, radius: float = 1.0, seed: int = 999):
    env = ReachEnv(num_envs = 64, curriculum = RadiusCurriculum(initial = radius, max_radius = radius, step = 0.), seed = seed)
    env.reset()

    for _ in range(200):
        obs = torch.as_tensor(env._obs()['obs'])
        dist, _ = model(obs, block_ids = torch.zeros(env.num_envs, dtype = torch.long))
        env.step(dist.mean)

        if len(env.completed) >= episodes:
            return float(np.mean(env.completed[:episodes]))

    return float(np.mean(env.completed)) if env.completed else 0.

# train

def train_reach(
    iterations: int = 80,
    num_envs: int = 32,
    num_blocks: int = 4,
    horizon: int = 32,
    epochs: int = 4,
    lr: float = 1e-3,
    output: str | Path = 'policy.pt',
    seed: int = 0
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = make_policy(num_blocks)
    curriculum = RadiusCurriculum()

    train(
        Population(model, num_blocks),
        envs = ReachEnv(num_envs = num_envs, curriculum = curriculum, seed = seed),
        curriculum = curriculum,
        self_play = False,
        iterations = iterations,
        horizon = horizon,
        epochs = epochs,
        lr = lr,
        output = output,
        seed = seed
    )

    success = evaluate(model)
    print(f'zero-shot success at radius 1.0: {success:.1%}')
    return dict(success = success, radius = curriculum.radius, policy = str(output))

if __name__ == '__main__':
    from fire import Fire
    Fire(train_reach)
