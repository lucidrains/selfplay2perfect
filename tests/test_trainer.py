import numpy as np
import torch

from selfplay2perfect import ActorCritic, Population, load_policy, train

# a tiny vector env, enough to exercise the whole loop

class ToyEnv:
    is_vector_env = True
    autoresets = True
    use_sim2real = True

    def __init__(self, num_envs = 4):
        self.num_envs = num_envs
        self.curriculum = None
        self.opponent_agent = None
        self.completed_episodes = []
        self.steps = 0

    def reset(self, **kwargs):
        self.steps = 0
        return dict(obs = np.zeros((self.num_envs, 4), np.float32)), {}

    def step(self, action):
        self.steps += 1
        self.completed_episodes = [dict(success = 1.)]

        obs = dict(obs = np.zeros((self.num_envs, 4), np.float32))
        reward = np.ones(self.num_envs, np.float32)
        terminated = np.zeros(self.num_envs, bool)
        truncated = np.full(self.num_envs, self.steps >= 3)

        if truncated.any():
            self.steps = 0

        return obs, reward, terminated, truncated, {}

def make_model(num_blocks = 2):
    return ActorCritic(
        dim_obs = 4,
        dim_action = 2,
        num_blocks = num_blocks,
        dim_proprio_embed = 16,
        dim_embed = 32,
        depth = 1
    )

def test_train_writes_policy_and_loads(tmp_path):
    model = make_model()
    env = ToyEnv()
    curriculum = object()

    train(
        model,
        env,
        curriculum,
        population = Population(model, 2),
        iterations = 2,
        horizon = 2,
        epochs = 1,
        output = tmp_path / 'policy.pt',
        verbose = False
    )

    checkpoint = torch.load(tmp_path / 'policy.pt', weights_only = False)

    assert checkpoint['population'] == 2
    assert checkpoint['sim2real'] is True
    assert env.curriculum is curriculum
    assert load_policy(make_model(), tmp_path / 'policy.pt') is not None

def test_train_many_envs_and_self_play(tmp_path):
    model = make_model()

    train(
        model,
        [ToyEnv(), ToyEnv()],
        self_play = True,
        iterations = 1,
        horizon = 2,
        epochs = 1,
        output = tmp_path / 'policy.pt',
        verbose = False
    )

    checkpoint = torch.load(tmp_path / 'policy.pt', weights_only = False)

    assert checkpoint['population'] == 2
    assert checkpoint['self_play'] is True
