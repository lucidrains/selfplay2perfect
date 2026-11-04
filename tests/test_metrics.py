import math

import numpy as np
import torch

from selfplay2perfect.metrics import (
    EpisodeAccumulator,
    RunningMean,
    RunLogger,
    bootstrap_ci,
    competence_point,
    curriculum_stats,
    load_runs
)

# helpers

class StubSampler:
    # duck typed against env_ssl_wrapper.SGSSampler

    def __init__(self, success_rates, counts, probs):
        self.success_rates = torch.tensor(success_rates, dtype = torch.float32)
        self.counts = torch.tensor(counts, dtype = torch.long)
        self.probs = torch.tensor(probs, dtype = torch.float32)

# tests

def test_running_mean():
    mean = RunningMean()

    for value in (1., 2., 3.):
        mean.update(value)

    assert math.isclose(mean.value, 2.)

    ema = RunningMean(momentum = 0.5)
    ema.update(1.)
    ema.update(3.)
    assert math.isclose(ema.value, 2.)

def test_episode_accumulator_snapshot_and_clear():
    accumulator = EpisodeAccumulator()

    accumulator.add_episode(success = 1., difficulty = 0.01, dwell = 5.)
    accumulator.add_episode(success = 0., difficulty = 0.09, dwell = 0.)
    accumulator.add_steps(reward = 1.)
    accumulator.add_steps(reward = 3.)

    snapshot = accumulator.snapshot()

    assert snapshot['episodes'] == 2
    assert math.isclose(snapshot['success_rate'], 0.5)
    assert math.isclose(snapshot['mean_dwell'], 2.5)
    assert math.isclose(snapshot['step_mean_reward'], 2.)
    assert any(key.startswith('success_at_difficulty_bucket_') for key in snapshot)

    # cleared after snapshot

    assert accumulator.snapshot()['episodes'] == 0

def test_competence_point_interpolates_the_crossing():
    difficulty = np.array([0., 0.1, 0.2, 0.3])
    success = np.array([1., 0.6, 0.4, 0.])

    # descending crossing between 0.6 and 0.4 lands at 0.15

    point = competence_point(difficulty, success)
    assert point is not None
    assert abs(point - 0.15) < 1e-6

def test_competence_point_absent_when_never_crossed():
    difficulty = np.array([0., 0.1, 0.2])
    success = np.array([1., 0.9, 0.8])

    assert competence_point(difficulty, success) is None
    assert competence_point(np.array([0.1]), np.array([0.5])) is None

def test_curriculum_stats():
    sampler = StubSampler(
        success_rates = [0.0, 0.5, 1.0, float('nan')],
        counts = [5, 5, 5, 0],
        probs = [0.05, 0.8, 0.05, 0.1]
    )

    stats = curriculum_stats(sampler, difficulty = [0.2, 0.1, 0.05, 0.3], target = 0.5, band = 0.2)

    assert stats['bank_size'] == 4
    assert stats['unvisited'] == 1
    assert math.isclose(stats['frontier_frac'], 1. / 3.)
    assert math.isclose(stats['mastered_frac'], 1. / 3.)
    assert math.isclose(stats['impossible_frac'], 1. / 3.)
    assert math.isclose(stats['calibration_regret'], 1. / 3.)
    assert math.isclose(stats['meta_reward'], 1. / 3.)
    assert math.isclose(stats['frontier_difficulty'], 0.1)
    assert stats['competence_point'] is not None

def test_run_logger_roundtrip(tmp_path):
    logger = RunLogger(tmp_path / 'play_seed0', config = dict(arm = 'play', seed = 0))

    logger.log(100, kind = 'train', success_rate = 0.5, in_hand_fraction = float('nan'))
    logger.log(100, kind = 'curriculum', competence_point = 0.1)
    logger.close()

    runs = load_runs(tmp_path)
    assert len(runs) == 1

    run = runs[0]
    assert run.arm == 'play' and run.seed == 0

    steps, values = run.series('curriculum', 'competence_point')
    assert steps.tolist() == [100]
    assert values.tolist() == [0.1]

    # null values are dropped, not crashed on

    steps, values = run.series('train', 'in_hand_fraction')
    assert len(steps) == 0

def test_bootstrap_ci():
    values = [1., 2., 3., 4., 5.]
    lo, hi, mean = bootstrap_ci(values, seed = 0)

    assert math.isclose(mean, 3.)
    assert lo < mean < hi

    assert bootstrap_ci([]) == (None, None, None)
