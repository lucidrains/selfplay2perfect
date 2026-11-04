import math

import torch

from selfplay2perfect.adversary import SelfCertifiedAdversary, wilson_bounds

# helpers

def difficulty_of(config):
    return config['value']

def make_harder(config, rng):
    config['value'] = config['value'] * 1.5
    return config

def make_easier(config, rng):
    config['value'] = config['value'] * 0.5
    return config

def make_adversary(values, **kwargs):
    defaults = dict(
        mastery_window = 16,
        min_attempts = 12,
        mastery_threshold = 0.7,
        impossible_threshold = 0.3,
        make_easier = make_easier
    )

    return SelfCertifiedAdversary(
        configs = [dict(value = float(v)) for v in values],
        difficulty_of = difficulty_of,
        make_harder = make_harder,
        **{**defaults, **kwargs}
    )

# tests

def test_wilson_bounds():
    lo, hi = wilson_bounds(torch.tensor([0., 5., 10., 0.]), torch.tensor([10., 10., 10., 0.]))

    assert lo[0] == 0.
    assert hi[0] > 0.
    assert lo[1] < 0.5 < hi[1]
    assert hi[2] == 1.

    # unvisited configs get the full interval

    assert lo[3] == 0. and hi[3] == 1.

def test_score_fn_pressure_towards_harder_challenges():
    adversary = make_adversary([1., 10.], pressure = 1.)

    p = torch.tensor([0.3, 0.3])
    counts = torch.tensor([5, 5])

    weights = adversary.score_fn(p, counts, 0)
    assert weights[1] > weights[0]  # same frontier position, harder challenge carries more weight

    unvisited = adversary.score_fn(torch.tensor([float('nan'), float('nan')]), torch.tensor([0, 0]), 0)
    assert (unvisited > 0.).all()

def test_mastered_challenge_spawns_harder_child():
    adversary = make_adversary([10.])

    for _ in range(16):
        adversary.sampler.update(0, 1.)

    assert adversary.mastery_fraction() == 1.

    out = adversary.refresh()
    assert out['hardened'] == 1

    assert len(adversary.configs) == 2
    assert len(adversary.sampler.configs) == 2
    assert len(adversary.sampler.mastery_history) == 2
    assert adversary.difficulty.tolist() == [10., 15.]
    assert adversary.hardened.tolist() == [True, False]

    # only hardens once per challenge

    out = adversary.refresh()
    assert out['hardened'] == 0

def test_impossible_challenge_spawns_easier_child():
    adversary = make_adversary([10.])

    for _ in range(16):
        adversary.sampler.update(0, 0.)

    out = adversary.refresh()
    assert out['softened'] == 1
    assert adversary.difficulty.tolist() == [10., 5.]

def test_softening_respects_the_floor():
    adversary = make_adversary([2.], min_difficulty = 1.5)

    for _ in range(16):
        adversary.sampler.update(0, 0.)

    out = adversary.refresh()
    assert out['softened'] == 0 and out['dropped'] == 1
    assert len(adversary.configs) == 1

def test_hardening_respects_the_ceiling():
    adversary = make_adversary([10.], max_difficulty = 12.)

    for _ in range(16):
        adversary.sampler.update(0, 1.)

    out = adversary.refresh()
    assert out['hardened'] == 0
    assert len(adversary.configs) == 1

def test_not_enough_attempts_means_no_moves():
    adversary = make_adversary([10.])

    for _ in range(3):
        adversary.sampler.update(0, 1.)

    out = adversary.refresh()
    assert out['hardened'] == 0 and out['softened'] == 0
    assert not adversary.hardened.any()

def test_objective_is_the_furthest_certified_unmastered_challenge():
    adversary = make_adversary([5., 10., 20.])

    # 5 - mastered, 10 - frontier (certified but not mastered), 20 - unattempted

    for _ in range(16):
        adversary.sampler.update(0, 1.)

    for success in (1., 0., 1., 0., 1., 0., 1., 0., 1., 1., 1., 1., 1., 1., 1., 1.):
        adversary.sampler.update(1, success)

    assert math.isclose(adversary.objective(), 10.)

    certified = adversary.certified()
    assert certified.tolist() == [True, True, False]

    assert math.isclose(adversary.mastery_fraction(), 0.5)

    # mastering the frontier leaves nothing - 20 was never certified

    for _ in range(16):
        adversary.sampler.update(1, 1.)

    assert math.isnan(adversary.objective())
    assert adversary.mastery_fraction() == 1.

def test_stats():
    adversary = make_adversary([5., 10.])

    for _ in range(16):
        adversary.sampler.update(0, 1.)

    stats = adversary.stats()

    for key in ('competence_point', 'calibration_regret', 'mastery_fraction', 'objective', 'certified', 'bank_size'):
        assert key in stats

    assert stats['bank_size'] == 2
    assert stats['certified'] == 1
