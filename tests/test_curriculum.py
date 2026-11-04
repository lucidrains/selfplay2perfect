import numpy as np
import torch

from selfplay2perfect import (
    FINE_STAGE_NAMES,
    STAGE_NAMES,
    AdversarialPickPlaceCurriculum,
    MonotoneFrontierTracker,
    OpponentLeague,
    PickAndPlaceCurriculum,
    PickPlaceConfig,
    SelfCertifiedAdversary,
    SelfPlayMetaCriteria,
    mirror_3d_xy,
    reverse_pick_place_config
)

def test_self_certified_adversary_precedence_fix():
    adv = SelfCertifiedAdversary(
        configs = [0.1, 0.5, 0.9],
        difficulty_of = lambda x: float(x),
        make_harder = lambda x, rng: min(1.0, x + 0.1)
    )
    # config 0 has 10 failures (0 successes), config 1 has 1 success, config 2 is unvisited
    for _ in range(10):
        adv.sampler.update([0], [0.0])
    adv.sampler.update([1], [1.0])

    cert = adv.certified()
    assert not bool(cert[0]), 'config with 0 successes must NOT be certified'
    assert bool(cert[1]), 'config with >= 1 success must be certified'
    assert not bool(cert[2]), 'unvisited config must NOT be certified'

def test_hierarchical_pick_and_place_curriculum():
    curriculum = PickAndPlaceCurriculum(
        ladder_size = 44,
        native_size = 11,
        min_count = 3,
        max_frontier_step = 4,
        hierarchical = True,
        seed = 42
    )

    assert curriculum.sampler.depth == 3
    group_probs = curriculum.group_probs
    assert 'pick_and_place' in group_probs
    for stage_name in STAGE_NAMES:
        assert stage_name in group_probs
    for fine_name in FINE_STAGE_NAMES:
        assert fine_name in group_probs

    # sample a batch of configs and round-trip through array serialization
    configs, ids = curriculum.sample(batch_size = 16)
    assert len(configs) == 16
    assert ids.shape == (16,)
    arr = configs[0].to_array()
    restored = PickPlaceConfig.from_array(arr)
    assert restored.grasped == configs[0].grasped
    assert np.allclose(restored.obj_pos, configs[0].obj_pos)

    # credit successes on the first 8 rungs and verify monotone frontier advance
    initial_k = curriculum.k_star
    for _ in range(5):
        curriculum.update(np.arange(8), np.ones(8, dtype = np.float32))

    assert curriculum.k_star > initial_k
    assert curriculum.k_star <= initial_k + 5 * curriculum.frontier.max_step_advance

    # verify fluke success at far rung 40 does not teleport k_star past unvisited rungs
    prev_k = curriculum.k_star
    for _ in range(6):
        curriculum.update(np.array([40]), np.array([1.0]))
    assert curriculum.k_star <= prev_k + curriculum.frontier.max_step_advance

    exam = curriculum.build_exam_ladder(num_per_stage = 3)
    assert len(exam) == 12

def test_adversarial_pick_place_curriculum_and_league():
    curriculum = AdversarialPickPlaceCurriculum(
        ladder_size = 32,
        symmetric_size = 8,
        hierarchical = True,
        seed = 7
    )
    assert curriculum.sampler.depth == 3
    configs, ids = curriculum.sample(batch_size = 8)
    assert len(configs) == 8

    # verify canonical 180-deg rotation symmetry on goal pedestals
    c0 = configs[0]
    m_pos, m_yaw = mirror_3d_xy(c0.goal0_pos, c0.goal0_yaw)
    assert np.allclose(m_pos, c0.goal1_pos, atol = 1e-5)
    assert np.isclose(m_yaw, c0.goal1_yaw, atol = 1e-5)

    # evaluate SelfPlayMetaCriteria on synthetic 3D trajectory statistics
    criteria = SelfPlayMetaCriteria(
        contact_distance = 0.14,
        min_contested_steps = 2,
        min_block_travel = 0.025,
        min_deflection = 0.04,
        meta_threshold = 0.40
    )
    b = 8
    wins = torch.ones(b, dtype = torch.bool)
    opp_wins = torch.zeros(b, dtype = torch.bool)
    timeout = torch.zeros(b, dtype = torch.bool)
    meta = criteria.evaluate(
        protagonist_success = wins,
        opponent_success = opp_wins,
        timeout = timeout,
        min_opp_dist = torch.full((b,), 0.04),
        opp_contact_steps = torch.full((b,), 4.0),
        block_travel = torch.full((b,), 0.12),
        angle_deflection = torch.full((b,), 0.25),
        recovery_gain = torch.full((b,), 0.08),
        terminal_dwell = torch.full((b,), 4.0)
    )

    curriculum.update(ids, wins.float().numpy(), meta_measure = meta)
    stats = curriculum.stats()
    assert 'mean_meta_score' in stats
    assert 'group_probs' in stats

    # test opponent league SGS sampling
    league = OpponentLeague(max_snapshots = 6, seed = 0)
    for i in range(4):
        league.add_snapshot({'w': torch.tensor([float(i)])}, step = i * 10, init_win_rate = 0.2 * (i + 1))
    snap_idx, snap = league.sample_opponent()
    assert 0 <= snap_idx < 4
    league.update(snap_idx, [1.0, 0.0, 1.0])
