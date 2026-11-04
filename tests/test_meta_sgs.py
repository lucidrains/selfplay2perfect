import math
import numpy as np
import torch

from selfplay2perfect.meta_sgs import (
    ContestedMetaSGS,
    CoupledMatchupMetaSGS,
    MetaCriteriaAdversary,
    MultiAgentMetaConfigSGS,
    SelfPlayMetaCriteria,
    Sim2RealPhysicsMetaSGS,
    TacticalArchetypeMetaSGS,
    harden_selfplay_config,
    pack_selfplay_config,
    project_outside_t_block,
    selfplay_config_difficulty,
    soften_selfplay_config,
    unjam_selfplay_config,
    unpack_selfplay_config,
)

# helpers

def make_sample_configs():
    c_easy = pack_selfplay_config(
        p0 = (220., 220.),
        p1 = (350., 350.),
        block = (242., 242., math.pi / 4),
        g0 = (256., 256., math.pi / 4),
        g1 = (180., 320., 3. * math.pi / 4),
        opp_strength = 0.45
    )
    c_hard = pack_selfplay_config(
        p0 = (290., 290.),
        p1 = (240., 230.),
        block = (195., 195., math.pi / 4 + 0.65),
        g0 = (256., 256., math.pi / 4),
        g1 = (320., 180., -math.pi / 4),
        opp_strength = 0.65
    )
    return [c_easy, c_hard]

# tests

def test_pack_unpack_and_difficulty():
    c_easy, c_hard = make_sample_configs()
    parts = unpack_selfplay_config(c_easy)

    assert parts['p0'].shape == (2,)
    assert parts['block'].shape == (3,)
    assert parts['g0'].shape == (3,)
    assert parts['g1'].shape == (3,)
    assert math.isclose(parts['opp_strength'], 0.45, rel_tol = 1e-5)

    d_easy = selfplay_config_difficulty(c_easy)
    d_hard = selfplay_config_difficulty(c_hard)
    assert d_hard > d_easy > 0.

def test_meta_criteria_distinguishes_contested_stalemate_and_uncontested():
    criteria = SelfPlayMetaCriteria()

    # batch of 3 rollouts:
    # 0: ideal contested recovery win
    # 1: jammed collinear stalemate (timed out, minimal travel)
    # 2: uncontested walk-in (opponent never came near block)

    measure = criteria.evaluate(
        protagonist_success = [True, False, True],
        opponent_success = [False, False, False],
        timeout = [False, True, False],
        min_opp_dist = [38., 35., 190.],
        opp_contact_steps = [6, 10, 0],
        block_travel = [58., 6., 32.],
        angle_deflection = [0.35, 0.02, 0.01],
        recovery_gain = [42., 0., 10.],
        terminal_dwell = [3, 0, 3]
    )

    assert bool(measure.meta_success[0]) is True
    assert bool(measure.stalemate[0]) is False
    assert bool(measure.worth_harvesting[0]) is True

    assert bool(measure.stalemate[1]) is True
    assert bool(measure.meta_success[1]) is False
    assert float(measure.meta_score[0]) > float(measure.meta_score[1]) * 3.

    assert bool(measure.uncontested[2]) is True
    assert bool(measure.meta_success[2]) is False
    assert float(measure.meta_score[0]) > float(measure.meta_score[2])

def test_meta_adversary_score_penalizes_stalemates_and_boosts_high_meta():
    configs = make_sample_configs()
    adv = MetaCriteriaAdversary(configs = configs, min_attempts = 4, mastery_window = 12)
    criteria = adv.criteria

    # both configs have 50% protagonist task success, but config 0 is contested recovery while config 1 is half stalemate

    good_win = criteria.evaluate([True], [False], [False], [36.], [5], [55.], [0.30], [35.], [3])
    good_loss = criteria.evaluate([False], [True], [False], [36.], [5], [50.], [0.30], [20.], [0])
    jam_loss = criteria.evaluate([False], [False], [True], [32.], [8], [4.], [0.01], [0.], [0])

    for _ in range(3):
        adv.record_episodes([0], good_win)
        adv.record_episodes([0], good_loss)
        adv.record_episodes([1], good_win)
        adv.record_episodes([1], jam_loss)

    p = torch.tensor([0.5, 0.5])
    counts = torch.tensor([6, 6])
    # compare with equal difficulty to isolate the meta + anti-jam weighting
    adv.difficulty = torch.tensor([50., 50.])
    scores = adv.score_fn(p, counts, 12)

    assert float(scores[0]) > float(scores[1])

def test_meta_adversary_harvests_and_unjams_and_hardens():
    configs = make_sample_configs()
    adv = MetaCriteriaAdversary(
        configs = configs,
        min_attempts = 6,
        mastery_window = 12,
        mastery_threshold = 0.7,
        jam_threshold = 0.4
    )
    criteria = adv.criteria

    # config 0: mastered with high meta score, plus one harvestable mid-game state
    good_win = criteria.evaluate([True], [False], [False], [35.], [6], [60.], [0.35], [40.], [3])
    cand = harden_selfplay_config(configs[0], np.random.default_rng(0))

    for i in range(12):
        adv.record_episodes([0], good_win, candidate_configs = [cand] if i == 0 else None)

    assert adv.total_harvested == 1
    assert len(adv.configs) == 3

    # config 1: stalemated repeatedly
    jam = criteria.evaluate([False], [False], [True], [32.], [8], [5.], [0.01], [0.], [0])
    for _ in range(12):
        adv.record_episodes([1], jam)

    moves = adv.refresh()
    assert moves['hardened'] >= 1
    assert moves['unjammed'] == 1

    stats = adv.stats()
    assert stats['total_harvested'] == 1
    assert stats['total_unjammed'] == 1
    assert stats['bank_size'] == len(adv.configs)

def test_project_outside_t_block_prevents_overlap():
    bx, by, b_th = 256., 256., 0.
    # point inside the T-stem (u=0, v=75)
    px, py = project_outside_t_block(256., 331., bx, by, b_th, min_clearance = 26.)
    assert abs(px - 256.) >= 40.
    # point inside the crossbar (u=20, v=15)
    px2, py2 = project_outside_t_block(276., 271., bx, by, b_th, min_clearance = 26.)
    assert py2 <= 230. or abs(px2 - 256.) >= 85.

def test_3d_meter_scale_self_play_meta_criteria():
    criteria_3d = SelfPlayMetaCriteria(
        contact_distance = 0.14,
        min_contested_steps = 2,
        min_block_travel = 0.025,
        min_deflection = 0.04,
        meta_threshold = 0.40
    )
    # 0: close contested 3D snatch-and-place win (min_opp_dist = 0.055m)
    # 1: uncontested walk-in (min_opp_dist = 0.25m)
    measure = criteria_3d.evaluate(
        protagonist_success = [True, True],
        opponent_success = [False, False],
        timeout = [False, False],
        min_opp_dist = [0.055, 0.25],
        opp_contact_steps = [4, 0],
        block_travel = [0.09, 0.09],
        angle_deflection = [0.15, 0.02],
        recovery_gain = [0.04, 0.0],
        terminal_dwell = [3, 3]
    )
    assert float(measure.contestedness[0]) > 0.70
    assert float(measure.contestedness[1]) < 0.10
    assert float(measure.meta_score[0]) > float(measure.meta_score[1]) + 0.30

def test_contested_meta_sgs_suppresses_stalemates_and_boosts_contested():
    gate = ContestedMetaSGS(num_configs = 3, window = 10)
    # Config 0: 100% decisive resolution, high contestedness (0.85)
    # Config 1: 0% decisive resolution (all timeout stalemates), low contestedness (0.10)
    # Config 2: unvisited prior
    for _ in range(8):
        gate.update([0, 1], [1.0, 0.0], [0.0, 0.0], [0.85, 0.10])

    base_weights = torch.tensor([1.0, 1.0, 1.0])
    modulated = gate.modulate(base_weights)
    assert float(modulated[0]) > float(modulated[2])
    assert float(modulated[1]) < 0.25 * float(modulated[0])

def test_coupled_matchup_meta_sgs_adapts_speed_tier_by_stage():
    coupled = CoupledMatchupMetaSGS(
        num_stages = 4,
        max_opponents = 4,
        speed_tiers = (0.28, 0.45, 0.65, 0.85),
        target = 0.50,
        kappa = 4.0,
        uniform_prob = 0.0
    )
    # On easy stage 0, slow speeds (0, 1, 2) are mastered (p=1.0), fast speed 3 is at frontier (p=0.50)
    # On hard stage 3, fast speeds (1, 2, 3) fail (p=0.0), slow handicap speed 0 is at frontier (p=0.50)
    for _ in range(8):
        for sp in (0, 1, 2):
            coupled.update([0], 0, [sp], [1.0])
        coupled.update([0], 0, [3], [1.0])
        coupled.update([0], 0, [3], [0.0])

        for sp in (1, 2, 3):
            coupled.update([3], 0, [sp], [0.0])
        coupled.update([3], 0, [0], [1.0])
        coupled.update([3], 0, [0], [0.0])

    p_easy = coupled.speed_probs_for_stage(0, 0)
    p_hard = coupled.speed_probs_for_stage(3, 0)
    assert int(torch.argmax(p_easy).item()) == 3
    assert int(torch.argmax(p_hard).item()) == 0

def test_tactical_archetype_meta_sgs_targets_weakest_counter_strategy():
    tac = TacticalArchetypeMetaSGS(
        target = 0.42,
        kappa = 3.5,
        weakness_gain = 0.80,
        uniform_prob = 0.0
    )
    # Archetype 0 (race_snatch): mastered (p=0.95)
    # Archetype 1 (high_arc_blockade): mastered (p=0.90)
    # Archetype 2 (contested_strip): at frontier weakness (p=0.40)
    for _ in range(10):
        tac.update([0, 1], [1.0, 1.0])
    for k in range(10):
        tac.update([2], [1.0 if k < 4 else 0.0])

    probs = tac.sample_probs()
    assert int(torch.argmax(probs).item()) == 2
    assert float(probs[2]) > 0.65

def test_sim2real_physics_meta_sgs_advances_to_slippery_frontier():
    phys = Sim2RealPhysicsMetaSGS(
        target = 0.48,
        kappa = 3.5,
        uniform_prob = 0.0
    )
    # Master regimes 0, 1, 2 (p=1.0), while regime 3 (slippery_adversary) sits near frontier (p=0.50)
    for _ in range(8):
        phys.update([0, 1, 2], [1.0, 1.0, 1.0])
        phys.update([3], [1.0])
        phys.update([3], [0.0])

    probs = phys.sample_probs()
    assert int(torch.argmax(probs).item()) == 3
    assert float(probs[3]) > 0.60

def test_multi_agent_meta_config_sgs_unified_controller():
    ctrl = MultiAgentMetaConfigSGS(
        num_configs = 16,
        num_stages = 4,
        max_opponents = 4,
        use_contested_gate = True,
        use_coupled_matchup = True,
        use_tactical_archetypes = True,
        use_sim2real_sgs = True,
        seed = 42
    )
    batch = ctrl.sample_meta_batch([0, 1, 2, 3], num_active_opponents = 2)
    assert batch['speed_scales'].shape == (4,)
    assert batch['archetype_ids'].shape == (4,)
    assert batch['regime_ids'].shape == (4,)
    assert batch['friction_scales'].shape == (4,)
    assert batch['mass_scales'].shape == (4,)

    ctrl.update(
        config_ids = [0, 4, 8, 12],
        stages = [0, 1, 2, 3],
        opp_idx = batch['opp_idx'],
        speed_ids = batch['speed_ids'],
        archetype_ids = batch['archetype_ids'],
        regime_ids = batch['regime_ids'],
        win0 = [1.0, 0.0, 1.0, 0.0],
        win1 = [0.0, 1.0, 0.0, 0.0],
        contestedness = [0.8, 0.7, 0.6, 0.2]
    )
    st = ctrl.stats()
    assert 'tactical_rates' in st and 'physics_rates' in st


