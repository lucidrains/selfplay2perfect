import numpy as np

import play2perfect_core as C


def test_assets():
    for name in ("robot", "table", "pipette_body", "pipette_tube"):
        assert C.asset(name).exists()


def test_scene_and_task():
    s = C.scene()
    assert s.robot.name == "iiwa14_sharpa"
    assert len(s.robot.hand.joints) == 22
    assert s.tool.name == "pipette"
    assert s.tool.raw.mesh
    assert any(e.name == "shelf" for e in s.entities)

    task = C.PickTask(s, nworld=1, seed=0, verbose=False)
    obs = task.reset()
    assert obs["object_pos"].shape == (1, 3)
    assert obs["goal_pos"].shape == (1, 3)
    _, reward, done, _ = task.step(np.zeros((1, 29), np.float32))
    assert reward.shape == (1,)
    assert done.shape == (1,)
    task.close()


def test_challenge_bank():
    bank = C.bank(goal_tiers=(0, 1))
    assert len(bank) == 10
    rng = np.random.default_rng(0)
    c = bank[0](rng)
    assert c.preshape in ("open", "pinch")
    assert C.harden(bank[0], rng).difficulty() >= 0.
    assert C.soften(bank[-1], rng).stage >= bank[-1].stage


def test_real_mujoco_contact_physics_and_sim2real():
    from train_pick_place import OBJECT_BID, VectorPickPlaceEnv
    from train_adversarial_pick_place import OBJECT_BID_DUAL, VectorAdversarialPickPlaceEnv

    env_pp = VectorPickPlaceEnv(num_envs=4, use_sim2real=True, seed=7)
    obs_pp, _ = env_pp.reset()
    assert obs_pp["obs"].shape == (4, 46)
    assert obs_pp["priv_obs"].shape == (4, 8)
    assert obs_pp["scene"].shape == (4, 12, 6)
    # Verify Sim2Real randomized mass and friction across worlds
    masses = [env_pp.mjms[i].body_mass[OBJECT_BID] for i in range(4)]
    assert not np.allclose(masses, masses[0])
    _, rew_pp, term_pp, trunc_pp, info_pp = env_pp.step(np.zeros((4, 29), dtype=np.float32))
    assert rew_pp.shape == (4,)
    assert "finger_contacts" in info_pp

    env_adv = VectorAdversarialPickPlaceEnv(num_envs=4, use_sim2real=True, seed=11)
    obs_adv, _ = env_adv.reset()
    assert obs_adv["obs"].shape == (4, 46)
    assert obs_adv["priv_obs"].shape == (4, 8)
    assert obs_adv["scene"].shape == (4, 16, 6)
    masses_adv = [env_adv.mjms[i].body_mass[OBJECT_BID_DUAL] for i in range(4)]
    assert not np.allclose(masses_adv, masses_adv[0])
    _, rew_adv, _, _, info_adv = env_adv.step(np.zeros((4, 29), dtype=np.float32))
    assert rew_adv.shape == (4,)
    assert "fc0_contacts" in info_adv and "fc1_contacts" in info_adv
