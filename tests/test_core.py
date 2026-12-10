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
    from selfplay2perfect.envs.play2perfect_dex import DIM_ACTION, DIM_STATE, Play2PerfectDexEnv

    env = Play2PerfectDexEnv(num_envs=4, families=('hammer', 'wrench', 'mallet', 'pipette'), use_sim2real=True, seed=7)
    assert env.states.shape == (4, DIM_STATE)
    # Verify Sim2Real randomized mass across worlds
    masses = [env.mjms[i].body_mass[env.obj_bid] for i in range(4)]
    assert not np.allclose(masses, masses[0])
    ns, nc, term, trunc, info = env.step(np.zeros((4, DIM_ACTION), dtype=np.float32))
    assert ns.shape == (4, DIM_STATE)
    assert nc.shape == (4, 5)
    assert 'kp_error' in info and 'rot_error_deg' in info
    env.close()
