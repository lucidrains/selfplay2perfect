import numpy as np

import play2perfect_core as C
import play2perfect_env as E
from play2perfect_env import REWARDS, RewardTerm, Scene


def test_config_sections():
    config = E.load_config()
    play, pick = config.play, config.pick

    assert play.name == "play"
    assert pick.name == "pick"
    assert pick.robot.arm.joints == play.robot.arm.joints
    assert pick.scene.table.size == play.scene.table.size
    assert pick.task.pick.default_tool == "pipette"
    assert pick.task.type == "pick"
    assert "base.xml" in config.templates


def test_assets_registry():
    assets = E.AssetRegistry.from_config(E.PLAY_CONFIG.assets)

    assert assets.path("robot").exists()
    assert assets.path("table").exists()
    assert "<mesh" in assets.urdf_fragment("robot")[0]


def test_scene_is_composable():
    assets = E.AssetRegistry.from_config(E.PLAY_CONFIG.assets)
    scene = Scene("custom", assets, E.PLAY_CONFIG.simulation)
    scene.add_entity("floor", '<geom name="floor" type="plane" size="1 1 0.1"/>')

    xml = scene.xml()
    assert 'model="custom"' in xml
    assert 'name="floor"' in xml
    assert "$" not in xml


def test_default_scene_renders():
    xml = E.build_scene_xml()
    assert "<mujoco" in xml
    assert 'name="object"' in xml
    assert 'name="goal"' in xml
    assert "$" not in xml


def test_reward_terms_are_registered():
    composer = E.RewardComposer.from_config(E.PICK_CONFIG.task.reward)
    assert [term.name for term in composer.terms] == ["distance", "lift_height", "success_bonus"]


def test_builtin_registries():
    assert {"pick", "play"} <= set(E.TASKS.keys())
    assert "keypoint" in E.SCENARIOS
    assert "lift" in E.REWARDS
    assert callable(E.make)
    assert callable(C.make_tool)


def test_custom_reward_term():
    @REWARDS.register("constant_test")
    class ConstantReward(RewardTerm):
        def value(self, env):
            return np.full(env.nworld, self.params["value"])

    class Dummy:
        nworld = 2

    term = REWARDS.create("constant_test", value=3.0)
    assert np.allclose(term(Dummy()), 3.0)


def test_diverse_tool_catalog_12_types():
    expected_tools = (
        "hammer",
        "screwdriver",
        "marker",
        "spatula",
        "eraser",
        "brush",
        "pipette",
        "mallet",
        "wrench",
        "chisel",
        "scalpel",
        "roller",
    )
    assert tuple(C.TOOL_TYPES) == expected_tools
    catalog = C.sample_tool_catalog(seed=42)
    assert set(catalog.keys()) == set(expected_tools)

    for name, tool in catalog.items():
        assert tool.type == name
        assert len(tool.proxies) == 3, f"{name} must have 3-segment axial collision proxies"
        assert 0.015 <= tool.mass <= 0.060, f"{name} mass {tool.mass} out of calibrated range"
        assert np.all(np.asarray(tool.inertia) > 0.0)
        for radius, half_length, center in tool.proxies:
            assert 0.006 <= radius <= 0.020
            assert half_length > 0.0
            assert isinstance(center, float)

    # Check multi-part anatomical diversity
    assert catalog["hammer"].head is not None
    assert catalog["mallet"].head_cyl is not None
    assert catalog["roller"].head_cyl is not None
    assert catalog["screwdriver"].bulb is not None
    assert catalog["spatula"].head is not None
    assert catalog["wrench"].head is not None
    assert catalog["pipette"].mesh == "pipette"
    assert len(catalog["pipette"].mesh_parts) == 2


def test_bake_tool_to_mjm_and_pick_task_set_tool():
    from copy import copy
    import mujoco
    import train_pick_place as tpp

    catalog = C.sample_tool_catalog(seed=42)
    mjm = copy(tpp.MJM)
    mesh0_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "mesh0_vis")
    head_box_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "head_box_vis")
    head_cyl_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "head_cyl_vis")

    # Bake procedural tool (hammer) -> mesh should be hidden, head_box visible
    E.bake_tool_to_mjm(mjm, catalog["hammer"], orig_mesh_pos=tpp.ORIG_MESH_POS)
    assert mjm.geom_rgba[mesh0_id, 3] == 0.0
    assert mjm.geom_rgba[head_box_id, 3] == 1.0
    assert np.isclose(mjm.body_mass[tpp.OBJECT_BID], catalog["hammer"].mass)

    # Bake cylindrical head tool (mallet) -> head_cyl visible
    E.bake_tool_to_mjm(mjm, catalog["mallet"], orig_mesh_pos=tpp.ORIG_MESH_POS)
    assert mjm.geom_rgba[head_cyl_id, 3] == 1.0
    assert np.isclose(mjm.body_mass[tpp.OBJECT_BID], catalog["mallet"].mass)

    # Bake mesh tool (pipette) -> mesh should be restored
    E.bake_tool_to_mjm(mjm, catalog["pipette"], orig_mesh_pos=tpp.ORIG_MESH_POS)
    assert mjm.geom_rgba[mesh0_id, 3] == 1.0
    assert np.allclose(mjm.geom_pos[mesh0_id], tpp.ORIG_MESH_POS[0])

    # Test PickTask.set_tool
    task = C.PickTask(seed=0)
    task.set_tool(catalog["wrench"])
    obs = task.reset()
    assert task.impl.tool.type == "wrench"
    assert task.impl.tools[0].type == "wrench"
    assert "object_pos" in obs


def test_vector_pick_place_env_diverse_tools():
    import torch
    import train_pick_place as tpp

    env = tpp.VectorPickPlaceEnv(num_envs=12, max_steps=8, seed=7)
    obs_dict, _ = env.reset()
    env.reset_slots(np.arange(12), explicit_tools=list(C.TOOL_TYPES))
    assert obs_dict["obs"].shape == (12, tpp.VectorPickPlaceEnv.DIM_OBS)
    assert obs_dict["priv_obs"].shape == (12, tpp.VectorPickPlaceEnv.DIM_PRIV_OBS)
    assert obs_dict["scene"].shape == (12, tpp.VectorPickPlaceEnv.NUM_POINTS, tpp.VectorPickPlaceEnv.DIM_POINT)
    assert list(env.tool_names) == list(C.TOOL_TYPES)

    # Step 1 iteration with zero actions and verify finite real MuJoCo physics
    acts = torch.zeros((12, tpp.VectorPickPlaceEnv.DIM_ACTION), dtype=torch.float32)
    next_dict, rewards, terms, truncs, _ = env.step(acts)
    assert next_dict["obs"].shape == (12, tpp.VectorPickPlaceEnv.DIM_OBS)
    assert np.all(np.isfinite(next_dict["obs"]))
    assert np.all(np.isfinite(rewards))


def test_single_arm_ergonomics():
    import selfplay2perfect as sp2p

    # 1. One-line single-arm PickTask via E.make / selfplay2perfect
    task = E.make("single_arm", tool="hammer", goal_tier=1, seed=0)
    assert task.tool_name == "hammer"
    assert task.goal_tier == 1
    obs = task.reset(tool="spatula", goal_tier=0)
    assert task.tool_name == "spatula"
    assert task.goal_tier == 0
    assert "object_pos" in obs
    task.close()

    # 2. One-line single-arm vectorized RL env & agent via selfplay2perfect / train_pick_place
    env = sp2p.make_single_arm_env(num_envs=4, tool="mallet", goal_tier=1, use_sim2real=True, seed=3)
    obs_dict, _ = env.reset()
    assert env.tool_names == ["mallet"] * 4
    assert np.all(env.tiers == 1)

    env.reset(tool="roller", goal_tier=0)
    assert env.tool_names == ["roller"] * 4
    assert np.all(env.tiers == 0)

    agent = sp2p.make_single_arm_agent()
    assert agent.dim_action == 29
    assert tuple(sp2p.TOOL_TYPES) == tuple(C.TOOL_TYPES)


