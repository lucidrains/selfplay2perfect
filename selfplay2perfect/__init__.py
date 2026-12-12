import importlib

from supermimic_pytorch import (
    Actor as SuperMimicActor,
    Critic as SuperMimicCritic,
    HistoryWindow,
    PolicyOptimizer,
    StructuredActor,
    SuperMimic,
    WelfordNormalizer,
    WorldModel,
    WorldModelEnsemble,
    WorldModelTrainer,
)

from selfplay2perfect.agent import (
    ActorCritic,
    PointCloudEncoder,
    RunningNorm,
)

from selfplay2perfect.sapg import (
    SAPG,
    SAPGLoss,
    Experience,
    all_reduce_mean_,
    is_distributed,
)

from selfplay2perfect.self_play import (
    SelfPlayGoalProposer,
)

from selfplay2perfect.success import (
    SuccessCriteria,
    SuccessMeasure,
)

from selfplay2perfect.adversary import (
    SelfCertifiedAdversary,
)

from selfplay2perfect.meta_sgs import (
    ContestedMetaSGS,
    CoupledMatchupMetaSGS,
    MetaCriteriaAdversary,
    MetaSelfPlaySampler,
    MultiAgentMetaConfigSGS,
    SelfPlayMetaCriteria,
    SelfPlayMetaMeasure,
    Sim2RealPhysicsMetaSGS,
    Sim2RealRegime,
    TacticalArchetypeMetaSGS,
    harden_selfplay_config,
    pack_selfplay_config,
    project_outside_t_block,
    selfplay_config_difficulty,
    soften_selfplay_config,
    unjam_selfplay_config,
    unpack_selfplay_config,
)

from selfplay2perfect.metrics import (
    EpisodeAccumulator,
    RunLogger,
    competence_point,
    curriculum_stats,
)

from selfplay2perfect.curriculum import (
    STAGE_NAMES,
    FINE_STAGE_NAMES,
    ADV_STAGE_NAMES,
    ADV_FINE_STAGE_NAMES,
    MonotoneFrontierTracker,
    PickPlaceConfig,
    reverse_pick_place_config,
    build_hierarchical_pick_place_bank,
    PickAndPlaceCurriculum,
    AdversarialPickPlaceConfig,
    adversarial_pick_place_config,
    build_hierarchical_adversarial_bank,
    OpponentLeague,
    AdversarialPickPlaceCurriculum,
    mirror_3d_xy,
)

from selfplay2perfect.trainer import (
    Population,
    load_policy,
    train,
)


_LAZY_EXPORTS = {
    'TOOL_TYPES': ('play2perfect_core', 'TOOL_TYPES'),
    'PickTask': ('play2perfect_core', 'PickTask'),
    'make_single_arm': ('play2perfect_core', 'make_single_arm'),
    'make_tool': ('play2perfect_core', 'make_tool'),
    'sample_tool_catalog': ('play2perfect_core', 'sample_tool_catalog'),
    'Play2PerfectDexEnv': ('selfplay2perfect.envs.play2perfect_dex', 'Play2PerfectDexEnv'),
    'Play2PerfectReward': ('selfplay2perfect.envs.play2perfect_dex', 'Play2PerfectReward'),
    'GoalPoseRelabeler': ('selfplay2perfect.envs.play2perfect_dex', 'GoalPoseRelabeler'),
    'get_reachable_goal_bank': ('selfplay2perfect.envs.play2perfect_dex', 'get_reachable_goal_bank'),
    'get_tool_pools': ('selfplay2perfect.envs.play2perfect_dex', 'get_tool_pools'),
    'play_state_to_obs': ('selfplay2perfect.envs.play2perfect_dex', 'play_state_to_obs'),
    'play_state_to_critic_feat': ('selfplay2perfect.envs.play2perfect_dex', 'play_state_to_critic_feat'),
    'play_termination_fn': ('selfplay2perfect.envs.play2perfect_dex', 'play_termination_fn'),
    'GoalInvariantWorldModel': ('selfplay2perfect.play_supermimic', 'GoalInvariantWorldModel'),
    'Play2PerfectActor': ('selfplay2perfect.play_supermimic', 'Play2PerfectActor'),
    'Play2PerfectCritic': ('selfplay2perfect.play_supermimic', 'Play2PerfectCritic'),
    'Play2PerfectDeployPolicy': ('selfplay2perfect.play_supermimic', 'Play2PerfectDeployPolicy'),
    'build_play2perfect_supermimic': ('selfplay2perfect.play_supermimic', 'build_play2perfect_supermimic'),
    'evaluate_play2perfect': ('selfplay2perfect.play_supermimic', 'evaluate_play2perfect'),
    'render_play2perfect_showcase': ('selfplay2perfect.play_supermimic', 'render_play2perfect_showcase'),
    'save_alternating_convergence_plot': ('selfplay2perfect.play_supermimic', 'save_alternating_convergence_plot'),
    'save_method_comparison_plot': ('selfplay2perfect.play_supermimic', 'save_method_comparison_plot'),
    'PickPlaceDexEnv': ('selfplay2perfect.envs.pick_and_place_dex', 'PickPlaceDexEnv'),
    'PickPlaceGoalRelabeler': ('selfplay2perfect.envs.pick_and_place_dex', 'PickPlaceGoalRelabeler'),
    'PickPlaceReward': ('selfplay2perfect.envs.pick_and_place_dex', 'PickPlaceReward'),
    'DIM_PRIV': ('selfplay2perfect.vision_dagger', 'DIM_PRIV'),
    'DIM_PROPRIO': ('selfplay2perfect.vision_dagger', 'DIM_PROPRIO'),
    'DIM_PROPRIO_WITH_GOAL': ('selfplay2perfect.vision_dagger', 'DIM_PROPRIO_WITH_GOAL'),
    'DEFAULT_CAMERA_SPECS': ('selfplay2perfect.vision_dagger', 'DEFAULT_CAMERA_SPECS'),
    'VISION_IMAGE_SIZE': ('selfplay2perfect.vision_dagger', 'VISION_IMAGE_SIZE'),
    'VISION_NUM_VIEWS': ('selfplay2perfect.vision_dagger', 'VISION_NUM_VIEWS'),
    'MultiViewWorkspaceRenderer': ('selfplay2perfect.vision_dagger', 'MultiViewWorkspaceRenderer'),
    'Play2PerfectVisionDaggerEnv': ('selfplay2perfect.vision_dagger', 'Play2PerfectVisionDaggerEnv'),
    'Play2PerfectVisionDeployPolicy': ('selfplay2perfect.vision_dagger', 'Play2PerfectVisionDeployPolicy'),
    'Play2PerfectVisionStudentActor': ('selfplay2perfect.vision_dagger', 'Play2PerfectVisionStudentActor'),
    'compose_vision_hud_frame': ('selfplay2perfect.vision_dagger', 'compose_vision_hud_frame'),
    'distill_vision_student': ('selfplay2perfect.vision_dagger', 'distill_vision_student'),
    'evaluate_vision_student': ('selfplay2perfect.vision_dagger', 'evaluate_vision_student'),
    'make_vision_augment_fn': ('selfplay2perfect.vision_dagger', 'make_vision_augment_fn'),
    'play_state_to_priv': ('selfplay2perfect.vision_dagger', 'play_state_to_priv'),
    'play_state_to_proprio': ('selfplay2perfect.vision_dagger', 'play_state_to_proprio'),
    'save_vision_comparison_plot': ('selfplay2perfect.vision_dagger', 'save_vision_comparison_plot'),
    'save_vision_dagger_plot': ('selfplay2perfect.vision_dagger', 'save_vision_dagger_plot'),
    'student_actor_from_config': ('selfplay2perfect.vision_dagger', 'student_actor_from_config'),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr_name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
