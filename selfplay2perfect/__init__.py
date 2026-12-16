import importlib

from supermimic_pytorch import (
    Actor as SuperMimicActor,
    AnticipatoryContactHead,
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
    'DIM_PROPRIO': ('selfplay2perfect.vision', 'DIM_PROPRIO'),
    'DIM_PROPRIO_WITH_GOAL': ('selfplay2perfect.vision', 'DIM_PROPRIO_WITH_GOAL'),
    'DIM_SCENE': ('selfplay2perfect.vision', 'DIM_SCENE'),
    'DEFAULT_CAMERA_SPECS': ('selfplay2perfect.vision', 'DEFAULT_CAMERA_SPECS'),
    'VISION_IMAGE_SIZE': ('selfplay2perfect.vision', 'VISION_IMAGE_SIZE'),
    'VISION_NUM_VIEWS': ('selfplay2perfect.vision', 'VISION_NUM_VIEWS'),
    'MultiViewWorkspaceRenderer': ('selfplay2perfect.vision', 'MultiViewWorkspaceRenderer'),
    'Play2PerfectVisionActor': ('selfplay2perfect.vision', 'Play2PerfectVisionActor'),
    'Play2PerfectVisionDeployPolicy': ('selfplay2perfect.vision', 'Play2PerfectVisionDeployPolicy'),
    'VisionHistory': ('selfplay2perfect.vision', 'VisionHistory'),
    'assemble_actor_obs': ('selfplay2perfect.vision', 'assemble_actor_obs'),
    'augment_vision': ('selfplay2perfect.vision', 'augment_vision'),
    'compose_vision_hud_frame': ('selfplay2perfect.vision', 'compose_vision_hud_frame'),
    'evaluate_vision_policy': ('selfplay2perfect.vision', 'evaluate_vision_policy'),
    'format_vision_eval': ('selfplay2perfect.vision', 'format_vision_eval'),
    'play_state_to_proprio': ('selfplay2perfect.vision', 'play_state_to_proprio'),
    'play_state_to_scene': ('selfplay2perfect.vision', 'play_state_to_scene'),
    'scene_reconstruction_loss': ('selfplay2perfect.vision', 'scene_reconstruction_loss'),
    'vision_actor_from_config': ('selfplay2perfect.vision', 'vision_actor_from_config'),
    'AsymmetricConfig': ('selfplay2perfect.asymmetric', 'AsymmetricConfig'),
    'AsymmetricPOStats': ('selfplay2perfect.asymmetric', 'AsymmetricPOStats'),
    'AsymmetricRollout': ('selfplay2perfect.asymmetric', 'AsymmetricRollout'),
    'AsymmetricVisionPolicyOptimizer': ('selfplay2perfect.asymmetric', 'AsymmetricVisionPolicyOptimizer'),
    'AsymmetricVisionTrainer': ('selfplay2perfect.asymmetric', 'AsymmetricVisionTrainer'),
    'save_asymmetric_plot': ('selfplay2perfect.asymmetric', 'save_asymmetric_plot'),
    'train_asymmetric_vision_policy': ('selfplay2perfect.asymmetric', 'train_asymmetric_vision_policy'),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr_name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
