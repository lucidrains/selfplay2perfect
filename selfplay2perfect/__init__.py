from selfplay2perfect.agent import (
    ActorCritic,
    PointCloudEncoder,
    RunningNorm
)

from selfplay2perfect.sapg import (
    SAPG,
    SAPGLoss,
    Experience,
    all_reduce_mean_,
    is_distributed
)

from selfplay2perfect.self_play import (
    SelfPlayGoalProposer
)

from selfplay2perfect.success import (
    SuccessCriteria,
    SuccessMeasure
)

from selfplay2perfect.adversary import (
    SelfCertifiedAdversary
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
    curriculum_stats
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
    mirror_3d_xy
)

from selfplay2perfect.trainer import (
    Population,
    load_policy,
    train
)


_LAZY_EXPORTS = {
    'TOOL_TYPES': ('play2perfect_core', 'TOOL_TYPES'),
    'PickTask': ('play2perfect_core', 'PickTask'),
    'make_single_arm': ('play2perfect_core', 'make_single_arm'),
    'make_tool': ('play2perfect_core', 'make_tool'),
    'sample_tool_catalog': ('play2perfect_core', 'sample_tool_catalog'),
    'SingleArmPickPlaceEnv': ('train_pick_place', 'SingleArmPickPlaceEnv'),
    'VectorPickPlaceEnv': ('train_pick_place', 'VectorPickPlaceEnv'),
    'make_single_arm_env': ('train_pick_place', 'make_single_arm_env'),
    'make_single_arm_agent': ('train_pick_place', 'make_single_arm_agent'),
    'rollout_single_arm': ('train_pick_place', 'rollout_single_arm'),
    'VectorAdversarialPickPlaceEnv': ('train_adversarial_pick_place', 'VectorAdversarialPickPlaceEnv'),
    'make_adversarial_env': ('train_adversarial_pick_place', 'make_adversarial_env'),
    'make_adversarial_agent': ('train_adversarial_pick_place', 'make_adversarial_agent')
}

def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib
        mod_name, attr_name = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr_name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

