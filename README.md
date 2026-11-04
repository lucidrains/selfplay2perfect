## selfplay2perfect (wip)

Implementation of [Play2Perfect](https://play2perfect.github.io/), from Tyler Ga Wei Lum et al. of Stanford, with a Self Play element and [AlphaNIST](https://arxiv.org/abs/2610.13354) Success-Guided Sampling (SGS).

## install

```shell
$ pip install selfplay2perfect
```

## usage

```python
import torch
from selfplay2perfect import (
    ActorCritic,
    PointCloudEncoder,
    SAPG,
    SuccessCriteria,
    PickAndPlaceCurriculum,
    MultiAgentMetaConfigSGS,
    make_single_arm,
    make_single_arm_env,
    rollout_single_arm,
    TOOL_TYPES
)

# single-arm 29-dof kuka + sharpa task across 12 tools
# ('hammer', 'screwdriver', 'marker', 'spatula', 'eraser', 'brush', 'pipette', 'mallet', 'wrench', 'chisel', 'scalpel', 'roller')

task = make_single_arm(tool = 'hammer', goal_tier = 0)
obs = task.reset(tool = 'spatula', goal_tier = 1)

# vectorized single-arm real mujoco + sim2real rl environment

env = make_single_arm_env(
    num_envs = 64,
    tool = 'wrench',
    goal_tier = 0,
    use_sim2real = True
)

obs_dict, _ = env.reset()

# alphanist sensory-fused actor-critic + sapg

agent = ActorCritic(
    dim_obs = 46,
    dim_action = 29,
    dim_priv_obs = 8,
    num_blocks = 4,
    scene_encoder = PointCloudEncoder(dim_point = 6, dim_hidden = 128, dim_embed = 96)
)

sapg = SAPG(
    agent,
    num_blocks = 4
)

# binary success criteria + hierarchical sgs curriculum

criteria = SuccessCriteria(
    pos_tolerance = 0.038,
    rot_tolerance = 2.40,
    dwell_steps = 3,
    min_finger_contacts = 2
)

curriculum = PickAndPlaceCurriculum(
    ladder_size = 55,
    native_size = 11,
    hierarchical = True
)

# multi-agent meta-sgs curriculum for adversarial self-play

meta_sgs = MultiAgentMetaConfigSGS()
batch = meta_sgs.sample(batch_size = 32)
```

## train

```shell
# single-arm 3d pick-and-place across all 12 tools (or pass --tool=hammer --goal_tier=0)
$ uv run train_pick_place.py

# two-player 3d adversarial snatch-and-place self-play
$ uv run train_adversarial_pick_place.py

# dexterous play pretraining
$ uv run train_play.py
```

## citations

```bibtex
@misc{lum2026play2perfectmattersdexterousplay,
    title   = {Play2Perfect: What Matters in Dexterous Play Pretraining for Precise Assembly?}, 
    author  = {Tyler Ga Wei Lum and Kushal Kedia and C. Karen Liu and Jeannette Bohg},
    year    = {2026},
    eprint  = {2606.26428},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2606.26428}, 
}
```

```bibtex
@misc{zhang2026alphanistemergentassemblyskills,
    title     = {AlphaNIST: Emergent Assembly Skills from Binary Task Rewards}, 
    author    = {Octi Zhang and Iretiayo Akinola and Rosario Scalise and Mateo Guaman Castro and Patrick Yin and Tobias Widmer and Miles Macklin and Chris Amevor and Dylan Turpin and Dirk Van Gelder and Jan Carius and Ankur Handa and Gavriel State and Yunrong Guo and Yashraj Narang},
    year      = {2026},
    eprint    = {2610.13354},
    archivePrefix = {arXiv},
    primaryClass = {cs.AI},
    url       = {https://arxiv.org/abs/2610.13354}, 
}
```

```bibtex
@misc{zhang2026omnireset,
    title     = {OmniReset: Success-Guided Sampling for Reinforcement Learning},
    author    = {Octi Zhang and others},
    year      = {2026},
    eprint    = {2610.12465},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url       = {https://arxiv.org/abs/2610.12465},
}
```

```bibtex
@inproceedings{singla2024sapg,
    title     = {SAPG: Split and Aggregate Policy Gradients},
    author    = {Jayesh Singla and Ananye Agarwal and Deepak Pathak},
    booktitle = {International Conference on Machine Learning (ICML)},
    year      = {2024},
    url       = {https://arxiv.org/abs/2407.20230},
}
```
