## selfplay2perfect (wip)

Implementation of [Play2Perfect](https://play2perfect.github.io/), from Tyler Ga Wei Lum et al. of Stanford, with alternating [`supermimic-pytorch`](https://github.com/lucidrains/supermimic-pytorch) world-model training, Self Play, and [AlphaNIST](https://arxiv.org/abs/2610.13354) Success-Guided Sampling (SGS).

## install

```shell
$ pip install selfplay2perfect
```

## usage

Train a single 29-DoF policy (`KUKA iiwa14 + Sharpa Hand`) with alternating SuperMimic ↔ HPO/PPO or pure PPO/HPO baselines, scaling tools and diverse/chained 6D goals via CLI (runs with `tqdm` progress bars and periodically saves checkpoints, `metrics.json`, `convergence.png`, and 3D videos/GIFs):

```shell
# alternating SuperMimic (WM + BPTT) <-> HPO (or --policy_opt_method=ppo)
$ python examples/train_play2perfect_supermimic.py \
    --mode=alternating \
    --num_tool_families=12 \
    --train_per_family=10 \
    --num_goals=4096 \
    --chain_goals=True \
    --goal_pos_scale=1.0 \
    --goal_rot_max_deg=180 \
    --save_every=15

# pure SuperMimic / pure PPO / pure HPO for comparison
$ python examples/train_play2perfect_supermimic.py --mode=supermimic
$ python examples/train_play2perfect_supermimic.py --mode=ppo
$ python examples/train_play2perfect_supermimic.py --mode=hpo

# single-stage asymmetric actor-critic with 3-camera VisionSimba (privileged critic + world model, zero teacher distillation)
$ python examples/train_pick_and_place_vision.py --use_vision=True
$ python examples/train_play2perfect_supermimic.py --use_vision=True

# compare runs (6-panel plot + env-step / wall-clock speedup table)
$ python examples/compare_play2perfect.py \
    "SuperMimic=runs/play2perfect_supermimic_alt_hpo/metrics.json" \
    "PPO=runs/play2perfect_ppo_only/metrics.json" \
    --out=runs/comparison.png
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
@misc{liao2026supermimicscalinghumanoidwholebody,
    title   = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
    author  = {Qiayuan Liao and Yiyang Shao and Junfeng Long and Kevin Zakka and Roberto Horowitz and Pieter Abbeel and Koushil Sreenath},
    year    = {2026},
    eprint  = {2610.28480},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2610.28480},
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
