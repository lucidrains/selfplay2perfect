# 29-dof kuka iiwa14 + sharpa hand tabletop pick-and-place
# single-stage asymmetric actor-critic (privileged critic & world model, deployable 3-cam VisionSimba actor)

from __future__ import annotations

import json
from pathlib import Path

import fire
import torch
from tqdm import tqdm

from selfplay2perfect.asymmetric import save_asymmetric_plot, train_asymmetric_vision_policy
from selfplay2perfect.envs.pick_and_place_dex import (
    DEFAULT_PICK_XY_RANGE,
    DEFAULT_PLACE_XY_RANGE,
    PickPlaceDexEnv,
    PickPlaceGoalRelabeler,
    PickPlaceReward,
)
from selfplay2perfect.envs.play2perfect_dex import parse_csv
from selfplay2perfect.play_supermimic import default, exists, select_device
from selfplay2perfect.vision import (
    evaluate_vision_policy,
    format_vision_eval,
    vision_actor_from_config,
)

# helpers

def load_checkpoint_result(ckpt_path: Path, perception: str, device: torch.device) -> dict:
    assert ckpt_path.exists(), f'vision_ckpt not found: {ckpt_path}'
    ckpt = torch.load(ckpt_path, map_location = device, weights_only = False)
    metrics_path = ckpt_path.parent / f'metrics_{ckpt.get("mode", f"asymmetric_{perception}")}.json'
    history = json.loads(metrics_path.read_text())['history'] if metrics_path.exists() else ckpt.get('history', [])

    return dict(
        best_ckpt = str(ckpt_path),
        history = history,
        env_steps = int(ckpt.get('env_steps', 0)),
    )

def evaluate_causal_ablation(
    ckpt_path: Path,
    eval_env_factory,
    reward_fn,
    device: torch.device,
    out_path: Path,
    primary_history: list[dict],
    *,
    horizon: int,
    save_video: bool,
    blind_result: dict | None = None,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location = device, weights_only = False)
    actor = vision_actor_from_config(ckpt['actor_cfg']).to(device)
    actor.load_state_dict(ckpt['actor'])
    actor.eval()

    eval_kw = dict(reward_fn = reward_fn, horizon = horizon, clean_reset = True)
    video_path = (out_path / 'asymmetric_vision' / 'pick_place_asymmetric_vision.mp4') if save_video else None
    steps_k = int(ckpt.get('env_steps', 0)) // 1000

    live = evaluate_vision_policy(
        eval_env_factory,
        actor,
        device,
        camera_mode = 'live',
        render_path = video_path,
        render_label = f'Asymmetric VisionSimba 3-Cam ({steps_k}k)',
        **eval_kw,
    )
    gt_diag = evaluate_vision_policy(eval_env_factory, actor, device, use_gt_diag = True, **eval_kw)
    blackout = evaluate_vision_policy(eval_env_factory, actor, device, camera_mode = 'blackout', **eval_kw)
    freeze_t0 = evaluate_vision_policy(eval_env_factory, actor, device, camera_mode = 'freeze_t0', **eval_kw)

    ablation = dict(gt_diag = gt_diag, live = live, blackout = blackout, freeze_t0 = freeze_t0)
    if exists(blind_result) and exists(blind_result.get('best_final')):
        ablation['blind'] = blind_result['best_final']

    lines = [
        '[Causal Vision Ablation — Single-Stage Asymmetric Actor-Critic]',
        f'  GT-Scene Diagnostic            : {format_vision_eval(gt_diag)}',
        f'  3-Cam VisionSimba (Live)       : {format_vision_eval(live)}',
        f'  3-Cam VisionSimba (Blackout)   : {format_vision_eval(blackout)}',
        f'  3-Cam VisionSimba (Frozen t=0) : {format_vision_eval(freeze_t0)}',
    ]
    if 'blind' in ablation:
        lines.append(f'  Blind Proprio-Only Control     : {format_vision_eval(ablation["blind"])}')
    tqdm.write('\n'.join(lines))

    ablation_bars = [
        ('GT-Scene\nDiag', gt_diag, '#9467bd'),
        ('VisionSimba\n3-Cam Live', live, '#17becf'),
        ('VisionSimba\nBlackout', blackout, '#d62728'),
        ('VisionSimba\nFrozen t=0', freeze_t0, '#ff7f0e'),
    ]
    if 'blind' in ablation:
        ablation_bars.append(('Blind\nProprio Only', ablation['blind'], '#7f7f7f'))

    save_asymmetric_plot(
        primary_history,
        out_path / 'asymmetric_vision_comparison.png',
        blind_history = blind_result['history'] if exists(blind_result) else None,
        ablation_bars = ablation_bars,
    )
    (out_path / 'causal_ablation.json').write_text(json.dumps(ablation, indent = 2))
    return ablation

# cli entrypoint

def run(
    out_dir: str = 'runs/pick_place_asymmetric',
    families: tuple[str, ...] | str = ('mallet',),
    seed: int = 42,
    use_vision: bool = True,
    blind: bool = False,
    vision_ckpt: str | None = None,
    resume_from: str | None = None,
    num_envs: int = 16,
    eval_episodes: int = 16,
    horizon: int = 100,
    in_hand_frac: float = 0.35,
    run_blind_control: bool = False,
    run_causal_ablation: bool = True,
    save_video: bool = True,
    device: str | None = None,
    **train_kwargs,
) -> dict:
    dev = select_device(device)
    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)

    tool_families = default(parse_csv(families), ('mallet',))
    perception = 'blind' if blind else ('vision' if use_vision else 'state')
    reward_fn = PickPlaceReward().to(dev)
    relabeler = PickPlaceGoalRelabeler(DEFAULT_PLACE_XY_RANGE, device = dev)

    env_kwargs = dict(
        families = tool_families,
        max_steps = horizon,
        pick_xy_range = DEFAULT_PICK_XY_RANGE,
        place_xy_range = DEFAULT_PLACE_XY_RANGE,
    )
    train_env_factory = lambda: PickPlaceDexEnv(
        num_envs = num_envs,
        split = 'train',
        in_hand_frac = in_hand_frac,
        seed = seed,
        **env_kwargs,
    )
    eval_env_factory = lambda: PickPlaceDexEnv(
        num_envs = eval_episodes,
        split = 'test',
        in_hand_frac = 0.,
        balanced_eval = True,
        seed = seed + 3000,
        **env_kwargs,
    )

    shared_kwargs = dict(
        train_env_factory = train_env_factory,
        eval_env_factory = eval_env_factory,
        reward_fn = reward_fn,
        relabeler = relabeler,
        seed = seed,
        horizon = horizon,
        include_goal = False,
        in_hand_frac = in_hand_frac,
        clean_eval_reset = True,
        save_video = save_video,
        device = dev,
        **train_kwargs,
    )

    if exists(vision_ckpt):
        primary_result = load_checkpoint_result(Path(vision_ckpt), perception, dev)
    else:
        primary_result = train_asymmetric_vision_policy(
            out_dir = out_path / f'asymmetric_{perception}',
            perception = perception,
            resume_from = resume_from,
            **shared_kwargs,
        )

    result: dict = {f'asymmetric_{perception}': primary_result}
    if perception != 'vision':
        return result

    blind_result = (
        train_asymmetric_vision_policy(out_dir = out_path / 'asymmetric_blind', perception = 'blind', **shared_kwargs)
        if run_blind_control else None
    )
    if exists(blind_result):
        result['asymmetric_blind'] = blind_result

    best_ckpt = Path(primary_result['best_ckpt'])
    if run_causal_ablation and best_ckpt.exists():
        result['causal_ablation'] = evaluate_causal_ablation(
            best_ckpt,
            eval_env_factory,
            reward_fn,
            dev,
            out_path,
            primary_result['history'],
            horizon = horizon,
            save_video = save_video,
            blind_result = blind_result,
        )

    return result

if __name__ == '__main__':
    fire.Fire(run, serialize = lambda _: '')
