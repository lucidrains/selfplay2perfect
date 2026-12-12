from __future__ import annotations

from copy import copy
import json
import math
from pathlib import Path
import time
from typing import Callable, Sequence

from einops import rearrange, repeat
from ema_pytorch import EMA
import mujoco
import numpy as np
import torch
from torch import Tensor, as_tensor
import torch.nn.functional as F
from torch.nn import Identity, Linear, Module, RMSNorm, SiLU, init
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_einops_utils import safe_cat, temp_eval
from tqdm import tqdm
from x_mlps_pytorch import VisionSimba
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP
from x_ppo import DaggerDistiller, mse_loss

from supermimic_pytorch import HistoryWindow, WelfordNormalizer

from selfplay2perfect.envs.play2perfect_dex import (
    DIM_ACTION,
    DIM_GOAL,
    DIM_OBS,
    DIM_STATE,
    NUM_FINGERS,
    SL_CONTACTS,
    SL_DQ_ARM,
    SL_FT_POS,
    SL_GOAL,
    SL_GOAL_POS,
    SL_OBJ_POS,
    SL_OBJ_ROT,
    SL_OBJ_VEL,
    SL_PALM_POS,
    SL_PALM_ROT,
    SL_Q_ARM,
    SL_Q_HAND,
    TABLE_ORIGIN,
    TABLE_TOP_Z,
    mat_to_quat_wxyz_np,
    play_state_to_obs,
    rot6d_to_mat_np,
)
from selfplay2perfect.play_supermimic import (
    Play2PerfectActor,
    Play2PerfectDeployPolicy,
    default,
    exists,
    select_device,
)

# constants

# unprivileged robot proprioception only (joint encoders + fk; zero object, goal, tool, or contact state):
# q_arm(7) + q_hand(22) + dq_arm(7) + palm_pos(3) + palm_rot6d(6) + ft_rel_palm(15) = 60

DIM_PROPRIO = 60
DIM_PROPRIO_WITH_GOAL = DIM_PROPRIO + DIM_GOAL  # 69

# training-only privileged aux target (never fed to the student):
# obj_pos(3) + goal_pos(3) + obj_rel_palm(3) + goal_rel_obj(3) + obj_rot6d(6) + obj_vel(6) + contacts(5) = 29

DIM_PRIV = 29

VISION_NUM_VIEWS = 3
VISION_IMAGE_SIZE = 64
VISION_CHANNELS = 3

# 3 fixed complementary cameras around the tabletop workspace (unoccluded by kuka arm base at +y)

DEFAULT_CAMERA_SPECS = (
    ('Cam 1 Front-Left',   48.0, -30.0, 0.78),
    ('Cam 2 Front-Right', 132.0, -30.0, 0.78),
    ('Cam 3 Overhead',     90.0, -74.0, 0.72),
)
DEFAULT_CAMERA_LOOKAT = np.array([0.005, 0.015, TABLE_TOP_Z + 0.055], dtype = np.float64)

# helpers

def import_pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt

def load_hud_font(font_size: int = 14):
    from PIL import ImageFont

    for font_path in (
        '/System/Library/Fonts/Menlo.ttc',
        '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
        '/System/Library/Fonts/Helvetica.ttc',
    ):
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, font_size)
            except Exception:
                pass

    return ImageFont.load_default()

def make_free_camera(
    lookat: np.ndarray,
    distance: float,
    azimuth: float,
    elevation: float,
) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = np.asarray(lookat, dtype = np.float64)
    camera.distance = float(distance)
    camera.azimuth = float(azimuth)
    camera.elevation = float(elevation)
    return camera

# state split (strict unprivileged proprio vs training-only aux target)

def play_state_to_proprio(state: Tensor, *, include_goal: bool = False) -> Tensor:
    palm_pos = state[..., SL_PALM_POS]
    fingertip_pos = rearrange(state[..., SL_FT_POS], '... (f c) -> ... f c', f = NUM_FINGERS)
    fingertip_rel_palm = rearrange(fingertip_pos - rearrange(palm_pos, '... c -> ... 1 c'), '... f c -> ... (f c)')

    parts = [
        state[..., SL_Q_ARM],
        state[..., SL_Q_HAND],
        state[..., SL_DQ_ARM],
        palm_pos,
        state[..., SL_PALM_ROT],
        fingertip_rel_palm,
    ]

    if include_goal:
        parts.append(state[..., SL_GOAL])

    return torch.cat(parts, dim = -1)

def play_state_to_priv(state: Tensor) -> Tensor:
    palm_pos = state[..., SL_PALM_POS]
    obj_pos = state[..., SL_OBJ_POS]
    goal_pos = state[..., SL_GOAL_POS]

    return torch.cat((
        obj_pos,
        goal_pos,
        obj_pos - palm_pos,
        goal_pos - obj_pos,
        state[..., SL_OBJ_ROT],
        state[..., SL_OBJ_VEL],
        state[..., SL_CONTACTS],
    ), dim = -1)

# 3-camera offscreen workspace renderer

class MultiViewWorkspaceRenderer:
    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        image_size: int = VISION_IMAGE_SIZE,
        camera_specs: Sequence[tuple[str, float, float, float]] = DEFAULT_CAMERA_SPECS,
        lookat: np.ndarray = DEFAULT_CAMERA_LOOKAT,
        fast_render: bool = True,
    ):
        self.render_model = copy(model)
        self.image_size = int(image_size)
        self.camera_specs = tuple(
            (str(name), float(azimuth), float(elevation), float(distance))
            for name, azimuth, elevation, distance in camera_specs
        )
        self.num_views = len(self.camera_specs)
        self.lookat = np.asarray(lookat, dtype = np.float64).copy()
        self.fast_render = bool(fast_render)

        self.obj_body_id = mujoco.mj_name2id(self.render_model, mujoco.mjtObj.mjOBJ_BODY, 'object')
        self.goal_body_id = mujoco.mj_name2id(self.render_model, mujoco.mjtObj.mjOBJ_BODY, 'goal')
        self.obj_visual_geom_ids = np.array([
            geom_id for geom_id in range(self.render_model.ngeom)
            if int(self.render_model.geom_bodyid[geom_id]) == self.obj_body_id
            and int(self.render_model.geom_group[geom_id]) == 2
        ], dtype = np.int32)

        self.scene_option = mujoco.MjvOption()
        self.scene_option.geomgroup[:3] = 1
        self.scene_option.geomgroup[3] = 0

        self.cameras = [
            make_free_camera(self.lookat, distance, azimuth, elevation)
            for _, azimuth, elevation, distance in self.camera_specs
        ]
        self.renderer = mujoco.Renderer(self.render_model, height = self.image_size, width = self.image_size)

        if self.fast_render:
            for flag in (
                mujoco.mjtRndFlag.mjRND_SHADOW,
                mujoco.mjtRndFlag.mjRND_REFLECTION,
                mujoco.mjtRndFlag.mjRND_SKYBOX,
            ):
                self.renderer.scene.flags[flag] = 0

    def sync_slot_visuals(self, slot_model: mujoco.MjModel | None):
        if not exists(slot_model) or len(self.obj_visual_geom_ids) == 0:
            return

        geom_ids = self.obj_visual_geom_ids
        self.render_model.geom_size[geom_ids] = slot_model.geom_size[geom_ids]
        self.render_model.geom_pos[geom_ids] = slot_model.geom_pos[geom_ids]
        self.render_model.geom_rgba[geom_ids] = slot_model.geom_rgba[geom_ids]

    def render_one(self, mj_data: mujoco.MjData, *, slot_model: mujoco.MjModel | None = None) -> np.ndarray:
        # returns (num_views, 3, height, width) uint8 rgb

        self.sync_slot_visuals(slot_model)
        views = np.empty((self.num_views, VISION_CHANNELS, self.image_size, self.image_size), dtype = np.uint8)

        for view_idx, camera in enumerate(self.cameras):
            self.renderer.update_scene(mj_data, camera = camera, scene_option = self.scene_option)
            views[view_idx] = rearrange(self.renderer.render(), 'h w c -> c h w')

        return views

    def render_batch(
        self,
        mj_datas: Sequence[mujoco.MjData],
        *,
        slot_models: Sequence[mujoco.MjModel] | None = None,
        sync_tool_visuals: bool = True,
    ) -> np.ndarray:
        if exists(slot_models) and sync_tool_visuals:
            return np.stack([
                self.render_one(mj_data, slot_model = slot_model)
                for mj_data, slot_model in zip(mj_datas, slot_models)
            ], axis = 0)

        return np.stack([self.render_one(mj_data) for mj_data in mj_datas], axis = 0)

    def render_env(self, env) -> np.ndarray:
        should_sync = not getattr(env, 'single_tool_visual', False)
        return self.render_batch(
            env.mjds,
            slot_models = env.mjms if should_sync else None,
            sync_tool_visuals = should_sync,
        )

    def close(self):
        if exists(self.renderer):
            self.renderer.close()
            self.renderer = None

# multi-view VisionSimba student policy

class Play2PerfectVisionStudentActor(Module):
    # deployable 29-dof visuomotor student: unprivileged proprio + past actions + 3-cam VisionSimba

    def __init__(
        self,
        obs_window: int = 2,
        action_window: int = 2,
        vision_window: int = 2,
        image_size: int = VISION_IMAGE_SIZE,
        num_views: int = VISION_NUM_VIEWS,
        include_goal: bool = False,
        vision_dim: int = 48,
        vision_depth: int = 2,
        vision_dim_proj: int = 24,
        vision_dim_out: int = 128,
        vision_downsample_factor: int = 8,
        vision_share_params: bool = False,
        vision_view_embed_mode: str = 'film',
        vision_combine_views: str = 'concat',
        vision_pool_weight: float | str | None = None,
        dim_hiddens: tuple[int, ...] = (512, 512, 256),
        use_vision: bool = True,
        predict_aux_priv: bool = True,
    ):
        super().__init__()
        self.obs_window = int(obs_window)
        self.action_window = int(action_window)
        self.vision_window = int(vision_window)
        self.image_size = int(image_size)
        self.num_views = int(num_views)
        self.include_goal = bool(include_goal)
        self.dim_proprio = DIM_PROPRIO_WITH_GOAL if self.include_goal else DIM_PROPRIO
        self.dim_action = DIM_ACTION
        self.dim_hiddens = tuple(int(hidden) for hidden in dim_hiddens)
        self.use_vision = bool(use_vision)

        self.proprio_norm = WelfordNormalizer(self.dim_proprio)
        self.proprio_history = HistoryWindow(self.obs_window, self.dim_proprio, pad_mode = 'replicate')
        self.action_history = HistoryWindow(self.action_window, DIM_ACTION, lag = 1, pad_mode = 'zero')

        dim_proprio_flat = self.obs_window * self.dim_proprio
        dim_actions_flat = self.action_window * DIM_ACTION

        if self.use_vision:
            self.vision_encoder = VisionSimba(
                dim = vision_dim,
                channels = self.vision_window * VISION_CHANNELS,
                dim_out = vision_dim_out,
                depth = vision_depth,
                expansion_factor = 2.,
                dim_proj = vision_dim_proj,
                image_size = (self.image_size, self.image_size),
                downsample_factor = vision_downsample_factor,
                coord_conv = True,
                pool_weight = vision_pool_weight,
                num_views = self.num_views,
                share_params = vision_share_params,
                view_embed_mode = vision_view_embed_mode,
                combine_views = vision_combine_views,
            )
            dim_vision_out = int(self.vision_encoder.dim_out)
            self.vision_norm = RMSNorm(dim_vision_out)
        else:
            self.vision_encoder = None
            self.vision_norm = None
            dim_vision_out = 0

        self.dim_vision_out = dim_vision_out
        self.dim_in = dim_proprio_flat + dim_actions_flat + dim_vision_out

        self.aux_feat = Identity()
        self.net = NormedMLP(self.dim_in, *self.dim_hiddens, DIM_ACTION, activation = SiLU())
        init.orthogonal_(self.net.layers[-1][0].weight, gain = 0.01)
        init.zeros_(self.net.layers[-1][0].bias)

        # training-only aux head decoding 29-d object/target pose & contacts from vision + proprio

        self.aux_priv_head = (
            NormedMLP(dim_vision_out + dim_proprio_flat, 256, DIM_PRIV, activation = SiLU())
            if predict_aux_priv else None
        )

    def init_proprio_norm_from_teacher(self, teacher_obs_norm: WelfordNormalizer, sample_states: Tensor | None = None):
        device = self.proprio_norm.mean.device

        if self.include_goal and exists(sample_states):
            self.proprio_norm.update(play_state_to_proprio(sample_states.to(device), include_goal = True))

        self.proprio_norm.mean[:DIM_PROPRIO].copy_(teacher_obs_norm.mean[:DIM_PROPRIO].to(device))
        self.proprio_norm.m2[:DIM_PROPRIO].copy_(teacher_obs_norm.m2[:DIM_PROPRIO].to(device))

        if not (self.include_goal and exists(sample_states)):
            self.proprio_norm.count.copy_(teacher_obs_norm.count.to(device))

        self.proprio_norm.freeze()

    def encode_vision(self, vision_window: Tensor) -> Tensor:
        images = rearrange(vision_window, 'b w v c height width -> b v (w c) height width')
        images = images.float() * (2. / 255.) - 1. if images.dtype == torch.uint8 else images.float() * 2. - 1.
        return self.vision_norm(self.vision_encoder(images))

    def extract_features(self, state: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        proprio_window = state['proprio']
        past_actions = state['past_act']

        assert proprio_window.shape[-1] == self.dim_proprio, (
            f'expected {self.dim_proprio}-d unprivileged proprio, got {proprio_window.shape[-1]} '
            f'(never pass privileged {DIM_OBS}-d teacher obs or {DIM_STATE}-d full state)'
        )

        proprio_flat = rearrange(self.proprio_norm.normalize(proprio_window), 'b w d -> b (w d)')
        actions_flat = rearrange(past_actions, 'b w d -> b (w d)')

        if self.use_vision:
            vision_embed = self.encode_vision(state['vision'])
            actor_features = torch.cat((proprio_flat, actions_flat, vision_embed), dim = -1)
            aux_features = self.aux_feat(torch.cat((vision_embed, proprio_flat), dim = -1))
            return actor_features, aux_features

        actor_features = torch.cat((proprio_flat, actions_flat), dim = -1)
        aux_features = self.aux_feat(proprio_flat)
        return actor_features, aux_features

    def forward(self, state: dict[str, Tensor], *, return_aux: bool = False):
        actor_features, aux_features = self.extract_features(state)
        action = self.net(actor_features).tanh()

        if return_aux:
            aux_pred = self.aux_priv_head(aux_features) if exists(self.aux_priv_head) else None
            return action, aux_pred

        return action

    def predict_aux(self, state: dict[str, Tensor]) -> Tensor | None:
        if not exists(self.aux_priv_head):
            return None

        _, aux_features = self.extract_features(state)
        return self.aux_priv_head(aux_features)

def student_actor_from_config(config: dict) -> Play2PerfectVisionStudentActor:
    kwargs = dict(config)

    if 'img_size' in kwargs and 'image_size' not in kwargs:
        kwargs['image_size'] = kwargs.pop('img_size')
    if 'vis_window' in kwargs and 'vision_window' not in kwargs:
        kwargs['vision_window'] = kwargs.pop('vis_window')
    if 'dim_hiddens' in kwargs:
        kwargs['dim_hiddens'] = tuple(int(hidden) for hidden in kwargs['dim_hiddens'])

    return Play2PerfectVisionStudentActor(**kwargs)

# streaming deploy policy (with live / blackout / freeze_t0 causal modes)

class Play2PerfectVisionDeployPolicy:
    def __init__(
        self,
        actor: Play2PerfectVisionStudentActor,
        batch_size: int,
        device: torch.device,
        *,
        camera_mode: str = 'live',
    ):
        assert camera_mode in ('live', 'blackout', 'freeze_t0'), f'unknown camera_mode {camera_mode!r}'
        self.actor = actor
        self.batch_size = int(batch_size)
        self.device = device
        self.camera_mode = camera_mode

        self.proprio_cache = None
        self.vision_buffer = None
        self.frozen_first_frame = None
        self.action_cache = actor.action_history.init_cache(self.batch_size, device = device)

    def step_vision(self, vision_uint8: np.ndarray | Tensor | None) -> Tensor | None:
        if not self.actor.use_vision:
            return None

        assert exists(vision_uint8), '3-camera vision frames required when actor.use_vision=True'
        frames = as_tensor(vision_uint8, dtype = torch.uint8, device = self.device)

        if self.camera_mode == 'blackout':
            frames = torch.zeros_like(frames)
        elif self.camera_mode == 'freeze_t0':
            self.frozen_first_frame = default(self.frozen_first_frame, frames.clone())
            frames = self.frozen_first_frame

        if not exists(self.vision_buffer):
            self.vision_buffer = repeat(frames, 'b ... -> b w ...', w = self.actor.vision_window).contiguous()
        else:
            if self.actor.vision_window > 1:
                self.vision_buffer[:, :-1] = self.vision_buffer[:, 1:].clone()
            self.vision_buffer[:, -1] = frames

        return self.vision_buffer

    @torch.no_grad()
    def __call__(self, proprio: Tensor, vision: np.ndarray | Tensor | None = None, *, return_aux: bool = False):
        assert proprio.shape[-1] == self.actor.dim_proprio, (
            f'expected {self.actor.dim_proprio}-d proprio, got {proprio.shape[-1]}'
        )

        proprio_window, self.proprio_cache = self.actor.proprio_history.step(proprio, self.proprio_cache)
        past_actions = self.actor.action_history.read(self.action_cache)

        state = dict(proprio = proprio_window, past_act = past_actions)
        vision_window = self.step_vision(vision)
        if exists(vision_window):
            state['vision'] = vision_window

        output = self.actor(state, return_aux = return_aux)
        action = output[0] if return_aux else output
        self.action_cache = self.actor.action_history.push(action, self.action_cache)
        return output

    def reset(self, done: Tensor | None = None):
        if not exists(done):
            self.proprio_cache = None
            self.vision_buffer = None
            self.frozen_first_frame = None
            self.action_cache = self.actor.action_history.init_cache(self.batch_size, device = self.device)
            return

        self.proprio_cache = self.actor.proprio_history.reset(self.proprio_cache, done)
        self.action_cache = self.actor.action_history.reset(self.action_cache, done)

        if exists(self.vision_buffer):
            self.vision_buffer[done] = 0
        if exists(self.frozen_first_frame):
            self.frozen_first_frame[done] = 0

# vectorized env adapter for x_ppo.DaggerDistiller

class Play2PerfectVisionDaggerEnv:
    def __init__(
        self,
        envs,
        renderer: MultiViewWorkspaceRenderer | None,
        teacher_obs_norm: WelfordNormalizer,
        priv_norm: WelfordNormalizer | None = None,
        *,
        obs_window: int = 2,
        action_window: int = 2,
        include_goal: bool = False,
        device: torch.device = torch.device('cpu'),
    ):
        self.envs = envs
        self.renderer = renderer
        self.teacher_obs_norm = teacher_obs_norm
        self.priv_norm = priv_norm
        self.include_goal = bool(include_goal)
        self.device = device
        self.num_envs = envs.num_envs

        self.teacher_obs_history = HistoryWindow(obs_window, DIM_OBS, pad_mode = 'replicate')
        self.action_history = HistoryWindow(action_window, DIM_ACTION, lag = 1, pad_mode = 'zero')
        self.teacher_obs_cache = None
        self.action_cache = None

    @torch.no_grad()
    def build_obs(self) -> dict[str, np.ndarray | Tensor]:
        states = as_tensor(self.envs.states, dtype = torch.float32, device = self.device)
        teacher_obs = self.teacher_obs_norm.normalize(play_state_to_obs(states))
        teacher_obs_window, self.teacher_obs_cache = self.teacher_obs_history.step(teacher_obs, self.teacher_obs_cache)
        past_actions = self.action_history.read(self.action_cache)

        teacher_features = safe_cat((
            rearrange(teacher_obs_window, 'b w d -> b (w d)'),
            rearrange(past_actions, 'b w d -> b (w d)'),
        ), dim = -1)

        proprio = play_state_to_proprio(states, include_goal = self.include_goal)
        priv = play_state_to_priv(states)
        priv = self.priv_norm.normalize(priv) if exists(self.priv_norm) else priv

        obs: dict[str, np.ndarray | Tensor] = dict(
            proprio = proprio.detach().cpu().numpy(),
            past_act = past_actions.detach(),
            teacher_feat = teacher_features.detach(),
            priv = priv.detach(),
        )

        if exists(self.renderer):
            obs['vision'] = self.renderer.render_env(self.envs)

        return obs

    def reset(self):
        self.envs.reset_all()
        self.teacher_obs_cache = None
        self.action_cache = self.action_history.init_cache(self.num_envs, device = self.device)
        return self.build_obs(), {}

    def step(self, actions):
        actions_tensor = as_tensor(actions, dtype = torch.float32, device = self.device).clamp(-1., 1.)
        self.action_cache = self.action_history.push(actions_tensor, self.action_cache)

        _, _, terminated, truncated, _ = self.envs.step(actions_tensor.detach().cpu().numpy(), auto_reset = True)
        done = terminated | truncated

        if done.any():
            done_mask = as_tensor(done, dtype = torch.bool, device = self.device)
            self.teacher_obs_cache = self.teacher_obs_history.reset(self.teacher_obs_cache, done_mask)
            self.action_cache = self.action_history.reset(self.action_cache, done_mask)

        zero_rewards = np.zeros(self.num_envs, dtype = np.float32)
        return self.build_obs(), zero_rewards, terminated, truncated, {}

def make_vision_augment_fn(noise_std: float = 0.015, brightness_jitter: float = 0.05):
    def augment(state: dict[str, Tensor]) -> dict[str, Tensor]:
        if 'vision' not in state:
            return state

        vision = state['vision']
        frames = vision.float() * (1. / 255.) if vision.dtype == torch.uint8 else vision.float()

        if brightness_jitter > 0.:
            jitter_shape = (frames.shape[0], 1, 1, 1, 1, 1)
            scale = 1. + (torch.rand(jitter_shape, device = frames.device) * 2. - 1.) * brightness_jitter
            shift = (torch.rand(jitter_shape, device = frames.device) * 2. - 1.) * (brightness_jitter * 0.5)
            frames = frames * scale + shift

        if noise_std > 0.:
            frames = frames + torch.randn_like(frames) * noise_std

        return {**state, 'vision': frames.clamp_(0., 1.)}

    return augment

# hud composition & rollout video export

def compose_vision_hud_frame(
    hero_rgb: np.ndarray,
    cam_views_chw: np.ndarray | None,
    camera_specs: Sequence[tuple[str, float, float, float]],
    header: str,
    footer: str,
    *,
    accent_rgb: tuple[int, int, int] = (23, 190, 207),
) -> np.ndarray:
    from PIL import Image, ImageDraw

    image = Image.fromarray(hero_rgb)
    draw = ImageDraw.Draw(image)
    width, height = image.size

    draw.rectangle([0, 0, width, 32], fill = (16, 20, 28))
    draw.rectangle([0, 0, 6, 32], fill = accent_rgb)
    draw.text((14, 7), header, fill = (244, 248, 252), font = load_hud_font(13 if len(header) > 46 else 15))
    draw.rectangle([0, height - 28, width, height], fill = (16, 20, 28))
    draw.text((10, height - 22), footer, fill = (224, 234, 244), font = load_hud_font(12))
    hero_frame = np.asarray(image)

    if not exists(cam_views_chw):
        return hero_frame

    tile_size = height // len(camera_specs)
    cam_font = load_hud_font(11)
    tiles = []

    for view_idx, (cam_name, *_) in enumerate(camera_specs):
        view_rgb = rearrange(cam_views_chw[view_idx], 'c h w -> h w c')
        tile = Image.fromarray(view_rgb).resize((tile_size, tile_size), Image.NEAREST)
        tile_draw = ImageDraw.Draw(tile)
        tile_draw.rectangle([0, 0, tile_size, 20], fill = (16, 20, 28))
        tile_draw.rectangle([0, 0, 4, 20], fill = accent_rgb)
        tile_draw.text((7, 3), cam_name, fill = (235, 242, 250), font = cam_font)
        tile_draw.rectangle([0, 0, tile_size - 1, tile_size - 1], outline = (45, 55, 70), width = 1)
        tiles.append(np.asarray(tile))

    strip = np.concatenate(tiles, axis = 0)
    if strip.shape[0] < height:
        pad = np.full((height - strip.shape[0], tile_size, 3), 16, dtype = np.uint8)
        strip = np.concatenate((strip, pad), axis = 0)

    return np.concatenate((hero_frame, strip), axis = 1)

def render_vision_eval_video(
    env,
    qpos_history: np.ndarray,
    goal_pos_history: np.ndarray,
    goal_rot_history: np.ndarray,
    meta_history: list[dict],
    slot_idx: int,
    *,
    render_path: Path,
    render_label: str,
    render_accent: tuple[int, int, int] = (23, 190, 207),
    cam_image_size: int | None = VISION_IMAGE_SIZE,
    camera_specs: Sequence[tuple[str, float, float, float]] = DEFAULT_CAMERA_SPECS,
    camera_lookat: np.ndarray = DEFAULT_CAMERA_LOOKAT,
    fps: int = 20,
) -> dict:
    import imageio.v2 as imageio

    mj_model = copy(env.mjms[slot_idx])
    mj_data = mujoco.MjData(mj_model)
    is_mocap_goal = hasattr(env, 'goal_mocap_id') and int(env.goal_mocap_id) >= 0

    scene_option = mujoco.MjvOption()
    scene_option.geomgroup[:3] = 1
    scene_option.geomgroup[3] = 0

    hero_renderer = mujoco.Renderer(mj_model, height = 480, width = 480)
    hero_camera = make_free_camera(np.array([0.005, 0.02, TABLE_TOP_Z + 0.08]), 0.98, 128., -24.)
    cam_renderer = (
        MultiViewWorkspaceRenderer(mj_model, image_size = cam_image_size, camera_specs = camera_specs, lookat = camera_lookat)
        if exists(cam_image_size) else None
    )

    frames = []
    try:
        for step, meta in enumerate(meta_history):
            mj_data.qpos[:] = qpos_history[step]

            if is_mocap_goal:
                mj_data.mocap_pos[env.goal_mocap_id] = [
                    float(goal_pos_history[step, 0]),
                    float(goal_pos_history[step, 1]),
                    TABLE_TOP_Z + 0.002,
                ]
                mj_data.mocap_quat[env.goal_mocap_id] = [1., 0., 0., 0.]
            else:
                mj_model.body_pos[env.goal_bid] = goal_pos_history[step] + TABLE_ORIGIN
                mj_model.body_quat[env.goal_bid] = mat_to_quat_wxyz_np(rot6d_to_mat_np(goal_rot_history[step]))

            mujoco.mj_forward(mj_model, mj_data)
            hero_renderer.update_scene(mj_data, camera = hero_camera, scene_option = scene_option)
            cam_views = cam_renderer.render_one(mj_data) if exists(cam_renderer) else None

            status = 'PLACED!' if meta['placed'] else ('LIFTED' if meta['lifted'] else ('GRASPED' if meta['grasped'] else 'REACH'))
            header = f'{render_label} | {meta["tool"].upper()} | {status}'
            footer = (
                f't={step:03d} | z:{meta["z_cm"]:+4.1f}cm (pk {meta["peak_z_cm"]:4.1f}cm) '
                f'| xy_err:{meta["xy_err_cm"]:4.1f}cm | c:{meta["contacts"]} | ret:{meta["ret"]:5.1f}'
            )
            frames.append(compose_vision_hud_frame(
                hero_renderer.render().copy(),
                cam_views,
                camera_specs,
                header,
                footer,
                accent_rgb = render_accent,
            ))
    finally:
        hero_renderer.close()
        if exists(cam_renderer):
            cam_renderer.close()

    render_path = Path(render_path)
    render_path.parent.mkdir(parents = True, exist_ok = True)
    mp4_path = render_path.with_suffix('.mp4')
    webp_path = render_path.with_suffix('.webp')
    strip_path = render_path.with_name(f'filmstrip_{render_path.stem}.png')

    if frames:
        padded_frames = frames + [frames[-1]] * 12
        imageio.mimsave(mp4_path, padded_frames, fps = fps, codec = 'libx264', quality = 8, macro_block_size = 1)
        imageio.mimsave(webp_path, padded_frames[::2], fps = max(8, fps // 2), loop = 0, quality = 72, method = 4)
        frame_indices = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype = int)
        imageio.imwrite(strip_path, np.concatenate([frames[frame_idx] for frame_idx in frame_indices], axis = 1))

    return dict(mp4 = str(mp4_path), webp = str(webp_path), filmstrip = str(strip_path))

# shared held-out tabletop rollout evaluation (teacher & vision student)

@torch.no_grad()
def evaluate_policy_rollout(
    env_factory: Callable,
    step_policy_fn: Callable,
    device: torch.device,
    *,
    reward_fn: Module | None = None,
    teacher_actor: Play2PerfectActor | None = None,
    teacher_obs_norm: WelfordNormalizer | None = None,
    priv_norm: WelfordNormalizer | None = None,
    horizon: int = 100,
    clean_reset: bool = True,
    render_path: Path | None = None,
    render_label: str = 'Policy',
    render_accent: tuple[int, int, int] = (23, 190, 207),
    render_cam_image_size: int | None = VISION_IMAGE_SIZE,
    camera_specs: Sequence[tuple[str, float, float, float]] = DEFAULT_CAMERA_SPECS,
    camera_lookat: np.ndarray = DEFAULT_CAMERA_LOOKAT,
) -> dict:
    env = env_factory()
    num_envs = env.num_envs
    env.reset_all(clean = clean_reset)

    track_teacher = exists(teacher_actor) and exists(teacher_obs_norm)
    teacher_obs_cache = None
    teacher_action_cache = teacher_actor.action_history.init_cache(num_envs, device = device) if track_teacher else None
    priv_mean = priv_norm.mean.to(device) if exists(priv_norm) else None
    priv_std = priv_norm.std.to(device) if exists(priv_norm) else None

    alive = np.ones(num_envs, dtype = bool)
    lifted_ever = np.zeros(num_envs, dtype = bool)
    grasped_ever = np.zeros(num_envs, dtype = bool)
    success_ever = np.zeros(num_envs, dtype = bool)
    peak_lift_cm = np.zeros(num_envs, dtype = np.float32)
    min_xy_cm = np.full(num_envs, 999., dtype = np.float32)
    min_pos_cm = np.full(num_envs, 999., dtype = np.float32)
    returns = np.zeros(num_envs, dtype = np.float64)

    action_mses = []
    obj_loc_errors_mm = []
    goal_loc_errors_mm = []
    action_delta_sq = []
    prev_actions = None

    should_render = exists(render_path)
    qpos_history = np.empty((horizon, num_envs, env.mjms[0].nq), dtype = np.float64) if should_render else None
    goal_pos_history = np.empty((horizon, num_envs, 3), dtype = np.float32) if should_render else None
    goal_rot_history = np.empty((horizon, num_envs, 6), dtype = np.float32) if should_render else None
    meta_by_slot: list[list[dict]] = [[] for _ in range(num_envs)] if should_render else []

    try:
        for step in range(horizon):
            step_alive = alive.copy()

            if alive.any():
                states = as_tensor(env.states, dtype = torch.float32, device = device)
                actions, pred_priv_norm = step_policy_fn(env, states)
                actions_np = actions.cpu().numpy()

                if track_teacher:
                    teacher_obs = teacher_obs_norm.normalize(play_state_to_obs(states))
                    teacher_obs_window, teacher_obs_cache = teacher_actor.obs_history.step(teacher_obs, teacher_obs_cache)
                    teacher_features = safe_cat((
                        rearrange(teacher_obs_window, 'b w d -> b (w d)'),
                        rearrange(teacher_actor.action_history.read(teacher_action_cache), 'b w d -> b (w d)'),
                    ), dim = -1)

                    with temp_eval(teacher_actor):
                        teacher_actions = teacher_actor(teacher_features).cpu().numpy()

                    action_mses.append(float(np.mean((actions_np[step_alive] - teacher_actions[step_alive]) ** 2)))
                    teacher_action_cache = teacher_actor.action_history.push(actions, teacher_action_cache)

                if exists(pred_priv_norm) and exists(priv_mean):
                    pred_priv = (pred_priv_norm * priv_std + priv_mean).cpu().numpy()
                    true_priv = play_state_to_priv(states).cpu().numpy()
                    obj_err = np.linalg.norm(pred_priv[step_alive, 0:3] - true_priv[step_alive, 0:3], axis = -1) * 1000.
                    goal_err = np.linalg.norm(pred_priv[step_alive, 3:6] - true_priv[step_alive, 3:6], axis = -1) * 1000.
                    obj_loc_errors_mm.append(float(np.mean(obj_err)))
                    goal_loc_errors_mm.append(float(np.mean(goal_err)))

                if exists(prev_actions):
                    action_delta_sq.append(float(np.mean((actions_np[step_alive] - prev_actions[step_alive]) ** 2)))
                prev_actions = actions_np.copy()

                next_states, _, terminated, _, info = env.step(actions_np, auto_reset = False)

                if exists(reward_fn):
                    step_rewards = reward_fn(as_tensor(next_states, dtype = torch.float32, device = device), actions = actions)
                    returns[step_alive] += step_rewards.cpu().numpy()[step_alive]

                lifted_ever |= info['lifted'] & step_alive
                grasped_ever |= info['grasped'] & step_alive
                success_ever |= info['place_hit' if 'place_hit' in info else 'goal_hit'] & step_alive

                obj_z_cm = next_states[:, SL_OBJ_POS.start + 2] * 100.
                peak_lift_cm = np.maximum(peak_lift_cm, np.where(step_alive, obj_z_cm, 0.))

                if 'xy_error' in info:
                    xy_err_cm = info['xy_error'] * 100.
                else:
                    obj_xy = next_states[:, SL_OBJ_POS.start : SL_OBJ_POS.start + 2]
                    xy_err_cm = np.linalg.norm(obj_xy - env.goal_pos[:, :2], axis = -1) * 100.

                pos_err_cm = info['pos_error'] * 100.
                min_xy_cm = np.where(step_alive, np.minimum(min_xy_cm, xy_err_cm), min_xy_cm)
                min_pos_cm = np.where(step_alive, np.minimum(min_pos_cm, pos_err_cm), min_pos_cm)

                if should_render:
                    for slot_idx in range(num_envs):
                        qpos_history[step, slot_idx] = (
                            env.mjds[slot_idx].qpos if (step_alive[slot_idx] or step == 0)
                            else qpos_history[step - 1, slot_idx]
                        )
                        goal_pos_history[step, slot_idx] = env.goal_pos[slot_idx]
                        goal_rot_history[step, slot_idx] = env.goal_rot[slot_idx]
                        meta_by_slot[slot_idx].append(dict(
                            tool = env.slot_family[slot_idx],
                            z_cm = float(obj_z_cm[slot_idx]),
                            peak_z_cm = float(peak_lift_cm[slot_idx]),
                            xy_err_cm = float(xy_err_cm[slot_idx]),
                            contacts = int(round(float(info['n_contacts'][slot_idx]))),
                            grasped = bool(grasped_ever[slot_idx]),
                            lifted = bool(lifted_ever[slot_idx]),
                            placed = bool(success_ever[slot_idx]),
                            ret = float(returns[slot_idx]),
                        ))

                alive &= ~terminated
            elif should_render:
                for slot_idx in range(num_envs):
                    qpos_history[step, slot_idx] = qpos_history[step - 1, slot_idx]
                    goal_pos_history[step, slot_idx] = goal_pos_history[step - 1, slot_idx]
                    goal_rot_history[step, slot_idx] = goal_rot_history[step - 1, slot_idx]
                    meta_by_slot[slot_idx].append(meta_by_slot[slot_idx][-1])
            else:
                break

        media = None
        if should_render:
            best_slot = int(np.argmax(success_ever.astype(np.float64) * 1000. + returns))
            media = render_vision_eval_video(
                env,
                qpos_history[:, best_slot],
                goal_pos_history[:, best_slot],
                goal_rot_history[:, best_slot],
                meta_by_slot[best_slot],
                best_slot,
                render_path = Path(render_path),
                render_label = render_label,
                render_accent = render_accent,
                cam_image_size = render_cam_image_size,
                camera_specs = camera_specs,
                camera_lookat = camera_lookat,
            )
    finally:
        env.close()

    metrics = dict(
        ev_return = round(float(returns.mean()), 2),
        ev_success_pct = round(float(success_ever.mean() * 100.), 1),
        ev_lift_pct = round(float(lifted_ever.mean() * 100.), 1),
        ev_grasp_pct = round(float(grasped_ever.mean() * 100.), 1),
        ev_max_lift_cm = round(float(peak_lift_cm.mean()), 1),
        ev_xy_err_cm = round(float(min_xy_cm.mean()), 2),
        ev_pos_err_cm = round(float(min_pos_cm.mean()), 2),
        ev_survival_pct = round(float(alive.mean() * 100.), 1),
        ev_da_rms = round(float(math.sqrt(np.mean(action_delta_sq))) if action_delta_sq else 0., 3),
    )

    if action_mses:
        metrics['ev_act_mse'] = round(float(np.mean(action_mses)), 5)
    if obj_loc_errors_mm:
        metrics['ev_obj_loc_mm'] = round(float(np.mean(obj_loc_errors_mm)), 2)
    if goal_loc_errors_mm:
        metrics['ev_goal_loc_mm'] = round(float(np.mean(goal_loc_errors_mm)), 2)
    if exists(media):
        metrics['media'] = media

    return metrics

@torch.no_grad()
def evaluate_vision_student(
    env_factory,
    student: Play2PerfectVisionStudentActor,
    device: torch.device,
    *,
    reward_fn: Module | None = None,
    renderer: MultiViewWorkspaceRenderer | None = None,
    teacher_actor: Play2PerfectActor | None = None,
    teacher_obs_norm: WelfordNormalizer | None = None,
    priv_norm: WelfordNormalizer | None = None,
    horizon: int = 100,
    clean_reset: bool = True,
    camera_mode: str = 'live',
    camera_specs: Sequence[tuple[str, float, float, float]] = DEFAULT_CAMERA_SPECS,
    camera_lookat: np.ndarray = DEFAULT_CAMERA_LOOKAT,
    render_path: Path | None = None,
    render_label: str = 'VisionSimba Student (3-Cam)',
    render_accent: tuple[int, int, int] = (23, 190, 207),
) -> dict:
    owns_renderer = student.use_vision and not exists(renderer)
    active_renderer = renderer
    deploy_policy = None

    def step_student(env, states: Tensor):
        nonlocal active_renderer, deploy_policy

        if owns_renderer and not exists(active_renderer):
            active_renderer = MultiViewWorkspaceRenderer(
                env.proto['mjm'],
                image_size = student.image_size,
                camera_specs = camera_specs,
                lookat = camera_lookat,
            )

        if not exists(deploy_policy):
            deploy_policy = Play2PerfectVisionDeployPolicy(student, env.num_envs, device, camera_mode = camera_mode)

        proprio = play_state_to_proprio(states, include_goal = student.include_goal)
        vision_frames = active_renderer.render_env(env) if student.use_vision else None
        output = deploy_policy(proprio, vision_frames, return_aux = exists(student.aux_priv_head))
        return output if isinstance(output, tuple) else (output, None)

    try:
        with temp_eval(student):
            return evaluate_policy_rollout(
                env_factory,
                step_student,
                device,
                reward_fn = reward_fn,
                teacher_actor = teacher_actor,
                teacher_obs_norm = teacher_obs_norm,
                priv_norm = priv_norm,
                horizon = horizon,
                clean_reset = clean_reset,
                render_path = render_path,
                render_label = render_label,
                render_accent = render_accent,
                render_cam_image_size = student.image_size if student.use_vision else None,
                camera_specs = camera_specs,
                camera_lookat = camera_lookat,
            )
    finally:
        if owns_renderer and exists(active_renderer):
            active_renderer.close()

def format_vision_eval(metrics: dict) -> str:
    parts = [
        f'ret {metrics["ev_return"]:6.1f}',
        f'succ {metrics["ev_success_pct"]:5.1f}%',
        f'lift {metrics["ev_lift_pct"]:4.0f}% ({metrics["ev_max_lift_cm"]:4.1f}cm)',
        f'xy {metrics["ev_xy_err_cm"]:4.1f}cm',
    ]

    if 'ev_act_mse' in metrics:
        parts.append(f'mse {metrics["ev_act_mse"]:.4f}')
    if 'ev_obj_loc_mm' in metrics:
        parts.append(f'obj {metrics["ev_obj_loc_mm"]:4.1f}mm')
    if 'ev_goal_loc_mm' in metrics:
        parts.append(f'pad {metrics["ev_goal_loc_mm"]:4.1f}mm')

    return ' | '.join(parts)

# plotting

def save_vision_dagger_plot(
    history: list[dict],
    teacher_eval: dict,
    out_path: Path | str,
    *,
    title: str = 'Play2Perfect 29-DoF Pick-and-Place — 3-Camera VisionSimba DAgger',
):
    if len(history) < 2:
        return

    plt = import_pyplot()
    fig, axes = plt.subplots(2, 2, figsize = (12., 7.6), dpi = 150)
    steps_k = [entry['env_steps'] / 1000. for entry in history]

    def plot_panel(ax, key, ylabel, plot_title, teacher_key = None, color = '#17becf'):
        ax.plot(steps_k, [entry[key] for entry in history], '-o', ms = 3.5, lw = 2., color = color, label = 'VisionSimba 3-Cam Student')
        if exists(teacher_key) and teacher_key in teacher_eval:
            ax.axhline(
                teacher_eval[teacher_key],
                ls = '--',
                lw = 1.6,
                color = '#9467bd',
                label = f'Privileged Teacher ({teacher_eval[teacher_key]:.1f})',
            )
        ax.set(title = plot_title, xlabel = 'DAgger Env Steps (k)', ylabel = ylabel)
        ax.grid(alpha = 0.3)
        ax.legend(fontsize = 8.5)

    plot_panel(axes[0, 0], 'ev_success_pct', 'Success %', 'Pick-and-Place Success % (Held-Out)', teacher_key = 'ev_success_pct')
    axes[0, 0].set_ylim(-5, 105)
    plot_panel(axes[0, 1], 'ev_return', 'Episode Return', 'Episode Return (Held-Out)', teacher_key = 'ev_return')

    ax = axes[1, 0]
    if 'ev_act_mse' in history[-1]:
        ax.plot(steps_k, [entry.get('ev_act_mse', float('nan')) for entry in history], '-o', ms = 3.2, lw = 2., color = '#ff7f0e', label = 'Action MSE (29-DoF)')
        ax.set_yscale('log')
        ax.set(title = 'Held-Out Action Imitation MSE vs Teacher', xlabel = 'DAgger Env Steps (k)', ylabel = 'Action MSE')
        ax.grid(alpha = 0.3)
        ax.legend(fontsize = 8.5)
    else:
        plot_panel(ax, 'ev_xy_err_cm', 'cm', 'Min Target Pad XY Error (cm)', teacher_key = 'ev_xy_err_cm')

    ax = axes[1, 1]
    if 'ev_obj_loc_mm' in history[-1]:
        ax.plot(steps_k, [entry.get('ev_obj_loc_mm', float('nan')) for entry in history], '-o', ms = 3.2, lw = 2., color = '#2ca02c', label = '3D Object Loc Err (mm)')
        if 'ev_goal_loc_mm' in history[-1]:
            ax.plot(steps_k, [entry.get('ev_goal_loc_mm', float('nan')) for entry in history], '--s', ms = 3., lw = 1.8, color = '#1f77b4', label = '3D Target Pad Loc Err (mm)')
        ax.set(title = '3D Localization Error (Decoded From Pixels Only)', xlabel = 'DAgger Env Steps (k)', ylabel = 'Error (mm)')
        ax.grid(alpha = 0.3)
        ax.legend(fontsize = 8.5)
    else:
        plot_panel(ax, 'ev_lift_pct', 'Lift %', 'Genuine Lift %', teacher_key = 'ev_lift_pct')

    fig.suptitle(title, fontsize = 12.5, fontweight = 'bold')
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(out_path, bbox_inches = 'tight')
    plt.close(fig)

def save_vision_comparison_plot(
    vision_history: list[dict],
    blind_history: list[dict] | None,
    ablation_bars: list[tuple[str, dict, str]],
    teacher_eval: dict,
    out_path: Path | str,
    *,
    title: str = 'Play2Perfect 29-DoF Pick-and-Place: 3-Camera VisionSimba DAgger (x-ppo)',
):
    plt = import_pyplot()
    fig, axes = plt.subplots(2, 2, figsize = (12.8, 8.), dpi = 150)
    vision_steps_k = [entry['env_steps'] / 1000. for entry in vision_history]
    blind_steps_k = [entry['env_steps'] / 1000. for entry in blind_history] if exists(blind_history) else []

    ax = axes[0, 0]
    ax.plot(vision_steps_k, [entry.get('ev_act_mse', float('nan')) for entry in vision_history], '-o', ms = 3.5, lw = 2., color = '#17becf', label = '3-Cam VisionSimba Student')
    if blind_steps_k:
        ax.plot(blind_steps_k, [entry.get('ev_act_mse', float('nan')) for entry in blind_history], '--s', ms = 3.2, lw = 1.7, color = '#7f7f7f', label = 'Blind Proprio-Only Control')
    ax.set_yscale('log')
    ax.set(title = 'Held-Out Action Imitation MSE vs Teacher', xlabel = 'DAgger Env Steps (k)', ylabel = 'Action MSE (29-DoF)')
    ax.grid(alpha = 0.3)
    ax.legend(fontsize = 8.5)

    ax = axes[0, 1]
    vision_obj_err = [entry.get('ev_obj_loc_mm', float('nan')) for entry in vision_history]
    vision_pad_err = [entry.get('ev_goal_loc_mm', float('nan')) for entry in vision_history]
    ax.plot(vision_steps_k, vision_obj_err, '-o', ms = 3.5, lw = 2., color = '#2ca02c', label = f'3-Cam Object Pos (final: {vision_obj_err[-1]:.1f} mm)')
    ax.plot(vision_steps_k, vision_pad_err, '-^', ms = 3.5, lw = 2., color = '#1f77b4', label = f'3-Cam Target Pad (final: {vision_pad_err[-1]:.1f} mm)')
    if blind_steps_k:
        blind_obj_err = [entry.get('ev_obj_loc_mm', float('nan')) for entry in blind_history]
        blind_pad_err = [entry.get('ev_goal_loc_mm', float('nan')) for entry in blind_history]
        ax.plot(blind_steps_k, blind_obj_err, '--s', ms = 3., lw = 1.5, color = '#7f7f7f', label = f'Blind Object Pos (final: {blind_obj_err[-1]:.1f} mm)')
        ax.plot(blind_steps_k, blind_pad_err, ':d', ms = 3., lw = 1.5, color = '#a0a0a0', label = f'Blind Target Pad (final: {blind_pad_err[-1]:.1f} mm)')
    ax.set(title = '3D Object & Target Localization (Decoded Without Priv Input)', xlabel = 'DAgger Env Steps (k)', ylabel = '3D Position Error (mm)')
    ax.grid(alpha = 0.3)
    ax.legend(fontsize = 8.)

    ax = axes[1, 0]
    ax.plot(vision_steps_k, [entry['ev_success_pct'] for entry in vision_history], '-o', ms = 3.5, lw = 2., color = '#17becf', label = '3-Cam VisionSimba Student')
    if blind_steps_k:
        ax.plot(blind_steps_k, [entry['ev_success_pct'] for entry in blind_history], '--s', ms = 3.2, lw = 1.7, color = '#7f7f7f', label = 'Blind Proprio-Only Control')
    ax.axhline(teacher_eval['ev_success_pct'], ls = ':', lw = 2., color = '#9467bd', label = f'Privileged Teacher ({teacher_eval["ev_success_pct"]:.0f}%)')
    ax.set_ylim(-5, 108)
    ax.set(title = 'Pick-and-Place Success % (Held-Out Randomized Targets)', xlabel = 'DAgger Env Steps (k)', ylabel = 'Success %')
    ax.grid(alpha = 0.3)
    ax.legend(fontsize = 8.5)

    ax = axes[1, 1]
    bar_positions = np.arange(len(ablation_bars))
    bar_values = [eval_metrics['ev_success_pct'] for _, eval_metrics, _ in ablation_bars]
    bar_colors = [color for _, _, color in ablation_bars]
    bars = ax.bar(bar_positions, bar_values, width = 0.58, color = bar_colors, edgecolor = '#222222', linewidth = 1.)

    for bar, (_, eval_metrics, _) in zip(bars, ablation_bars):
        bar_height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() * 0.5,
            min(104., bar_height + 2.5),
            f'{bar_height:.0f}%\n(ret {eval_metrics["ev_return"]:.0f})',
            ha = 'center',
            va = 'bottom',
            fontsize = 8.,
            fontweight = 'bold',
        )

    ax.set_xticks(bar_positions)
    ax.set_xticklabels([label for label, _, _ in ablation_bars], fontsize = 8.2)
    ax.set_ylim(0, 118)
    ax.set(title = 'Causal Proof: Vision Student Requires Live 3-Cam Feed', ylabel = 'Pick-and-Place Success %')
    ax.grid(axis = 'y', alpha = 0.3)

    fig.suptitle(title, fontsize = 13., fontweight = 'bold')
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(out_path, bbox_inches = 'tight')
    plt.close(fig)

# VisionSimba DAgger distillation runner (x_ppo.DaggerDistiller)

def distill_vision_student(
    *,
    teacher_actor: Play2PerfectActor,
    teacher_obs_norm: WelfordNormalizer,
    train_env_factory,
    eval_env_factory,
    reward_fn: Module,
    teacher_eval: dict,
    out_dir: str | Path,
    seed: int = 42,
    obs_window: int = 2,
    action_window: int = 2,
    vision_window: int = 2,
    include_goal: bool = False,
    vision_image_size: int = VISION_IMAGE_SIZE,
    vision_dim: int = 48,
    vision_depth: int = 2,
    vision_dim_proj: int = 24,
    vision_dim_out: int = 128,
    vision_downsample_factor: int = 8,
    vision_share_params: bool = False,
    vision_view_embed_mode: str = 'film',
    vision_combine_views: str = 'concat',
    vision_pool_weight: float | str | None = None,
    student_hiddens: tuple[int, ...] = (512, 512, 256),
    blind_student: bool = False,
    camera_specs: Sequence[tuple[str, float, float, float]] = DEFAULT_CAMERA_SPECS,
    camera_lookat: np.ndarray = DEFAULT_CAMERA_LOOKAT,
    dagger_bc_steps: int = 120,
    dagger_bc_epochs: int = 12,
    dagger_iters: int = 14,
    dagger_rollout_steps: int = 100,
    dagger_epochs: int = 2,
    dagger_batch_size: int = 128,
    dagger_max_samples: int = 12_288,
    dagger_buffer_size: int = 24_000,
    dagger_lr: float = 3e-4,
    dagger_lr_end: float = 3e-5,
    dagger_weight_decay: float = 1e-4,
    dagger_beta_start: float = 0.70,
    dagger_beta_decay_frac: float = 0.35,
    dagger_student_noise: float = 0.025,
    dagger_aux_priv_weight: float = 0.5,
    dagger_rep_align_weight: float = 0.25,
    dagger_ema_beta: float = 0.98,
    vision_aug_noise: float = 0.015,
    vision_aug_brightness: float = 0.05,
    dagger_eval_every: int = 2,
    eval_horizon: int = 100,
    save_video: bool = True,
    device: str | torch.device | None = None,
) -> dict:
    device = select_device(str(device) if exists(device) else None)
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)

    use_vision = not blind_student
    tag = 'vision_dagger' if use_vision else 'blind_dagger'
    label = 'VisionSimba 3-Cam Student' if use_vision else 'Blind Proprio Control'
    accent = (23, 190, 207) if use_vision else (130, 130, 130)

    teacher_actor = teacher_actor.to(device).eval()
    teacher_actor.requires_grad_(False)
    teacher_obs_norm = teacher_obs_norm.to(device)
    teacher_obs_norm.freeze()

    train_envs = train_env_factory()
    renderer = (
        MultiViewWorkspaceRenderer(
            train_envs.proto['mjm'],
            image_size = vision_image_size,
            camera_specs = camera_specs,
            lookat = camera_lookat,
        )
        if use_vision else None
    )

    # fit frozen normalizer for the training-only 29-d aux target from a brief teacher rollout

    priv_norm = WelfordNormalizer(DIM_PRIV).to(device)
    teacher_deploy = Play2PerfectDeployPolicy(teacher_actor, teacher_obs_norm, train_envs.num_envs, device, noise = 0.)
    sample_states = []

    with torch.no_grad():
        train_envs.reset_all()
        for _ in range(min(40, max(16, eval_horizon // 2))):
            states = as_tensor(train_envs.states, dtype = torch.float32, device = device)
            sample_states.append(states)
            priv_norm.update(play_state_to_priv(states))

            actions = teacher_deploy(states).cpu().numpy()
            _, _, terminated, truncated, _ = train_envs.step(actions, auto_reset = True)
            done = terminated | truncated
            if done.any():
                teacher_deploy.reset(as_tensor(done, dtype = torch.bool, device = device))

    priv_norm.freeze()

    student_config = dict(
        obs_window = obs_window,
        action_window = action_window,
        vision_window = vision_window,
        image_size = vision_image_size,
        num_views = len(camera_specs),
        include_goal = include_goal,
        vision_dim = vision_dim,
        vision_depth = vision_depth,
        vision_dim_proj = vision_dim_proj,
        vision_dim_out = vision_dim_out,
        vision_downsample_factor = vision_downsample_factor,
        vision_share_params = vision_share_params,
        vision_view_embed_mode = vision_view_embed_mode,
        vision_combine_views = vision_combine_views,
        vision_pool_weight = vision_pool_weight,
        dim_hiddens = list(student_hiddens),
        use_vision = use_vision,
        predict_aux_priv = dagger_aux_priv_weight > 0.,
    )
    student = student_actor_from_config(student_config).to(device)
    student.init_proprio_norm_from_teacher(
        teacher_obs_norm,
        sample_states = torch.cat(sample_states, dim = 0) if sample_states else None,
    )
    ema_student = EMA(
        student,
        beta = dagger_ema_beta,
        include_online_model = False,
        update_after_step = 40,
        update_every = 1,
    ).to(device)

    dim_student_hidden = int(student.net.layers[-1][0].in_features)
    dim_teacher_hidden = int(teacher_actor.net.layers[-1][0].in_features)
    use_rep_align = dagger_rep_align_weight > 0.
    rep_align_proj = Linear(dim_student_hidden, dim_teacher_hidden).to(device) if (use_rep_align and dim_student_hidden != dim_teacher_hidden) else None

    optim_params = list(student.parameters()) + (list(rep_align_proj.parameters()) if exists(rep_align_proj) else [])
    num_vision_params = sum(param.numel() for param in student.vision_encoder.parameters()) if use_vision else 0
    num_total_params = sum(param.numel() for param in student.parameters())

    tqdm.write(
        f'[{tag} s{seed}] VisionSimba views={len(camera_specs) if use_vision else 0} '
        f'({vision_image_size}x{vision_image_size}, w={vision_window}, share={vision_share_params}, comb={vision_combine_views}) | '
        f'proprio={student.dim_proprio}d (include_goal={include_goal}) | '
        f'params={num_total_params:,} (vision={num_vision_params:,}) | device={device}'
    )

    total_grad_steps = (
        max(1, math.ceil((train_envs.num_envs * dagger_bc_steps) / dagger_batch_size) * dagger_bc_epochs)
        + dagger_iters * max(1, math.ceil(dagger_max_samples / dagger_batch_size) * dagger_epochs)
    )
    optimizer = AdamW(optim_params, lr = dagger_lr, weight_decay = dagger_weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max = max(1, total_grad_steps), eta_min = dagger_lr_end)
    grad_steps = 0

    def on_train_step():
        nonlocal grad_steps
        grad_steps += 1
        if grad_steps <= total_grad_steps:
            scheduler.step()
        ema_student.update()

    dagger_env = Play2PerfectVisionDaggerEnv(
        train_envs,
        renderer,
        teacher_obs_norm,
        priv_norm,
        obs_window = obs_window,
        action_window = action_window,
        include_goal = include_goal,
        device = device,
    )

    aux_kwargs = dict(
        aux_obs_fn = lambda obs, info, step: obs['priv'],
        aux_layer = 'aux_feat',
        aux_loss_fn = lambda feat, target: F.smooth_l1_loss(student.aux_priv_head(feat), target, beta = 0.5, reduction = 'none').mean(dim = -1),
        aux_loss_weight = dagger_aux_priv_weight,
    ) if (dagger_aux_priv_weight > 0. and exists(student.aux_priv_head)) else dict()

    rep_align_kwargs = dict(
        student_layer = f'net.layers.{len(student.net.layers) - 2}',
        teacher_layer = f'net.layers.{len(teacher_actor.net.layers) - 2}',
        rep_align_weight = dagger_rep_align_weight,
        rep_align_projector = rep_align_proj,
    ) if use_rep_align else dict()

    distiller = DaggerDistiller(
        student,
        teacher_actor,
        env = dagger_env,
        optimizer = optimizer,
        student_state_fn = lambda obs, info, step: dict(
            proprio = obs['proprio'],
            past_act = obs['past_act'],
            **({'vision': obs['vision']} if use_vision else {}),
        ),
        teacher_obs_fn = lambda obs, info, step: obs['teacher_feat'],
        loss_fn = mse_loss,
        buffer_size = dagger_buffer_size,
        buffer_device = 'cpu',
        history_windows = dict(proprio = obs_window, **({'vision': vision_window} if use_vision else {})),
        augment_fn = make_vision_augment_fn(vision_aug_noise, vision_aug_brightness) if use_vision else None,
        on_train_step = on_train_step,
        max_samples = dagger_max_samples,
        batch_size = dagger_batch_size,
        epochs = dagger_epochs,
        max_grad_norm = 1.,
        action_to_env_fn = lambda action: action.clamp(-1., 1.),
        device = device,
        **aux_kwargs,
        **rep_align_kwargs,
    )

    start_time = time.perf_counter()
    history = []
    best_score = -float('inf')
    best_ckpt_path = out_path / f'{tag}_best.pt'
    last_ckpt_path = out_path / f'{tag}_last.pt'

    def save_ckpt(eval_model: Module, path: Path, extra: dict = dict()):
        torch.save(dict(
            mode = tag,
            seed = seed,
            teacher_ev = teacher_eval,
            student_cfg = student_config,
            camera_specs = [list(spec) for spec in camera_specs],
            camera_lookat = camera_lookat.tolist(),
            student = eval_model.state_dict(),
            online_student = student.state_dict(),
            priv_norm = priv_norm.state_dict(),
            env_steps = int(distiller.count),
            grad_steps = int(grad_steps),
            history = history,
            **extra,
        ), path)

    def write_summary(best_final: dict | None = None) -> dict:
        payload = dict(
            mode = tag,
            seed = seed,
            teacher_ev = teacher_eval,
            student_cfg = student_config,
            env_steps = int(distiller.count),
            grad_steps = int(grad_steps),
            total_s = round(time.perf_counter() - start_time, 2),
            history = history,
            best_ckpt = str(best_ckpt_path),
            **({'best_final': best_final} if exists(best_final) else {}),
        )
        (out_path / f'metrics_{tag}.json').write_text(json.dumps(payload, indent = 2))
        save_vision_dagger_plot(
            history,
            teacher_eval,
            out_path / f'convergence_{tag}.png',
            title = f'Play2Perfect 29-DoF Pick-and-Place — {label} vs Privileged Teacher (s{seed})',
        )
        return payload

    def run_eval(iteration: int, beta: float, stats: dict) -> dict:
        nonlocal best_score

        eval_model = ema_student.ema_model if grad_steps >= 40 else student
        eval_metrics = evaluate_vision_student(
            eval_env_factory,
            eval_model,
            device,
            reward_fn = reward_fn,
            renderer = renderer,
            teacher_actor = teacher_actor,
            teacher_obs_norm = teacher_obs_norm,
            priv_norm = priv_norm,
            horizon = eval_horizon,
            camera_specs = camera_specs,
            camera_lookat = camera_lookat,
        )

        elapsed = time.perf_counter() - start_time
        breakdown = stats.get('loss_breakdown')
        entry = dict(
            iter = int(iteration),
            env_steps = int(distiller.count),
            grad_steps = int(grad_steps),
            beta = round(float(beta), 3),
            train_loss = round(float(stats.get('loss', float('nan'))), 5),
            train_policy = round(float(breakdown.policy.item()), 5) if (exists(breakdown) and exists(breakdown.policy)) else None,
            train_align = round(float(breakdown.alignment.item()), 5) if (exists(breakdown) and exists(breakdown.alignment)) else None,
            train_aux = round(float(breakdown.aux.item()), 5) if (exists(breakdown) and exists(breakdown.aux)) else None,
            elapsed_s = round(elapsed, 2),
            **eval_metrics,
        )
        history.append(entry)

        tqdm.write(
            f'[{tag} s{seed} | it {iteration:2d}/{dagger_iters:2d} b={beta:.2f}] '
            f'steps {distiller.count:6d} | {format_vision_eval(eval_metrics)} | '
            f'loss {entry["train_loss"]:.4f} | {elapsed:5.1f}s'
        )

        score = eval_metrics['ev_success_pct'] * 2. + eval_metrics['ev_return'] - eval_metrics.get('ev_act_mse', 0.) * 50.
        if score > best_score:
            best_score = score
            save_ckpt(eval_model, best_ckpt_path, extra = dict(best = eval_metrics))

        save_ckpt(eval_model, last_ckpt_path)
        write_summary()
        return eval_metrics

    try:
        bc_stats = distiller.pretrain(steps = dagger_bc_steps, epochs = dagger_bc_epochs, return_loss_breakdown = True)
        run_eval(0, 1., bc_stats)

        decay_iters = max(1, int(round(dagger_iters * dagger_beta_decay_frac)))
        pbar = tqdm(range(1, dagger_iters + 1), desc = tag, dynamic_ncols = True)

        for iteration in pbar:
            beta = max(0., dagger_beta_start * (1. - iteration / decay_iters)) if dagger_beta_decay_frac > 0. else 0.
            student_noise = dagger_student_noise * max(0., 1. - iteration / max(1, dagger_iters))

            stats = distiller.step(
                collect_steps = dagger_rollout_steps,
                epochs = dagger_epochs,
                sample = False,
                beta = beta,
                episode_level_beta = True,
                student_noise = student_noise,
                return_loss_breakdown = True,
            )

            if (iteration % dagger_eval_every == 0) or (iteration == dagger_iters) or (iteration == 1):
                eval_metrics = run_eval(iteration, beta, stats)
                pbar.set_postfix(
                    steps = f'{distiller.count / 1000:.1f}k',
                    succ = f'{eval_metrics["ev_success_pct"]:.0f}%',
                    mse = f'{eval_metrics.get("ev_act_mse", 0.):.4f}',
                )

        pbar.close()
    finally:
        train_envs.close()
        if exists(renderer):
            renderer.close()

    best_final = None
    if best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location = device, weights_only = False)
        student.load_state_dict(best_ckpt['student'])
        best_final = evaluate_vision_student(
            eval_env_factory,
            student,
            device,
            reward_fn = reward_fn,
            teacher_actor = teacher_actor,
            teacher_obs_norm = teacher_obs_norm,
            priv_norm = priv_norm,
            horizon = eval_horizon,
            camera_specs = camera_specs,
            camera_lookat = camera_lookat,
            render_path = (out_path / f'pick_place_{tag}.mp4') if save_video else None,
            render_label = f'{label} ({distiller.count // 1000}k)',
            render_accent = accent,
        )

    payload = write_summary(best_final = best_final)

    if exists(best_final):
        tqdm.write(
            f'[DONE {tag} s{seed}] steps={distiller.count:,} | '
            f'student: {format_vision_eval(best_final)} | '
            f'teacher: succ {teacher_eval["ev_success_pct"]:.1f}% ret {teacher_eval["ev_return"]:.1f} | '
            f't={payload["total_s"]:.1f}s'
        )

    return payload
