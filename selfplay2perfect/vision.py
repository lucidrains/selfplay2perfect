from __future__ import annotations

from copy import copy
import math
from pathlib import Path
from typing import Callable, Literal, Sequence

from einops import rearrange, repeat
import mujoco
import numpy as np

import torch
from torch import Tensor, as_tensor, cat
import torch.nn.functional as F
from torch.nn import Module, Parameter, RMSNorm, SiLU, init

from torch_einops_utils import pad_right_at_dim, temp_eval
from torch_einops_utils.shape import size
from x_mlps_pytorch import VisionSimba
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from supermimic_pytorch import HistoryWindow, WelfordNormalizer

from selfplay2perfect.envs.play2perfect_dex import (
    DIM_ACTION,
    DIM_ARM,
    DIM_GOAL,
    DIM_HAND,
    DIM_OBS,
    DIM_STATE,
    HAND_CLOSE_ACTION,
    NUM_FINGERS,
    SL_CONTACTS,
    SL_DQ_ARM,
    SL_FT_POS,
    SL_GOAL,
    SL_GOAL_POS,
    SL_GOAL_ROT,
    SL_OBJ_POS,
    SL_OBJ_ROT,
    SL_PALM_POS,
    SL_PALM_ROT,
    SL_Q_ARM,
    SL_Q_HAND,
    SL_TOOL_OBS,
    TABLE_ORIGIN,
    TABLE_TOP_Z,
    keypoints_from_pose_torch,
    mat_to_quat_wxyz_np,
    play_state_to_obs,
    rot6d_to_mat_np,
)
from selfplay2perfect.play_supermimic import default, exists

# constants

PerceptionMode = Literal['vision', 'blind', 'state']

# unprivileged proprioception only (joint encoders + fk; no object, goal, tool, or contact state)
# q_arm(7) + q_hand(22) + dq_arm(7) + palm_pos(3) + palm_rot6d(6) + ft_rel_palm(15) = 60

DIM_PROPRIO = 60
DIM_PROPRIO_WITH_GOAL = DIM_PROPRIO + DIM_GOAL

# 29-d observable scene state reconstructed from pixels during training, never read from sim at deploy
# obj_pos(3) + obj_rot6d(6) + goal_pos(3) + goal_rot6d(6) + tool_obs(6) + contacts(5) = 29

SL_SCENE_OBJ_POS = slice(0, 3)
SL_SCENE_OBJ_ROT = slice(3, 9)
SL_SCENE_GOAL_POS = slice(9, 12)
SL_SCENE_GOAL_ROT = slice(12, 18)
SL_SCENE_TOOL_OBS = slice(18, 24)
SL_SCENE_CONTACTS = slice(24, 29)
DIM_SCENE = 29

SCENE_POS_SCALE = 0.10
IDENTITY_ROT6D = (1., 0., 0., 0., 1., 0.)

SCENE_NOISE_MIN = np.array(
    [0.008] * 3 + [0.03] * 6 + [0.005] * 3 + [0.02] * 6 + [0.02] * 6 + [0.05] * 5,
    dtype = np.float32,
)
SCENE_NOISE_MAX = np.array(
    [0.035] * 3 + [0.20] * 6 + [0.025] * 3 + [0.15] * 6 + [0.15] * 6 + [0.25] * 5,
    dtype = np.float32,
)

VISION_NUM_VIEWS = 3
VISION_IMAGE_SIZE = 64
VISION_CHANNELS = 3

DEFAULT_CAMERA_SPECS = (
    ('Cam 1 Front-Left',   48.0, -30.0, 0.78),
    ('Cam 2 Front-Right', 132.0, -30.0, 0.78),
    ('Cam 3 Overhead',     90.0, -74.0, 0.72),
)
DEFAULT_CAMERA_LOOKAT = np.array([0.005, 0.015, TABLE_TOP_Z + 0.055], dtype = np.float64)

# helpers

def scale_grad(tensor: Tensor, scale: float) -> Tensor:
    if scale >= 1.:
        return tensor

    return tensor * scale + tensor.detach() * (1. - scale)

def cosine_decay(start: float, end: float, frac: float) -> float:
    clamped = min(max(frac, 0.), 1.)
    return end + 0.5 * (start - end) * (1. + math.cos(math.pi * clamped))

def make_free_camera(
    lookat: np.ndarray,
    distance: float,
    azimuth: float,
    elevation: float,
) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.asarray(lookat, dtype = np.float64)
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam

# unprivileged proprio, 29-d scene state & exact differentiable 116-d obs assembly

def play_state_to_proprio(state: Tensor, *, include_goal: bool = False) -> Tensor:
    palm_pos = state[..., SL_PALM_POS]
    ft_pos = rearrange(state[..., SL_FT_POS], '... (f c) -> ... f c', f = NUM_FINGERS)
    ft_rel_palm = rearrange(ft_pos - rearrange(palm_pos, '... c -> ... 1 c'), '... f c -> ... (f c)')

    parts = [
        state[..., SL_Q_ARM],
        state[..., SL_Q_HAND],
        state[..., SL_DQ_ARM],
        palm_pos,
        state[..., SL_PALM_ROT],
        ft_rel_palm,
    ]
    if include_goal:
        parts.append(state[..., SL_GOAL])

    return cat(parts, dim = -1)

def play_state_to_scene(state: Tensor) -> Tensor:
    return cat((
        state[..., SL_OBJ_POS],
        state[..., SL_OBJ_ROT],
        state[..., SL_GOAL_POS],
        state[..., SL_GOAL_ROT],
        state[..., SL_TOOL_OBS],
        state[..., SL_CONTACTS],
    ), dim = -1)

def assemble_actor_obs(
    proprio: Tensor,
    scene: Tensor,
    *,
    include_goal: bool = False,
) -> Tensor:
    base = proprio[..., :DIM_PROPRIO]
    palm_pos = base[..., 36:39]
    ft_rel_palm = rearrange(base[..., 45:60], '... (f c) -> ... f c', f = NUM_FINGERS)
    ft_pos = ft_rel_palm + rearrange(palm_pos, '... c -> ... 1 c')

    obj_pos = scene[..., SL_SCENE_OBJ_POS]
    obj_rot = scene[..., SL_SCENE_OBJ_ROT]
    goal_pos = proprio[..., DIM_PROPRIO : DIM_PROPRIO + 3] if include_goal else scene[..., SL_SCENE_GOAL_POS]
    goal_rot = proprio[..., DIM_PROPRIO + 3 : DIM_PROPRIO + 9] if include_goal else scene[..., SL_SCENE_GOAL_ROT]

    ft_rel_obj = rearrange(ft_pos - rearrange(obj_pos, '... c -> ... 1 c'), '... f c -> ... (f c)')
    goal_kp = keypoints_from_pose_torch(goal_pos, goal_rot)
    obj_kp = keypoints_from_pose_torch(obj_pos, obj_rot)
    kp_err = rearrange(goal_kp - obj_kp, '... k c -> ... (k c)')

    return cat((
        base,
        obj_pos - palm_pos,
        obj_rot,
        ft_rel_obj,
        kp_err,
        goal_pos - obj_pos,
        goal_rot,
        scene[..., SL_SCENE_TOOL_OBS],
        scene[..., SL_SCENE_CONTACTS].clamp(0., 1.),
    ), dim = -1)

def scene_reconstruction_loss(
    pred_scene: Tensor,
    gt_scene: Tensor,
    *,
    include_goal: bool = False,
    contact_logits: Tensor | None = None,
    beta: float = 0.25,
) -> tuple[Tensor, dict]:
    inv_scale = pred_scene.new_tensor(
        [1. / SCENE_POS_SCALE] * 3 + [1.] * 6 + [1. / SCENE_POS_SCALE] * 3 + [1.] * 12
    )
    err = F.smooth_l1_loss(
        (pred_scene[..., :24] * inv_scale).contiguous(),
        (gt_scene[..., :24] * inv_scale).contiguous(),
        beta = beta,
        reduction = 'none',
    )

    gt_contacts = gt_scene[..., SL_SCENE_CONTACTS].clamp(0., 1.).contiguous()
    if exists(contact_logits):
        loss_contacts = F.binary_cross_entropy_with_logits(contact_logits.contiguous(), gt_contacts)
    else:
        loss_contacts = F.smooth_l1_loss(pred_scene[..., SL_SCENE_CONTACTS].contiguous(), gt_contacts, beta = beta)

    total = (
        3.0 * err[..., SL_SCENE_OBJ_POS].mean()
        + 1.0 * err[..., SL_SCENE_OBJ_ROT].mean()
        + 0.5 * err[..., SL_SCENE_TOOL_OBS].mean()
        + 0.5 * loss_contacts
    )
    if not include_goal:
        total = (
            total
            + 3.0 * err[..., SL_SCENE_GOAL_POS].mean()
            + 0.5 * err[..., SL_SCENE_GOAL_ROT].mean()
        )

    with torch.no_grad():
        pred_last = pred_scene[:, -1] if pred_scene.ndim == 3 else pred_scene
        gt_last = gt_scene[:, -1] if gt_scene.ndim == 3 else gt_scene
        diff = pred_last - gt_last

        info = dict(
            loss = float(total.detach().item()),
            obj_mm = float((diff[..., SL_SCENE_OBJ_POS].norm(dim = -1).mean() * 1000.).item()),
            goal_mm = float((diff[..., SL_SCENE_GOAL_POS].norm(dim = -1).mean() * 1000.).item()),
            rms_vec = diff.reshape(-1, DIM_SCENE).square().mean(dim = 0).sqrt(),
        )

    return total, info

def add_scene_noise(
    scene: Tensor,
    bias: Tensor,
    step_sigma: Tensor,
    *,
    include_goal: bool = False,
) -> Tensor:
    bias_b = bias.unsqueeze(1) if (scene.ndim == 3 and bias.ndim == 2) else bias
    noise = bias_b + torch.randn_like(scene) * step_sigma

    if include_goal:
        noise = noise.clone()
        noise[..., SL_SCENE_GOAL_POS] = 0.
        noise[..., SL_SCENE_GOAL_ROT] = 0.

    noisy = scene + noise
    contacts = noisy[..., SL_SCENE_CONTACTS].clamp(0., 1.)
    return cat((noisy[..., :SL_SCENE_CONTACTS.start], contacts), dim = -1)

def augment_vision(
    vision: Tensor,
    *,
    noise_std: float = 0.015,
    brightness_jitter: float = 0.05,
) -> Tensor:
    frames = vision.float() * (1. / 255.) if vision.dtype == torch.uint8 else vision.float()

    if brightness_jitter > 0.:
        jitter_shape = (frames.shape[0], 1, 1, 1, 1, 1)
        scale = 1. + (torch.rand(jitter_shape, device = frames.device) * 2. - 1.) * brightness_jitter
        shift = (torch.rand(jitter_shape, device = frames.device) * 2. - 1.) * (0.5 * brightness_jitter)
        frames = frames * scale + shift

    if noise_std > 0.:
        frames = frames + torch.randn_like(frames) * noise_std

    return frames.clamp_(0., 1.)

# sliding multi-view frame window with per-slot reset replication

class VisionHistory:
    def __init__(self, window: int, *, device: torch.device | str = 'cpu'):
        self.window = window
        self.device = torch.device(device)
        self.buffer: Tensor | None = None
        self.valid: Tensor | None = None

    def push(self, frames: np.ndarray | Tensor) -> Tensor:
        if isinstance(frames, np.ndarray):
            tensor = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)
        else:
            tensor = frames.to(self.device)

        if not exists(self.buffer):
            self.buffer = repeat(tensor, 'b ... -> b w ...', w = self.window).contiguous()
            self.valid = torch.ones(tensor.shape[0], dtype = torch.bool, device = self.device)
            return self.buffer

        if self.window > 1:
            self.buffer = cat((self.buffer[:, 1:], tensor.unsqueeze(1)), dim = 1)
        else:
            self.buffer = tensor.unsqueeze(1)

        invalid = ~self.valid
        if invalid.any():
            self.buffer[invalid] = repeat(tensor[invalid], 'b ... -> b w ...', w = self.window)
            self.valid[invalid] = True

        return self.buffer

    def reset(self, done: Tensor | None = None):
        if not exists(done):
            self.buffer = None
            self.valid = None
        elif exists(self.valid):
            self.valid[done.to(self.device)] = False

# temporally correlated ar(1) exploration noise for arm + hand

class ARNoise:
    def __init__(self, batch_size: int, device: torch.device):
        self.batch_size = batch_size
        self.device = device
        self.arm = torch.zeros((batch_size, DIM_ARM), device = device)
        self.hand_shared = torch.zeros((batch_size, 1), device = device)
        self.hand_indiv = torch.zeros((batch_size, DIM_HAND), device = device)
        self.close_action = as_tensor(HAND_CLOSE_ACTION, device = device, dtype = torch.float32)
        self.hold_mask = torch.rand(batch_size, 1, device = device) < 0.75

    def step(self, *, random: bool, contacts: Tensor | None = None) -> Tensor:
        rho = 0.88 if random else 0.82
        scale = math.sqrt(max(0., 1. - rho * rho))

        self.arm = rho * self.arm + scale * torch.randn_like(self.arm)
        self.hand_shared = rho * self.hand_shared + scale * torch.randn_like(self.hand_shared)
        self.hand_indiv = rho * self.hand_indiv + scale * torch.randn_like(self.hand_indiv)

        if not random:
            return cat((self.arm, 0.55 * self.hand_shared + 0.65 * self.hand_indiv), dim = -1)

        hand_noise = 0.72 * self.hand_shared + 0.35 * self.hand_indiv
        if not exists(contacts):
            return cat((self.arm * 0.75, hand_noise * 0.85), dim = -1)

        in_contact = (contacts.sum(dim = -1, keepdim = True) >= 1.5) & self.hold_mask
        hold_hand = 0.75 * self.close_action.unsqueeze(0) + 0.25 * self.hand_indiv
        return cat((
            torch.where(in_contact, self.arm * 0.85, self.arm * 0.75),
            torch.where(in_contact, hold_hand, hand_noise * 0.85),
        ), dim = -1)

    def reset(self, done: Tensor | None = None):
        fresh = torch.rand(self.batch_size, 1, device = self.device) < 0.75

        if not exists(done):
            self.arm.zero_()
            self.hand_shared.zero_()
            self.hand_indiv.zero_()
            self.hold_mask = fresh
            return

        self.arm[done] = 0.
        self.hand_shared[done] = 0.
        self.hand_indiv[done] = 0.
        self.hold_mask = torch.where(done.unsqueeze(-1), fresh, self.hold_mask)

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
        self.image_size = image_size
        self.camera_specs = tuple((str(n), float(az), float(el), float(d)) for n, az, el, d in camera_specs)
        self.num_views = len(self.camera_specs)
        self.lookat = np.asarray(lookat, dtype = np.float64).copy()

        obj_bid = mujoco.mj_name2id(self.render_model, mujoco.mjtObj.mjOBJ_BODY, 'object')
        self.obj_visual_geom_ids = np.array([
            g for g in range(self.render_model.ngeom)
            if int(self.render_model.geom_bodyid[g]) == obj_bid and int(self.render_model.geom_group[g]) == 2
        ], dtype = np.int32)

        self.scene_option = mujoco.MjvOption()
        self.scene_option.geomgroup[:3] = 1
        self.scene_option.geomgroup[3] = 0

        self.cameras = [make_free_camera(self.lookat, dist, az, el) for _, az, el, dist in self.camera_specs]
        self.renderer = mujoco.Renderer(self.render_model, height = self.image_size, width = self.image_size)

        if fast_render:
            for flag in (
                mujoco.mjtRndFlag.mjRND_SHADOW,
                mujoco.mjtRndFlag.mjRND_REFLECTION,
                mujoco.mjtRndFlag.mjRND_SKYBOX,
            ):
                self.renderer.scene.flags[flag] = 0

    def render_one(
        self,
        mj_data: mujoco.MjData,
        *,
        slot_model: mujoco.MjModel | None = None,
    ) -> np.ndarray:
        if exists(slot_model) and len(self.obj_visual_geom_ids) > 0:
            gids = self.obj_visual_geom_ids
            self.render_model.geom_size[gids] = slot_model.geom_size[gids]
            self.render_model.geom_pos[gids] = slot_model.geom_pos[gids]
            self.render_model.geom_rgba[gids] = slot_model.geom_rgba[gids]

        views = np.empty((self.num_views, VISION_CHANNELS, self.image_size, self.image_size), dtype = np.uint8)
        for i, cam in enumerate(self.cameras):
            self.renderer.update_scene(mj_data, camera = cam, scene_option = self.scene_option)
            views[i] = rearrange(self.renderer.render(), 'h w c -> c h w')

        return views

    def render_env(self, env) -> np.ndarray:
        sync_tool = not getattr(env, 'single_tool_visual', False)
        return np.stack([
            self.render_one(data, slot_model = model if sync_tool else None)
            for data, model in zip(env.mjds, env.mjms)
        ], axis = 0)

    def close(self):
        if exists(self.renderer):
            self.renderer.close()
            self.renderer = None

# single-stage deployable 29-dof actor (3-cam VisionSimba, blind proprio, or state baseline)

class Play2PerfectVisionActor(Module):
    def __init__(
        self,
        *,
        perception: PerceptionMode = 'vision',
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
        scene_hiddens: tuple[int, ...] = (256, 256),
        dim_hiddens: tuple[int, ...] = (512, 512, 256),
        **vision_kwargs,
    ):
        super().__init__()
        assert perception in ('vision', 'blind', 'state'), f'unknown perception mode {perception!r}'

        self.perception: PerceptionMode = perception
        self.has_perception = perception != 'state'
        self.use_vision = perception == 'vision'

        self.obs_window = obs_window
        self.action_window = action_window
        self.vision_window = vision_window
        self.image_size = image_size
        self.num_views = num_views
        self.include_goal = include_goal

        self.dim_action = DIM_ACTION
        self.dim_hidden = int(dim_hiddens[-1])
        self.dim_proprio = DIM_PROPRIO_WITH_GOAL if include_goal else DIM_PROPRIO
        self.dim_obs_flat = obs_window * DIM_OBS
        self.dim_act_flat = action_window * DIM_ACTION
        self.dim_in = self.dim_obs_flat + self.dim_act_flat

        self.proprio_norm = WelfordNormalizer(self.dim_proprio)
        self.obs_norm = WelfordNormalizer(DIM_OBS)

        self.obs_history = HistoryWindow(obs_window, DIM_OBS, pad_mode = 'replicate')
        self.proprio_history = HistoryWindow(obs_window, self.dim_proprio, pad_mode = 'replicate')
        self.action_history = HistoryWindow(action_window, DIM_ACTION, lag = 1, pad_mode = 'zero')
        self.register_buffer('identity_rot6d', torch.tensor(IDENTITY_ROT6D, dtype = torch.float32), persistent = False)

        # perception branch: 3-cam VisionSimba + unprivileged proprio -> 29-d scene window

        if self.use_vision:
            encoder_kwargs = dict(
                share_params = False,
                view_embed_mode = 'film',
                combine_views = 'concat',
                **vision_kwargs,
            )
            self.vision_encoder = VisionSimba(
                dim = vision_dim,
                channels = vision_window * VISION_CHANNELS,
                dim_out = vision_dim_out,
                depth = vision_depth,
                expansion_factor = 2.,
                dim_proj = vision_dim_proj,
                image_size = (image_size, image_size),
                downsample_factor = vision_downsample_factor,
                coord_conv = True,
                num_views = num_views,
                **encoder_kwargs,
            )
            dim_vision_out = int(self.vision_encoder.dim_out)
            self.vision_norm = RMSNorm(dim_vision_out)
        else:
            self.vision_encoder = None
            self.vision_norm = None
            dim_vision_out = 0

        if self.has_perception:
            dim_scene_in = dim_vision_out + obs_window * self.dim_proprio
            self.scene_head = NormedMLP(dim_scene_in, *scene_hiddens, obs_window * DIM_SCENE, activation = SiLU())
            init.orthogonal_(self.scene_head.layers[-1][0].weight, gain = 0.05)
            init.zeros_(self.scene_head.layers[-1][0].bias)
        else:
            self.scene_head = None

        # control branch: normalized 116-d obs window + past actions -> 29-dof action

        self.net = NormedMLP(self.dim_in, *dim_hiddens, DIM_ACTION, activation = SiLU())
        init.orthogonal_(self.net.layers[-1][0].weight, gain = 0.01)
        init.zeros_(self.net.layers[-1][0].bias)

    def perception_parameters(self) -> list[Parameter]:
        modules = (self.vision_encoder, self.vision_norm, self.scene_head)
        return [param for mod in modules if exists(mod) for param in mod.parameters()]

    def policy_parameters(self) -> list[Parameter]:
        return list(self.net.parameters())

    @torch.no_grad()
    def init_normalizers(self, sample_states: Tensor):
        states = sample_states.to(self.obs_norm.mean.device)

        self.proprio_norm.update(play_state_to_proprio(states, include_goal = self.include_goal))
        self.proprio_norm.freeze()

        self.obs_norm.update(play_state_to_obs(states))
        self.obs_norm.freeze()

    def encode_vision(self, vision_window: Tensor) -> Tensor:
        assert exists(self.vision_encoder), 'encode_vision requires perception="vision"'

        images = rearrange(vision_window, 'b w v c h w_img -> b v (w c) h w_img')
        if images.dtype == torch.uint8:
            images = images.float() * (2. / 255.) - 1.
        else:
            images = images.float() * 2. - 1.

        return self.vision_norm(self.vision_encoder(images))

    def predict_scene(
        self,
        vision_window: Tensor | None,
        proprio_window: Tensor,
        *,
        return_contact_logits: bool = False,
    ):
        assert exists(self.scene_head), 'predict_scene requires perception in ("vision", "blind")'
        assert proprio_window.shape[-1] == self.dim_proprio, (
            f'expected {self.dim_proprio}-d unprivileged proprio, got {proprio_window.shape[-1]} '
            f'(never pass privileged {DIM_OBS}-d obs or {DIM_STATE}-d full state)'
        )

        proprio_flat = rearrange(self.proprio_norm.normalize(proprio_window), 'b w d -> b (w d)')

        if self.use_vision:
            assert exists(vision_window), '3-camera vision frames required when perception="vision"'
            features = cat((self.encode_vision(vision_window), proprio_flat), dim = -1)
        else:
            features = proprio_flat

        raw = rearrange(self.scene_head(features), 'b (w d) -> b w d', w = self.obs_window, d = DIM_SCENE)
        id_rot = self.identity_rot6d.to(raw)
        contact_logits = raw[..., SL_SCENE_CONTACTS]

        scene = cat((
            (4. * SCENE_POS_SCALE) * torch.tanh(raw[..., SL_SCENE_OBJ_POS] / 4.),
            raw[..., SL_SCENE_OBJ_ROT] + id_rot,
            (4. * SCENE_POS_SCALE) * torch.tanh(raw[..., SL_SCENE_GOAL_POS] / 4.),
            raw[..., SL_SCENE_GOAL_ROT] + id_rot,
            3. * torch.tanh(raw[..., SL_SCENE_TOOL_OBS] / 3.),
            torch.sigmoid(contact_logits),
        ), dim = -1)

        return (scene, contact_logits) if return_contact_logits else scene

    def act_from_obs(self, obs_window: Tensor, past_actions: Tensor) -> Tensor:
        obs_flat = rearrange(self.obs_norm.normalize(obs_window), '... w d -> ... (w d)')
        act_flat = rearrange(past_actions, '... w d -> ... (w d)')
        return self.net(cat((obs_flat, act_flat), dim = -1)).tanh()

    def _flat_features(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        flat = cat(x, dim = -1) if isinstance(x, (list, tuple)) else x
        pad = self.dim_in - size(flat, '... [d]')
        if pad > 0:
            flat = pad_right_at_dim(flat, pad, dim = -1)

        obs_w = rearrange(flat[..., :self.dim_obs_flat], '... (w d) -> ... w d', w = self.obs_window, d = DIM_OBS)
        act_flat = flat[..., self.dim_obs_flat : self.dim_obs_flat + self.dim_act_flat]
        norm_obs_flat = rearrange(self.obs_norm.normalize(obs_w), '... w d -> ... (w d)')
        return cat((norm_obs_flat, act_flat), dim = -1)

    def latent(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        h = self._flat_features(x)
        for layer in self.net.layers[:-1]:
            h = layer(h)
        return h

    def forward(
        self,
        x: Tensor | tuple[Tensor, ...] | dict[str, Tensor],
        *,
        scene_grad_scale: float = 1.,
        return_scene: bool = False,
        return_contact_logits: bool = False,
    ):
        if isinstance(x, dict):
            proprio_w = x['proprio']
            past_act = x['past_act']
            assert proprio_w.shape[-1] == self.dim_proprio, f'expected {self.dim_proprio}-d proprio, got {proprio_w.shape[-1]}'

            contact_logits = None
            if exists(x.get('scene')):
                scene_w = x['scene']
            else:
                scene_w, contact_logits = self.predict_scene(x.get('vision'), proprio_w, return_contact_logits = True)

            obs_w = assemble_actor_obs(proprio_w, scale_grad(scene_w, scene_grad_scale), include_goal = self.include_goal)
            action = self.act_from_obs(obs_w, past_act)

            if return_scene and return_contact_logits:
                return action, scene_w, contact_logits
            return (action, scene_w) if return_scene else action

        # flat (obs_window, past_actions) path used by SuperMimic WM-BPTT

        return self.net.final_norm(self.net.layers[-1](self.latent(x))).tanh()

def vision_actor_from_config(config: dict) -> Play2PerfectVisionActor:
    kwargs = dict(config)
    for key in ('dim_hiddens', 'scene_hiddens'):
        if key in kwargs:
            kwargs[key] = tuple(int(h) for h in kwargs[key])
    return Play2PerfectVisionActor(**kwargs)

# streaming deploy & exploration runner (supports live / blackout / freeze_t0 causal modes)

class Play2PerfectVisionDeployPolicy:
    def __init__(
        self,
        actor: Play2PerfectVisionActor,
        batch_size: int,
        device: torch.device,
        *,
        camera_mode: str = 'live',
        noise: float = 0.,
        p_gt: float = 0.,
    ):
        assert camera_mode in ('live', 'blackout', 'freeze_t0'), f'unknown camera_mode {camera_mode!r}'

        self.actor = actor
        self.batch_size = batch_size
        self.device = device
        self.camera_mode = camera_mode
        self.noise = noise
        self.p_gt = p_gt

        self.proprio_cache = None
        self.scene_cache = None
        self.frozen_first_frame: Tensor | None = None
        self.vision_history = VisionHistory(actor.vision_window, device = device)
        self.scene_history = HistoryWindow(actor.obs_window, DIM_SCENE, pad_mode = 'replicate')
        self.action_cache = actor.action_history.init_cache(batch_size, device = device)
        self.ar_noise = ARNoise(batch_size, device)

        self.scene_sigma = as_tensor(SCENE_NOISE_MIN, device = device)
        self.env_use_gt = torch.zeros(batch_size, dtype = torch.bool, device = device)
        self.env_bias = torch.zeros((batch_size, DIM_SCENE), device = device)
        self.resample_modes()

    def resample_modes(self):
        self.env_use_gt = torch.rand(self.batch_size, device = self.device) < self.p_gt
        self.env_bias = torch.randn((self.batch_size, DIM_SCENE), device = self.device) * (0.70 * self.scene_sigma)

    def _step_vision(self, vision_uint8: np.ndarray | Tensor | None) -> Tensor | None:
        if not self.actor.use_vision or not exists(vision_uint8):
            return None

        frames = as_tensor(vision_uint8, dtype = torch.uint8, device = self.device)

        if self.camera_mode == 'blackout':
            frames = torch.zeros_like(frames)
        elif self.camera_mode == 'freeze_t0':
            self.frozen_first_frame = default(self.frozen_first_frame, frames.clone())
            frames = self.frozen_first_frame

        return self.vision_history.push(frames)

    def _resolve_scene(
        self,
        vision_w: Tensor | None,
        proprio_w: Tensor,
        scene_gt_w: Tensor | None,
        use_gt: bool,
    ) -> tuple[Tensor, Tensor | None]:
        if not self.actor.has_perception or use_gt:
            assert exists(scene_gt_w), 'scene_gt required when perception="state" or use_gt=True'
            return scene_gt_w, None

        if self.p_gt <= 0. or not self.env_use_gt.any() or not exists(scene_gt_w):
            pred = self.actor.predict_scene(vision_w, proprio_w)
            return pred, pred[:, -1]

        noisy_gt = add_scene_noise(scene_gt_w, self.env_bias, 0.40 * self.scene_sigma, include_goal = self.actor.include_goal)
        if self.env_use_gt.all():
            return noisy_gt, None

        pred = self.actor.predict_scene(vision_w, proprio_w)
        scene = torch.where(self.env_use_gt[:, None, None], noisy_gt, pred)
        return scene, pred[:, -1]

    @torch.no_grad()
    def __call__(
        self,
        proprio: Tensor,
        vision: np.ndarray | Tensor | None = None,
        *,
        scene_gt: Tensor | None = None,
        random: bool = False,
        use_gt: bool = False,
        return_scene: bool = False,
    ):
        assert proprio.shape[-1] == self.actor.dim_proprio, f'expected {self.actor.dim_proprio}-d proprio, got {proprio.shape[-1]}'

        proprio_w, self.proprio_cache = self.actor.proprio_history.step(proprio, self.proprio_cache)
        past_act = self.actor.action_history.read(self.action_cache)
        vision_w = self._step_vision(vision)

        scene_gt_w = None
        if exists(scene_gt):
            scene_gt_w, self.scene_cache = self.scene_history.step(scene_gt, self.scene_cache)

        contacts = scene_gt[:, SL_SCENE_CONTACTS] if exists(scene_gt) else None
        ar = self.ar_noise.step(random = random, contacts = contacts) if (random or self.noise > 0.) else None
        pred_scene = None

        if random:
            action = ar.clamp(-1., 1.)
        else:
            scene_in, pred_scene = self._resolve_scene(vision_w, proprio_w, scene_gt_w, use_gt)
            action = self.actor(dict(proprio = proprio_w, past_act = past_act, scene = scene_in))
            if self.noise > 0.:
                action = (action + ar * self.noise).clamp(-1., 1.)

        self.action_cache = self.actor.action_history.push(action, self.action_cache)
        return (action, pred_scene) if return_scene else action

    def reset(self, done: Tensor | None = None):
        if not exists(done):
            self.proprio_cache = None
            self.scene_cache = None
            self.frozen_first_frame = None
            self.vision_history.reset()
            self.action_cache = self.actor.action_history.init_cache(self.batch_size, device = self.device)
            self.ar_noise.reset()
            self.resample_modes()
            return

        self.proprio_cache = self.actor.proprio_history.reset(self.proprio_cache, done)
        self.scene_cache = self.scene_history.reset(self.scene_cache, done)
        self.action_cache = self.actor.action_history.reset(self.action_cache, done)
        self.vision_history.reset(done)
        self.ar_noise.reset(done)

        if exists(self.frozen_first_frame):
            self.frozen_first_frame[done] = 0

        if done.any() and self.actor.has_perception:
            num_done = int(done.sum().item())
            self.env_use_gt[done] = torch.rand(num_done, device = self.device) < self.p_gt
            self.env_bias[done] = torch.randn((num_done, DIM_SCENE), device = self.device) * (0.70 * self.scene_sigma)

# evaluation & optional HUD video export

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

    draw.rectangle([0, 0, width, 30], fill = (16, 20, 28))
    draw.rectangle([0, 0, 6, 30], fill = accent_rgb)
    draw.text((12, 8), header, fill = (244, 248, 252))
    draw.rectangle([0, height - 26, width, height], fill = (16, 20, 28))
    draw.text((10, height - 20), footer, fill = (224, 234, 244))

    hero = np.asarray(image)
    if not exists(cam_views_chw):
        return hero

    tile_size = height // len(camera_specs)
    tiles = []

    for i, (cam_name, *_) in enumerate(camera_specs):
        rgb = rearrange(cam_views_chw[i], 'c h w -> h w c')
        tile = Image.fromarray(rgb).resize((tile_size, tile_size), Image.NEAREST)
        td = ImageDraw.Draw(tile)
        td.rectangle([0, 0, tile_size, 18], fill = (16, 20, 28))
        td.rectangle([0, 0, 4, 18], fill = accent_rgb)
        td.text((7, 3), cam_name, fill = (235, 242, 250))
        tiles.append(np.asarray(tile))

    strip = np.concatenate(tiles, axis = 0)
    if strip.shape[0] < height:
        pad = np.full((height - strip.shape[0], tile_size, 3), 16, dtype = np.uint8)
        strip = np.concatenate((strip, pad), axis = 0)

    return np.concatenate((hero, strip), axis = 1)

def render_vision_eval_video(
    env,
    qpos_hist: np.ndarray,
    goal_pos_hist: np.ndarray,
    goal_rot_hist: np.ndarray,
    meta_hist: list[dict],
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

    mjm = copy(env.mjms[slot_idx])
    mjd = mujoco.MjData(mjm)
    is_mocap = hasattr(env, 'goal_mocap_id') and int(env.goal_mocap_id) >= 0

    vopt = mujoco.MjvOption()
    vopt.geomgroup[:3] = 1
    vopt.geomgroup[3] = 0

    hero_ren = mujoco.Renderer(mjm, height = 480, width = 480)
    hero_cam = make_free_camera(np.array([0.005, 0.02, TABLE_TOP_Z + 0.08]), 0.98, 128., -24.)
    cam_ren = (
        MultiViewWorkspaceRenderer(mjm, image_size = cam_image_size, camera_specs = camera_specs, lookat = camera_lookat)
        if exists(cam_image_size) else None
    )

    frames = []
    try:
        for step, meta in enumerate(meta_hist):
            mjd.qpos[:] = qpos_hist[step]

            if is_mocap:
                gx, gy = float(goal_pos_hist[step, 0]), float(goal_pos_hist[step, 1])
                mjd.mocap_pos[env.goal_mocap_id] = [gx, gy, TABLE_TOP_Z + 0.002]
                mjd.mocap_quat[env.goal_mocap_id] = [1., 0., 0., 0.]
            else:
                mjm.body_pos[env.goal_bid] = goal_pos_hist[step] + TABLE_ORIGIN
                mjm.body_quat[env.goal_bid] = mat_to_quat_wxyz_np(rot6d_to_mat_np(goal_rot_hist[step]))

            mujoco.mj_forward(mjm, mjd)
            hero_ren.update_scene(mjd, camera = hero_cam, scene_option = vopt)
            cam_views = cam_ren.render_one(mjd) if exists(cam_ren) else None

            status = 'PLACED!' if meta['placed'] else ('LIFTED' if meta['lifted'] else ('GRASPED' if meta['grasped'] else 'REACH'))
            header = f'{render_label} | {meta["tool"].upper()} | {status}'
            footer = f't={step:03d} | z:{meta["z_cm"]:+4.1f}cm | xy:{meta["xy_err_cm"]:4.1f}cm | c:{meta["contacts"]} | ret:{meta["ret"]:5.1f}'

            frames.append(compose_vision_hud_frame(
                hero_ren.render().copy(),
                cam_views,
                camera_specs,
                header,
                footer,
                accent_rgb = render_accent,
            ))
    finally:
        hero_ren.close()
        if exists(cam_ren):
            cam_ren.close()

    render_path = Path(render_path)
    render_path.parent.mkdir(parents = True, exist_ok = True)
    mp4 = render_path.with_suffix('.mp4')
    webp = render_path.with_suffix('.webp')
    strip = render_path.with_name(f'filmstrip_{render_path.stem}.png')

    if frames:
        padded = frames + [frames[-1]] * 12
        imageio.mimsave(mp4, padded, fps = fps, codec = 'libx264', quality = 8, macro_block_size = 1)
        imageio.mimsave(webp, padded[::2], fps = max(8, fps // 2), loop = 0, quality = 72, method = 4)

        snap_idx = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype = int)
        imageio.imwrite(strip, np.concatenate([frames[i] for i in snap_idx], axis = 1))

    return dict(mp4 = str(mp4), webp = str(webp), filmstrip = str(strip))

@torch.no_grad()
def evaluate_vision_policy(
    env_factory: Callable,
    actor: Play2PerfectVisionActor,
    device: torch.device,
    *,
    reward_fn: Module | None = None,
    renderer: MultiViewWorkspaceRenderer | None = None,
    horizon: int = 100,
    clean_reset: bool = True,
    camera_mode: str = 'live',
    use_gt_diag: bool = False,
    camera_specs: Sequence[tuple[str, float, float, float]] = DEFAULT_CAMERA_SPECS,
    camera_lookat: np.ndarray = DEFAULT_CAMERA_LOOKAT,
    render_path: Path | None = None,
    render_label: str = 'Asymmetric VisionSimba (3-Cam)',
    render_accent: tuple[int, int, int] = (23, 190, 207),
) -> dict:
    env = env_factory()
    num_envs = env.num_envs
    env.reset_all(clean = clean_reset)

    needs_vision = actor.use_vision and not use_gt_diag
    owns_renderer = needs_vision and not exists(renderer)
    active_renderer = (
        MultiViewWorkspaceRenderer(env.proto['mjm'], image_size = actor.image_size, camera_specs = camera_specs, lookat = camera_lookat)
        if owns_renderer else renderer
    )
    deploy = Play2PerfectVisionDeployPolicy(actor, num_envs, device, camera_mode = camera_mode)

    alive = np.ones(num_envs, dtype = bool)
    lifted = np.zeros(num_envs, dtype = bool)
    grasped = np.zeros(num_envs, dtype = bool)
    success = np.zeros(num_envs, dtype = bool)
    peak_lift = np.zeros(num_envs, dtype = np.float32)
    min_xy = np.full(num_envs, 999., dtype = np.float32)
    min_pos = np.full(num_envs, 999., dtype = np.float32)
    returns = np.zeros(num_envs, dtype = np.float64)

    obj_errs = []
    goal_errs = []
    da_sq = []
    prev_action = None
    should_render = exists(render_path)
    snaps: list[tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]] = []

    try:
        with temp_eval(actor):
            for _ in range(horizon):
                step_alive = alive.copy()
                if not alive.any():
                    if should_render and snaps:
                        snaps.append(snaps[-1])
                        continue
                    break

                states = as_tensor(env.states, dtype = torch.float32, device = device)
                proprio = play_state_to_proprio(states, include_goal = actor.include_goal)
                vision = active_renderer.render_env(env) if needs_vision else None
                scene_gt = play_state_to_scene(states) if (not actor.has_perception or use_gt_diag) else None

                output = deploy(
                    proprio,
                    vision,
                    scene_gt = scene_gt,
                    use_gt = use_gt_diag,
                    return_scene = actor.has_perception and not use_gt_diag,
                )
                actions, pred_scene = output if isinstance(output, tuple) else (output, None)
                act_np = actions.cpu().numpy()

                if exists(pred_scene):
                    pred_np = pred_scene.cpu().numpy()[step_alive]
                    true_np = play_state_to_scene(states).cpu().numpy()[step_alive]
                    obj_errs.append(float(np.linalg.norm(pred_np[:, SL_SCENE_OBJ_POS] - true_np[:, SL_SCENE_OBJ_POS], axis = -1).mean() * 1000.))
                    goal_errs.append(float(np.linalg.norm(pred_np[:, SL_SCENE_GOAL_POS] - true_np[:, SL_SCENE_GOAL_POS], axis = -1).mean() * 1000.))

                if exists(prev_action):
                    da_sq.append(float(np.mean((act_np[step_alive] - prev_action[step_alive]) ** 2)))
                prev_action = act_np.copy()

                next_states, _, term, _, info = env.step(act_np, auto_reset = False)

                if exists(reward_fn):
                    step_rew = reward_fn(as_tensor(next_states, dtype = torch.float32, device = device), actions = actions).cpu().numpy()
                    returns[step_alive] += step_rew[step_alive]

                lifted |= info['lifted'] & step_alive
                grasped |= info['grasped'] & step_alive
                success |= info['place_hit' if 'place_hit' in info else 'goal_hit'] & step_alive

                z_cm = next_states[:, SL_OBJ_POS.start + 2] * 100.
                peak_lift = np.maximum(peak_lift, np.where(step_alive, z_cm, 0.))

                if 'xy_error' in info:
                    xy_cm = info['xy_error'] * 100.
                else:
                    obj_xy = next_states[:, SL_OBJ_POS.start : SL_OBJ_POS.start + 2]
                    xy_cm = np.linalg.norm(obj_xy - env.goal_pos[:, :2], axis = -1) * 100.

                pos_cm = info['pos_error'] * 100.
                min_xy = np.where(step_alive, np.minimum(min_xy, xy_cm), min_xy)
                min_pos = np.where(step_alive, np.minimum(min_pos, pos_cm), min_pos)

                if should_render:
                    prev_q = snaps[-1][0] if snaps else None
                    qpos = np.stack([
                        env.mjds[s].qpos.copy() if (step_alive[s] or not exists(prev_q)) else prev_q[s]
                        for s in range(num_envs)
                    ])
                    meta = [
                        dict(
                            tool = env.slot_family[s],
                            z_cm = float(z_cm[s]),
                            xy_err_cm = float(xy_cm[s]),
                            contacts = int(round(float(info['n_contacts'][s]))),
                            grasped = bool(grasped[s]),
                            lifted = bool(lifted[s]),
                            placed = bool(success[s]),
                            ret = float(returns[s]),
                        )
                        for s in range(num_envs)
                    ]
                    snaps.append((qpos, env.goal_pos.copy(), env.goal_rot.copy(), meta))

                alive &= ~term

        media = None
        if should_render and snaps:
            best_slot = int(np.argmax(success.astype(np.float64) * 1000. + returns))
            media = render_vision_eval_video(
                env,
                np.stack([snap[0][best_slot] for snap in snaps]),
                np.stack([snap[1][best_slot] for snap in snaps]),
                np.stack([snap[2][best_slot] for snap in snaps]),
                [snap[3][best_slot] for snap in snaps],
                best_slot,
                render_path = Path(render_path),
                render_label = render_label,
                render_accent = render_accent,
                cam_image_size = actor.image_size if actor.use_vision else None,
                camera_specs = camera_specs,
                camera_lookat = camera_lookat,
            )
    finally:
        if owns_renderer and exists(active_renderer):
            active_renderer.close()
        env.close()

    metrics = dict(
        ev_return = round(float(returns.mean()), 2),
        ev_success_pct = round(float(success.mean() * 100.), 1),
        ev_lift_pct = round(float(lifted.mean() * 100.), 1),
        ev_grasp_pct = round(float(grasped.mean() * 100.), 1),
        ev_max_lift_cm = round(float(peak_lift.mean()), 1),
        ev_xy_err_cm = round(float(min_xy.mean()), 2),
        ev_pos_err_cm = round(float(min_pos.mean()), 2),
        ev_survival_pct = round(float(alive.mean() * 100.), 1),
        ev_da_rms = round(float(math.sqrt(np.mean(da_sq))) if da_sq else 0., 3),
    )
    if obj_errs:
        metrics['ev_obj_loc_mm'] = round(float(np.mean(obj_errs)), 2)
    if goal_errs:
        metrics['ev_goal_loc_mm'] = round(float(np.mean(goal_errs)), 2)
    if exists(media):
        metrics['media'] = media

    return metrics

def format_vision_eval(metrics: dict) -> str:
    parts = [
        f'ret {metrics["ev_return"]:6.1f}',
        f'succ {metrics["ev_success_pct"]:5.1f}%',
        f'lift {metrics["ev_lift_pct"]:4.0f}% ({metrics["ev_max_lift_cm"]:4.1f}cm)',
        f'xy {metrics["ev_xy_err_cm"]:4.1f}cm',
    ]
    if 'ev_obj_loc_mm' in metrics:
        parts.append(f'obj {metrics["ev_obj_loc_mm"]:4.1f}mm')
    if 'ev_goal_loc_mm' in metrics:
        parts.append(f'pad {metrics["ev_goal_loc_mm"]:4.1f}mm')

    return ' | '.join(parts)
