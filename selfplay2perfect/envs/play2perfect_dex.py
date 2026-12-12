from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import copy
import math
import os
from typing import Sequence

from einops import einsum, rearrange
import mujoco
import numpy as np
import torch
from torch import Tensor, nn

from play2perfect_core import Sim2Real, TOOL_TYPES
from play2perfect_env import (
    PLAY_CONFIG,
    AssetRegistry,
    Tool,
    ToolSampler,
    bake_tool_to_mjm,
    build_play_scene,
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def safe_norm(x: Tensor, dim: int = -1, keepdim: bool = False, eps: float = 1e-6) -> Tensor:
    return torch.sqrt(x.square().sum(dim = dim, keepdim = keepdim) + eps)

def parse_csv(v: Sequence[str] | str | None) -> tuple[str, ...] | None:
    if not exists(v):
        return None
    items = v.split(',') if isinstance(v, str) else v
    out = tuple(str(s).strip() for s in items if str(s).strip())
    return out or None

# constants & unified 99d state layout (80d phys + 9d goal + 10d tool)

TABLE_TOP_Z = float(PLAY_CONFIG.scene.table.z) + float(PLAY_CONFIG.scene.table.size[2]) / 2.0
TABLE_ORIGIN = np.array([0.0, 0.0, TABLE_TOP_Z], dtype = np.float32)

DIM_ARM = 7
DIM_HAND = 22
DIM_ACTION = DIM_ARM + DIM_HAND  # 29
NUM_FINGERS = 5

# Physical state predicted by the goal-invariant WorldModel (80D)
SL_Q_ARM = slice(0, 7)         # normalized arm joint angles in [-1, 1]
SL_Q_HAND = slice(7, 29)       # normalized hand joint angles in [-1, 1]
SL_DQ_ARM = slice(29, 36)      # arm joint velocities / 4.0
SL_PALM_POS = slice(36, 39)    # palm grasp-center pos rel to table origin (m)
SL_PALM_ROT = slice(39, 45)    # link7/palm 6D continuous rotation (col0, col1)
SL_FT_POS = slice(45, 60)      # 5 fingertip positions rel to table origin (m)
SL_OBJ_POS = slice(60, 63)     # object position rel to table origin (m)
SL_OBJ_ROT = slice(63, 69)     # object 6D continuous rotation (col0, col1)
SL_OBJ_VEL = slice(69, 75)     # privileged object linvel (3) + angvel/5 (3)
SL_CONTACTS = slice(75, 80)    # 5-finger binary contact indicators [thumb, idx, mid, ring, pinky]
DIM_PHYS = 80

# 6D Goal Pose (9D, constant per goal segment; freely relabeled in imagination)
SL_GOAL_POS = slice(80, 83)    # target object position rel to table origin (m)
SL_GOAL_ROT = slice(83, 89)    # target object 6D continuous rotation (col0, col1)
SL_GOAL = slice(80, 89)
DIM_GOAL = 9

# Tool Context (10D = 6D observable geometry + 4D privileged physics)
SL_TOOL_OBS = slice(89, 95)    # [handle_len, handle_rad*10, he(3)*10, has_head]
SL_TOOL_PRIV = slice(95, 99)   # [mass*20, mass_scale, friction_scale, com_x*10]
SL_TOOL = slice(89, 99)
DIM_TOOL = 10

DIM_STATE = DIM_PHYS + DIM_GOAL + DIM_TOOL  # 99

# Deployable actor observation dimension (zero privileged obj_vel or tool_priv!)
# q_arm(7) + q_hand(22) + dq_arm(7) + palm_pos(3) + palm_rot6d(6) + ft_rel_palm(15)
# + obj_rel_palm(3) + obj_rot6d(6) + ft_rel_obj(15) + kp_err(12)
# + goal_rel_obj(3) + goal_rot6d(6) + tool_obs(6) + finger_contacts(5) = 116
DIM_OBS = 7 + 22 + 7 + 3 + 6 + 15 + 3 + 6 + 15 + 12 + 3 + 6 + 6 + 5  # 116

# Asymmetric Critic feature dimension (full 99D state + 36D relational 6D geometry)
# state(99) + kp_err(12) + goal_rel_obj(3) + obj_rel_palm(3) + ft_rel_obj(15) + [d_palm, d_pos, cos_rot](3) = 135
DIM_CRITIC_FEAT = DIM_STATE + 12 + 3 + 3 + 15 + 3  # 135

# Isotropic 4-corner tetrahedron local keypoints (radius ~7.8cm, isotropic roll/pitch/yaw sensitivity)
KP_LOCAL_NP = (
    0.045
    * np.array(
        [
            [+1.0, +1.0, +1.0],
            [+1.0, -1.0, -1.0],
            [-1.0, +1.0, -1.0],
            [-1.0, -1.0, +1.0],
        ],
        dtype = np.float32,
    )
)

# Canonical overhead ready pose (hand open ~8 cm above the tabletop start region)
Q_ARM_CAGE = np.array([-1.22206, 1.08277, 1.43902, 1.50506, -0.45752, 1.74720, -0.17450], dtype = np.float32)
Q_ARM_READY = (Q_ARM_CAGE + np.array([0.04, -0.06, 0.0, -0.07, 0.0, -0.02, 0.0], dtype = np.float32)).astype(np.float32)

# Local grasp center & canonical power-grasp in-hand object frame relative to r_iiwa14_link_7
# (exact 0-deg alignment with tabletop tools at Q_ARM_READY + 36/36 verified 4-5 finger power grasps)
LOCAL_OBJ_POS = np.array([0.005, -0.046, 0.178], dtype = np.float32)
LOCAL_OBJ_R = np.array(
    [
        [ 0.919637, -0.160407, -0.358521],
        [ 0.361313, -0.012435,  0.932362],
        [-0.154015, -0.986973,  0.046521],
    ],
    dtype = np.float32,
)

# Natural tabletop yaw aligned with Q_ARM_READY power-grasp finger span (~43 deg)
TABLE_NATURAL_YAW = 0.76

# Compliant hand flexion direction in [-1, 1] action space (used ONLY during real-gravity
# in-hand training reset settling and random warmup exploration; never in the learned policy)
HAND_CLOSE_ACTION = np.array(
    [
        0.85, 0.40, 0.85, 0.00, 0.85,   # thumb (CMC_FE, CMC_AA, MCP_FE, MCP_AA, IP)
        0.90, 0.00, 0.95, 0.75,         # index (MCP_FE, MCP_AA, PIP, DIP)
        0.90, 0.00, 0.95, 0.75,         # middle
        0.90, 0.00, 0.95, 0.75,         # ring
        0.40, 0.90, 0.00, 0.95, 0.75,   # pinky (CMC, MCP_FE, MCP_AA, PIP, DIP)
    ],
    dtype = np.float32,
)

# Finger body ordering matching PLAY_CONFIG fingertips: [thumb, index, middle, ring, pinky]
FINGER_TIP_NAMES = (
    'r_left_thumb_DP',
    'r_left_index_DP',
    'r_left_middle_DP',
    'r_left_ring_DP',
    'r_left_pinky_DP',
)
FINGER_GROUP_KEYWORDS = ('thumb', 'index', 'middle', 'ring', 'pinky')

# differentiable 6d rotation & keypoint helpers

def rot6d_to_mat_torch(rot6d: Tensor) -> Tensor:
    a1, a2 = rot6d[..., :3], rot6d[..., 3:6]
    b1 = a1 / safe_norm(a1, keepdim = True, eps = 1e-8)
    u2 = a2 - (b1 * a2).sum(dim = -1, keepdim = True) * b1
    b2 = u2 / safe_norm(u2, keepdim = True, eps = 1e-8)
    b3 = torch.linalg.cross(b1, b2, dim = -1)
    return torch.stack((b1, b2, b3), dim = -1)

def rot6d_to_mat_np(rot6d: np.ndarray) -> np.ndarray:
    a1, a2 = rot6d[..., :3], rot6d[..., 3:6]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis = -1, keepdims = True), 1e-8)
    u2 = a2 - np.sum(b1 * a2, axis = -1, keepdims = True) * b1
    b2 = u2 / np.maximum(np.linalg.norm(u2, axis = -1, keepdims = True), 1e-8)
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis = -1).astype(np.float32)

def mat_to_quat_wxyz_np(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype = np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype = np.float64).reshape(-1))
    return q.astype(np.float32)

def rot_angle_deg_np(rot6d_a: np.ndarray, rot6d_b: np.ndarray) -> np.ndarray:
    Ra, Rb = rot6d_to_mat_np(rot6d_a), rot6d_to_mat_np(rot6d_b)
    tr = np.einsum('...ij,...ij->...', Ra, Rb)
    return np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))).astype(np.float32)

def keypoints_from_pose_torch(pos: Tensor, rot6d: Tensor, kp_local: Tensor | None = None) -> Tensor:
    R = rot6d_to_mat_torch(rot6d)
    kl = default(kp_local, torch.as_tensor(KP_LOCAL_NP, device = pos.device, dtype = pos.dtype))
    return rearrange(pos, '... c -> ... 1 c') + einsum(R, kl, '... i j, k j -> ... k i')

def keypoints_from_pose_np(pos: np.ndarray, rot6d: np.ndarray) -> np.ndarray:
    R = rot6d_to_mat_np(rot6d)
    return (pos[..., None, :] + np.einsum('...ij,kj->...ki', R, KP_LOCAL_NP)).astype(np.float32)

# cached model assets, procedural tool pools & reachable 6d goal bank

_PROTO_CACHE: dict[tuple[str, str | None], dict] = {}
_TOOL_FAMILY_CACHE: dict[tuple[str, int, int], list[Tool]] = {}
_GOAL_BANK_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def build_dex_model_assets(*, goal_xml: str | None = None, init_family: str = 'hammer') -> dict:
    # cached patched c mujoco model for 29-dof kuka iiwa14 + sharpa hand
    key = (init_family, goal_xml)
    if key in _PROTO_CACHE:
        return _PROTO_CACHE[key]

    assets = AssetRegistry.from_config(PLAY_CONFIG.assets)
    init_tool = ToolSampler(PLAY_CONFIG.tools, assets).sample(num_per_type = 1, seed = 42, types = (init_family,), shuffle = False)[0]
    xml = (
        build_play_scene(PLAY_CONFIG, assets, init_tool, goal_xml = goal_xml).xml()
        .replace('<body name="r_', '<body gravcomp="1" name="r_')
        .replace('<body name="robot"', '<body gravcomp="1" name="robot"')
    )
    mjm = mujoco.MjModel.from_xml_string(xml)

    body_id = lambda name: mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, name)
    jnt_id = lambda name: mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, name)
    geom_id = lambda name: mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, name)

    obj_bid, goal_bid, link7_bid, table_bid = map(body_id, ('object', 'goal', 'r_iiwa14_link_7', 'table'))
    goal_mocap_id = int(mjm.body_mocapid[goal_bid])
    obj_j = jnt_id('object_free')
    obj_free, obj_dof = int(mjm.jnt_qposadr[obj_j]), int(mjm.jnt_dofadr[obj_j])

    # patch collision masks & nyquist-damped elastomer contacts
    mjm.geom_contype[:] = 0
    mjm.geom_conaffinity[:] = 0
    solimp, solref = [0.90, 0.95, 0.002, 0.5, 2.0], [0.012, 1.0]

    for g in range(mjm.ngeom):
        b = int(mjm.geom_bodyid[g])
        gname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
        if b == obj_bid and gname.startswith('proxy'):
            mjm.geom_contype[g], mjm.geom_conaffinity[g] = 2, 9
            mjm.geom_friction[g] = [0.7, 0.015, 0.005]
            mjm.geom_solimp[g], mjm.geom_solref[g] = solimp, solref
        elif 2 <= b <= 31 and 8 <= int(mjm.geom_dataid[g]) <= 18:
            mjm.geom_contype[g], mjm.geom_conaffinity[g] = 1, 10
            mjm.geom_friction[g] = [2.5, 0.05, 0.02]
            mjm.geom_solimp[g], mjm.geom_solref[g] = solimp, solref
        elif gname in ('floor', 'table_top'):
            mjm.geom_contype[g], mjm.geom_conaffinity[g] = 8, 3
            mjm.geom_friction[g] = [0.5, 0.005, 0.001]

    for act in range(mjm.nu):
        mjm.actuator_ctrlrange[act] = mjm.jnt_range[int(mjm.actuator_trnid[act, 0])]
        mjm.actuator_ctrllimited[act] = 1

    hand_cfg = PLAY_CONFIG.robot.hand
    for jn, damp, arm, fric in zip(hand_cfg.joints, hand_cfg.damping, hand_cfg.armature, hand_cfg.frictionloss):
        jid = jnt_id(f'r_{jn}')
        if jid >= 0:
            adr = int(mjm.jnt_dofadr[jid])
            mjm.dof_damping[adr], mjm.dof_armature[adr], mjm.dof_frictionloss[adr] = float(damp), float(arm), float(fric)

    mjm.opt.timestep, mjm.opt.iterations, mjm.opt.noslip_iterations = 0.005, 30, 5

    orig_mesh_pos = {i: mjm.geom_pos[gid].copy() for i in range(2) if (gid := geom_id(f'mesh{i}_vis')) >= 0}
    bake_tool_to_mjm(mjm, init_tool, orig_mesh_pos = orig_mesh_pos)

    obj_vis_gids = np.array([
        geom_idx for geom_idx in range(mjm.ngeom)
        if int(mjm.geom_bodyid[geom_idx]) == obj_bid and int(mjm.geom_group[geom_idx]) == 2
    ], dtype = np.int32)

    jids = [jnt_id(f'r_{jn}') for jn in (*PLAY_CONFIG.robot.arm.joints, *hand_cfg.joints)]
    qadr = np.array([int(mjm.jnt_qposadr[j]) for j in jids], dtype = np.int32)
    dofadr = np.array([int(mjm.jnt_dofadr[j]) for j in jids], dtype = np.int32)
    joint_lo = np.array([mjm.jnt_range[j][0] for j in jids], dtype = np.float32)
    joint_hi = np.array([mjm.jnt_range[j][1] for j in jids], dtype = np.float32)
    ft_bids = np.array([body_id(name) for name in FINGER_TIP_NAMES], dtype = np.int32)

    body_to_finger = np.full(mjm.nbody, -1, dtype = np.int32)
    for b in range(mjm.nbody):
        bname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, b) or ''
        for f_idx, kw in enumerate(FINGER_GROUP_KEYWORDS):
            if kw in bname:
                body_to_finger[b] = f_idx
                break

    pre_hand = np.clip(
        np.array([
            0.55, -0.25, 0.15, 0.0, 0.15,
            0.30, 0.0, 0.35, 0.20,
            0.30, 0.0, 0.35, 0.20,
            0.30, 0.0, 0.35, 0.20,
            0.0, 0.20, 0.0, 0.25, 0.15,
        ], dtype = np.float32),
        joint_lo[DIM_ARM:],
        joint_hi[DIM_ARM:],
    )

    proto = dict(
        mjm = mjm, assets = assets, orig_mesh_pos = orig_mesh_pos, obj_vis_gids = obj_vis_gids,
        base_friction = mjm.geom_friction.copy(),
        obj_bid = obj_bid, goal_bid = goal_bid, goal_mocap_id = goal_mocap_id, link7_bid = link7_bid, table_bid = table_bid,
        obj_free = obj_free, obj_dof = obj_dof, qadr = qadr, dofadr = dofadr,
        joint_lo = joint_lo, joint_hi = joint_hi, ft_bids = ft_bids,
        body_to_finger = body_to_finger, pre_hand_q = pre_hand,
        ft_offset = np.array(PLAY_CONFIG.robot.fingertips.offset, dtype = np.float32),
    )
    _PROTO_CACHE[key] = proto
    return proto


def get_play2perfect_model_assets() -> dict:
    return build_dex_model_assets()


def _finger_contacts(mjm, mjd, obj_bid: int, body_to_finger: np.ndarray) -> np.ndarray:
    fc = np.zeros(NUM_FINGERS, dtype = np.float32)
    for ci in range(mjd.ncon):
        c = mjd.contact[ci]
        b1, b2 = int(mjm.geom_bodyid[c.geom1]), int(mjm.geom_bodyid[c.geom2])
        other = b2 if b1 == obj_bid else (b1 if b2 == obj_bid else -1)
        if other >= 0 and body_to_finger[other] >= 0:
            fc[int(body_to_finger[other])] = 1.0
    return fc


def get_tool_pools(
    train_per_family: int = 10,
    test_per_family: int = 3,
    train_seed: int = 100,
    test_seed: int = 999,
    families: Sequence[str] = TOOL_TYPES,
) -> tuple[dict[str, list[Tool]], dict[str, list[Tool]]]:
    train_per_family, test_per_family = max(1, int(train_per_family)), max(1, int(test_per_family))
    train_seed, test_seed = int(train_seed), int(test_seed)
    fam_index = {fam: idx for idx, fam in enumerate(TOOL_TYPES)}
    assets = get_play2perfect_model_assets()['assets']
    sampler = None

    def sample_family(fam: str, count: int, seed: int) -> list[Tool]:
        nonlocal sampler
        key = (fam, count, seed)
        if key not in _TOOL_FAMILY_CACHE:
            if not exists(sampler):
                sampler = ToolSampler(PLAY_CONFIG.tools, assets)
            raw = sampler.sample(num_per_type = count, seed = seed, types = (fam,), shuffle = False)
            sel = np.linspace(0, len(raw) - 1, count, dtype = int)
            _TOOL_FAMILY_CACHE[key] = [raw[int(i)] for i in sel]
        return _TOOL_FAMILY_CACHE[key]

    train_pool = {f: sample_family(f, train_per_family, train_seed + fam_index.get(f, 0) * 31) for f in families}
    test_pool = {f: sample_family(f, test_per_family, test_seed + fam_index.get(f, 0) * 37) for f in families}
    return train_pool, test_pool


def tool_half_extents(tool: Tool) -> np.ndarray:
    h = tool.handle
    hx = 0.5 * float(h[0])
    hy = 0.5 * float(h[1])
    hz = 0.5 * float(h[2] if len(h) == 3 else h[1])
    if tool.head is not None:
        hx += 0.5 * float(tool.head[0])
        hy = max(hy, 0.5 * float(tool.head[1]))
        hz = max(hz, 0.5 * float(tool.head[2]))
    if tool.head_cyl is not None:
        hx += 0.5 * float(tool.head_cyl[0])
        hy = max(hy, 0.5 * float(tool.head_cyl[1]))
        hz = max(hz, 0.5 * float(tool.head_cyl[1]))
    return np.array([hx, hy, hz], dtype = np.float32)


def tool_rest_half_height(tool: Tool) -> float:
    if tool.proxies:
        return float(max(r for r, _, _ in tool.proxies))
    he = tool_half_extents(tool)
    return float(max(he[1], he[2]))


def encode_tool_features(tool: Tool, mass_scale: float = 1.0, friction_scale: float = 1.0) -> np.ndarray:
    """Return 10D tool context = [6D observable geometry, 4D privileged physics]."""
    he = tool_half_extents(tool)
    h_len = float(tool.handle[0])
    h_rad = float(tool.handle[1]) * 0.5
    has_head = 1.0 if (tool.head is not None or tool.head_cyl is not None) else 0.0
    com_x = float(tool.ipos[0]) if tool.ipos else 0.0
    return np.array(
        [
            h_len,
            h_rad * 10.0,
            he[0] * 10.0,
            he[1] * 10.0,
            he[2] * 10.0,
            has_head,
            float(tool.mass) * 20.0,
            float(mass_scale),
            float(friction_scale),
            com_x * 10.0,
        ],
        dtype = np.float32,
    )


ZONE_NAMES = ('low_near', 'low_far', 'mid_lift', 'high_lift')
_ZONE_TO_ID = {name: i for i, name in enumerate(ZONE_NAMES)}


def _parse_goal_zones(goal_zones: Sequence[str] | str | None) -> tuple[int, ...] | None:
    names = parse_csv(goal_zones)
    if not exists(names):
        return None
    unknown = [z for z in names if z not in _ZONE_TO_ID]
    if unknown:
        raise ValueError(f'unknown goal_zones {unknown}; expected subset of {ZONE_NAMES}')
    return tuple(sorted({_ZONE_TO_ID[z] for z in names}))


def get_reachable_goal_bank(
    num_poses: int = 4096,
    *,
    goal_pos_scale: float = 1.0,
    goal_rot_max_deg: float = 180.0,
    goal_zones: Sequence[str] | str | None = None,
    seed: int = 12345,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # fk-verified reachable 6d goal poses (pos_rel, rot6d, zone_id in 0..3)
    num_poses = max(1, int(num_poses))
    pos_scale = max(0.05, float(goal_pos_scale))
    rot_max_deg = float(np.clip(goal_rot_max_deg, 1.0, 180.0))
    allowed_zones = _parse_goal_zones(goal_zones)
    seed = int(seed)

    cache_key = (num_poses, round(pos_scale, 4), round(rot_max_deg, 2), allowed_zones, seed)
    if cache_key in _GOAL_BANK_CACHE:
        return _GOAL_BANK_CACHE[cache_key]

    proto = get_play2perfect_model_assets()
    mjm, link7 = proto['mjm'], proto['link7_bid']
    d = mujoco.MjData(mjm)

    d.qpos[:DIM_ARM] = Q_ARM_READY
    mujoco.mj_kinematics(mjm, d)
    R_ref = (d.xmat[link7].reshape(3, 3) @ LOCAL_OBJ_R).astype(np.float32)
    cos_rot_min = math.cos(math.radians(rot_max_deg)) if rot_max_deg < 179.99 else -1.1

    span_lo = np.array([0.85, 0.70, 0.55, 0.85, 0.75, 0.75, 0.95], dtype = np.float32)
    span_hi = np.array([0.95, 0.35, 0.55, 0.35, 0.75, 0.45, 0.95], dtype = np.float32)
    if pos_scale > 1.0:
        span_lo[:4] *= min(1.5, pos_scale)
        span_hi[:4] *= min(1.5, pos_scale)
    if rot_max_deg < 60.0:
        wrist_mul = max(0.25, rot_max_deg / 60.0)
        span_lo[4:] *= wrist_mul
        span_hi[4:] *= wrist_mul

    lo = np.maximum(proto['joint_lo'][:DIM_ARM], Q_ARM_CAGE - span_lo)
    hi = np.minimum(proto['joint_hi'][:DIM_ARM], Q_ARM_CAGE + span_hi)

    center = np.array([0.01, 0.01, 0.19], dtype = np.float32)
    if exists(allowed_zones) and pos_scale < 1.0:
        center[2] = float(np.mean([{0: 0.10, 1: 0.10, 2: 0.185, 3: 0.275}[z] for z in allowed_zones]))
        if allowed_zones == (0,):
            center[0] = -0.08
        elif allowed_zones == (1,):
            center[0] = 0.10
    half = np.array([0.21, 0.13, 0.13], dtype = np.float32) * pos_scale
    box_lo = np.maximum([-0.28, -0.22, 0.06], center - half)
    box_hi = np.minimum([0.30, 0.24, 0.36], center + half)
    allowed_set = set(allowed_zones) if exists(allowed_zones) else None

    rng = np.random.default_rng(seed)
    pos_list, rot_list, zone_list = [], [], []
    for _ in range(max(250_000, num_poses * 200)):
        if len(pos_list) >= num_poses:
            break
        d.qpos[:DIM_ARM] = rng.uniform(lo, hi)
        mujoco.mj_kinematics(mjm, d)
        p7 = d.xpos[link7]
        R7 = d.xmat[link7].reshape(3, 3)
        p_rel = (p7 + R7 @ LOCAL_OBJ_POS - TABLE_ORIGIN).astype(np.float32)
        if not (np.all((p_rel >= box_lo) & (p_rel <= box_hi)) and p7[2] >= TABLE_TOP_Z + 0.055):
            continue
        zone = (0 if p_rel[0] <= 0.02 else 1) if p_rel[2] < 0.14 else (2 if p_rel[2] < 0.23 else 3)
        if exists(allowed_set) and zone not in allowed_set:
            continue
        R_obj = (R7 @ LOCAL_OBJ_R).astype(np.float32)
        if cos_rot_min > -1.0 and float(((R_obj * R_ref).sum() - 1.0) * 0.5) < cos_rot_min:
            continue
        pos_list.append(p_rel)
        rot_list.append(np.concatenate((R_obj[:, 0], R_obj[:, 1]), axis = 0))
        zone_list.append(zone)

    if not pos_list:
        raise ValueError(f'no reachable 6D goals for pos_scale={pos_scale}, rot_max_deg={rot_max_deg}, zones={goal_zones}')

    bank = (np.asarray(pos_list, np.float32), np.asarray(rot_list, np.float32), np.asarray(zone_list, np.int32))
    _GOAL_BANK_CACHE[cache_key] = bank
    return bank

# differentiable observation extractors, reward & goal relabeler

def play_state_to_obs(state: Tensor, sim_context: Tensor | None = None) -> Tensor:
    # deployable 116d actor obs (no privileged object velocity or physics randomization)
    palm_pos = state[..., SL_PALM_POS]
    obj_pos, obj_rot = state[..., SL_OBJ_POS], state[..., SL_OBJ_ROT]
    goal_pos, goal_rot = state[..., SL_GOAL_POS], state[..., SL_GOAL_ROT]

    ft = rearrange(state[..., SL_FT_POS], '... (f c) -> ... f c', f = NUM_FINGERS)
    ft_rel_palm = rearrange(ft - rearrange(palm_pos, '... c -> ... 1 c'), '... f c -> ... (f c)')
    ft_rel_obj = rearrange(ft - rearrange(obj_pos, '... c -> ... 1 c'), '... f c -> ... (f c)')

    kp_err = rearrange(
        keypoints_from_pose_torch(goal_pos, goal_rot) - keypoints_from_pose_torch(obj_pos, obj_rot),
        '... k c -> ... (k c)',
    )

    return torch.cat(
        (
            state[..., SL_Q_ARM],
            state[..., SL_Q_HAND],
            state[..., SL_DQ_ARM],
            palm_pos,
            state[..., SL_PALM_ROT],
            ft_rel_palm,
            obj_pos - palm_pos,
            obj_rot,
            ft_rel_obj,
            kp_err,
            goal_pos - obj_pos,
            goal_rot,
            state[..., SL_TOOL_OBS],
            state[..., SL_CONTACTS],
        ),
        dim = -1,
    )

def play_state_to_critic_feat(state: Tensor) -> Tensor:
    # asymmetric 135d critic input: 99d full state + 36d relational 6d geometry
    palm_pos = state[..., SL_PALM_POS]
    obj_pos, obj_rot = state[..., SL_OBJ_POS], state[..., SL_OBJ_ROT]
    goal_pos, goal_rot = state[..., SL_GOAL_POS], state[..., SL_GOAL_ROT]

    obj_rel_palm = obj_pos - palm_pos
    goal_rel_obj = goal_pos - obj_pos
    ft = rearrange(state[..., SL_FT_POS], '... (f c) -> ... f c', f = NUM_FINGERS)
    ft_rel_obj = rearrange(ft - rearrange(obj_pos, '... c -> ... 1 c'), '... f c -> ... (f c)')
    kp_err = rearrange(
        keypoints_from_pose_torch(goal_pos, goal_rot) - keypoints_from_pose_torch(obj_pos, obj_rot),
        '... k c -> ... (k c)',
    )

    d_palm = safe_norm(obj_rel_palm, keepdim = True)
    d_pos = safe_norm(goal_rel_obj, keepdim = True)
    R_obj, R_goal = rot6d_to_mat_torch(obj_rot), rot6d_to_mat_torch(goal_rot)
    cos_rot = (((R_obj * R_goal).sum(dim = (-2, -1)) - 1.0) * 0.5).clamp(-1.0, 1.0).unsqueeze(-1)

    return torch.cat((state, kp_err, goal_rel_obj, obj_rel_palm, ft_rel_obj, d_palm, d_pos, cos_rot), dim = -1)


class Play2PerfectReward(nn.Module):
    # smooth, markovian, differentiable 6d manipulation reward shared by world-model bptt and policy opt

    def __init__(
        self,
        w_reach: float = 2.0,
        w_grasp: float = 1.4,
        w_lift: float = 1.0,
        w_pose: float = 10.0,
        w_hold: float = 6.0,
        w_no_bat: float = 0.8,
        w_vel: float = 0.02,
        w_act: float = 0.01,
        reward_scale: float = 0.20,
        tol_coarse: float = 0.065,
        tol_fine: float = 0.038,
    ):
        super().__init__()
        self.w_reach = float(w_reach)
        self.w_grasp = float(w_grasp)
        self.w_lift = float(w_lift)
        self.w_pose = float(w_pose)
        self.w_hold = float(w_hold)
        self.w_no_bat = float(w_no_bat)
        self.w_vel = float(w_vel)
        self.w_act = float(w_act)
        self.reward_scale = float(reward_scale)
        self.tol_coarse = float(tol_coarse)
        self.tol_fine = float(tol_fine)
        self.register_buffer('kp_local', torch.from_numpy(KP_LOCAL_NP.copy()))

    def forward(
        self,
        next_states: Tensor,
        references = None,
        *,
        actions: Tensor | None = None,
        past_actions: Tensor | None = None,
        **_,
    ) -> Tensor:
        dq_arm = next_states[..., SL_DQ_ARM]
        palm_pos = next_states[..., SL_PALM_POS]
        ft_pos = rearrange(next_states[..., SL_FT_POS], '... (f c) -> ... f c', f = NUM_FINGERS)
        obj_pos, obj_rot = next_states[..., SL_OBJ_POS], next_states[..., SL_OBJ_ROT]
        obj_linvel = next_states[..., SL_OBJ_VEL.start : SL_OBJ_VEL.start + 3]
        contacts = next_states[..., SL_CONTACTS].clamp(0.0, 1.0)
        goal_pos, goal_rot = next_states[..., SL_GOAL_POS], next_states[..., SL_GOAL_ROT]

        # 1. reach: pull palm grasp center and fingertips smoothly onto the tool
        d_palm = safe_norm(palm_pos - obj_pos)
        d_ft_each = safe_norm(ft_pos - rearrange(obj_pos, '... c -> ... 1 c'))
        d_ft = d_ft_each.mean(dim = -1)
        d_thumb = d_ft_each[..., 0]
        d_fingers = d_ft_each[..., 1:].mean(dim = -1)

        r_reach = self.w_reach * (
            0.35 * torch.exp(-7.0 * d_palm)
            + 0.30 * torch.exp(-9.0 * d_thumb)
            + 0.35 * torch.exp(-9.0 * d_fingers)
            - 0.65 * d_palm.clamp(max = 0.6)
        )

        # 2. saturating opposing grasp gate (thumb + 1-2 opposing fingers)
        near_hand = torch.sigmoid((0.095 - d_ft) * 35.0)
        thumb_c = contacts[..., 0]
        other_c = contacts[..., 1:].sum(dim = -1).clamp(0.0, 1.2) / 1.2
        any_c = contacts.sum(dim = -1).clamp(0.0, 2.0) / 2.0
        grasp_gate = near_hand * (0.20 * any_c + 0.80 * thumb_c * other_c)
        r_grasp = self.w_grasp * grasp_gate

        # 3. lift gated on grasp, saturating at 6cm above table
        lift_frac = ((obj_pos[..., 2] - 0.022).clamp(min = 0.0) / 0.060).clamp(0.0, 1.0)
        r_lift = self.w_lift * grasp_gate * lift_frac

        # 4. 6d goal tracking with linear + exp funnel and geodesic orientation
        kp_obj = keypoints_from_pose_torch(obj_pos, obj_rot, self.kp_local)
        kp_goal = keypoints_from_pose_torch(goal_pos, goal_rot, self.kp_local)
        d_kp = safe_norm(kp_obj - kp_goal).mean(dim = -1)
        d_pos = safe_norm(obj_pos - goal_pos)

        R_obj, R_goal = rot6d_to_mat_torch(obj_rot), rot6d_to_mat_torch(goal_rot)
        cos_rot = (((R_obj * R_goal).sum(dim = (-2, -1)) - 1.0) * 0.5).clamp(-1.0, 1.0)
        rot_align = 0.5 * (0.5 * (cos_rot + 1.0) + torch.exp(-3.0 * (1.0 - cos_rot)))

        pos_funnel = 1.0 - (d_pos / 0.22).clamp(max = 2.5)
        pose_score = (
            0.32 * pos_funnel
            + 0.20 * torch.exp(-6.0 * d_kp)
            + 0.22 * torch.exp(-16.0 * d_kp)
            + 0.26 * rot_align
        )
        r_pose = self.w_pose * grasp_gate * (0.35 + 0.65 * lift_frac) * pose_score

        # 5. precision 6d dwell bonus
        in_coarse = torch.sigmoid((self.tol_coarse - d_kp) * 55.0)
        in_fine = torch.sigmoid((self.tol_fine - d_kp) * 75.0)
        r_hold = self.w_hold * grasp_gate * (0.45 * in_coarse + 0.55 * in_fine)

        # 6. anti-batting, workspace ceiling, smoothness & drop penalties
        r_no_bat = -self.w_no_bat * (1.0 - grasp_gate) * obj_linvel.square().sum(dim = -1).clamp(max = 4.0)
        r_ceil = -3.0 * (obj_pos[..., 2] - 0.35).clamp(min = 0.0)
        r_reg = -self.w_vel * dq_arm.square().mean(dim = -1)
        if exists(actions):
            r_reg = r_reg - self.w_act * actions.square().mean(dim = -1)
        r_fall = -2.5 * torch.sigmoid((-0.10 - obj_pos[..., 2]) * 25.0)

        return ((r_reach + r_grasp + r_lift + r_pose + r_hold + r_no_bat + r_ceil + r_reg + r_fall) * self.reward_scale).clamp(min = -1.0)


def play_termination_fn(next_states: Tensor, references = None) -> Tensor:
    return torch.sigmoid((-0.22 - next_states[..., SL_OBJ_POS.start + 2]) * 30.0)


class GoalPoseRelabeler:
    def __init__(
        self,
        device: torch.device | str = 'cpu',
        num_poses: int = 4096,
        *,
        goal_pos_scale: float = 1.0,
        goal_rot_max_deg: float = 180.0,
        goal_zones: Sequence[str] | str | None = None,
        seed: int = 12345,
    ):
        pos_np, rot_np, zone_np = get_reachable_goal_bank(
            num_poses,
            goal_pos_scale = goal_pos_scale,
            goal_rot_max_deg = goal_rot_max_deg,
            goal_zones = goal_zones,
            seed = seed,
        )
        dev = torch.device(device)
        self.goal_pos = torch.from_numpy(pos_np).to(dev)
        self.goal_rot = torch.from_numpy(rot_np).to(dev)
        self.zone_ids = torch.from_numpy(zone_np).to(dev)
        self.num_poses = int(len(pos_np))

    def to(self, device: torch.device | str):
        dev = torch.device(device)
        self.goal_pos = self.goal_pos.to(dev)
        self.goal_rot = self.goal_rot.to(dev)
        self.zone_ids = self.zone_ids.to(dev)
        return self

    def relabel(self, states: Tensor, relabel_prob: float = 0.50) -> Tensor:
        # supports both (b, d) single states and (b, t, d) seed windows
        if relabel_prob <= 0.0:
            return states
        batch = states.shape[0]
        idx = torch.randint(0, self.num_poses, (batch,), device = states.device)
        fresh = torch.cat((self.goal_pos[idx], self.goal_rot[idx]), dim = -1)
        mask_shape = (batch, *(1 for _ in range(states.ndim - 1)))
        mask = torch.rand(mask_shape, device = states.device) < relabel_prob
        if states.ndim == 3:
            fresh = fresh.unsqueeze(1).expand(-1, states.shape[1], -1)
        out = states.clone()
        out[..., SL_GOAL] = torch.where(mask, fresh, states[..., SL_GOAL])
        return out

# vectorized 29-dof mujoco environment


class Play2PerfectDexEnv:
    DIM_STATE, DIM_PHYS, DIM_GOAL, DIM_TOOL = DIM_STATE, DIM_PHYS, DIM_GOAL, DIM_TOOL
    DIM_OBS, DIM_ACTION, NUM_CONTACTS = DIM_OBS, DIM_ACTION, NUM_FINGERS

    def __init__(
        self,
        num_envs: int = 16,
        *,
        families: Sequence[str] = TOOL_TYPES,
        train_per_family: int = 10,
        test_per_family: int = 3,
        train_tool_seed: int = 100,
        test_tool_seed: int = 999,
        split: str = 'train',
        use_sim2real: bool = True,
        max_steps: int = 120,
        nstep: int = 5,
        arm_step_scale: float = 0.065,
        hand_step_scale: float = 0.45,
        kp_tolerance: float = 0.060,
        pos_tolerance: float = 0.050,
        dwell_steps: int = 4,
        chain_goals: bool = True,
        num_goals: int = 4096,
        goal_zones: Sequence[str] | str | None = None,
        goal_pos_scale: float = 1.0,
        goal_rot_max_deg: float = 180.0,
        goal_min_chain_dist: float = 0.10,
        goal_seed: int = 12345,
        start_xy_range: tuple[tuple[float, float], tuple[float, float]] = ((-0.145, -0.035), (0.025, 0.115)),
        start_yaw_jitter: float = 0.45,
        arm_init_jitter: float = 0.035,
        in_hand_frac: float = 0.0,
        balanced_eval: bool = False,
        num_workers: int | None = None,
        seed: int = 0,
    ):
        self.num_envs = int(num_envs)
        self.families = tuple(families)
        self.split, self.use_sim2real = str(split), bool(use_sim2real)
        self.max_steps, self.nstep = int(max_steps), int(nstep)
        self.arm_step_scale, self.hand_step_scale = float(arm_step_scale), float(hand_step_scale)
        self.action_scale = np.concatenate((
            np.full(DIM_ARM, self.arm_step_scale, dtype = np.float32),
            np.full(DIM_HAND, self.hand_step_scale, dtype = np.float32),
        ))
        self.kp_tolerance, self.pos_tolerance = float(kp_tolerance), float(pos_tolerance)
        self.dwell_steps, self.chain_goals = int(dwell_steps), bool(chain_goals)
        self.goal_min_chain_dist = float(goal_min_chain_dist)
        self.start_xy_range, self.start_yaw_jitter, self.arm_init_jitter = start_xy_range, float(start_yaw_jitter), float(arm_init_jitter)
        self.balanced_eval = bool(balanced_eval)
        self.in_hand_frac = 0.0 if self.balanced_eval else float(np.clip(in_hand_frac, 0.0, 1.0))
        self.rng = np.random.default_rng(seed)
        self.sim2real = Sim2Real()

        proto = get_play2perfect_model_assets()
        self.proto = proto
        for key in (
            'obj_bid', 'goal_bid', 'link7_bid', 'obj_free', 'obj_dof',
            'qadr', 'dofadr', 'joint_lo', 'joint_hi', 'ft_bids',
            'body_to_finger', 'pre_hand_q', 'ft_offset', 'base_friction', 'orig_mesh_pos',
        ):
            setattr(self, key, proto[key])
        self.joint_mid = 0.5 * (self.joint_lo + self.joint_hi)
        self.joint_half = np.maximum(0.5 * (self.joint_hi - self.joint_lo), 1e-4)

        tr_pool, te_pool = get_tool_pools(
            train_per_family = train_per_family, test_per_family = test_per_family,
            train_seed = train_tool_seed, test_seed = test_tool_seed, families = self.families,
        )
        raw_pool = te_pool if split == 'test' else tr_pool
        self.tool_pool = {f: raw_pool[f] for f in self.families}

        self.goal_bank_pos, self.goal_bank_rot, self.goal_bank_zone = get_reachable_goal_bank(
            num_goals, goal_pos_scale = goal_pos_scale, goal_rot_max_deg = goal_rot_max_deg,
            goal_zones = goal_zones, seed = goal_seed,
        )
        self.available_zones = tuple(sorted({int(z) for z in self.goal_bank_zone}))

        self.mjms = [copy(proto['mjm']) for _ in range(self.num_envs)]
        self.mjds = [mujoco.MjData(m) for m in self.mjms]
        nw = max(1, int(num_workers)) if exists(num_workers) else (min(4, max(1, (os.cpu_count() or 1) // 2)) if self.num_envs >= 8 else 1)
        self.num_workers = min(nw, self.num_envs)
        self._pool = ThreadPoolExecutor(max_workers = self.num_workers) if self.num_workers > 1 else None
        self._step_chunks = [c for c in np.array_split(np.arange(self.num_envs), self.num_workers) if len(c) > 0]

        n = self.num_envs
        self.q_ctrl = np.zeros((n, DIM_ACTION), dtype = np.float32)
        self.goal_pos = np.zeros((n, 3), dtype = np.float32)
        self.goal_rot = np.zeros((n, 6), dtype = np.float32)
        self.goal_zone = np.zeros(n, dtype = np.int32)
        self.tool_feats = np.zeros((n, DIM_TOOL), dtype = np.float32)
        self.slot_family = [self.families[0]] * n
        self.slot_tools: list[Tool | None] = [None] * n
        self.states = np.zeros((n, DIM_STATE), dtype = np.float32)
        self.contacts = np.zeros((n, NUM_FINGERS), dtype = np.float32)
        self.steps = np.zeros(n, dtype = np.int32)
        self.dwell = np.zeros(n, dtype = np.int32)
        self.goals_reached = np.zeros(n, dtype = np.int32)
        self.reset_all()

    def close(self):
        if exists(self._pool):
            self._pool.shutdown(wait = False)
            self._pool = None

    def __del__(self):
        self.close()

    def _sample_goal_for_slot(self, i: int, *, zone_idx: int | None = None, min_dist_from: np.ndarray | None = None):
        pool = np.flatnonzero(self.goal_bank_zone == int(zone_idx)) if exists(zone_idx) else None
        for _ in range(16):
            idx = int(pool[int(self.rng.integers(0, len(pool)))]) if (exists(pool) and len(pool) > 0) else int(self.rng.integers(0, len(self.goal_bank_pos)))
            if not exists(min_dist_from) or np.linalg.norm(self.goal_bank_pos[idx] - min_dist_from) >= self.goal_min_chain_dist:
                break
        self.goal_pos[i], self.goal_rot[i], self.goal_zone[i] = self.goal_bank_pos[idx], self.goal_bank_rot[idx], int(self.goal_bank_zone[idx])
        self._sync_goal_body(i)

    def _sync_goal_body(self, i: int):
        mjm = self.mjms[i]
        mjm.body_pos[self.goal_bid] = self.goal_pos[i] + TABLE_ORIGIN
        R = rot6d_to_mat_np(self.goal_rot[i])
        mjm.body_quat[self.goal_bid] = mat_to_quat_wxyz_np(R)

    def _extract_slot_state(self, i: int):
        mjm = self.mjms[i]
        mjd = self.mjds[i]

        q = mjd.qpos[self.qadr].astype(np.float32)
        q_norm = np.clip((q - self.joint_mid) / self.joint_half, -1.2, 1.2)
        dq_arm = np.clip(mjd.qvel[self.dofadr[:DIM_ARM]].astype(np.float32) / 4.0, -3.0, 3.0)

        p7 = mjd.xpos[self.link7_bid].astype(np.float32)
        R7 = mjd.xmat[self.link7_bid].reshape(3, 3).astype(np.float32)
        palm_pos = (p7 + R7 @ LOCAL_OBJ_POS) - TABLE_ORIGIN
        palm_rot = np.concatenate((R7[:, 0], R7[:, 1]), axis = 0)

        ft_pos = np.empty((NUM_FINGERS, 3), dtype = np.float32)
        for fi, bid in enumerate(self.ft_bids):
            Rf = mjd.xmat[bid].reshape(3, 3).astype(np.float32)
            ft_pos[fi] = (mjd.xpos[bid].astype(np.float32) + Rf @ self.ft_offset) - TABLE_ORIGIN

        obj_pos = mjd.qpos[self.obj_free : self.obj_free + 3].astype(np.float32) - TABLE_ORIGIN
        R_obj = mjd.xmat[self.obj_bid].reshape(3, 3).astype(np.float32)
        obj_rot = np.concatenate((R_obj[:, 0], R_obj[:, 1]), axis = 0)
        obj_linvel = np.clip(mjd.qvel[self.obj_dof : self.obj_dof + 3].astype(np.float32), -4.0, 4.0)
        obj_angvel = np.clip(mjd.qvel[self.obj_dof + 3 : self.obj_dof + 6].astype(np.float32) / 5.0, -4.0, 4.0)

        fc = _finger_contacts(mjm, mjd, self.obj_bid, self.body_to_finger)
        self.contacts[i] = fc
        st = self.states[i]
        st[SL_Q_ARM] = q_norm[:DIM_ARM]
        st[SL_Q_HAND] = q_norm[DIM_ARM:]
        st[SL_DQ_ARM] = dq_arm
        st[SL_PALM_POS] = palm_pos
        st[SL_PALM_ROT] = palm_rot
        st[SL_FT_POS] = ft_pos.reshape(-1)
        st[SL_OBJ_POS] = obj_pos
        st[SL_OBJ_ROT] = obj_rot
        st[SL_OBJ_VEL] = np.concatenate((obj_linvel, obj_angvel), axis = 0)
        st[SL_CONTACTS] = fc
        st[SL_GOAL_POS] = self.goal_pos[i]
        st[SL_GOAL_ROT] = self.goal_rot[i]
        st[SL_TOOL] = self.tool_feats[i]

    def reset_slots(self, indices: np.ndarray | Sequence[int], *, clean: bool = False):
        indices = np.asarray(indices, dtype = np.int64)
        for slot in indices:
            i = int(slot)
            if self.balanced_eval:
                fam = self.families[i % len(self.families)]
                inst_list = self.tool_pool[fam]
                tool = inst_list[(i // len(self.families)) % len(inst_list)]
                zone_idx = self.available_zones[i % len(self.available_zones)]
            else:
                fam = self.families[int(self.rng.integers(0, len(self.families)))]
                inst_list = self.tool_pool[fam]
                tool = inst_list[int(self.rng.integers(0, len(inst_list)))]
                zone_idx = None

            self.slot_family[i] = fam
            self.slot_tools[i] = tool
            mjm = self.mjms[i]
            mjd = self.mjds[i]
            bake_tool_to_mjm(mjm, tool, orig_mesh_pos = self.orig_mesh_pos)

            if self.use_sim2real and not clean:
                f_s, m_s = self.sim2real.apply_mjm(mjm, self.base_friction, float(tool.mass), self.obj_bid, self.rng)
            else:
                mjm.geom_friction[:] = self.base_friction
                mjm.body_mass[self.obj_bid] = float(tool.mass)
                mjm.body_subtreemass[self.obj_bid] = float(tool.mass)
                f_s, m_s = 1.0, 1.0

            self.tool_feats[i] = encode_tool_features(tool, mass_scale = m_s, friction_scale = f_s)

            use_in_hand = (
                (not clean)
                and (not self.balanced_eval)
                and (self.in_hand_frac > 0.0)
                and (float(self.rng.random()) < self.in_hand_frac)
            )
            in_hand_ok = False
            if use_in_hand:
                in_hand_ok = self._settle_in_hand_reset(i)

            if not in_hand_ok:
                # Randomize tabletop start XY + yaw (or deterministic center when clean=True)
                if clean:
                    ox = 0.5 * (self.start_xy_range[0][0] + self.start_xy_range[0][1])
                    oy = 0.5 * (self.start_xy_range[1][0] + self.start_xy_range[1][1])
                    oyaw = TABLE_NATURAL_YAW
                    q_arm = Q_ARM_READY.copy()
                else:
                    ox = float(self.rng.uniform(*self.start_xy_range[0]))
                    oy = float(self.rng.uniform(*self.start_xy_range[1]))
                    oyaw = TABLE_NATURAL_YAW + float(self.rng.uniform(-self.start_yaw_jitter, self.start_yaw_jitter))
                    q_arm = np.clip(
                        Q_ARM_READY + self.rng.uniform(-self.arm_init_jitter, self.arm_init_jitter, size = DIM_ARM).astype(np.float32),
                        self.joint_lo[:DIM_ARM],
                        self.joint_hi[:DIM_ARM],
                    )

                oz = TABLE_TOP_Z + tool_rest_half_height(tool) + 0.004
                mjd.qpos[:] = 0.0
                mjd.qvel[:] = 0.0
                q_init = np.concatenate((q_arm, self.pre_hand_q), axis = 0)
                mjd.qpos[self.qadr] = q_init
                mjd.ctrl[:DIM_ACTION] = q_init
                self.q_ctrl[i] = q_init

                mjd.qpos[self.obj_free : self.obj_free + 3] = [ox, oy, oz]
                mjd.qpos[self.obj_free + 3 : self.obj_free + 7] = [math.cos(0.5 * oyaw), 0.0, 0.0, math.sin(0.5 * oyaw)]
                mujoco.mj_forward(mjm, mjd)
                # Briefly settle object onto table under gravity (robot held steady by gravcomp)
                for _ in range(4):
                    mujoco.mj_step(mjm, mjd, nstep = 4)
                mjd.qvel[:] = 0.0
                mujoco.mj_forward(mjm, mjd)

            obj_pos_rel = mjd.qpos[self.obj_free : self.obj_free + 3].astype(np.float32) - TABLE_ORIGIN
            self._sample_goal_for_slot(i, zone_idx = zone_idx, min_dist_from = obj_pos_rel if in_hand_ok else None)
            self.steps[i] = 0
            self.dwell[i] = 0
            self.goals_reached[i] = 0
            self._extract_slot_state(i)

    def _settle_in_hand_reset(self, i: int) -> bool:
        """Initialize slot `i` holding the current tool above the table under 100% real MuJoCo gravity.

        Used ONLY during training (`in_hand_frac > 0`, never during eval) so the goal-invariant
        WorldModel and policy observe genuine in-hand 6D transport & wrist reorientation dynamics
        alongside tabletop pick-up trajectories. Zero kinematic welding once the episode starts.
        """
        mjm = self.mjms[i]
        mjd = self.mjds[i]
        lo = np.maximum(self.joint_lo[:DIM_ARM], Q_ARM_CAGE - np.array([0.75, 0.55, 0.45, 0.70, 0.65, 0.65, 0.85], dtype = np.float32))
        hi = np.minimum(self.joint_hi[:DIM_ARM], Q_ARM_CAGE + np.array([0.85, 0.25, 0.45, 0.25, 0.65, 0.35, 0.85], dtype = np.float32))

        for _ in range(3):
            qa = Q_ARM_READY.copy()
            po = None
            R7 = None
            for _ in range(48):
                cand = self.rng.uniform(lo, hi).astype(np.float32)
                mjd.qpos[:DIM_ARM] = cand
                mujoco.mj_kinematics(mjm, mjd)
                p7_c = mjd.xpos[self.link7_bid].copy()
                R7_c = mjd.xmat[self.link7_bid].reshape(3, 3).copy()
                po_c = p7_c + R7_c @ LOCAL_OBJ_POS
                pr_c = po_c - TABLE_ORIGIN
                if -0.18 <= pr_c[0] <= 0.20 and -0.10 <= pr_c[1] <= 0.12 and 0.10 <= pr_c[2] <= 0.28 and p7_c[2] >= TABLE_TOP_Z + 0.08:
                    qa = cand
                    po = po_c
                    R7 = R7_c
                    break
            if po is None or R7 is None:
                return False

            quat = mat_to_quat_wxyz_np(R7 @ LOCAL_OBJ_R)
            mjd.qpos[:] = 0.0
            mjd.qvel[:] = 0.0
            mjd.qpos[self.qadr[:DIM_ARM]] = qa
            mjd.qpos[self.qadr[DIM_ARM:]] = self.pre_hand_q
            mjd.qpos[self.obj_free : self.obj_free + 3] = po
            mjd.qpos[self.obj_free + 3 : self.obj_free + 7] = quat
            mjd.ctrl[:DIM_ARM] = qa
            mjd.ctrl[DIM_ARM:] = self.pre_hand_q
            mujoco.mj_forward(mjm, mjd)

            def step_close(pin_obj: bool):
                q_cur = mjd.qpos[self.qadr].astype(np.float32)
                mjd.ctrl[:DIM_ARM] = qa
                mjd.ctrl[DIM_ARM:] = np.clip(
                    q_cur[DIM_ARM:] + self.hand_step_scale * HAND_CLOSE_ACTION,
                    self.joint_lo[DIM_ARM:],
                    self.joint_hi[DIM_ARM:],
                )
                if pin_obj:
                    mjd.qpos[self.obj_free : self.obj_free + 3] = po
                    mjd.qpos[self.obj_free + 3 : self.obj_free + 7] = quat
                    mjd.qvel[self.obj_dof : self.obj_dof + 6] = 0.0
                mujoco.mj_step(mjm, mjd, nstep = self.nstep)

            for _ in range(6):
                step_close(pin_obj = True)
            for _ in range(5):
                step_close(pin_obj = False)

            po_end = mjd.qpos[self.obj_free : self.obj_free + 3]
            p7_e = mjd.xpos[self.link7_bid]
            R7_e = mjd.xmat[self.link7_bid].reshape(3, 3)
            d_palm = float(np.linalg.norm(po_end - (p7_e + R7_e @ LOCAL_OBJ_POS)))
            fc_count = int(_finger_contacts(mjm, mjd, self.obj_bid, self.body_to_finger).sum())

            if np.isfinite(mjd.qpos).all() and (po_end[2] - TABLE_TOP_Z > 0.06) and d_palm < 0.075 and fc_count >= 2:
                self.q_ctrl[i] = mjd.ctrl[:DIM_ACTION].astype(np.float32)
                return True
        return False

    def reset_all(self, *, clean: bool = False) -> np.ndarray:
        self.reset_slots(np.arange(self.num_envs), clean = clean)
        return self.states.copy()

    def set_slot_goal(self, slot: int, goal_pos_rel: np.ndarray, goal_rot6d: np.ndarray):
        """Explicitly assign a 6D goal pose for slot `slot` (for deterministic waypoint evaluations)."""
        i = int(slot)
        self.goal_pos[i] = np.asarray(goal_pos_rel, dtype = np.float32)
        self.goal_rot[i] = np.asarray(goal_rot6d, dtype = np.float32)
        self._sync_goal_body(i)
        self.dwell[i] = 0
        self._extract_slot_state(i)

    def step(
        self,
        actions: np.ndarray | Tensor,
        *,
        auto_reset: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        """Step all parallel MuJoCo environments with full 29-DoF actions in `[-1, 1]`."""
        act = actions.detach().cpu().numpy() if isinstance(actions, Tensor) else np.asarray(actions, dtype = np.float32)
        act = np.clip(act, -1.0, 1.0).astype(np.float32)
        if act.ndim == 1:
            act = act[None, :]

        # 100% Markovian compliant PD impedance control on ALL 29 joints relative to current qpos:
        # C MuJoCo mj_step releases the Python GIL -> parallel multi-core stepping for 64+ envs!
        nan_mask = np.zeros(self.num_envs, dtype = bool)

        def _step_chunk(idxs: np.ndarray):
            for idx in idxs:
                i = int(idx)
                mjm, mjd = self.mjms[i], self.mjds[i]
                q_cur = mjd.qpos[self.qadr].astype(np.float32)
                self.q_ctrl[i] = np.clip(q_cur + self.action_scale * act[i], self.joint_lo, self.joint_hi)
                mjd.ctrl[:DIM_ACTION] = self.q_ctrl[i]
                mujoco.mj_step(mjm, mjd, nstep = self.nstep)
                if not (np.isfinite(mjd.qpos).all() and np.isfinite(mjd.qvel).all()):
                    nan_mask[i] = True
                else:
                    self._extract_slot_state(i)

        if self._pool is not None:
            list(self._pool.map(_step_chunk, self._step_chunks))
        else:
            _step_chunk(np.arange(self.num_envs))

        self.steps += 1

        # Evaluate 6D keypoint pose error & grasping telemetry
        obj_pos = self.states[:, SL_OBJ_POS]
        obj_rot = self.states[:, SL_OBJ_ROT]
        kp_obj = keypoints_from_pose_np(obj_pos, obj_rot)
        kp_goal = keypoints_from_pose_np(self.goal_pos, self.goal_rot)
        kp_err = np.linalg.norm(kp_obj - kp_goal, axis = -1).mean(axis = -1)
        pos_err = np.linalg.norm(obj_pos - self.goal_pos, axis = -1)
        rot_err_deg = rot_angle_deg_np(obj_rot, self.goal_rot)
        n_contacts = self.contacts.sum(axis = -1)
        lifted = obj_pos[:, 2] >= 0.045
        grasped = (n_contacts >= 2.0) & (self.contacts[:, 0] > 0.5)

        in_goal = (kp_err <= self.kp_tolerance) & (pos_err <= self.pos_tolerance) & (n_contacts >= 1.0)
        self.dwell = np.where(in_goal, self.dwell + 1, 0)
        goal_hit = self.dwell >= self.dwell_steps

        # Pre-reset snapshot so world-model transitions are always exact across resets/chaining
        next_states = self.states.copy()
        next_contacts = self.contacts.copy()

        # Fall off table -> true termination; horizon timeout -> physical reset;
        # goal_hit in chain_goals mode -> GAE truncation (bootstraps V(next_s, g_old) with zero TD shock)
        # while keeping the held tool continuous in MuJoCo for the next 6D goal pose!
        fell = (obj_pos[:, 2] < -0.22) | nan_mask
        timeout = (self.steps >= self.max_steps) & (~fell)
        terminated = fell
        chained_hit = self.chain_goals & goal_hit & (~fell) & (~timeout)
        truncated = timeout | chained_hit
        phys_reset = fell | timeout

        # Continuous multi-goal chaining inside non-reset episodes
        if np.any(chained_hit):
            for i in np.flatnonzero(chained_hit):
                self.goals_reached[i] += 1
                self.dwell[i] = 0
                self._sample_goal_for_slot(i, min_dist_from = obj_pos[i])
                self._extract_slot_state(i)
        elif np.any(goal_hit):
            self.goals_reached += goal_hit.astype(np.int32)

        info = dict(
            contacts = next_contacts,
            kp_error = kp_err.astype(np.float32),
            pos_error = pos_err.astype(np.float32),
            rot_error_deg = rot_err_deg.astype(np.float32),
            n_contacts = n_contacts.astype(np.float32),
            grasped = grasped,
            lifted = lifted,
            goal_hit = goal_hit,
            goals_reached = self.goals_reached.copy(),
        )

        if auto_reset and phys_reset.any():
            self.reset_slots(np.flatnonzero(phys_reset))

        return next_states, next_contacts, terminated, truncated, info
