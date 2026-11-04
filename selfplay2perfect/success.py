from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from torch_einops_utils import cast_tensor

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else (d() if callable(d) else d)

# errors

def position_error(obj_pos, goal_pos):
    return (obj_pos - goal_pos).norm(dim = -1)

def quat_geodesic_error(quat, goal_quat):
    # geodesic angle in [0, pi] between unit quaternions, (..., 4)

    dot = (quat * goal_quat).sum(dim = -1).abs().clamp(max = 1.)
    return 2. * dot.acos()

# success criteria
#
# these decide what counts as success - and since success guided sampling feeds the curriculum
# on success, any loophole in the criteria is a loophole the policy will be trained to exploit
# so read each knob as a definition of the trait we want to emerge
#
#  - pos_tolerance - goal poses must be matched, not approached (play2perfect uses a fixed 1 cm)
#  - rot_tolerance - and be matched in orientation, not only in translation
#  - dwell_steps - the goal must be held, not batted through - kills ballistic flukes
#  - min_lift - the object must be off the table - an object resting on the table is not in hand
#  - min_finger_contacts - the fingers must be doing the work, not the palm or the arm
#  - enforce_no_support - no contact with the table or fixture at the moment of success
#
# the goals are expected to be expressed in the palm frame - moving the arm cannot satisfy a
# palm-relative goal, so reach-in-palm-frame is already an in-hand manipulation criterion

class SuccessMeasure(NamedTuple):
    instant: Tensor          # criteria met on this step
    success: Tensor          # criteria met for the full required dwell
    dwell: Tensor            # consecutive steps with the criteria met
    pos_error: Tensor
    rot_error: Tensor | None

class SuccessCriteria:
    def __init__(
        self,
        pos_tolerance = 0.01,
        rot_tolerance = None,
        dwell_steps = 1,
        min_lift = None,
        min_finger_contacts = None,
        enforce_no_support = False
    ):
        assert pos_tolerance > 0., 'pos_tolerance must be positive'
        assert dwell_steps >= 1, 'dwell_steps must be at least one'

        self.pos_tolerance = pos_tolerance
        self.rot_tolerance = rot_tolerance
        self.dwell_steps = dwell_steps
        self.min_lift = min_lift
        self.min_finger_contacts = min_finger_contacts
        self.enforce_no_support = enforce_no_support

        self.dwell = None

    def reset(self, num_envs = None):
        self.dwell = None if not exists(num_envs) else torch.zeros(num_envs, dtype = torch.long)
        return self

    def reset_slots(self, indices):
        # e.g. when success guided sampling reseeds individual environments mid rollout

        if exists(self.dwell):
            self.dwell[indices] = 0
        return self

    def step(
        self,
        obj_pos,
        goal_pos,
        obj_quat = None,
        goal_quat = None,
        lift = None,
        finger_contacts = None,
        support_contact = None
    ):
        obj_pos, goal_pos = cast_tensor(obj_pos), cast_tensor(goal_pos)

        num_envs, device = obj_pos.shape[0], obj_pos.device

        if not exists(self.dwell) or self.dwell.shape[0] != num_envs or self.dwell.device != device:
            self.dwell = torch.zeros(num_envs, dtype = torch.long, device = device)

        pos_error = position_error(obj_pos, goal_pos)
        instant = pos_error <= self.pos_tolerance

        rot_error = None
        if exists(self.rot_tolerance):
            assert exists(obj_quat) and exists(goal_quat), 'rotation tolerance requires quaternions'
            rot_error = quat_geodesic_error(cast_tensor(obj_quat), cast_tensor(goal_quat))
            instant = instant & (rot_error <= self.rot_tolerance)

        if exists(self.min_lift):
            assert exists(lift), 'min_lift requires the object height above its rest pose'
            instant = instant & (cast_tensor(lift) >= self.min_lift)

        if exists(self.min_finger_contacts):
            assert exists(finger_contacts), 'min_finger_contacts requires the number of finger contacts'
            instant = instant & (cast_tensor(finger_contacts) >= self.min_finger_contacts)

        if self.enforce_no_support:
            assert exists(support_contact), 'enforce_no_support requires the table / fixture contact signal'
            instant = instant & ~cast_tensor(support_contact, dtype = torch.bool)

        self.dwell = torch.where(instant, self.dwell + 1, torch.zeros_like(self.dwell))
        success = self.dwell >= self.dwell_steps

        return SuccessMeasure(instant, success, self.dwell.clone(), pos_error, rot_error)
