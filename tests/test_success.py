import math

import torch

from selfplay2perfect import SuccessCriteria
from selfplay2perfect.success import quat_geodesic_error

# tests

def test_instant_success_within_tolerance():
    criteria = SuccessCriteria(pos_tolerance = 0.1)

    goal = torch.zeros(2, 3)
    inside = torch.tensor([[0.05, 0., 0.], [0.09, 0., 0.]])
    outside = torch.tensor([[0.05, 0., 0.], [0.2, 0., 0.]])

    assert criteria.step(inside, goal).instant.all()
    assert not criteria.step(outside, goal).instant.all()

def test_success_requires_dwell():
    criteria = SuccessCriteria(pos_tolerance = 0.1, dwell_steps = 3)

    goal = torch.zeros(1, 3)
    obj = torch.tensor([[0.01, 0., 0.]])

    for expected_dwell in (1, 2):
        measure = criteria.step(obj, goal)
        assert not measure.success.any()
        assert int(measure.dwell) == expected_dwell

    measure = criteria.step(obj, goal)
    assert measure.success.all()
    assert int(measure.dwell) == 3

def test_dwell_resets_on_violation():
    criteria = SuccessCriteria(pos_tolerance = 0.1, dwell_steps = 3)

    goal = torch.zeros(1, 3)
    obj = torch.tensor([[0.01, 0., 0.]])
    out = torch.tensor([[1., 0., 0.]])

    criteria.step(obj, goal)
    criteria.step(obj, goal)

    measure = criteria.step(out, goal)
    assert int(measure.dwell) == 0

    measure = criteria.step(obj, goal)
    assert int(measure.dwell) == 1 and not measure.success.any()

def test_rotation_gate():
    criteria = SuccessCriteria(pos_tolerance = 0.1, rot_tolerance = math.pi / 4)

    goal_pos = torch.zeros(1, 3)
    obj_pos = torch.zeros(1, 3)

    identity = torch.tensor([[1., 0., 0., 0.]])
    quarter_turn = torch.tensor([[math.cos(math.pi / 4), 0., 0., math.sin(math.pi / 4)]])
    half_turn = torch.tensor([[0., 0., 0., 1.]])

    assert criteria.step(obj_pos, goal_pos, identity, identity).instant.all()
    assert not criteria.step(obj_pos, goal_pos, quarter_turn, identity).instant.all()
    assert not criteria.step(obj_pos, goal_pos, half_turn, identity).instant.all()

    # quaternions are double covers - q and -q are the same rotation

    assert math.isclose(float(quat_geodesic_error(-identity, identity)), 0., abs_tol = 1e-6)
    assert math.isclose(float(quat_geodesic_error(half_turn, identity)), math.pi, abs_tol = 1e-6)

def test_lift_gate_keeps_objects_off_the_table():
    criteria = SuccessCriteria(pos_tolerance = 0.1, min_lift = 0.05)

    goal = torch.zeros(2, 3)
    obj = torch.zeros(2, 3)

    measure = criteria.step(obj, goal, lift = torch.tensor([0.01, 0.5]))
    assert measure.instant.tolist() == [False, True]

def test_finger_contact_gate():
    criteria = SuccessCriteria(pos_tolerance = 0.1, min_finger_contacts = 2)

    goal = torch.zeros(2, 3)
    obj = torch.zeros(2, 3)

    measure = criteria.step(obj, goal, finger_contacts = torch.tensor([1, 3]))
    assert measure.instant.tolist() == [False, True]

def test_no_support_gate():
    criteria = SuccessCriteria(pos_tolerance = 0.1, enforce_no_support = True)

    goal = torch.zeros(2, 3)
    obj = torch.zeros(2, 3)

    measure = criteria.step(obj, goal, support_contact = torch.tensor([True, False]))
    assert measure.instant.tolist() == [False, True]

def test_reset_clears_dwell():
    criteria = SuccessCriteria(pos_tolerance = 0.1, dwell_steps = 2)

    goal = torch.zeros(1, 3)
    obj = torch.tensor([[0.01, 0., 0.]])

    criteria.step(obj, goal)
    criteria.reset(1)

    measure = criteria.step(obj, goal)
    assert int(measure.dwell) == 1 and not measure.success.any()

def test_reset_slots_clears_individual_envs():
    criteria = SuccessCriteria(pos_tolerance = 0.1, dwell_steps = 2)

    goal = torch.zeros(2, 3)
    obj = torch.zeros(2, 3)

    criteria.step(obj, goal)
    criteria.reset_slots([1])

    measure = criteria.step(obj, goal)
    assert measure.dwell.tolist() == [2, 1]
    assert measure.success.tolist() == [True, False]
