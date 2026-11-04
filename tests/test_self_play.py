import torch

from selfplay2perfect import SelfPlayGoalProposer

# tests

def test_goals_fall_back_to_own_state_within_radius():
    torch.manual_seed(0)

    proposer = SelfPlayGoalProposer(num_envs = 4, dim_goal = 6, init_radius = 0.1)

    states = torch.zeros(4, 6)
    goals = proposer.propose(states)

    # empty pool - anchored on the states themselves

    distances = (goals - states).norm(dim = -1)

    assert (distances <= 0.1 + 1e-5).all()
    assert (distances > 0.).any()

def test_goals_anchor_on_states_already_achieved():
    torch.manual_seed(0)

    proposer = SelfPlayGoalProposer(num_envs = 2, dim_goal = 3, init_radius = 0.01)

    achieved = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
    proposer.add_states(achieved)
    proposer.add_states(achieved + 0.5)

    goals = proposer.propose(torch.zeros(2, 3))

    all_achieved = torch.cat((achieved, achieved + 0.5))
    distances = torch.cdist(goals, all_achieved)

    assert (distances.min(dim = -1).values <= 0.01 + 1e-5).all()

def test_resample_mask_leaves_other_goals_untouched():
    torch.manual_seed(0)

    proposer = SelfPlayGoalProposer(num_envs = 4, dim_goal = 2, init_radius = 0.1)

    states = torch.zeros(4, 2)
    previous_goals = proposer.propose(states).clone()

    resample = torch.tensor([True, False, False, False])
    goals = proposer.propose(states + 1., resample = resample)

    assert not torch.allclose(goals[0], previous_goals[0])
    assert torch.equal(goals[1:], previous_goals[1:])

def test_radius_widens_on_success_and_contracts_on_timeout():
    proposer = SelfPlayGoalProposer(
        num_envs = 4,
        dim_goal = 1,
        init_radius = 0.1,
        widen_factor = 2.,
        shrink_factor = 0.5
    )

    proposer.update(
        success = torch.tensor([True, True, False, False]),
        timeout = torch.tensor([False, False, True, True])
    )

    assert torch.allclose(proposer.radius, torch.tensor([0.2, 0.2, 0.05, 0.05]))

    proposer.update(success = torch.ones(4, dtype = torch.bool))

    assert torch.allclose(proposer.radius, torch.tensor([0.4, 0.4, 0.1, 0.1]))

def test_radius_stays_within_bounds():
    proposer = SelfPlayGoalProposer(
        num_envs = 2,
        dim_goal = 1,
        init_radius = 0.1,
        min_radius = 0.05,
        max_radius = 0.2,
        widen_factor = 10.,
        shrink_factor = 0.1
    )

    proposer.update(success = torch.ones(2, dtype = torch.bool))
    assert torch.allclose(proposer.radius, torch.full((2,), 0.2))

    proposer.update(success = torch.zeros(2, dtype = torch.bool), timeout = torch.ones(2, dtype = torch.bool))
    assert torch.allclose(proposer.radius, torch.full((2,), 0.05))
