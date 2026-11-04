from train_reach import train_reach

# the contrived task is the end-to-end check - it must actually learn, not just run

def test_reach_learns(tmp_path):
    result = train_reach(iterations = 80, output = tmp_path / 'policy.pt', seed = 0)

    assert result['success'] >= 0.5
    assert (tmp_path / 'policy.pt').exists()
