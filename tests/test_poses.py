import numpy as np

from cupflip.poses import cup_axis, sample_cup_qpos


def test_axis_per_pose():
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert np.allclose(cup_axis(sample_cup_qpos("upright", rng)[3:]), (0, 0, 1), atol=1e-6)
        assert np.allclose(cup_axis(sample_cup_qpos("inverted", rng)[3:]), (0, 0, -1), atol=1e-6)
        q = sample_cup_qpos("lying", rng)
        assert abs(cup_axis(q[3:])[2]) < 1e-6
        assert abs(np.linalg.norm(q[3:]) - 1) < 1e-9


def test_xy_within_range():
    rng = np.random.default_rng(1)
    for pose in ("upright", "lying", "inverted"):
        xy = np.array([sample_cup_qpos(pose, rng)[:2] for _ in range(1000)])
        assert np.abs(xy).max() <= 0.10


def test_fixed_lying_yaw():
    rng = np.random.default_rng(2)
    for _ in range(20):
        ax = cup_axis(sample_cup_qpos("lying", rng, fixed_lying_yaw=0.0)[3:])
        assert np.allclose(ax, (1, 0, 0), atol=1e-6) or np.allclose(ax, (-1, 0, 0), atol=1e-6)


def test_rest_height():
    rng = np.random.default_rng(3)
    assert abs(sample_cup_qpos("lying", rng)[2] - 0.04) < 1e-9
    assert abs(sample_cup_qpos("upright", rng)[2] - 0.05) < 1e-9
