import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from cupflip.env import OBS_SLICES, CupFlipEnv
from cupflip.poses import cup_axis

POSES = ("upright", "lying", "inverted")


def test_check_env():
    check_env(CupFlipEnv(poses=POSES), skip_render_check=True)


def test_obs_shapes_and_slices():
    env = CupFlipEnv(poses=POSES)
    o, _ = env.reset(seed=0)
    assert o["obs"].shape == (19,) and o["priv"].shape == (12,)
    q = o["priv"][:4]
    assert np.allclose(o["obs"][OBS_SLICES["cup_axis"]], cup_axis(q), atol=1e-5)
    assert np.allclose(o["obs"][OBS_SLICES["rel"]], o["obs"][OBS_SLICES["cup_pos"]] - o["obs"][OBS_SLICES["grip_pos"]], atol=1e-5)


@pytest.mark.parametrize("pose", POSES)
def test_random_actions_200_steps(pose):
    env = CupFlipEnv(poses=(pose,))
    env.reset(seed=1)
    for _ in range(200):
        o, r, term, trunc, info = env.step(env.action_space.sample())
        assert np.isfinite(o["obs"]).all() and np.isfinite(o["priv"]).all() and np.isfinite(r)
        if term or trunc:
            env.reset()


def test_in_hand_reset_is_grasped():
    env = CupFlipEnv(poses=("lying",), p_in_hand=1.0)
    for s in range(5):
        o, _ = env.reset(seed=s)
        assert o["obs"][OBS_SLICES["contact"]].tolist() == [1.0, 1.0]


def test_out_of_workspace_terminates():
    env = CupFlipEnv()
    env.reset(seed=0)
    env.data.qpos[env._cup_q:env._cup_q + 2] = (0.35, 0.0)
    _, r, term, _, _ = env.step(np.zeros(6))
    assert term and r <= -10


def test_nan_state_terminates():
    env = CupFlipEnv()
    env.reset(seed=0)
    env.data.qvel[:6] = 1e10
    _, r, term, _, _ = env.step(np.zeros(6))
    assert term and r <= -10
    o, _ = env.reset()
    o, *_ = env.step(np.zeros(6))
    assert np.isfinite(o["obs"]).all()


def test_obs_noise_changes_only_cup_fields():
    clean, noisy = CupFlipEnv(), CupFlipEnv(obs_noise=(0.1, 0.01))
    a, _ = clean.reset(seed=3)
    b, _ = noisy.reset(seed=3)
    for k in ("grip_pos", "yaw", "pitch", "finger", "contact"):
        assert np.array_equal(a["obs"][OBS_SLICES[k]], b["obs"][OBS_SLICES[k]]), k
    for k in ("cup_pos", "cup_axis"):
        assert not np.array_equal(a["obs"][OBS_SLICES[k]], b["obs"][OBS_SLICES[k]]), k
    assert np.array_equal(a["priv"], b["priv"])
    assert abs(np.linalg.norm(b["obs"][OBS_SLICES["cup_axis"]]) - 1) < 1e-5


def test_render_camera():
    env = CupFlipEnv()
    env.reset(seed=0)
    img = env.render_camera(96)
    assert img.shape == (96, 96, 3) and img.dtype == np.uint8 and img.std() > 1
