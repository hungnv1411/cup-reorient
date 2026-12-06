import numpy as np

from cupflip.env import OBS_SLICES, CupFlipEnv
from cupflip.vision.wrapper import VisionObsWrapper


class Fake:
    calls = 0

    def __call__(self, img):
        Fake.calls += 1
        assert img.shape == (96, 96, 3) and img.dtype == np.uint8
        return np.array([1.0, 0, 0]), np.array([0, 0, 0.5])


def test_wrapper_replaces_only_cup_fields():
    raw = CupFlipEnv()
    wrapped = VisionObsWrapper(CupFlipEnv(), Fake())
    a, _ = raw.reset(seed=0)
    b, _ = wrapped.reset(seed=0)
    S = OBS_SLICES
    assert np.allclose(b["obs"][S["cup_axis"]], (1, 0, 0)) and np.allclose(b["obs"][S["cup_pos"]], (0, 0, 0.5))
    assert np.allclose(b["obs"][S["rel"]], np.array([0, 0, 0.5]) - a["obs"][S["grip_pos"]], atol=1e-5)
    for k in ("grip_pos", "yaw", "pitch", "finger", "contact"):
        assert np.array_equal(a["obs"][S[k]], b["obs"][S[k]]), k
    assert np.array_equal(a["priv"], b["priv"])


def test_wrapper_calls_predictor_every_step():
    Fake.calls = 0
    env = VisionObsWrapper(CupFlipEnv(), Fake())
    env.reset(seed=0)
    for _ in range(7):
        env.step(env.action_space.sample())
    assert Fake.calls == 8
