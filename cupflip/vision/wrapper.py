"""Thay các trường về cốc trong obs bằng dự đoán của CNN từ ảnh camera (chạy ở MỌI bước điều khiển)."""
import gymnasium as gym
import numpy as np

from ..env import OBS_SLICES as S


class VisionObsWrapper(gym.ObservationWrapper):
    def __init__(self, env, predictor):
        super().__init__(env)
        self.predictor = predictor

    def observation(self, obs):
        axis, pos = self.predictor(self.env.unwrapped.render_camera(96))
        o = obs["obs"].copy()
        o[S["cup_pos"]], o[S["cup_axis"]] = pos, axis
        o[S["rel"]] = pos - o[S["grip_pos"]]
        # priv giữ nguyên: chỉ critic dùng; thưởng/thành công vẫn tính từ trạng thái thật trong env
        return dict(obs=o.astype(np.float32), priv=obs["priv"])
