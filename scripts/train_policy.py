"""Huấn luyện SAC theo bậc. Bậc 1: cốc nằm. Bậc 2: nằm + úp + đứng (khởi tạo từ bậc 1)."""
import argparse
import os
from math import radians

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from cupflip.env import CupFlipEnv
from cupflip.policy import AsymSACPolicy

STAGE_POSES = {1: ("lying",), 2: ("lying", "inverted", "upright")}


class InHandCurriculum(BaseCallback):
    """p_in_hand giảm tuyến tính 0.5 -> 0 trong nửa đầu: học ngược từ cuối (cốc đã trong kẹp) rồi bỏ dần trợ giúp."""

    def __init__(self, total, p0=0.5):
        super().__init__()
        self.total, self.p0 = total, p0

    def _on_step(self):
        if self.n_calls % 200 == 1:
            p = self.p0 * max(0.0, 1 - self.num_timesteps / (0.5 * self.total))
            self.training_env.env_method("set_p_in_hand", p)
        return True


def make_env(poses, kw, p0, vision=None):
    def f():
        # obs_noise ~ sai số mạng thị giác (5°, 5 mm) để chính sách bậc 2 chịu được dự đoán từ camera ở bậc 4
        if vision:  # tinh chỉnh với đầu vào từ camera thật (không thêm nhiễu giả)
            from cupflip.vision.model import load_predictor
            from cupflip.vision.wrapper import VisionObsWrapper
            return Monitor(VisionObsWrapper(CupFlipEnv(poses=poses, p_in_hand=p0, **kw), load_predictor(vision)))
        return Monitor(CupFlipEnv(poses=poses, p_in_hand=p0, obs_noise=(radians(5), 0.005), **kw))
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init")
    ap.add_argument("--fixed-lying-yaw", type=float)
    ap.add_argument("--xy-range", type=float, default=0.10)
    ap.add_argument("--vision", help="CNN .pt để tinh chỉnh với quan sát từ camera")
    ap.add_argument("--learning-starts", type=int, default=5000)
    ap.add_argument("--gradient-steps", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    kw = dict(xy_range=a.xy_range, fixed_lying_yaw=a.fixed_lying_yaw)
    fns = [make_env(STAGE_POSES[a.stage], kw, 0.5, a.vision) for _ in range(a.n_envs)]
    env = (SubprocVecEnv if a.n_envs > 1 else DummyVecEnv)(fns)
    # gamma 0.98: tập ngắn (200 bước), cần nhìn xa vừa phải; mặc định SAC còn lại theo SB3
    hp = dict(learning_rate=3e-4, buffer_size=1_000_000, batch_size=256, learning_starts=a.learning_starts,
              gamma=0.98, gradient_steps=a.gradient_steps)
    if a.init:
        model = SAC.load(a.init, env=env, tensorboard_log=f"{a.out}/tb", **hp)
    else:
        model = SAC(AsymSACPolicy, env, policy_kwargs=dict(share_features_extractor=False), tensorboard_log=f"{a.out}/tb",
                    verbose=1, **hp)
    cbs = [InHandCurriculum(a.steps), CheckpointCallback(max(50_000 // a.n_envs, 1), a.out, "ckpt")]
    model.learn(a.steps, callback=cbs, tb_log_name=".", progress_bar=False)
    model.save(f"{a.out}/final.zip")


if __name__ == "__main__":
    main()
