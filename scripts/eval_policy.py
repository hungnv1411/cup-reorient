"""Đánh giá: tỉ lệ thành công theo từng tư thế (không nhiễu quan sát). Dòng cuối stdout là JSON."""
import argparse
import json

import imageio
import numpy as np
from stable_baselines3 import SAC

from cupflip.env import CupFlipEnv
from cupflip.vision.model import load_predictor
from cupflip.vision.wrapper import VisionObsWrapper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--episodes", type=int, default=100, help="số tập cho MỖI tư thế")
    ap.add_argument("--poses", nargs="+", default=["lying", "inverted", "upright"])
    ap.add_argument("--xy-range", type=float, default=0.10)
    ap.add_argument("--fixed-lying-yaw", type=float)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--video")
    ap.add_argument("--vision", help="CNN .pt: thay tư thế cốc thật bằng dự đoán từ camera")
    a = ap.parse_args()
    model = SAC.load(a.model, device="cpu")
    res, frames = {}, []
    for pose in a.poses:
        env = CupFlipEnv(poses=(pose,), xy_range=a.xy_range, fixed_lying_yaw=a.fixed_lying_yaw,
                         render_mode="human" if a.viewer else None)
        if a.vision:
            env = VisionObsWrapper(env, load_predictor(a.vision))
        wins = 0
        for ep in range(a.episodes):
            o, _ = env.reset(seed=ep)
            done, rec = False, bool(a.video) and ep < 3
            while not done:
                if rec:
                    frames.append(env.unwrapped.render_camera(480))
                act, _ = model.predict(o, deterministic=True)
                o, _, term, trunc, info = env.step(act)
                done = term or trunc
            wins += info["success"]
        res[pose] = wins / a.episodes
        print(f"{pose:10s} {res[pose]:.2f}")
        env.close()
    res["overall"] = float(np.mean([res[p] for p in a.poses]))
    print(f"{'overall':10s} {res['overall']:.2f}")
    if a.video:
        imageio.mimsave(a.video, frames, fps=20)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
