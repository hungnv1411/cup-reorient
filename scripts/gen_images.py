import argparse
import os

from cupflip.vision.data import generate

ap = argparse.ArgumentParser()
ap.add_argument("--n-static", type=int, default=15000)
ap.add_argument("--n-rollout", type=int, default=15000)
ap.add_argument("--policy", help="chính sách bậc 2 (.zip); bỏ trống = hành động ngẫu nhiên")
ap.add_argument("--out", default="data/cup_images.npz")
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
generate(a.n_static, a.n_rollout, a.policy, a.out)
